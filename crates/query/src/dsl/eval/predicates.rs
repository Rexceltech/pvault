//! Single-Predicate Tier-0 Domain Evaluators (`pvault_query::dsl::eval::predicates`).

use core::num::NonZeroU32;
use pvault_core::types::{
    ClusterId, DomainLocusId, FamilyId, PfamTier, ProteinExistence, SeqId, TaxId,
};
use pvault_storage::metadata::index::{
    ROARING_VIEW_PROBE_MAX_CANDIDATES, filter_bitmap_by_any_view, filter_bitmap_by_view,
    filter_bitmap_excluding_all_views, filter_bitmap_excluding_view,
};
use pvault_storage::metadata::{
    DescriptionScanTerm, FamilyMappingMode, MonotonicRunBitmap, RoaringKeyRange,
};
use roaring::{MultiOps, RoaringBitmap};

use crate::dsl::ast::{
    ArchPattern, ArchTarget, BoundKind, DEFAULT_ARCH_MIN_LINKER_GAP, FieldPredicate,
    FusedDescriptionPredicate, NumericPredicate, PositiveCompOp, PositiveNumericPredicate,
    PredicatePolarity, StringMatchPredicate,
};
use crate::dsl::eval::context::{DslEval, DslVaultEnv};
use pvault_storage::backend::VaultStorage;

enum CompiledArchTarget {
    Wildcard,
    Families {
        family_ids: Vec<u32>,
        seq_bitmap: RoaringBitmap,
    },
}

struct CompiledArchStep {
    target: CompiledArchTarget,
    min_rep: u8,
    max_rep: u8,
    min_linker_gap: i32,
    max_linker_gap: i32,
}

#[derive(Copy, Clone)]
struct ProteinDomainSliceEntry {
    raw_sid: u32,
    locus_id: Option<DomainLocusId>,
    fam_id: Option<FamilyId>,
    env_start: u16,
    env_end: u16,
}

fn parse_accession_domain_bounds(acc: &str) -> Option<[u16; 2]> {
    let (_, range_part) = acc.rsplit_once('/')?;
    let (start_s, end_s) = range_part.split_once('-')?;
    let start: u16 = start_s.parse().ok()?;
    let end: u16 = end_s.parse().ok()?;
    Some([start, end])
}

struct ArchAlignmentCtx<'a> {
    domains: &'a [ProteinDomainSliceEntry],
    steps: &'a [CompiledArchStep],
    dom_opt: Option<&'a pvault_storage::format::DomainSidecarView<'a>>,
    gap_states: usize,
    stride: usize,
    memo: &'a mut [Option<bool>],
}

impl ArchAlignmentCtx<'_> {
    /// Computes the intersected `(min_linker_gap, max_linker_gap)` across all steps strictly after
    /// `prev_step` through `step_idx`, preserving linker constraints even when intermediate
    /// `min_rep == 0` optional/wildcard steps are skipped (`P2-6`).
    #[inline]
    fn effective_linker_gap(&self, prev_step: usize, step_idx: usize) -> (i32, i32) {
        let mut lo = i32::MIN;
        let mut hi = i32::MAX;
        for step in &self.steps[(prev_step + 1)..=step_idx] {
            lo = lo.max(step.min_linker_gap);
            hi = hi.min(step.max_linker_gap);
        }
        (lo, hi)
    }

    fn match_from(&mut self, step_idx: usize, dom_idx: usize, prev_step: Option<usize>) -> bool {
        if step_idx == self.steps.len() {
            return true;
        }
        let gap_state = prev_step.map_or(0, |p| p + 1);
        let memo_idx = step_idx * self.stride + dom_idx * self.gap_states + gap_state;
        if let Some(cached) = self.memo[memo_idx] {
            return cached;
        }

        let step = &self.steps[step_idx];
        let prev_end = prev_step
            .filter(|_| dom_idx > 0)
            .map(|p| (p, self.domains[dom_idx - 1].env_end));
        let mut matched = false;

        if step.min_rep == 0 && self.match_from(step_idx + 1, dom_idx, prev_step) {
            matched = true;
        }

        if !matched {
            for r in 1..=step.max_rep {
                let cur_idx = dom_idx + (r as usize) - 1;
                let Some(&dom_entry) = self.domains.get(cur_idx) else {
                    break;
                };
                let target_matches = match &step.target {
                    CompiledArchTarget::Wildcard => true,
                    CompiledArchTarget::Families {
                        family_ids,
                        seq_bitmap,
                    } => {
                        dom_entry
                            .fam_id
                            .is_some_and(|f| family_ids.contains(&f.get()))
                            || seq_bitmap.contains(dom_entry.raw_sid)
                            || dom_entry
                                .locus_id
                                .zip(self.dom_opt)
                                .is_some_and(|(lid, dom)| {
                                    dom.locus_seq_ids(lid)
                                        .iter()
                                        .any(|&sid| seq_bitmap.contains(sid))
                                })
                    }
                };
                if !target_matches {
                    break;
                }
                if r == 1 {
                    if let Some((p_step, p_end)) = prev_end {
                        let (eff_min_gap, eff_max_gap) =
                            self.effective_linker_gap(p_step, step_idx);
                        let gap = i32::from(dom_entry.env_start) - i32::from(p_end);
                        if gap < eff_min_gap || gap > eff_max_gap {
                            break;
                        }
                    }
                } else {
                    let prev_r_end = self.domains[cur_idx - 1].env_end;
                    let gap = i32::from(dom_entry.env_start) - i32::from(prev_r_end);
                    if gap < DEFAULT_ARCH_MIN_LINKER_GAP {
                        break;
                    }
                }

                if r >= step.min_rep && self.match_from(step_idx + 1, cur_idx + 1, Some(step_idx)) {
                    matched = true;
                    break;
                }
            }
        }

        self.memo[memo_idx] = Some(matched);
        matched
    }
}

/// Evaluates `arch` as a protein-scoped predicate (`INV-ARCH-PROTEIN-SCOPED-7`): whenever the
/// parent protein matches `steps`, emits ALL active domain-slice rows of that protein (respecting
/// `umask`), guaranteeing `eval(arch = A~B~C) ⊆ eval(arch = A~B)` and `eval(arch = A~B) & eval(arch = B~C)`.
fn collect_matched_protein_domains(
    domains: &[ProteinDomainSliceEntry],
    steps: &[CompiledArchStep],
    min_total_domains: usize,
    dom_opt: Option<&pvault_storage::format::DomainSidecarView<'_>>,
    umask: Option<&RoaringBitmap>,
    out_seq_ids: &mut Vec<u32>,
) {
    if domains.len() < min_total_domains {
        return;
    }
    let gap_states = steps.len() + 1;
    let stride = (domains.len() + 1) * gap_states;
    let mut memo = vec![None; steps.len() * stride];
    let max_start = domains.len() - min_total_domains;
    let mut protein_matched = false;
    {
        let mut ctx = ArchAlignmentCtx {
            domains,
            steps,
            dom_opt,
            gap_states,
            stride,
            memo: &mut memo,
        };
        for start_idx in 0..=max_start {
            if ctx.match_from(0, start_idx, None) {
                protein_matched = true;
                break;
            }
        }
    }
    if !protein_matched {
        return;
    }
    for entry in domains {
        if let (Some(lid), Some(dom)) = (entry.locus_id, dom_opt) {
            for &raw_sid in dom.locus_seq_ids(lid) {
                if umask.is_none_or(|u| u.contains(raw_sid)) {
                    out_seq_ids.push(raw_sid);
                }
            }
        } else if umask.is_none_or(|u| u.contains(entry.raw_sid)) {
            out_seq_ids.push(entry.raw_sid);
        }
    }
}

impl<S: VaultStorage, E: DslVaultEnv<S> + ?Sized> DslEval<'_, S, E> {
    const MAX_UNPRUNED_SUBSTRING_SCAN_SEQS: u64 = 1_000_000;

    pub(super) fn eval_tier0_field_predicate(
        self,
        pred: &FieldPredicate,
        candidates: Option<&RoaringBitmap>,
    ) -> anyhow::Result<RoaringBitmap> {
        match pred {
            FieldPredicate::TaxId(np) => Ok(self.eval_tax_id_predicate(np, candidates)),
            FieldPredicate::Clade {
                selectors,
                polarity,
            } => self.eval_clade_predicate(selectors, *polarity, candidates),
            FieldPredicate::Species(sp) => Ok(self.eval_species_predicate(sp, candidates)),
            FieldPredicate::FamilyId(np) => Ok(self.eval_family_id_predicate(np, candidates)),
            FieldPredicate::FamilyName(sp) => self.eval_family_name_predicate(sp, candidates),
            FieldPredicate::ClusterId(np) => Ok(self.eval_cluster_id_predicate(np, candidates)),
            FieldPredicate::SeqId(np) => Ok(self.eval_seq_id_predicate(np, candidates)),
            FieldPredicate::Accession(sp) => self.eval_accession_predicate(sp, candidates),
            FieldPredicate::Gene(sp) => Ok(self.eval_gene_predicate(sp, candidates)),
            FieldPredicate::Ec(sp) => Ok(self.eval_ec_predicate(sp, candidates)),
            FieldPredicate::Location {
                locations,
                polarity,
            } => Ok(self.eval_location_predicate(locations, *polarity, candidates)),
            FieldPredicate::Pe(np) => Ok(self.eval_pe_predicate(np, candidates)),
            FieldPredicate::Reviewed(bp) => {
                Ok(self.eval_reviewed_predicate(bp.effective_value(), candidates))
            }
            FieldPredicate::Has3d(conf_filter) => {
                Ok(self.eval_has_3d_filter(candidates, conf_filter.effective_filter()))
            }
            FieldPredicate::ChainCount(np) => Ok(self.eval_chain_count_predicate(np, candidates)),
            FieldPredicate::Tier { tiers, polarity } => {
                Ok(self.eval_pfam_tier_predicate(tiers, *polarity, candidates))
            }
            FieldPredicate::Description(sp) => self.eval_description_predicate(sp, candidates),
            FieldPredicate::DescriptionFused(fused) => {
                self.eval_description_fused_predicate(fused, candidates)
            }
            FieldPredicate::DomainArch(pat) => self.eval_domain_arch_predicate(pat, candidates),
            _ => Ok(RoaringBitmap::new()),
        }
    }

    #[inline]
    fn apply_polarity_bitmap(
        &self,
        candidates: Option<&RoaringBitmap>,
        pos_bm: RoaringBitmap,
        polarity: PredicatePolarity,
    ) -> RoaringBitmap {
        match (candidates, polarity) {
            (Some(c), PredicatePolarity::Positive) => c & &pos_bm,
            (None, PredicatePolarity::Positive) => pos_bm,
            (Some(c), PredicatePolarity::Negated) => c - &pos_bm,
            (None, PredicatePolarity::Negated) => self.full_universe_bitmap() - pos_bm,
        }
    }

    #[inline]
    fn apply_polarity_bitmap_ref(
        &self,
        candidates: Option<&RoaringBitmap>,
        pos_bm: &RoaringBitmap,
        polarity: PredicatePolarity,
    ) -> RoaringBitmap {
        match (candidates, polarity) {
            (Some(c), PredicatePolarity::Positive) => c & pos_bm,
            (None, PredicatePolarity::Positive) => pos_bm.clone(),
            (Some(c), PredicatePolarity::Negated) => c - pos_bm,
            (None, PredicatePolarity::Negated) => self.full_universe_bitmap() - pos_bm,
        }
    }

    #[inline]
    fn eval_pfam_tier_predicate(
        &self,
        tiers: &[PfamTier],
        polarity: PredicatePolarity,
        candidates: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        if let Some(c) = candidates
            && c.len() <= ROARING_VIEW_PROBE_MAX_CANDIDATES
            && let Some(filtered) = self.reader().filter_pfam_tiers_by_view(
                tiers,
                c,
                matches!(polarity, PredicatePolarity::Negated),
            )
        {
            return filtered;
        }
        let mut pos_bm = RoaringBitmap::new();
        for &t in tiers {
            if let Some(bm) = self.reader().pfam_tier_bitmap(t) {
                pos_bm |= bm.as_ref();
            }
        }
        self.apply_polarity_bitmap(candidates, pos_bm, polarity)
    }

    fn resolve_arch_family_target(
        &self,
        name: &str,
        dom: Option<&pvault_storage::format::DomainSidecarView<'_>>,
    ) -> (Vec<u32>, RoaringBitmap) {
        if name.contains('|') {
            let mut family_ids = Vec::new();
            let mut seq_bitmap = RoaringBitmap::new();
            for alt in name.split('|') {
                let alt_trimmed = alt.trim();
                if alt_trimmed.is_empty() {
                    continue;
                }
                let (fids, bm) = self.resolve_single_arch_family_target(alt_trimmed, dom);
                for fid in fids {
                    if !family_ids.contains(&fid) {
                        family_ids.push(fid);
                    }
                }
                seq_bitmap |= bm;
            }
            family_ids.sort_unstable();
            family_ids.dedup();
            return (family_ids, seq_bitmap);
        }
        self.resolve_single_arch_family_target(name, dom)
    }

    fn resolve_single_arch_family_target(
        &self,
        name: &str,
        dom: Option<&pvault_storage::format::DomainSidecarView<'_>>,
    ) -> (Vec<u32>, RoaringBitmap) {
        let reader = self.reader();
        let meta = reader.metadata();
        let view = reader.index_view();
        let mut family_ids = Vec::new();
        let mut seq_bitmap = RoaringBitmap::new();

        let resolved_fids = meta.resolve_all_family_names(name);
        if !resolved_fids.is_empty() {
            for fid in resolved_fids {
                family_ids.push(fid.get());
                if let Some(bm) = reader.bitmap_for_family_arc(fid) {
                    seq_bitmap |= bm.as_ref();
                } else {
                    seq_bitmap |= self.eval_family_id_predicate(
                        &NumericPredicate::compare(crate::dsl::ast::CompOp::Eq, fid.get()),
                        None,
                    );
                }
            }
            family_ids.sort_unstable();
            family_ids.dedup();
            if let Some(umask) = self.universe_mask() {
                seq_bitmap &= umask;
            }
            return (family_ids, seq_bitmap);
        }

        if let Some(gene_bm) = meta.bitmap_for_gene(name, None)
            && !gene_bm.is_empty()
        {
            for raw_sid in &gene_bm {
                let Some(sid) = SeqId::new(raw_sid) else {
                    continue;
                };
                let fid_opt = dom
                    .and_then(|d| d.family_id_for_seq(sid))
                    .map(pvault_core::types::FamilyId::get)
                    .or_else(|| {
                        let cid = view.cluster_id_for_seq(sid)?;
                        reader.family_for_cluster(cid).map(|(f, _)| f.get())
                    });
                if let Some(fid_u32) = fid_opt
                    && !family_ids.contains(&fid_u32)
                {
                    family_ids.push(fid_u32);
                    seq_bitmap |= self.eval_family_id_predicate(
                        &NumericPredicate::compare(crate::dsl::ast::CompOp::Eq, fid_u32),
                        None,
                    );
                }
            }
            seq_bitmap |= gene_bm;
        }

        if let Some(umask) = self.universe_mask() {
            seq_bitmap &= umask;
        }
        family_ids.sort_unstable();
        family_ids.dedup();
        (family_ids, seq_bitmap)
    }

    fn eval_domain_arch_predicate(
        &self,
        pat: &ArchPattern,
        candidates: Option<&RoaringBitmap>,
    ) -> anyhow::Result<RoaringBitmap> {
        let reader = self.reader();
        let meta = reader.metadata();
        let dom_opt = reader.domain_sidecar();
        if dom_opt.is_none() && meta.family_count() == 0 {
            anyhow::bail!(
                "Cannot evaluate domain architecture filter '{}' on this vault ({} sequences): no companion .pdom domain sidecar or Pfam family index is present (use FROM pfam_a WHERE arch = 'PF1~PF2').",
                pat.raw,
                meta.num_seqs()
            );
        }
        let mut compiled_steps = Vec::with_capacity(pat.steps.len());
        let mut min_total_domains = 0usize;

        for step in &pat.steps {
            min_total_domains += usize::from(step.min_rep);
            let target = match &step.target {
                ArchTarget::Wildcard => CompiledArchTarget::Wildcard,
                ArchTarget::Family(name) => {
                    let (family_ids, seq_bitmap) =
                        self.resolve_arch_family_target(name, dom_opt.as_ref());
                    if step.min_rep >= 1 && family_ids.is_empty() && seq_bitmap.is_empty() {
                        return Ok(self.apply_polarity_bitmap(
                            candidates,
                            RoaringBitmap::new(),
                            pat.polarity,
                        ));
                    }
                    CompiledArchTarget::Families {
                        family_ids,
                        seq_bitmap,
                    }
                }
            };
            compiled_steps.push(CompiledArchStep {
                target,
                min_rep: step.min_rep,
                max_rep: step.max_rep,
                min_linker_gap: step.min_linker_gap,
                max_linker_gap: step.max_linker_gap,
            });
        }

        // Both positive `arch = X` and negated `arch != X` emit strictly the matched domain
        // sequences before applying polarity, preserving `eval(arch != X) == eval(NOT (arch = X))`
        // (`INV-DSL-SEMANTIC-TOTALITY-4`).
        let pos_bm = if let Some(ref dom) = dom_opt
            && dom.has_protein_csr()
        {
            self.eval_domain_arch_with_csr(dom, &compiled_steps, min_total_domains, candidates)
        } else {
            self.eval_domain_arch_fallback(
                dom_opt.as_ref(),
                &compiled_steps,
                min_total_domains,
                candidates,
            )
        };

        Ok(self.apply_polarity_bitmap(candidates, pos_bm, pat.polarity))
    }

    fn eval_domain_arch_with_csr(
        &self,
        dom: &pvault_storage::format::DomainSidecarView<'_>,
        compiled_steps: &[CompiledArchStep],
        min_total_domains: usize,
        pos_candidates: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        let reader = self.reader();
        let view = reader.index_view();
        let anchor_bm = compiled_steps
            .iter()
            .filter(|s| s.min_rep >= 1)
            .filter_map(|s| match &s.target {
                CompiledArchTarget::Families { seq_bitmap, .. } => Some(seq_bitmap),
                CompiledArchTarget::Wildcard => None,
            })
            .min_by_key(|bm| bm.len());
        let seed_bm_opt = match (anchor_bm, pos_candidates) {
            (Some(a), Some(c)) => Some(if c.len() < a.len() { c } else { a }),
            (Some(a), None) => Some(a),
            (None, Some(c)) if c.len() < u64::from(dom.num_proteins()) => Some(c),
            (None, _) => None,
        };
        let candidate_pids: Vec<u32> = if let Some(seed_bm) = seed_bm_opt {
            let mut pids = Vec::with_capacity(usize::try_from(seed_bm.len()).unwrap_or(0));
            for raw_sid in seed_bm {
                if let Some(sid) = SeqId::new(raw_sid)
                    && let Some(pid) = dom.protein_id_for_seq(sid)
                {
                    pids.push(pid);
                }
            }
            pids.sort_unstable();
            pids.dedup();
            pids
        } else {
            (0..dom.num_proteins()).collect()
        };

        let mut matched_seq_ids = Vec::new();
        let mut dom_scratch = Vec::with_capacity(8);
        let umask = self.universe_mask();
        let all_loci = dom.loci();
        for pid in candidate_pids {
            let locus_range = dom.protein_locus_range(pid);
            if locus_range.len() < min_total_domains {
                continue;
            }
            dom_scratch.clear();
            for locus_idx in locus_range {
                let Some(locus) = all_loci.get(locus_idx) else {
                    continue;
                };
                let Some((sid, span_opt)) =
                    dom.resolve_active_locus_for_mask(locus_idx, locus, umask)
                else {
                    continue;
                };
                let fam_id = FamilyId::new(locus.family_id)
                    .or_else(|| dom.family_id_for_seq(sid))
                    .or_else(|| {
                        let cid = view.cluster_id_for_seq(sid)?;
                        reader.family_for_cluster(cid).map(|(f, _)| f)
                    });
                let [env_start, env_end] =
                    span_opt.map_or([1, u16::MAX], |s| [s.start_1based(), s.end_1based()]);
                let locus_id = u32::try_from(locus_idx).ok().and_then(DomainLocusId::new);
                dom_scratch.push(ProteinDomainSliceEntry {
                    raw_sid: sid.get(),
                    locus_id,
                    fam_id,
                    env_start,
                    env_end,
                });
            }
            collect_matched_protein_domains(
                &dom_scratch,
                compiled_steps,
                min_total_domains,
                Some(dom),
                umask,
                &mut matched_seq_ids,
            );
        }

        matched_seq_ids.sort_unstable();
        matched_seq_ids.dedup();
        RoaringBitmap::from_sorted_iter(matched_seq_ids).unwrap_or_default()
    }

    fn eval_domain_arch_fallback(
        &self,
        dom_opt: Option<&pvault_storage::format::DomainSidecarView<'_>>,
        compiled_steps: &[CompiledArchStep],
        min_total_domains: usize,
        pos_candidates: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        const MAX_ANCHOR_PREFIX_PROBES: usize = 16_384;

        let reader = self.reader();
        let meta = reader.metadata();

        let anchor_bm = compiled_steps
            .iter()
            .filter(|s| s.min_rep >= 1)
            .filter_map(|s| match &s.target {
                CompiledArchTarget::Families { seq_bitmap, .. } => Some(seq_bitmap),
                CompiledArchTarget::Wildcard => None,
            })
            .min_by_key(|bm| bm.len());
        let seed_bm_opt = match (anchor_bm, pos_candidates) {
            (Some(a), Some(c)) => Some(if c.len() < a.len() { c } else { a }),
            (Some(a), None) => Some(a),
            (None, Some(c)) => Some(c),
            (None, None) => None,
        };

        let mut by_protein: std::collections::HashMap<String, Vec<ProteinDomainSliceEntry>> =
            std::collections::HashMap::new();
        if let Some(seed_bm) = seed_bm_opt {
            for raw_sid in seed_bm {
                if let Some(sid) = SeqId::new(raw_sid)
                    && let Ok(acc) = meta.get_accession(sid)
                {
                    let stem =
                        pvault_storage::format::extract_uniprot_protein_stem(&acc).to_owned();
                    by_protein.entry(stem).or_default();
                }
            }
            if by_protein.is_empty() {
                return RoaringBitmap::new();
            }
        }

        // Always load ALL domains of every candidate protein (even when `!has_wildcard`) so
        // intervening non-matching domains (e.g. `A~C~B` against `A~B`) are never dropped (`P2-6`).
        let mut union_bm = RoaringBitmap::new();
        if seed_bm_opt.is_some() && by_protein.len() <= MAX_ANCHOR_PREFIX_PROBES {
            let umask = self.universe_mask();
            for stem in by_protein.keys() {
                for (sid, _) in meta.scan_accession_prefix(stem, NonZeroU32::MAX) {
                    let raw_sid = sid.get();
                    if umask.is_none_or(|u| u.contains(raw_sid)) {
                        union_bm.insert(raw_sid);
                    }
                }
            }
        } else {
            union_bm = self.full_universe_bitmap();
        }

        self.populate_fallback_protein_domains(
            dom_opt,
            &union_bm,
            seed_bm_opt.is_some(),
            &mut by_protein,
        );

        let mut matched_seq_ids = Vec::new();
        for mut domains in by_protein.into_values() {
            if domains.len() < min_total_domains {
                continue;
            }
            domains.sort_unstable_by_key(|d| (d.env_start, d.env_end, d.raw_sid));
            collect_matched_protein_domains(
                &domains,
                compiled_steps,
                min_total_domains,
                None,
                self.universe_mask(),
                &mut matched_seq_ids,
            );
        }

        matched_seq_ids.sort_unstable();
        matched_seq_ids.dedup();
        RoaringBitmap::from_sorted_iter(matched_seq_ids).unwrap_or_default()
    }

    fn populate_fallback_protein_domains(
        &self,
        dom_opt: Option<&pvault_storage::format::DomainSidecarView<'_>>,
        union_bm: &RoaringBitmap,
        has_seed_filter: bool,
        by_protein: &mut std::collections::HashMap<String, Vec<ProteinDomainSliceEntry>>,
    ) {
        let reader = self.reader();
        let meta = reader.metadata();
        let view = reader.index_view();
        for raw_sid in union_bm {
            let Some(sid) = SeqId::new(raw_sid) else {
                continue;
            };
            let Ok(acc) = meta.get_accession(sid) else {
                continue;
            };
            let stem_ref = pvault_storage::format::extract_uniprot_protein_stem(&acc);
            if has_seed_filter && !by_protein.contains_key(stem_ref) {
                continue;
            }
            let fam_id = dom_opt.and_then(|d| d.family_id_for_seq(sid)).or_else(|| {
                let cid = view.cluster_id_for_seq(sid)?;
                reader.family_for_cluster(cid).map(|(f, _)| f)
            });
            let [env_start, env_end] = dom_opt
                .and_then(|d| d.domain_bounds_for_seq(sid))
                .map(|(s, e)| [s.get(), e.get()])
                .or_else(|| parse_accession_domain_bounds(&acc))
                .unwrap_or([1, u16::MAX]);
            by_protein
                .entry(stem_ref.to_owned())
                .or_default()
                .push(ProteinDomainSliceEntry {
                    raw_sid,
                    locus_id: None,
                    fam_id,
                    env_start,
                    env_end,
                });
        }
    }

    fn eval_clade_predicate(
        &self,
        selectors: &[pvault_storage::taxonomy::CladeSelector],
        polarity: PredicatePolarity,
        candidates: Option<&RoaringBitmap>,
    ) -> anyhow::Result<RoaringBitmap> {
        let meta = self.reader().metadata();
        if let [sel] = selectors {
            if let Some(c) = candidates
                && let Some(filtered) = meta.try_filter_candidates_by_clade(
                    c,
                    sel,
                    matches!(polarity, PredicatePolarity::Negated),
                )?
            {
                return Ok(filtered);
            }
            let bm = meta.eval_clade_bitmap(sel)?;
            if candidates.is_none() && matches!(polarity, PredicatePolarity::Positive) {
                return Ok(std::sync::Arc::unwrap_or_clone(bm));
            }
            return Ok(self.apply_polarity_bitmap_ref(candidates, bm.as_ref(), polarity));
        }
        let mut pos_bm = RoaringBitmap::new();
        for sel in selectors {
            let bm = meta.eval_clade_bitmap(sel)?;
            if pos_bm.is_empty() {
                pos_bm.clone_from(bm.as_ref());
            } else {
                pos_bm |= bm.as_ref();
            }
        }
        Ok(self.apply_polarity_bitmap(candidates, pos_bm, polarity))
    }

    #[inline]
    fn eval_reviewed_predicate(
        &self,
        want_reviewed: bool,
        candidates: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        let meta = self.reader().metadata();
        if let Some(c) = candidates
            && c.len() <= ROARING_VIEW_PROBE_MAX_CANDIDATES
        {
            return match (meta.reviewed_bitmap_view(), want_reviewed) {
                (Some(view), true) => filter_bitmap_by_view(c, &view),
                (Some(view), false) => filter_bitmap_excluding_view(c, &view),
                (None, true) => RoaringBitmap::new(),
                (None, false) => c.clone(),
            };
        }
        let rev_bm = meta.bitmap_for_reviewed();
        match (candidates, want_reviewed) {
            (Some(c), true) => c & rev_bm,
            (None, true) => rev_bm.clone(),
            (Some(c), false) => c - rev_bm,
            (None, false) => self.full_universe_bitmap() - rev_bm,
        }
    }

    #[inline]
    fn eval_pe_predicate(
        &self,
        np: &NumericPredicate<u8>,
        candidates: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        let meta = self.reader().metadata();
        let (pos_pred, polarity) = np.split_negation();
        if let Some(c) = candidates
            && c.len() <= ROARING_VIEW_PROBE_MAX_CANDIDATES
        {
            let views: Vec<_> = ProteinExistence::ALL
                .into_iter()
                .filter(|pe| pos_pred.matches_ord(pe.as_u8()))
                .filter_map(|pe| meta.pe_bitmap_view(pe))
                .collect();
            return match polarity {
                PredicatePolarity::Positive => filter_bitmap_by_any_view(c, &views),
                PredicatePolarity::Negated => filter_bitmap_excluding_all_views(c, &views),
            };
        }
        let pos_bm = ProteinExistence::ALL
            .into_iter()
            .filter(|pe| pos_pred.matches_ord(pe.as_u8()))
            .map(|pe| meta.bitmap_for_pe(pe))
            .symmetric_difference();
        self.apply_polarity_bitmap(candidates, pos_bm, polarity)
    }

    #[inline]
    fn eval_gene_predicate(
        &self,
        sp: &StringMatchPredicate,
        candidates: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        let meta = self.reader().metadata();
        let key_range = candidates.and_then(RoaringKeyRange::from_bitmap);
        let (pos_bm, polarity) = match sp {
            StringMatchPredicate::Exact { pattern, polarity } => {
                let kr = (*polarity == PredicatePolarity::Positive)
                    .then_some(key_range)
                    .flatten();
                let bm = meta.bitmap_for_gene(pattern, kr).unwrap_or_default();
                (bm, *polarity)
            }
            StringMatchPredicate::Prefix { prefix, polarity } => {
                let kr = (*polarity == PredicatePolarity::Positive)
                    .then_some(key_range)
                    .flatten();
                let bm = meta.bitmap_for_gene_prefix(prefix, kr);
                (bm, *polarity)
            }
            StringMatchPredicate::InSet { values, polarity } => {
                let kr = (*polarity == PredicatePolarity::Positive)
                    .then_some(key_range)
                    .flatten();
                let mut norm: Vec<String> = values
                    .iter()
                    .map(|v| v.as_str().to_ascii_uppercase())
                    .collect();
                norm.sort_unstable();
                norm.dedup();
                let u = norm
                    .iter()
                    .filter_map(|v| meta.bitmap_for_gene(v, kr))
                    .filter(|bm| !bm.is_empty())
                    .union();
                (u, *polarity)
            }
            StringMatchPredicate::Contains { needle, polarity } => {
                let kr = (*polarity == PredicatePolarity::Positive)
                    .then_some(key_range)
                    .flatten();
                let pos_sp = StringMatchPredicate::Contains {
                    needle: needle.clone(),
                    polarity: PredicatePolarity::Positive,
                };
                let u = (0..meta.gene_count())
                    .filter(|&idx| {
                        meta.gene_name_at(idx)
                            .is_some_and(|gname| pos_sp.matches_str(gname))
                    })
                    .filter_map(|idx| meta.bitmap_for_gene_index(idx, kr))
                    .filter(|bm| !bm.is_empty())
                    .union();
                (u, *polarity)
            }
            StringMatchPredicate::Suffix { suffix, polarity } => {
                let kr = (*polarity == PredicatePolarity::Positive)
                    .then_some(key_range)
                    .flatten();
                let pos_sp = StringMatchPredicate::Suffix {
                    suffix: suffix.clone(),
                    polarity: PredicatePolarity::Positive,
                };
                let u = (0..meta.gene_count())
                    .filter(|&idx| {
                        meta.gene_name_at(idx)
                            .is_some_and(|gname| pos_sp.matches_str(gname))
                    })
                    .filter_map(|idx| meta.bitmap_for_gene_index(idx, kr))
                    .filter(|bm| !bm.is_empty())
                    .union();
                (u, *polarity)
            }
            StringMatchPredicate::AnyNonEmpty { polarity } => {
                let kr = (*polarity == PredicatePolarity::Positive)
                    .then_some(key_range)
                    .flatten();
                let u = (0..meta.gene_count())
                    .filter(|&idx| meta.gene_name_at(idx).is_some_and(|g| !g.is_empty()))
                    .filter_map(|idx| meta.bitmap_for_gene_index(idx, kr))
                    .filter(|bm| !bm.is_empty())
                    .union();
                (u, *polarity)
            }
        };
        self.apply_polarity_bitmap(candidates, pos_bm, polarity)
    }

    #[inline]
    fn eval_location_predicate(
        &self,
        locations: &[pvault_core::types::SubcellularLocation],
        polarity: PredicatePolarity,
        candidates: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        let meta = self.reader().metadata();
        if let Some(c) = candidates
            && c.len() <= ROARING_VIEW_PROBE_MAX_CANDIDATES
        {
            let views: Vec<_> = locations
                .iter()
                .filter_map(|&loc| meta.location_bitmap_view(loc))
                .collect();
            return match polarity {
                PredicatePolarity::Positive => filter_bitmap_by_any_view(c, &views),
                PredicatePolarity::Negated => filter_bitmap_excluding_all_views(c, &views),
            };
        }
        let mut pos_bm = RoaringBitmap::new();
        for &loc in locations {
            pos_bm |= meta.bitmap_for_location(loc);
        }
        self.apply_polarity_bitmap(candidates, pos_bm, polarity)
    }

    fn clean_ec_query(raw: &str) -> &str {
        let s = raw.trim();
        if s.len() >= 3
            && s.as_bytes()
                .get(..2)
                .is_some_and(|b| b.eq_ignore_ascii_case(b"ec"))
            && let Some(after) = s.get(2..)
        {
            let rest = after.trim_start();
            let rest = rest
                .strip_prefix(':')
                .or_else(|| rest.strip_prefix('='))
                .unwrap_or(rest)
                .trim_start();
            if !rest.is_empty() {
                return rest;
            }
        }
        s
    }

    fn wildcard_ec_prefix(clean: &str) -> Option<&str> {
        let mut cur = clean;
        let mut stripped = false;
        while let Some(stem) = cur.strip_suffix(".*") {
            cur = stem;
            stripped = true;
        }
        if stripped && !cur.is_empty() {
            let end_with_dot = cur.len() + 1;
            clean.get(..end_with_dot)
        } else {
            None
        }
    }

    fn eval_literal_ec_prefix(
        meta: &pvault_storage::metadata::index::MetadataIndex,
        pfx: &str,
        kr: Option<RoaringKeyRange>,
    ) -> RoaringBitmap {
        let count = meta.ec_count();
        if count == 0 || pfx.is_empty() {
            return RoaringBitmap::new();
        }
        let pfx_bytes = pfx.as_bytes();
        // `meta.ec_name_at(idx)` is sorted lexicographically in uppercase ASCII; find first entry
        // >= `pfx` (case-insensitive) in O(log E) and scan the contiguous matching prefix run.
        let mut lo = 0usize;
        let mut hi = count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let ord = meta.ec_name_at(mid).map_or(core::cmp::Ordering::Less, |e| {
                e.bytes()
                    .map(|b| b.to_ascii_uppercase())
                    .cmp(pfx_bytes.iter().map(u8::to_ascii_uppercase))
            });
            if ord == core::cmp::Ordering::Less {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let mut bitmaps = Vec::new();
        for idx in lo..count {
            let Some(ename) = meta.ec_name_at(idx) else {
                break;
            };
            let eb = ename.as_bytes();
            if eb.len() < pfx_bytes.len() || !eb[..pfx_bytes.len()].eq_ignore_ascii_case(pfx_bytes)
            {
                break;
            }
            if let Some(bm) = meta.bitmap_for_ec_index(idx, kr)
                && !bm.is_empty()
            {
                bitmaps.push(bm);
            }
        }
        bitmaps.into_iter().union()
    }

    #[inline]
    fn eval_ec_predicate(
        &self,
        sp: &StringMatchPredicate,
        candidates: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        let meta = self.reader().metadata();
        let key_range = candidates.and_then(RoaringKeyRange::from_bitmap);
        let (pos_bm, polarity) = match sp {
            StringMatchPredicate::Exact { pattern, polarity } => {
                let kr = (*polarity == PredicatePolarity::Positive)
                    .then_some(key_range)
                    .flatten();
                let clean = Self::clean_ec_query(pattern);
                let bm = if let Some(pfx) = Self::wildcard_ec_prefix(clean) {
                    meta.bitmap_for_ec_prefix(pfx, kr)
                } else {
                    meta.bitmap_for_ec(clean, kr).unwrap_or_default()
                };
                (bm, *polarity)
            }
            StringMatchPredicate::Prefix { prefix, polarity } => {
                let kr = (*polarity == PredicatePolarity::Positive)
                    .then_some(key_range)
                    .flatten();
                let clean = Self::clean_ec_query(prefix);
                let pfx = Self::wildcard_ec_prefix(clean).unwrap_or(clean);
                let bm = if pfx.ends_with('-') {
                    Self::eval_literal_ec_prefix(meta, pfx, kr)
                } else {
                    meta.bitmap_for_ec_prefix(pfx, kr)
                };
                (bm, *polarity)
            }
            StringMatchPredicate::InSet { values, polarity } => {
                let kr = (*polarity == PredicatePolarity::Positive)
                    .then_some(key_range)
                    .flatten();
                let u = values
                    .iter()
                    .map(|v| {
                        let clean = Self::clean_ec_query(v);
                        if let Some(pfx) = Self::wildcard_ec_prefix(clean) {
                            meta.bitmap_for_ec_prefix(pfx, kr)
                        } else {
                            meta.bitmap_for_ec(clean, kr).unwrap_or_default()
                        }
                    })
                    .filter(|bm| !bm.is_empty())
                    .union();
                (u, *polarity)
            }
            StringMatchPredicate::Contains { needle, polarity } => {
                let kr = (*polarity == PredicatePolarity::Positive)
                    .then_some(key_range)
                    .flatten();
                let clean = Self::clean_ec_query(needle);
                let pos_sp = StringMatchPredicate::Contains {
                    needle: clean.to_owned(),
                    polarity: PredicatePolarity::Positive,
                };
                let u = (0..meta.ec_count())
                    .filter(|&idx| {
                        meta.ec_name_at(idx)
                            .is_some_and(|ename| pos_sp.matches_str(ename))
                    })
                    .filter_map(|idx| meta.bitmap_for_ec_index(idx, kr))
                    .filter(|bm| !bm.is_empty())
                    .union();
                (u, *polarity)
            }
            StringMatchPredicate::Suffix { suffix, polarity } => {
                let kr = (*polarity == PredicatePolarity::Positive)
                    .then_some(key_range)
                    .flatten();
                let clean = Self::clean_ec_query(suffix);
                let pos_sp = StringMatchPredicate::Suffix {
                    suffix: clean.to_owned(),
                    polarity: PredicatePolarity::Positive,
                };
                let u = (0..meta.ec_count())
                    .filter(|&idx| {
                        meta.ec_name_at(idx)
                            .is_some_and(|ename| pos_sp.matches_str(ename))
                    })
                    .filter_map(|idx| meta.bitmap_for_ec_index(idx, kr))
                    .filter(|bm| !bm.is_empty())
                    .union();
                (u, *polarity)
            }
            StringMatchPredicate::AnyNonEmpty { polarity } => {
                let kr = (*polarity == PredicatePolarity::Positive)
                    .then_some(key_range)
                    .flatten();
                let u = (0..meta.ec_count())
                    .filter(|&idx| meta.ec_name_at(idx).is_some_and(|e| !e.is_empty()))
                    .filter_map(|idx| meta.bitmap_for_ec_index(idx, kr))
                    .filter(|bm| !bm.is_empty())
                    .union();
                (u, *polarity)
            }
        };
        self.apply_polarity_bitmap(candidates, pos_bm, polarity)
    }

    #[inline]
    fn eval_tax_id_candidates_with_view(
        meta: &pvault_storage::metadata::index::MetadataIndex,
        np: &NumericPredicate<TaxId>,
        candidates: &RoaringBitmap,
    ) -> Option<RoaringBitmap> {
        match (&np.pred, np.polarity) {
            (
                PositiveNumericPredicate::Compare {
                    op: PositiveCompOp::Eq,
                    val,
                },
                PredicatePolarity::Positive,
            ) => Some(
                meta.tax_bitmap_view(*val)
                    .map_or_else(RoaringBitmap::new, |v| {
                        filter_bitmap_by_view(candidates, &v)
                    }),
            ),
            (
                PositiveNumericPredicate::Compare {
                    op: PositiveCompOp::Eq,
                    val,
                },
                PredicatePolarity::Negated,
            ) => Some(meta.tax_bitmap_view(*val).map_or_else(
                || candidates.clone(),
                |v| filter_bitmap_excluding_view(candidates, &v),
            )),
            (PositiveNumericPredicate::InSet { values }, PredicatePolarity::Positive) => {
                let views: Vec<_> = values
                    .iter()
                    .filter_map(|&tid| meta.tax_bitmap_view(tid))
                    .collect();
                Some(filter_bitmap_by_any_view(candidates, &views))
            }
            (PositiveNumericPredicate::InSet { values }, PredicatePolarity::Negated) => {
                let views: Vec<_> = values
                    .iter()
                    .filter_map(|&tid| meta.tax_bitmap_view(tid))
                    .collect();
                Some(filter_bitmap_excluding_all_views(candidates, &views))
            }
            _ => None,
        }
    }

    fn scan_tax_id_ranks_matching(
        meta: &pvault_storage::metadata::index::MetadataIndex,
        kr: Option<RoaringKeyRange>,
        np: &PositiveNumericPredicate<TaxId>,
    ) -> RoaringBitmap {
        (0..meta.tax_count())
            .filter(|&idx| {
                meta.tax_entry_by_index(idx)
                    .is_some_and(|(tid, _)| np.matches_ord(tid))
                    && kr.is_none_or(|range| meta.tax_bitmap_has_key_range_by_rank(idx, range))
            })
            .filter_map(|idx| meta.bitmap_for_tax_rank(idx))
            .filter(|bm| !bm.is_empty())
            .symmetric_difference()
    }

    fn eval_tax_id_predicate(
        &self,
        np: &NumericPredicate<TaxId>,
        candidates: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        let meta = self.reader().metadata();
        if let Some(c) = candidates
            && c.len() <= ROARING_VIEW_PROBE_MAX_CANDIDATES
            && let Some(filtered) = Self::eval_tax_id_candidates_with_view(meta, np, c)
        {
            return filtered;
        }
        let tax_bm = match (&np.pred, np.polarity) {
            (
                PositiveNumericPredicate::Compare {
                    op: PositiveCompOp::Eq,
                    val,
                },
                PredicatePolarity::Positive,
            ) => {
                let Some(bm) = meta.bitmap_for_tax_arc(*val) else {
                    return RoaringBitmap::new();
                };
                return match candidates {
                    Some(c) => c & bm.as_ref(),
                    None => std::sync::Arc::unwrap_or_clone(bm),
                };
            }
            (
                PositiveNumericPredicate::Compare {
                    op: PositiveCompOp::Eq,
                    val,
                },
                PredicatePolarity::Negated,
            ) => {
                let mut base = candidates
                    .cloned()
                    .unwrap_or_else(|| self.full_universe_bitmap());
                if let Some(ex) = meta.bitmap_for_tax_arc(*val) {
                    base -= ex.as_ref();
                }
                return base;
            }
            (PositiveNumericPredicate::InSet { values }, PredicatePolarity::Positive) => {
                let mut tids = values.clone();
                tids.sort_unstable();
                tids.dedup();
                let arcs: Vec<std::sync::Arc<RoaringBitmap>> = tids
                    .into_iter()
                    .filter_map(|tid| meta.bitmap_for_tax_arc(tid))
                    .collect();
                arcs.iter()
                    .map(std::sync::Arc::as_ref)
                    .symmetric_difference()
            }
            (PositiveNumericPredicate::InSet { values }, PredicatePolarity::Negated) => {
                let mut base = candidates
                    .cloned()
                    .unwrap_or_else(|| self.full_universe_bitmap());
                for &tid in values {
                    if let Some(ex) = meta.bitmap_for_tax_arc(tid) {
                        base -= ex.as_ref();
                    }
                }
                return base;
            }
            (pos_pred, polarity) => {
                let kr = candidates.and_then(RoaringKeyRange::from_bitmap);
                let pos_bm = Self::scan_tax_id_ranks_matching(meta, kr, pos_pred);
                return self.apply_polarity_bitmap(candidates, pos_bm, polarity);
            }
        };
        match candidates {
            Some(c) => c & &tax_bm,
            None => tax_bm,
        }
    }

    const MAX_SUFFIX_POSTVERIFY_HITS: u64 = 65_536;

    fn scan_species_by_rank(
        meta: &pvault_storage::metadata::index::MetadataIndex,
        kr: Option<RoaringKeyRange>,
        mut pred: impl FnMut(usize, TaxId) -> bool,
    ) -> RoaringBitmap {
        let mut bitmaps = Vec::new();
        for rank_idx in 0..meta.tax_count() {
            let Some((tax_id, _)) = meta.tax_entry_by_index(rank_idx) else {
                continue;
            };
            if kr.is_some_and(|range| !meta.tax_bitmap_has_key_range_by_rank(rank_idx, range)) {
                continue;
            }
            if pred(rank_idx, tax_id)
                && let Some(bm) = meta.bitmap_for_tax_rank(rank_idx)
                && !bm.is_empty()
            {
                bitmaps.push(bm);
            }
        }
        bitmaps.into_iter().union()
    }

    fn scan_species_with_matcher(
        meta: &pvault_storage::metadata::index::MetadataIndex,
        kr: Option<RoaringKeyRange>,
        exact_terms: Option<&[&str]>,
        match_decimal: bool,
        mut matcher: impl FnMut(&str) -> bool,
    ) -> RoaringBitmap {
        let prematched = pvault_storage::metadata::collect_matching_species_alias_tax_ids(
            exact_terms,
            &mut matcher,
        );
        Self::scan_species_by_rank(meta, kr, |rank_idx, tax_id| {
            pvault_storage::metadata::species_tax_matches_matcher(
                meta,
                rank_idx,
                tax_id,
                &prematched,
                match_decimal,
                &mut matcher,
            )
        })
    }

    /// Evaluates `species` predicates across `Exact`, `InSet`, `Prefix`, `Suffix`, `Contains`, and
    /// `AnyNonEmpty` using one unified mnemonic + organism-name matcher (`INV-SPECIES-MNEMONIC-UNIFIED-8`).
    fn eval_species_predicate(
        &self,
        sp: &StringMatchPredicate,
        candidates: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        let meta = self.reader().metadata();
        let kr = candidates.and_then(RoaringKeyRange::from_bitmap);
        let (pos_sp, is_negated) = sp.split_negation();
        let polarity = if is_negated {
            PredicatePolarity::Negated
        } else {
            PredicatePolarity::Positive
        };
        let pos_bm = match &pos_sp {
            StringMatchPredicate::AnyNonEmpty { .. } => {
                Self::scan_species_by_rank(meta, kr, |_, _| true)
            }
            StringMatchPredicate::Exact { pattern, .. } => {
                if pattern.is_empty() {
                    RoaringBitmap::new()
                } else {
                    // Gate `UniProtReferenceTable::lookup_mnemonic_tax_id` (which internally trims)
                    // so boundary-whitespace literals never match trimmed mnemonics (`INV-SPECIES-MNEMONIC-UNIFIED-8`).
                    let exact_slice: &[&str] = if pattern.trim() == pattern.as_str() {
                        &[pattern.as_str()]
                    } else {
                        &[]
                    };
                    Self::scan_species_with_matcher(
                        meta,
                        kr,
                        Some(exact_slice),
                        pattern.bytes().all(|b| b.is_ascii_digit()),
                        |cand| cand.eq_ignore_ascii_case(pattern),
                    )
                }
            }
            StringMatchPredicate::InSet { values, .. } => {
                let terms: Vec<&str> = values
                    .iter()
                    .map(crate::dsl::ast::ExactLiteral::as_str)
                    .filter(|s| !s.is_empty())
                    .collect();
                if terms.is_empty() {
                    RoaringBitmap::new()
                } else {
                    let exact_mnemonic_terms: Vec<&str> =
                        terms.iter().copied().filter(|t| t.trim() == *t).collect();
                    let match_decimal = terms.iter().any(|t| t.bytes().all(|b| b.is_ascii_digit()));
                    Self::scan_species_with_matcher(
                        meta,
                        kr,
                        Some(&exact_mnemonic_terms),
                        match_decimal,
                        |cand| terms.iter().any(|t| cand.eq_ignore_ascii_case(t)),
                    )
                }
            }
            StringMatchPredicate::Prefix { prefix: raw, .. }
            | StringMatchPredicate::Suffix { suffix: raw, .. }
            | StringMatchPredicate::Contains { needle: raw, .. } => {
                if raw.is_empty() {
                    RoaringBitmap::new()
                } else {
                    Self::scan_species_with_matcher(
                        meta,
                        kr,
                        None,
                        raw.bytes().all(|b| b.is_ascii_digit()),
                        |cand| pos_sp.matches_str(cand),
                    )
                }
            }
        };
        self.apply_polarity_bitmap(candidates, pos_bm, polarity)
    }

    #[inline]
    fn eval_family_id_predicate(
        &self,
        np: &NumericPredicate<u32>,
        candidates: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        let reader = self.reader();
        let view = reader.index_view();
        let meta = reader.metadata();
        let is_identity_cluster_family = matches!(
            meta.family_mapping_mode(),
            FamilyMappingMode::IdentityClusterCentroid | FamilyMappingMode::ExplicitFamilyNames
        );
        let total_fams = match meta.family_mapping_mode() {
            FamilyMappingMode::IdentityClusterCentroid => {
                u32::try_from(view.num_clusters()).unwrap_or(u32::MAX)
            }
            FamilyMappingMode::ExplicitFamilyNames => {
                u32::try_from(meta.family_count().min(view.num_clusters())).unwrap_or(u32::MAX)
            }
            FamilyMappingMode::GeneralDisjointBitmaps => {
                u32::try_from(meta.family_count()).unwrap_or(u32::MAX)
            }
        };
        match (&np.pred, np.polarity) {
            (
                PositiveNumericPredicate::Compare {
                    op: PositiveCompOp::Eq,
                    val,
                },
                PredicatePolarity::Positive,
            ) => {
                if is_identity_cluster_family {
                    let Some(cid) = ClusterId::new(*val) else {
                        return RoaringBitmap::new();
                    };
                    let r = view.cluster_seq_id_range(cid);
                    if r.is_empty() {
                        return RoaringBitmap::new();
                    }
                    if let Some(c) = candidates {
                        return RoaringBitmap::from_sorted_iter(c.range(r)).unwrap_or_default();
                    }
                    let mut bm = RoaringBitmap::new();
                    pvault_storage::metadata::insert_range_non_run(&mut bm, r.start, r.end);
                    return bm;
                }
                if let Some(c) = candidates
                    && c.len() <= ROARING_VIEW_PROBE_MAX_CANDIDATES
                {
                    return FamilyId::new(*val)
                        .and_then(|fid| meta.family_bitmap_view(fid))
                        .map_or_else(RoaringBitmap::new, |v| filter_bitmap_by_view(c, &v));
                }
                let Some(bm) =
                    FamilyId::new(*val).and_then(|fid| reader.bitmap_for_family_arc(fid))
                else {
                    return RoaringBitmap::new();
                };
                match candidates {
                    Some(c) => c & bm.as_ref(),
                    None => std::sync::Arc::unwrap_or_clone(bm),
                }
            }
            (
                PositiveNumericPredicate::Compare {
                    op: PositiveCompOp::Eq,
                    val,
                },
                PredicatePolarity::Negated,
            ) => {
                let mut base = candidates
                    .cloned()
                    .unwrap_or_else(|| self.full_universe_bitmap());
                if is_identity_cluster_family {
                    if let Some(cid) = ClusterId::new(*val) {
                        let r = view.cluster_seq_id_range(cid);
                        if !r.is_empty() {
                            base.remove_range(r);
                        }
                    }
                } else if let Some(fid) = FamilyId::new(*val)
                    && let Some(ex) = reader.bitmap_for_family_arc(fid)
                {
                    base -= ex.as_ref();
                }
                base
            }
            _ => self.eval_family_id_range_or_set(
                np,
                total_fams,
                is_identity_cluster_family,
                candidates,
            ),
        }
    }

    fn eval_family_id_range_or_set(
        &self,
        np: &NumericPredicate<u32>,
        total_fams: u32,
        is_identity_cluster_family: bool,
        candidates: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        if total_fams == 0 {
            return self.apply_polarity_bitmap(candidates, RoaringBitmap::new(), np.polarity);
        }
        let reader = self.reader();
        match &np.pred {
            PositiveNumericPredicate::InSet { values } => {
                let mut fids = values.clone();
                fids.sort_unstable();
                fids.dedup();
                let pos_bm = if is_identity_cluster_family {
                    let view = reader.index_view();
                    let mut u = MonotonicRunBitmap::new();
                    for raw_f in fids {
                        if raw_f < total_fams
                            && let Some(cid) = ClusterId::new(raw_f)
                        {
                            u.push_monotonic_range(view.cluster_seq_id_range(cid));
                        }
                    }
                    u.into_bitmap()
                } else {
                    let arcs: Vec<std::sync::Arc<RoaringBitmap>> = fids
                        .into_iter()
                        .filter(|&raw_f| raw_f < total_fams)
                        .filter_map(FamilyId::new)
                        .filter_map(|fid| reader.bitmap_for_family_arc(fid))
                        .collect();
                    arcs.iter()
                        .map(std::sync::Arc::as_ref)
                        .symmetric_difference()
                };
                self.apply_polarity_bitmap(candidates, pos_bm, np.polarity)
            }
            PositiveNumericPredicate::Interval { .. }
            | PositiveNumericPredicate::Compare { .. } => {
                match np
                    .pred
                    .exact_discrete_bounds(0, total_fams.saturating_sub(1))
                {
                    crate::dsl::ast::DiscreteBounds::Empty
                    | crate::dsl::ast::DiscreteBounds::NonContiguous => {
                        self.apply_polarity_bitmap(candidates, RoaringBitmap::new(), np.polarity)
                    }
                    crate::dsl::ast::DiscreteBounds::Interval { min, max } => self
                        .eval_family_id_interval(
                            min,
                            max,
                            total_fams,
                            is_identity_cluster_family,
                            np.polarity,
                            candidates,
                        ),
                }
            }
        }
    }

    fn eval_family_id_interval(
        &self,
        min: u32,
        max: u32,
        total_fams: u32,
        is_identity_cluster_family: bool,
        polarity: PredicatePolarity,
        candidates: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        let hi = max.min(total_fams.saturating_sub(1));
        if min > hi {
            return match polarity {
                PredicatePolarity::Positive => RoaringBitmap::new(),
                PredicatePolarity::Negated => candidates
                    .cloned()
                    .unwrap_or_else(|| self.full_universe_bitmap()),
            };
        }
        let reader = self.reader();
        if is_identity_cluster_family {
            let (Some(min_cid), Some(hi_cid)) = (ClusterId::new(min), ClusterId::new(hi)) else {
                return self.apply_polarity_bitmap(candidates, RoaringBitmap::new(), polarity);
            };
            let view = reader.index_view();
            let seq_start = view.cluster_seq_id_range(min_cid).start;
            let seq_end = view.cluster_seq_id_range(hi_cid).end;
            if polarity == PredicatePolarity::Negated {
                let mut base = candidates
                    .cloned()
                    .unwrap_or_else(|| self.full_universe_bitmap());
                if seq_start < seq_end {
                    base.remove_range(seq_start..seq_end);
                }
                return base;
            }
            if seq_start >= seq_end {
                return RoaringBitmap::new();
            }
            if let Some(c) = candidates {
                return RoaringBitmap::from_sorted_iter(c.range(seq_start..seq_end))
                    .unwrap_or_default();
            }
            let mut bm = RoaringBitmap::new();
            pvault_storage::metadata::insert_range_non_run(&mut bm, seq_start, seq_end);
            return bm;
        }
        let arcs: Vec<std::sync::Arc<RoaringBitmap>> = (min..=hi)
            .filter_map(FamilyId::new)
            .filter_map(|fid| reader.bitmap_for_family_arc(fid))
            .collect();
        let pos_bm = arcs
            .iter()
            .map(std::sync::Arc::as_ref)
            .symmetric_difference();
        self.apply_polarity_bitmap(candidates, pos_bm, polarity)
    }

    #[inline]
    fn eval_family_name_predicate(
        &self,
        sp: &StringMatchPredicate,
        candidates: Option<&RoaringBitmap>,
    ) -> anyhow::Result<RoaringBitmap> {
        let reader = self.reader();
        let meta = reader.metadata();
        if reader.entity_kind() == pvault_core::types::VaultEntityKind::DomainSlice
            && meta.family_mapping_mode() != FamilyMappingMode::IdentityClusterCentroid
            && meta.gene_count() > 0
        {
            return Ok(self.eval_domain_slice_family_name_predicate(sp, candidates));
        }
        let (pos_bm, polarity) = match sp {
            StringMatchPredicate::Exact { pattern, polarity } => {
                let bm = (pattern.trim() == pattern.as_str())
                    .then(|| reader.resolve_family_name(pattern))
                    .flatten()
                    .and_then(|fid| reader.bitmap_for_family_arc(fid));
                if *polarity == PredicatePolarity::Positive
                    && let Some(c) = candidates
                {
                    return Ok(match bm {
                        Some(b) => c & b.as_ref(),
                        None => RoaringBitmap::new(),
                    });
                }
                (
                    bm.map_or_else(RoaringBitmap::new, std::sync::Arc::unwrap_or_clone),
                    *polarity,
                )
            }
            StringMatchPredicate::InSet { values, polarity } => {
                let mut fids: Vec<FamilyId> = values
                    .iter()
                    .filter(|v| v.as_str().trim() == v.as_str())
                    .filter_map(|v| reader.resolve_family_name(v))
                    .collect();
                fids.sort_unstable();
                fids.dedup();
                let u = self.materialize_family_ids_bitmap(&fids);
                (u, *polarity)
            }
            StringMatchPredicate::Prefix {
                prefix: pat,
                polarity,
            }
            | StringMatchPredicate::Suffix {
                suffix: pat,
                polarity,
            }
            | StringMatchPredicate::Contains {
                needle: pat,
                polarity,
            } => {
                let positive_sp = match sp {
                    StringMatchPredicate::Prefix { prefix, .. } => StringMatchPredicate::Prefix {
                        prefix: prefix.clone(),
                        polarity: PredicatePolarity::Positive,
                    },
                    StringMatchPredicate::Suffix { suffix, .. } => StringMatchPredicate::Suffix {
                        suffix: suffix.clone(),
                        polarity: PredicatePolarity::Positive,
                    },
                    _ => StringMatchPredicate::Contains {
                        needle: pat.clone(),
                        polarity: PredicatePolarity::Positive,
                    },
                };
                (
                    self.eval_family_name_substr(&positive_sp, candidates)?,
                    *polarity,
                )
            }
            StringMatchPredicate::AnyNonEmpty { polarity } => {
                let positive_sp = StringMatchPredicate::AnyNonEmpty {
                    polarity: PredicatePolarity::Positive,
                };
                (
                    self.eval_family_name_substr(&positive_sp, candidates)?,
                    *polarity,
                )
            }
        };
        Ok(self.apply_polarity_bitmap(candidates, pos_bm, polarity))
    }

    fn eval_domain_slice_family_name_predicate(
        &self,
        sp: &StringMatchPredicate,
        candidates: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        let reader = self.reader();
        let view = reader.index_view();
        let meta = reader.metadata();
        let total_families = match meta.family_mapping_mode() {
            FamilyMappingMode::ExplicitFamilyNames => meta.family_count().min(view.num_clusters()),
            _ => meta.family_count(),
        };
        let (pos_sp, is_neg) = sp.split_negation();
        let polarity = if is_neg {
            PredicatePolarity::Negated
        } else {
            PredicatePolarity::Positive
        };

        let mut fids: Vec<FamilyId> = Vec::new();
        match &pos_sp {
            StringMatchPredicate::Exact { pattern, .. } => {
                if pattern.trim() == pattern.as_str() {
                    fids.extend(meta.resolve_all_family_names(pattern));
                }
            }
            StringMatchPredicate::InSet { values, .. } => {
                for v in values {
                    if v.as_str().trim() == v.as_str() {
                        fids.extend(meta.resolve_all_family_names(v.as_str()));
                    }
                }
            }
            StringMatchPredicate::Prefix { .. }
            | StringMatchPredicate::Suffix { .. }
            | StringMatchPredicate::Contains { .. }
            | StringMatchPredicate::AnyNonEmpty { .. } => {
                for idx in 0..total_families {
                    if meta
                        .family_name_by_index(idx)
                        .is_some_and(|fname| pos_sp.matches_str(fname))
                        && let Some(fid) = u32::try_from(idx).ok().and_then(FamilyId::new)
                    {
                        fids.push(fid);
                    }
                }
            }
        }
        fids.sort_unstable();
        fids.dedup();

        // Family-saturation short-circuit (`INV-SPOT-4`): skip decoding `gene_names` bitmaps
        // completely when `family_names` already matched every family in the vault (e.g. `family = '*'`).
        if fids.len() < total_families {
            self.collect_domain_slice_gene_family_ids(&pos_sp, total_families, &mut fids);
            fids.sort_unstable();
            fids.dedup();
        }

        let pos_bm = self.materialize_family_ids_bitmap(&fids);
        self.apply_polarity_bitmap(candidates, pos_bm, polarity)
    }

    fn collect_domain_slice_gene_family_ids(
        &self,
        pos_sp: &StringMatchPredicate,
        total_families: usize,
        out_fids: &mut Vec<FamilyId>,
    ) {
        let meta = self.reader().metadata();
        let gene_count = meta.gene_count();
        if gene_count == 0 {
            return;
        }
        let mut matched_gene_indices: Vec<usize> = Vec::new();
        match pos_sp {
            StringMatchPredicate::Exact { pattern, .. } => {
                if let Some(idx) = find_gene_dict_exact_index(meta, pattern) {
                    matched_gene_indices.push(idx);
                }
            }
            StringMatchPredicate::InSet { values, .. } => {
                for v in values {
                    if let Some(idx) = find_gene_dict_exact_index(meta, v.as_str()) {
                        matched_gene_indices.push(idx);
                    }
                }
                matched_gene_indices.sort_unstable();
                matched_gene_indices.dedup();
            }
            StringMatchPredicate::Prefix { prefix, .. } => {
                collect_gene_dict_prefix_indices(meta, prefix, &mut matched_gene_indices);
            }
            StringMatchPredicate::Suffix { .. }
            | StringMatchPredicate::Contains { .. }
            | StringMatchPredicate::AnyNonEmpty { .. } => {
                for idx in 0..gene_count {
                    if meta
                        .gene_name_at(idx)
                        .is_some_and(|gname| pos_sp.matches_str(gname))
                    {
                        matched_gene_indices.push(idx);
                    }
                }
            }
        }
        for g_idx in matched_gene_indices {
            if let Some(gene_bm) = meta.bitmap_for_gene_index(g_idx, None)
                && !gene_bm.is_empty()
            {
                self.append_family_ids_from_gene_bitmap(&gene_bm, total_families, out_fids);
            }
        }
    }

    fn append_family_ids_from_gene_bitmap(
        &self,
        gene_bm: &RoaringBitmap,
        total_families: usize,
        out_fids: &mut Vec<FamilyId>,
    ) {
        let reader = self.reader();
        let view = reader.index_view();
        let meta = reader.metadata();
        if meta.family_mapping_mode() == FamilyMappingMode::ExplicitFamilyNames {
            // Strict-progress $O(k \log C)$ cluster-skip cursor (`INV-SPOT-4`): jumps past entire
            // matched clusters without per-sequence scanning and terminates safely even on corrupted
            // or out-of-range cluster directories.
            let mut next_start = 0u32;
            while let Some(raw_sid) = gene_bm.range(next_start..).next() {
                if let Some(sid) = SeqId::new(raw_sid)
                    && let Some(cid) = view.cluster_id_for_seq(sid)
                {
                    if (cid.get() as usize) < total_families
                        && let Some(fid) = FamilyId::new(cid.get())
                    {
                        out_fids.push(fid);
                    }
                    let c_end = view.cluster_seq_id_range(cid).end;
                    if c_end == u32::MAX {
                        break;
                    }
                    if c_end > raw_sid {
                        next_start = c_end;
                        continue;
                    }
                }
                let Some(step) = raw_sid.checked_add(1) else {
                    break;
                };
                next_start = step;
            }
            return;
        }
        let dom = reader.domain_sidecar();
        for raw_sid in gene_bm {
            let Some(sid) = SeqId::new(raw_sid) else {
                continue;
            };
            let fid_opt = dom.and_then(|d| d.family_id_for_seq(sid)).or_else(|| {
                let cid = view.cluster_id_for_seq(sid)?;
                reader.family_for_cluster(cid).map(|(f, _)| f)
            });
            if let Some(fid) = fid_opt {
                out_fids.push(fid);
            }
        }
    }

    fn materialize_family_ids_bitmap(&self, fids: &[FamilyId]) -> RoaringBitmap {
        if fids.is_empty() {
            return RoaringBitmap::new();
        }
        let reader = self.reader();
        let meta = reader.metadata();
        match meta.family_mapping_mode() {
            FamilyMappingMode::IdentityClusterCentroid | FamilyMappingMode::ExplicitFamilyNames => {
                let view = reader.index_view();
                let mut bm = MonotonicRunBitmap::new();
                for &fid in fids {
                    if let Some(cid) = ClusterId::new(fid.get()) {
                        bm.push_monotonic_range(view.cluster_seq_id_range(cid));
                    }
                }
                bm.into_bitmap()
            }
            FamilyMappingMode::GeneralDisjointBitmaps => {
                let arcs: Vec<std::sync::Arc<RoaringBitmap>> = fids
                    .iter()
                    .filter_map(|&fid| reader.bitmap_for_family_arc(fid))
                    .collect();
                arcs.iter()
                    .map(std::sync::Arc::as_ref)
                    .symmetric_difference()
            }
        }
    }

    fn eval_family_name_substr(
        &self,
        positive_sp: &StringMatchPredicate,
        candidates: Option<&RoaringBitmap>,
    ) -> anyhow::Result<RoaringBitmap> {
        let reader = self.reader();
        let view = reader.index_view();
        let meta = reader.metadata();
        match meta.family_mapping_mode() {
            FamilyMappingMode::ExplicitFamilyNames => {
                let mut u = MonotonicRunBitmap::new();
                let count = meta.family_count().min(view.num_clusters());
                for idx in 0..count {
                    if meta
                        .family_name_by_index(idx)
                        .is_some_and(|fname| positive_sp.matches_str(fname))
                        && let Some(cid) = u32::try_from(idx).ok().and_then(ClusterId::new)
                    {
                        u.push_monotonic_range(view.cluster_seq_id_range(cid));
                    }
                }
                Ok(u.into_bitmap())
            }
            FamilyMappingMode::GeneralDisjointBitmaps => {
                let arcs: Vec<std::sync::Arc<RoaringBitmap>> = (0..meta.family_count())
                    .filter(|&idx| {
                        meta.family_name_by_index(idx)
                            .is_some_and(|fname| positive_sp.matches_str(fname))
                    })
                    .filter_map(|idx| u32::try_from(idx).ok().and_then(FamilyId::new))
                    .filter_map(|fid| meta.bitmap_for_family_arc(fid))
                    .collect();
                Ok(arcs
                    .iter()
                    .map(std::sync::Arc::as_ref)
                    .symmetric_difference())
            }
            FamilyMappingMode::IdentityClusterCentroid => {
                self.eval_identity_cluster_family_name_substr(positive_sp, candidates)
            }
        }
    }

    fn eval_identity_cluster_family_name_substr(
        &self,
        positive_sp: &StringMatchPredicate,
        candidates: Option<&RoaringBitmap>,
    ) -> anyhow::Result<RoaringBitmap> {
        let reader = self.reader();
        let view = reader.index_view();
        let meta = reader.metadata();
        let active_cands = candidates.or(self.universe_mask());
        let centroid_cands = self.candidate_centroids_for_identity_family(active_cands);
        let acc_hits = match positive_sp {
            StringMatchPredicate::Prefix { prefix, .. } => {
                meta.bitmap_for_accession_prefix(prefix, centroid_cands.as_ref())
            }
            StringMatchPredicate::Contains { needle, .. } => {
                if !needle.is_empty()
                    && pvault_storage::metadata::ascii_upper_trigram_mask_64(needle.as_bytes()) == 0
                {
                    let cand_count = centroid_cands.as_ref().map_or_else(
                        || u64::try_from(view.num_clusters()).unwrap_or(u64::MAX),
                        RoaringBitmap::len,
                    );
                    if cand_count > Self::MAX_UNPRUNED_SUBSTRING_SCAN_SEQS {
                        anyhow::bail!(
                            "Substring filter 'family ~= {needle:?}' has fewer than 3 ASCII characters (cannot use the 3-gram Bloom index) across {cand_count} candidate clusters (max {}). Provide at least 3 ASCII characters or combine with a selective filter.",
                            Self::MAX_UNPRUNED_SUBSTRING_SCAN_SEQS
                        );
                    }
                }
                meta.try_scan_accession_contains_with_candidates(needle, centroid_cands.as_ref())?
            }
            StringMatchPredicate::Suffix { suffix, .. } => {
                if !suffix.is_empty()
                    && pvault_storage::metadata::ascii_upper_trigram_mask_64(suffix.as_bytes()) == 0
                {
                    let cand_count = centroid_cands.as_ref().map_or_else(
                        || u64::try_from(view.num_clusters()).unwrap_or(u64::MAX),
                        RoaringBitmap::len,
                    );
                    if cand_count > Self::MAX_UNPRUNED_SUBSTRING_SCAN_SEQS {
                        anyhow::bail!(
                            "Suffix filter 'family LIKE \"%{suffix}\"' has fewer than 3 ASCII characters (cannot use the 3-gram Bloom index) across {cand_count} candidate clusters (max {}). Provide at least 3 ASCII characters or combine with a selective filter.",
                            Self::MAX_UNPRUNED_SUBSTRING_SCAN_SEQS
                        );
                    }
                }
                let superset = meta
                    .try_scan_accession_contains_with_candidates(suffix, centroid_cands.as_ref())?;
                self.postverify_accession_suffix(&superset, positive_sp, "family")?
            }
            StringMatchPredicate::AnyNonEmpty { .. } => {
                let mut pos_bm = candidates
                    .cloned()
                    .unwrap_or_else(|| self.full_universe_bitmap());
                if meta.lookup_accession("").is_some() {
                    let mut empty_clusters = RoaringBitmap::new();
                    for raw_id in &pos_bm {
                        if let Some(sid) = SeqId::new(raw_id)
                            && let Some(cid) = view.cluster_id_for_seq(sid)
                            && let Some(cmeta) = view.cluster_meta(cid)
                            && let Some(centroid_sid) = SeqId::new(cmeta.first_seq_id)
                            && meta.get_accession(centroid_sid).is_ok_and(|a| a.is_empty())
                        {
                            empty_clusters.insert(raw_id);
                        }
                    }
                    pos_bm -= empty_clusters;
                }
                return Ok(pos_bm);
            }
            _ => return Ok(RoaringBitmap::new()),
        };
        if acc_hits.is_empty() {
            return Ok(RoaringBitmap::new());
        }
        let mut u = MonotonicRunBitmap::new();
        for raw_id in acc_hits {
            if let Some(sid) = SeqId::new(raw_id)
                && let Some(cid) = view.cluster_id_for_seq(sid)
                && let Some(cmeta) = view.cluster_meta(cid)
                && cmeta.first_seq_id == raw_id
            {
                u.push_monotonic_range(cmeta.seq_id_range());
            }
        }
        Ok(u.into_bitmap())
    }

    fn candidate_centroids_for_identity_family(
        &self,
        active_cands: Option<&RoaringBitmap>,
    ) -> Option<RoaringBitmap> {
        let cands = active_cands?;
        let reader = self.reader();
        let meta = reader.metadata();
        let num_seqs = u64::from(meta.num_seqs());
        if cands.len() > (num_seqs / 4).max(1) {
            return None;
        }
        let view = reader.index_view();
        let mut centroids = RoaringBitmap::new();
        let mut skip_until_seq_id = 0u32;
        for raw_id in cands {
            if raw_id < skip_until_seq_id {
                continue;
            }
            if let Some(sid) = SeqId::new(raw_id)
                && let Some(cid) = view.cluster_id_for_seq(sid)
                && let Some(cmeta) = view.cluster_meta(cid)
            {
                centroids.insert(cmeta.first_seq_id);
                skip_until_seq_id = cmeta.first_seq_id.saturating_add(cmeta.member_count);
            }
        }
        Some(centroids)
    }

    #[inline]
    fn eval_cluster_id_predicate(
        &self,
        np: &NumericPredicate<ClusterId>,
        candidates: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        let reader = self.reader();
        let view = reader.index_view();
        let mut cluster_bm = RoaringBitmap::new();
        match (&np.pred, np.polarity) {
            (
                PositiveNumericPredicate::Compare {
                    op: PositiveCompOp::Eq,
                    val,
                },
                PredicatePolarity::Positive,
            ) => {
                let r = view.cluster_seq_id_range(*val);
                if !r.is_empty() {
                    pvault_storage::metadata::insert_range_non_run(&mut cluster_bm, r.start, r.end);
                }
            }
            (PositiveNumericPredicate::InSet { values }, PredicatePolarity::Positive) => {
                let mut cids = values.clone();
                cids.sort_unstable();
                cids.dedup();
                let mut run_bm = MonotonicRunBitmap::with_bitmap(cluster_bm);
                for cid in cids {
                    run_bm.push_monotonic_range(view.cluster_seq_id_range(cid));
                }
                cluster_bm = run_bm.into_bitmap();
            }
            _ => {
                return reader
                    .filter_by_cluster_predicate_opt(candidates, |cid, _| np.matches_ord(cid));
            }
        }
        match candidates {
            Some(c) => c & &cluster_bm,
            None => cluster_bm,
        }
    }

    #[inline]
    fn eval_seq_id_predicate(
        &self,
        np: &NumericPredicate<SeqId>,
        candidates: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        let reader = self.reader();
        let num_seqs = reader.metadata().num_seqs();
        let mut seq_bm = RoaringBitmap::new();
        match (&np.pred, np.polarity) {
            (
                PositiveNumericPredicate::Compare {
                    op: PositiveCompOp::Eq,
                    val,
                },
                PredicatePolarity::Positive,
            ) => {
                if val.get() < num_seqs {
                    seq_bm.insert(val.get());
                }
            }
            (PositiveNumericPredicate::Interval { lo, hi }, PredicatePolarity::Positive) => {
                let eff_lo = match lo.kind {
                    BoundKind::Included => Some(lo.value.get()),
                    BoundKind::Excluded => lo.value.get().checked_add(1),
                };
                let eff_hi = match hi.kind {
                    BoundKind::Included => Some(hi.value.get()),
                    BoundKind::Excluded => hi.value.get().checked_sub(1),
                };
                if let (Some(a), Some(b)) = (eff_lo, eff_hi)
                    && num_seqs > 0
                {
                    let clamped_lo = a.min(num_seqs);
                    let clamped_hi = b.min(num_seqs.saturating_sub(1));
                    if clamped_lo <= clamped_hi {
                        pvault_storage::metadata::insert_range_non_run(
                            &mut seq_bm,
                            clamped_lo,
                            clamped_hi.saturating_add(1),
                        );
                    }
                }
            }
            (PositiveNumericPredicate::InSet { values }, PredicatePolarity::Positive) => {
                let mut ids: Vec<u32> = values
                    .iter()
                    .map(|sid| sid.get())
                    .filter(|&id| id < num_seqs)
                    .collect();
                ids.sort_unstable();
                ids.dedup();
                seq_bm = RoaringBitmap::from_sorted_iter(ids).unwrap_or_default();
            }
            _ => {
                return reader
                    .filter_by_seq_entry_predicate(candidates, |sid, _| np.matches_ord(sid));
            }
        }
        match candidates {
            Some(c) => c & &seq_bm,
            None => seq_bm,
        }
    }

    #[inline]
    fn eval_accession_predicate(
        &self,
        sp: &StringMatchPredicate,
        candidates: Option<&RoaringBitmap>,
    ) -> anyhow::Result<RoaringBitmap> {
        let meta = self.reader().metadata();
        let resolve_acc_pattern = |pat: &str| -> RoaringBitmap {
            let mut bm = RoaringBitmap::new();
            if let Some(sid) = meta.lookup_accession(pat) {
                bm.insert(sid.get());
            }
            // Only invoke stem lookup for trimmed bare accession stems (never explicit `/start-end`
            // domain slices, fully qualified `sp|...|...` pipe-delimited accessions, or
            // boundary-whitespace-padded literals, `INV-DSL-ACCESSION-STEM-EXACT-8`).
            if pat.trim() == pat && !pat.contains('/') && !pat.contains('|') {
                for (sid, _) in meta.lookup_accession_stem(pat, NonZeroU32::MAX) {
                    bm.insert(sid.get());
                }
            }
            bm
        };
        match sp {
            StringMatchPredicate::Exact { pattern, polarity } => {
                let pos_bm = resolve_acc_pattern(pattern);
                Ok(self.apply_polarity_bitmap(candidates, pos_bm, *polarity))
            }
            StringMatchPredicate::InSet { values, polarity } => {
                let pos_bm = values
                    .iter()
                    .map(|v| resolve_acc_pattern(v))
                    .filter(|bm| !bm.is_empty())
                    .union();
                Ok(self.apply_polarity_bitmap(candidates, pos_bm, *polarity))
            }
            StringMatchPredicate::Prefix { prefix, polarity } => {
                let cands_for_scan = (*polarity == PredicatePolarity::Positive)
                    .then_some(candidates.or(self.universe_mask()))
                    .flatten();
                let pos_bm = meta.bitmap_for_accession_prefix(prefix, cands_for_scan);
                Ok(self.apply_polarity_bitmap(candidates, pos_bm, *polarity))
            }
            StringMatchPredicate::Contains { needle, polarity } => {
                let cands_for_scan = candidates.or(self.universe_mask());
                if !needle.is_empty()
                    && pvault_storage::metadata::ascii_upper_trigram_mask_64(needle.as_bytes()) == 0
                {
                    let cand_count = cands_for_scan
                        .map_or_else(|| u64::from(meta.num_seqs()), RoaringBitmap::len);
                    if cand_count > Self::MAX_UNPRUNED_SUBSTRING_SCAN_SEQS {
                        anyhow::bail!(
                            "Substring filter 'accession ~= {needle:?}' has fewer than 3 ASCII characters (cannot use the 3-gram Bloom index) across {cand_count} candidate sequences (max {}). Provide at least 3 ASCII characters or combine with a selective filter.",
                            Self::MAX_UNPRUNED_SUBSTRING_SCAN_SEQS
                        );
                    }
                }
                let pos_bm =
                    meta.try_scan_accession_contains_with_candidates(needle, cands_for_scan)?;
                Ok(self.apply_polarity_bitmap(candidates, pos_bm, *polarity))
            }
            StringMatchPredicate::Suffix { suffix, polarity } => {
                let cands_for_scan = candidates.or(self.universe_mask());
                if !suffix.is_empty()
                    && pvault_storage::metadata::ascii_upper_trigram_mask_64(suffix.as_bytes()) == 0
                {
                    let cand_count = cands_for_scan
                        .map_or_else(|| u64::from(meta.num_seqs()), RoaringBitmap::len);
                    if cand_count > Self::MAX_UNPRUNED_SUBSTRING_SCAN_SEQS {
                        anyhow::bail!(
                            "Suffix filter 'accession LIKE \"%{suffix}\"' has fewer than 3 ASCII characters (cannot use the 3-gram Bloom index) across {cand_count} candidate sequences (max {}). Provide at least 3 ASCII characters or combine with a selective filter.",
                            Self::MAX_UNPRUNED_SUBSTRING_SCAN_SEQS
                        );
                    }
                }
                let pos_sp = StringMatchPredicate::Suffix {
                    suffix: suffix.clone(),
                    polarity: PredicatePolarity::Positive,
                };
                let superset =
                    meta.try_scan_accession_contains_with_candidates(suffix, cands_for_scan)?;
                let pos_bm = self.postverify_accession_suffix(&superset, &pos_sp, "accession")?;
                Ok(self.apply_polarity_bitmap(candidates, pos_bm, *polarity))
            }
            StringMatchPredicate::AnyNonEmpty { polarity } => {
                let mut pos_bm = candidates
                    .cloned()
                    .unwrap_or_else(|| self.full_universe_bitmap());
                if meta.lookup_accession("").is_some() {
                    let mut empties = Vec::new();
                    for raw_id in &pos_bm {
                        if let Some(sid) = SeqId::new(raw_id)
                            && meta.get_accession(sid).is_ok_and(|a| a.is_empty())
                        {
                            empties.push(raw_id);
                        }
                    }
                    for raw_id in empties {
                        pos_bm.remove(raw_id);
                    }
                }
                Ok(self.apply_polarity_bitmap(candidates, pos_bm, *polarity))
            }
        }
    }

    fn postverify_accession_suffix(
        &self,
        superset: &RoaringBitmap,
        pos_sp: &StringMatchPredicate,
        field_name: &str,
    ) -> anyhow::Result<RoaringBitmap> {
        if superset.len() > Self::MAX_SUFFIX_POSTVERIFY_HITS {
            anyhow::bail!(
                "Suffix filter on '{field_name}' matched {} substring candidates (exceeding post-verification cap {}); combine with a selective filter to narrow candidates",
                superset.len(),
                Self::MAX_SUFFIX_POSTVERIFY_HITS
            );
        }
        let meta = self.reader().metadata();
        let mut verified = MonotonicRunBitmap::new();
        for raw_id in superset {
            if let Some(sid) = SeqId::new(raw_id)
                && let Ok(acc) = meta.get_accession(sid)
                && pos_sp.matches_str(&acc)
            {
                verified.push_monotonic(raw_id);
            }
        }
        Ok(verified.into_bitmap())
    }

    #[inline]
    fn eval_description_predicate(
        &self,
        sp: &StringMatchPredicate,
        candidates: Option<&RoaringBitmap>,
    ) -> anyhow::Result<RoaringBitmap> {
        let meta = self.reader().metadata();
        let mut needs_suffix_postverify = false;
        let (pos_sp, pos_term, polarity, is_non_empty_pattern) = match sp {
            StringMatchPredicate::Exact { pattern, polarity } => (
                StringMatchPredicate::Exact {
                    pattern: pattern.clone(),
                    polarity: PredicatePolarity::Positive,
                },
                DescriptionScanTerm::exact(pattern, false),
                *polarity,
                !pattern.is_empty(),
            ),
            StringMatchPredicate::Prefix { prefix, polarity } => (
                StringMatchPredicate::Prefix {
                    prefix: prefix.clone(),
                    polarity: PredicatePolarity::Positive,
                },
                DescriptionScanTerm::prefix(prefix, false),
                *polarity,
                !prefix.is_empty(),
            ),
            StringMatchPredicate::Suffix { suffix, polarity } => {
                needs_suffix_postverify = true;
                (
                    StringMatchPredicate::Suffix {
                        suffix: suffix.clone(),
                        polarity: PredicatePolarity::Positive,
                    },
                    DescriptionScanTerm::contains(suffix, false),
                    *polarity,
                    !suffix.is_empty(),
                )
            }
            StringMatchPredicate::Contains { needle, polarity } => (
                StringMatchPredicate::Contains {
                    needle: needle.clone(),
                    polarity: PredicatePolarity::Positive,
                },
                DescriptionScanTerm::contains(needle, false),
                *polarity,
                !needle.is_empty(),
            ),
            StringMatchPredicate::InSet { values, polarity } => (
                StringMatchPredicate::InSet {
                    values: values.clone(),
                    polarity: PredicatePolarity::Positive,
                },
                DescriptionScanTerm::in_set(values, false),
                *polarity,
                values.iter().any(|v| !v.is_empty()),
            ),
            StringMatchPredicate::AnyNonEmpty { polarity } => (
                StringMatchPredicate::AnyNonEmpty {
                    polarity: PredicatePolarity::Positive,
                },
                DescriptionScanTerm::exact("", true),
                *polarity,
                false,
            ),
        };
        let req_bloom = pos_sp.positive_trigram_bloom_256();
        let cands_for_scan = candidates.or(self.universe_mask());
        if req_bloom.is_zero() && is_non_empty_pattern && meta.header_page_count() > 0 {
            let cand_count =
                cands_for_scan.map_or_else(|| u64::from(meta.num_seqs()), RoaringBitmap::len);
            if cand_count > Self::MAX_UNPRUNED_SUBSTRING_SCAN_SEQS {
                anyhow::bail!(
                    "Description filter has fewer than 3 ASCII characters per term (cannot use the 256-bit 3-gram page Bloom index) across {cand_count} candidate sequences (max {}). Provide at least 3 ASCII characters or combine with a selective metadata/biophysics filter.",
                    Self::MAX_UNPRUNED_SUBSTRING_SCAN_SEQS
                );
            }
        }
        let mut pos_bm =
            meta.scan_description_with_candidates(req_bloom, cands_for_scan, &[pos_term])?;
        if needs_suffix_postverify {
            if pos_bm.len() > Self::MAX_SUFFIX_POSTVERIFY_HITS {
                anyhow::bail!(
                    "Suffix filter on 'description' matched {} substring candidates (exceeding post-verification cap {}); combine with a selective filter to narrow candidates",
                    pos_bm.len(),
                    Self::MAX_SUFFIX_POSTVERIFY_HITS
                );
            }
            let mut verified = MonotonicRunBitmap::new();
            for raw_id in &pos_bm {
                if let Some(sid) = SeqId::new(raw_id)
                    && let Ok(desc) = meta.get_description(sid)
                    && pos_sp.matches_str(&desc)
                {
                    verified.push_monotonic(raw_id);
                }
            }
            pos_bm = verified.into_bitmap();
        }
        Ok(self.apply_polarity_bitmap(candidates, pos_bm, polarity))
    }

    #[inline]
    fn eval_description_fused_predicate(
        &self,
        fused: &FusedDescriptionPredicate,
        candidates: Option<&RoaringBitmap>,
    ) -> anyhow::Result<RoaringBitmap> {
        let meta = self.reader().metadata();
        let cands_for_scan = candidates.or(self.universe_mask());
        if fused.required_bloom.is_zero() && meta.header_page_count() > 0 {
            let cand_count =
                cands_for_scan.map_or_else(|| u64::from(meta.num_seqs()), RoaringBitmap::len);
            if cand_count > Self::MAX_UNPRUNED_SUBSTRING_SCAN_SEQS {
                anyhow::bail!(
                    "Description filter has fewer than 3 ASCII characters per positive term (cannot use the 256-bit 3-gram page Bloom index) across {cand_count} candidate sequences (max {}). Provide at least 3 ASCII characters or combine with a selective metadata/biophysics filter.",
                    Self::MAX_UNPRUNED_SUBSTRING_SCAN_SEQS
                );
            }
        }
        let mut terms: Vec<DescriptionScanTerm> = Vec::with_capacity(fused.preds.len());
        for p in &fused.preds {
            let term = match p {
                StringMatchPredicate::Exact { pattern, polarity } => {
                    DescriptionScanTerm::exact(pattern, *polarity == PredicatePolarity::Negated)
                }
                StringMatchPredicate::Prefix { prefix, polarity } => {
                    DescriptionScanTerm::prefix(prefix, *polarity == PredicatePolarity::Negated)
                }
                StringMatchPredicate::Contains { needle, polarity } => {
                    DescriptionScanTerm::contains(needle, *polarity == PredicatePolarity::Negated)
                }
                StringMatchPredicate::InSet { values, polarity } => {
                    DescriptionScanTerm::in_set(values, *polarity == PredicatePolarity::Negated)
                }
                StringMatchPredicate::AnyNonEmpty { polarity } => {
                    DescriptionScanTerm::exact("", *polarity == PredicatePolarity::Positive)
                }
                StringMatchPredicate::Suffix { .. } => {
                    anyhow::bail!(
                        "Suffix description predicate cannot be fused into DescriptionScanTerm (INV-DSL-SUFFIX-STORAGE-FROZEN-1)"
                    );
                }
            };
            terms.push(term);
        }
        let matched =
            meta.scan_description_with_candidates(fused.required_bloom, cands_for_scan, &terms)?;
        Ok(match candidates {
            Some(c) => c & &matched,
            None => matched,
        })
    }
}

fn find_gene_dict_exact_index(
    meta: &pvault_storage::metadata::MetadataIndex,
    raw: &str,
) -> Option<usize> {
    if raw.is_empty() {
        return None;
    }
    let upper = raw.to_ascii_uppercase();
    let needle = upper.as_bytes();
    let count = meta.gene_count();
    let (mut left, mut right) = (0usize, count);
    while left < right {
        let mid = left + (right - left) / 2;
        let cand = meta.gene_name_at(mid)?;
        match cand.as_bytes().cmp(needle) {
            core::cmp::Ordering::Less => left = mid + 1,
            core::cmp::Ordering::Greater => right = mid,
            core::cmp::Ordering::Equal => return Some(mid),
        }
    }
    None
}

fn collect_gene_dict_prefix_indices(
    meta: &pvault_storage::metadata::MetadataIndex,
    raw_prefix: &str,
    out: &mut Vec<usize>,
) {
    if raw_prefix.is_empty() {
        return;
    }
    let upper = raw_prefix.to_ascii_uppercase();
    let prefix_bytes = upper.as_bytes();
    let count = meta.gene_count();
    let (mut left, mut right) = (0usize, count);
    while left < right {
        let mid = left + (right - left) / 2;
        let Some(cand) = meta.gene_name_at(mid) else {
            break;
        };
        if cand.as_bytes() < prefix_bytes {
            left = mid + 1;
        } else {
            right = mid;
        }
    }
    for idx in left..count {
        let Some(cand) = meta.gene_name_at(idx) else {
            break;
        };
        if !cand.as_bytes().starts_with(prefix_bytes) {
            break;
        }
        out.push(idx);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsl::ast::FilterExpr;
    use pvault_core::types::{EntropyBin, Residue, SectionKind, TopologyMode};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::format::{
        RawFooter, RawHeader, RawPvpackFooter, RawPvpackHeader, compute_header_crc32c,
        compute_pvpack_footer_crc32c, compute_pvpack_header_crc32c, pvpack_companion_path,
    };
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::{IngestCluster, IngestMember, VaultWriter};
    use std::sync::Arc;

    fn build_multi_key_gene_ec_test_env(
        vault_path: &std::path::Path,
    ) -> anyhow::Result<crate::dsl::eval::context::ReaderOnlyDslEnv<LocalMmapStorage>> {
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        writer.add_cluster(IngestCluster {
            family_accession: "PF00001".to_string(),
            family_id_name: "FamTest".to_string(),
            centroid: vec![Residue::A; 16],
            col_entropy_bins: vec![EntropyBin::Conserved; 16],
            members: vec![
                IngestMember::centroid(
                    "S0".to_string(),
                    "Kinase OS=Homo sapiens OX=9606 GN=BRCA1 EC=2.4.1.15".to_string(),
                    TaxId::new(9606),
                    16,
                ),
                IngestMember::aligned_member(
                    "S1".to_string(),
                    "Kinase OS=Homo sapiens OX=9606 GN=BRCA2 EC=2.4.1.16".to_string(),
                    TaxId::new(9606),
                    16,
                    100,
                    100,
                    pvault_core::types::SequenceDelta {
                        start_pos: 0,
                        ops: Vec::new(),
                    },
                ),
                IngestMember::aligned_member(
                    "S2".to_string(),
                    "Kinase OS=Homo sapiens OX=9606 GN=BRCA2 EC=2.4.1.16".to_string(),
                    TaxId::new(9606),
                    16,
                    100,
                    100,
                    pvault_core::types::SequenceDelta {
                        start_pos: 0,
                        ops: Vec::new(),
                    },
                ),
            ],
        })?;
        writer.finish(vault_path)?;

        let mut bytes = std::fs::read(vault_path)?;
        let hdr_len = core::mem::size_of::<RawHeader>();
        let mut hdr: RawHeader = bytemuck::pod_read_unaligned(&bytes[..hdr_len]);
        let sec4 = *hdr.descriptor(SectionKind::MetadataArena);
        let sec4_start = usize::try_from(sec4.offset)?;
        let sec4_end = sec4_start + usize::try_from(sec4.byte_len)?;

        let mut bm_12 = Vec::new();
        RoaringBitmap::from_iter([1u32, 2u32]).serialize_into(&mut bm_12)?;
        let mut bm_01 = Vec::new();
        RoaringBitmap::from_iter([0u32, 1u32]).serialize_into(&mut bm_01)?;
        assert_eq!(bm_12.len(), bm_01.len());

        let mut patched = 0usize;
        for pos in sec4_start..=sec4_end.saturating_sub(bm_12.len()) {
            if bytes[pos..pos + bm_12.len()] == bm_12[..] {
                bytes[pos..pos + bm_01.len()].copy_from_slice(&bm_01);
                patched += 1;
            }
        }
        assert!(patched >= 2, "expected gene & EC bitmaps to be patched");

        hdr.descriptor_mut(SectionKind::MetadataArena).crc32c =
            crc32c::crc32c(&bytes[sec4_start..sec4_end]);
        let new_hdr_crc = compute_header_crc32c(&hdr);
        hdr.descriptor_mut(SectionKind::Header).crc32c = new_hdr_crc;
        bytes[..hdr_len].copy_from_slice(bytemuck::bytes_of(&hdr));

        let ftr_start = bytes.len() - 64;
        let mut ftr: RawFooter = bytemuck::pod_read_unaligned(&bytes[ftr_start..]);
        ftr.header_crc32c = new_hdr_crc;
        bytes[ftr_start..].copy_from_slice(bytemuck::bytes_of(&ftr));
        ftr.footer_crc32c = crc32c::crc32c(&bytes[ftr_start..ftr_start + 44]);
        bytes[ftr_start..].copy_from_slice(bytemuck::bytes_of(&ftr));
        std::fs::write(vault_path, &bytes)?;

        let pack_path = pvpack_companion_path(vault_path);
        if pack_path.exists() {
            let mut pack_bytes = std::fs::read(&pack_path)?;
            let mut pack_hdr: RawPvpackHeader = bytemuck::pod_read_unaligned(&pack_bytes[..64]);
            pack_hdr.header_crc32c = new_hdr_crc;
            pack_hdr.pack_header_crc32c = compute_pvpack_header_crc32c(&pack_hdr);
            pack_bytes[..64].copy_from_slice(bytemuck::bytes_of(&pack_hdr));

            let pack_ftr_start = pack_bytes.len() - 64;
            let mut pack_ftr: RawPvpackFooter =
                bytemuck::pod_read_unaligned(&pack_bytes[pack_ftr_start..]);
            pack_ftr.header_crc32c = new_hdr_crc;
            pack_ftr.footer_crc32c = compute_pvpack_footer_crc32c(&pack_ftr);
            pack_bytes[pack_ftr_start..].copy_from_slice(bytemuck::bytes_of(&pack_ftr));
            std::fs::write(&pack_path, &pack_bytes)?;
        }

        let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(vault_path)?)?);
        Ok(crate::dsl::eval::context::ReaderOnlyDslEnv(reader))
    }

    #[test]
    fn eval_gene_and_ec_multi_key_union_retains_overlapping_seq() -> anyhow::Result<()> {
        let tmp = tempfile::tempdir()?;
        let env = build_multi_key_gene_ec_test_env(&tmp.path().join("multi.pvault"))?;
        let service = DslEval::new(&env, crate::dsl::eval::EvalContext::quantized());

        let gene_inset = service.evaluate_filter_expr(&FilterExpr::Pred(FieldPredicate::Gene(
            StringMatchPredicate::InSet {
                values: vec![
                    crate::dsl::ast::ExactLiteral::try_new("BRCA1".to_string()).expect("literal"),
                    crate::dsl::ast::ExactLiteral::try_new("BRCA2".to_string()).expect("literal"),
                ],
                polarity: PredicatePolarity::Positive,
            },
        )))?;
        assert_eq!(gene_inset.iter().collect::<Vec<_>>(), vec![0, 1]);

        let gene_contains = service.evaluate_filter_expr(&FilterExpr::Pred(
            FieldPredicate::Gene(StringMatchPredicate::Contains {
                needle: "BRCA".to_string(),
                polarity: PredicatePolarity::Positive,
            }),
        ))?;
        assert_eq!(gene_contains.iter().collect::<Vec<_>>(), vec![0, 1]);

        let ec_contains = service.evaluate_filter_expr(&FilterExpr::Pred(FieldPredicate::Ec(
            StringMatchPredicate::Contains {
                needle: "2.4".to_string(),
                polarity: PredicatePolarity::Positive,
            },
        )))?;
        assert_eq!(ec_contains.iter().collect::<Vec<_>>(), vec![0, 1]);

        Ok(())
    }

    fn build_domain_slice_short_name_service(
        dir: &std::path::Path,
    ) -> anyhow::Result<crate::service::VaultService<LocalMmapStorage>> {
        use pvault_core::types::{SequenceDelta, VaultEntityKind};

        let seq = b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKL"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect::<Vec<_>>();
        let seq_len = u16::try_from(seq.len()).unwrap();
        let pfam_path = dir.join("pfam_short.pvault");
        let mut pw = VaultWriter::new(TopologyMode::Monolithic)
            .with_entity_kind(VaultEntityKind::DomainSlice);
        pw.add_cluster(IngestCluster {
            family_accession: "PF00069".to_owned(),
            family_id_name: "Pkinase".to_owned(),
            centroid: seq.clone(),
            col_entropy_bins: vec![EntropyBin::Conserved; seq.len()],
            members: vec![
                IngestMember::centroid(
                    "P00533/712-968".to_owned(),
                    "EGFR kinase GN=Pkinase".to_owned(),
                    TaxId::new(9606),
                    seq_len,
                ),
                IngestMember::aligned_member(
                    "P04626/720-976".to_owned(),
                    "ERBB2 kinase without gene tag".to_owned(),
                    TaxId::new(9606),
                    seq_len,
                    95,
                    100,
                    SequenceDelta {
                        start_pos: 0,
                        ops: Vec::new(),
                    },
                ),
            ],
        })?;
        for (acc, fam_name, mem_acc, desc) in [
            ("PF00017", "SH2", "P12931/151-248", "SRC SH2 domain GN=SH2"),
            (
                "PF00001",
                "7TM_1",
                "P08100/50-300",
                "Rhodopsin GPCR GN=7TM_1",
            ),
            ("PF00099", "TwinSH2", "Q99999/1-30", "Twin family GN=SH2"),
        ] {
            pw.add_cluster(IngestCluster {
                family_accession: acc.to_owned(),
                family_id_name: fam_name.to_owned(),
                centroid: seq.clone(),
                col_entropy_bins: vec![EntropyBin::Conserved; seq.len()],
                members: vec![IngestMember::centroid(
                    mem_acc.to_owned(),
                    desc.to_owned(),
                    TaxId::new(9606),
                    seq_len,
                )],
            })?;
        }
        pw.finish(&pfam_path)?;
        let pfam_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&pfam_path)?)?);
        Ok(crate::service::VaultService::new(pfam_reader))
    }

    #[test]
    fn test_domain_slice_family_short_name_resolution_and_full_length_isolation()
    -> anyhow::Result<()> {
        use pvault_core::types::VaultEntityKind;

        let tmp = tempfile::tempdir()?;
        let pfam_svc = build_domain_slice_short_name_service(tmp.path())?;
        let eval = |q: &str| -> RoaringBitmap {
            pfam_svc
                .evaluate_filter_expr(&FilterExpr::parse(q).unwrap())
                .unwrap()
        };

        let pkin = eval("family = 'Pkinase'");
        let pf69 = eval("family = 'PF00069'");
        assert_eq!(pkin, pf69);
        assert_eq!(pkin.iter().collect::<Vec<_>>(), vec![0, 1]);
        assert_eq!(
            eval("family = 'SH2'").iter().collect::<Vec<_>>(),
            vec![2, 4]
        );
        assert_eq!(
            eval("family IN ('Pkinase', 'PF00001')")
                .iter()
                .collect::<Vec<_>>(),
            vec![0, 1, 3]
        );
        assert_eq!(eval("family ^= 'Pkin'"), pf69);
        assert_eq!(eval("family ^= '7'").iter().collect::<Vec<_>>(), vec![3]);
        assert_eq!(eval("family ENDS_WITH 'kinase'"), pf69);
        assert_eq!(eval("family ~= 'kin'"), pf69);
        assert_eq!(eval("family = '*'").len(), 5);
        assert!(eval("family != '*'").is_empty());

        for tok in ["Pkinase", "7TM_1", "SH2", "PF00069", "NoSuchFam"] {
            let eq_bm = eval(&format!("family = '{tok}'"));
            let pre_bm = eval(&format!("family ^= '{tok}'"));
            let con_bm = eval(&format!("family ~= '{tok}'"));
            assert!(eq_bm.is_subset(&pre_bm), "eq ⊆ prefix failed for {tok}");
            assert!(
                pre_bm.is_subset(&con_bm),
                "prefix ⊆ contains failed for {tok}"
            );
            assert_eq!(
                eval(&format!("family != '{tok}'")),
                eval(&format!("NOT (family = '{tok}')"))
            );
        }

        let plan = pfam_svc.explain_filter_metadata(
            &crate::dsl::MetadataFilterSpec::parse_where(Some("family = 'Pkinase'"))?,
            Some("pfam"),
            None,
        );
        assert!(!plan.short_circuited_empty);

        let seq = b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKL"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect::<Vec<_>>();
        let seq_len = u16::try_from(seq.len()).unwrap();
        let fl_path = tmp.path().join("sprot_fl.pvault");
        let mut fw = VaultWriter::new(TopologyMode::Monolithic)
            .with_entity_kind(VaultEntityKind::FullLengthProtein);
        fw.add_cluster(IngestCluster {
            family_accession: "CLUST_0".to_owned(),
            family_id_name: "CLUST_0".to_owned(),
            centroid: seq.clone(),
            col_entropy_bins: vec![EntropyBin::Conserved; seq.len()],
            members: vec![IngestMember::centroid(
                "P04637".to_owned(),
                "Tumor protein p53 GN=TP53".to_owned(),
                TaxId::new(9606),
                seq_len,
            )],
        })?;
        fw.finish(&fl_path)?;
        let fl_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&fl_path)?)?);
        let fl_svc = crate::service::VaultService::new(fl_reader);
        assert!(
            fl_svc
                .evaluate_filter_expr(&FilterExpr::parse("family = 'TP53'")?)?
                .is_empty()
        );
        assert_eq!(
            fl_svc
                .evaluate_filter_expr(&FilterExpr::parse("gene = 'TP53'")?)?
                .len(),
            1
        );
        Ok(())
    }
}
