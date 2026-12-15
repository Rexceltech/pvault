//! Coupled Two-Stage 3D Structural Constellation Filtering (`pvault_query::service::structure3d::constellation`).

use super::super::{CertifiedChainJoinWindow, P3dJoinEntry, P3dJoinFlags, VaultService};
use super::resolve::resolve_join_entry_span_and_slice_gaps;
use pvault_3d::ConstellationEvalFrame;
use pvault_core::types::{
    P3dChainId, RefSegmentTarget, Residue, SeqHash64, SeqId, StructureSource, VaultEntityKind,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{
    AccessionDomainQuery, ChainHomologyMatchInput, CrossTableJoinKey,
    certify_homologous_chain_window_with_segments,
};
use rayon::prelude::*;
use roaring::RoaringBitmap;

fn eval_raw_ids_chunked<T: Send>(
    raw_ids: &[u32],
    eval_chunk: &(impl Fn(&[u32]) -> anyhow::Result<Vec<T>> + Sync),
) -> anyhow::Result<Vec<T>> {
    if raw_ids.len() >= 16 {
        let chunk_len = raw_ids
            .len()
            .div_ceil(rayon::current_num_threads().max(1) * 2)
            .max(8);
        raw_ids
            .par_chunks(chunk_len)
            .map(eval_chunk)
            .collect::<anyhow::Result<Vec<_>>>()
            .map(|chunks| chunks.into_iter().flatten().collect())
    } else {
        eval_chunk(raw_ids)
    }
}

struct PreparedJoinEntry<'a> {
    entry: P3dJoinEntry,
    start_0based: u16,
    eval_frame: ConstellationEvalFrame<'a>,
    eff_gaps: &'a [pvault_core::types::PolymerGapRun],
}

#[derive(Clone, Copy)]
struct ChimericJoinEntryCtx<'a> {
    entry: P3dJoinEntry,
    span_len: u16,
    chain_gaps: &'a [pvault_core::types::PolymerGapRun],
    ref_segs: &'a [pvault_core::types::RawRefSeqSegment],
    seq_acc: Option<&'a str>,
}

impl<S: VaultStorage> VaultService<S> {
    /// Evaluates one or more bare Tier 3B 3D [`pvault_3d::ConstellationSpec`] predicates (`RM-46`,
    /// `INV-P3D-CONSTELLATION-TRIAD`, `INV-DSL-CHAIN-SCOPE-1`) at the **protein** level:
    /// - Positive bare predicates evaluate independently ($\exists c \in \text{chains}(s): \text{spec}(c)$)
    ///   and intersect in `SeqId` space (same-chain coupling lives inside `chain(...)`).
    /// - Negated bare predicates (`triad != '...'`) evaluate as exact protein-universe complements
    ///   (`base - eval(spec, base)` == `NOT (triad = '...')`, including `has_3d = false` sequences)
    ///   while charging the `MAX_3D_CONSTELLATION_CANDIDATES` (`4,096`) budget strictly against the
    ///   `has_3d = true` candidate subset.
    pub(crate) fn eval_p3d_constellation_predicates(
        &self,
        candidates: Option<&RoaringBitmap>,
        preds: &[(&pvault_3d::ConstellationSpec, crate::dsl::PredicatePolarity)],
    ) -> anyhow::Result<RoaringBitmap> {
        if candidates.is_some_and(RoaringBitmap::is_empty) {
            return Ok(RoaringBitmap::new());
        }
        if preds.is_empty() {
            return Ok(candidates
                .cloned()
                .unwrap_or_else(|| self.full_universe_bitmap()));
        }

        let mut pos_specs: Vec<&pvault_3d::ConstellationSpec> = Vec::new();
        let mut neg_specs: Vec<&pvault_3d::ConstellationSpec> = Vec::new();
        for &(spec, polarity) in preds {
            match polarity {
                crate::dsl::PredicatePolarity::Positive => pos_specs.push(spec),
                crate::dsl::PredicatePolarity::Negated => neg_specs.push(spec),
            }
        }

        let Some(p3d) = self.structure_vault.as_ref() else {
            return if pos_specs.is_empty() {
                Ok(candidates
                    .cloned()
                    .unwrap_or_else(|| self.full_universe_bitmap()))
            } else {
                Ok(RoaringBitmap::new())
            };
        };

        let mut running: Option<RoaringBitmap> = None;
        for spec in pos_specs {
            let cand = running.as_ref().or(candidates);
            let cands_3d =
                self.eval_has_3d_filter(cand, crate::service::ConformationFilter::With3dEnsemble);
            if cands_3d.is_empty() {
                return Ok(RoaringBitmap::new());
            }
            let next = self.eval_positive_single_constellation_on_3d(p3d, &cands_3d, spec)?;
            if next.is_empty() {
                return Ok(RoaringBitmap::new());
            }
            running = Some(next);
        }

        if neg_specs.is_empty() {
            return Ok(running.unwrap_or_default());
        }

        let mut out = running
            .or_else(|| candidates.cloned())
            .unwrap_or_else(|| self.full_universe_bitmap());
        for spec in neg_specs {
            if out.is_empty() {
                break;
            }
            let cands_3d = self.eval_has_3d_filter(
                Some(&out),
                crate::service::ConformationFilter::With3dEnsemble,
            );
            if cands_3d.is_empty() {
                continue;
            }
            let pos_hits = self.eval_positive_single_constellation_on_3d(p3d, &cands_3d, spec)?;
            out -= &pos_hits;
        }
        Ok(out)
    }

    fn eval_positive_single_constellation_on_3d(
        &self,
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        cands_3d: &RoaringBitmap,
        spec: &pvault_3d::ConstellationSpec,
    ) -> anyhow::Result<RoaringBitmap> {
        let cand_count = cands_3d.len();
        if cand_count > pvault_3d::MAX_3D_CONSTELLATION_CANDIDATES as u64 {
            anyhow::bail!(
                "3D constellation filter requires at most {} candidate sequences (got {}); narrow the search first with a family, taxonomy, motif, or @handle pre-filter",
                pvault_3d::MAX_3D_CONSTELLATION_CANDIDATES,
                cand_count
            );
        }
        let raw_ids: Vec<u32> = cands_3d.iter().collect();
        let matched_ids = eval_raw_ids_chunked(&raw_ids, &|chunk| {
            let mut run_entries = Vec::new();
            let mut scratch_res = Vec::new();
            let mut local = Vec::new();
            for &raw_id in chunk {
                let Some(seq_id) = SeqId::new(raw_id) else {
                    continue;
                };
                if self.seq_matches_positive_constellation(
                    p3d,
                    seq_id,
                    spec,
                    &mut run_entries,
                    &mut scratch_res,
                )? {
                    local.push(raw_id);
                }
            }
            Ok(local)
        })?;
        Ok(RoaringBitmap::from_sorted_iter(matched_ids).unwrap_or_default())
    }

    pub(crate) fn certify_exempt_p3d_entries_for_seq(
        &self,
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        seq_id: SeqId,
        run_entries: &mut Vec<P3dJoinEntry>,
        scratch_seq: &mut Vec<Residue>,
        scratch_chain: &mut Vec<Residue>,
    ) {
        run_entries.clear();
        let Ok(decoded) = self.reader.decode_sequence(seq_id) else {
            return;
        };
        *scratch_seq = decoded;
        self.certify_exempt_p3d_entries_for_seq_with_residues(
            p3d,
            seq_id,
            scratch_seq,
            run_entries,
            scratch_chain,
        );
    }

    pub(super) fn certify_exempt_p3d_entries_for_seq_with_residues(
        &self,
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        seq_id: SeqId,
        seq_residues: &[Residue],
        run_entries: &mut Vec<P3dJoinEntry>,
        scratch_chain: &mut Vec<Residue>,
    ) {
        run_entries.clear();
        let Some(seq_entry) = self.reader.seq_entry(seq_id) else {
            return;
        };
        if seq_residues.is_empty() {
            return;
        }
        let acc = self.reader.metadata().get_accession(seq_id).ok();
        let parsed_acc = acc.as_deref().map(AccessionDomainQuery::parse);
        let explicit_domain = parsed_acc.and_then(|pa| pa.domain_range_1based);
        let target_bare_acc = parsed_acc.map(|pa| pa.bare_accession);
        let mut candidates = Vec::new();
        let mut acc_cids = Vec::new();
        if let Some(ref a) = acc {
            for cid in p3d.resolve_matching_chain_ids_for_accession(a, seq_entry.seq_len) {
                if !acc_cids.contains(&cid) {
                    acc_cids.push(cid);
                }
                if !candidates.contains(&cid) {
                    candidates.push(cid);
                }
            }
        }
        for cid in p3d.resolve_join(CrossTableJoinKey::BySeqHash(SeqHash64::compute(
            seq_residues,
        ))) {
            if !candidates.contains(&cid) {
                candidates.push(cid);
            }
        }
        if candidates.is_empty() {
            return;
        }
        let view = p3d.index_view();
        let soa = view.soa_3d();
        let packed_table = p3d.packed_residue_table();
        for cid in candidates {
            let Some(chain_entry) = view.chain_entry(cid) else {
                continue;
            };
            let is_hash_only = acc.is_some() && !acc_cids.contains(&cid);
            let c_idx = cid.get() as usize;
            let ref_segs = soa.chain_ref_segments(c_idx);
            let unpacked = packed_table
                .as_ref()
                .and_then(|tbl| {
                    tbl.resolve_residue_slice(cid, 0, chain_entry.span_len)
                        .map(|sl| sl.unpack_into(scratch_chain))
                })
                .unwrap_or(false);
            let win_opt = if unpacked {
                certify_homologous_chain_window_with_segments(
                    ChainHomologyMatchInput {
                        target_seq: seq_residues,
                        explicit_domain_1based: explicit_domain,
                        chain_residues: scratch_chain,
                        chain_span_start_0based: chain_entry.span_start,
                        chain_gap_runs: soa.chain_gap_runs(c_idx),
                        is_experimental: soa
                            .source(c_idx)
                            .is_some_and(StructureSource::is_experimental),
                    },
                    ref_segs,
                    target_bare_acc,
                )
            } else if let Ok(loaded) = p3d.load_chain(cid) {
                certify_homologous_chain_window_with_segments(
                    ChainHomologyMatchInput {
                        target_seq: seq_residues,
                        explicit_domain_1based: explicit_domain,
                        chain_residues: &loaded.residues,
                        chain_span_start_0based: chain_entry.span_start,
                        chain_gap_runs: &loaded.ensemble.state0.gap_runs,
                        is_experimental: loaded.source.is_experimental(),
                    },
                    &loaded.ref_segments,
                    target_bare_acc,
                )
            } else {
                None
            };
            if let Some(win) = win_opt
                && !(is_hash_only && win.flags.is_partial_seq_subspan())
            {
                run_entries.push(P3dJoinEntry::from_certified(seq_id.get(), cid, win));
            }
        }
    }

    fn collect_candidate_p3d_entries_for_seq(
        &self,
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        seq_id: SeqId,
        run_entries: &mut Vec<P3dJoinEntry>,
        scratch_res: &mut Vec<Residue>,
    ) {
        run_entries.clear();
        if self.requires_p3d_join_sidecar() {
            if let Some(join_idx) = self.p3d_join_bitmaps() {
                join_idx.collect_entries_for_seq(seq_id, run_entries);
            }
            return;
        }
        if self.is_coindexed_p3d()
            && let Some(cid) = P3dChainId::new(seq_id.get())
            && let Some(entry) = p3d.index_view().chain_entry(cid)
            && entry.span_len > 0
        {
            let explicit_dom = self.explicit_canonical_domain_for_seq(seq_id);
            let seq_start = if explicit_dom.is_some() {
                0
            } else {
                entry.span_start
            };
            let flags = if seq_start == 0 {
                P3dJoinFlags::EXACT_1D_EQUIV
            } else {
                P3dJoinFlags::PARTIAL_SEQ_SUBSPAN
            };
            run_entries.push(P3dJoinEntry::from_certified(
                seq_id.get(),
                cid,
                CertifiedChainJoinWindow {
                    seq_start_0based: seq_start,
                    chain_start_0based: 0,
                    chain_atom_len: entry.span_len,
                    flags,
                },
            ));
            return;
        }
        let mut scratch_chain = Vec::new();
        self.certify_exempt_p3d_entries_for_seq(
            p3d,
            seq_id,
            run_entries,
            scratch_res,
            &mut scratch_chain,
        );
    }

    fn unpack_join_entry_residues(
        &self,
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        seq_id: SeqId,
        entry: P3dJoinEntry,
        scratch_res: &mut Vec<Residue>,
    ) -> anyhow::Result<Option<(u16, u16)>> {
        let start_0based = entry.chain_start_0based;
        let eff_len = entry.chain_atom_len;
        if eff_len == 0 {
            return Ok(None);
        }
        if p3d.unpack_chain_residues_window(entry.chain_id, start_0based, eff_len, scratch_res)? {
            return Ok(Some((start_0based, eff_len)));
        }
        if entry.is_exact_1d_equiv() {
            let decoded = self.reader.decode_sequence(seq_id)?;
            if decoded.len() == usize::from(eff_len) {
                *scratch_res = decoded;
                return Ok(Some((start_0based, eff_len)));
            }
        }
        Ok(None)
    }

    fn visit_prepared_join_entries<R>(
        &self,
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        seq_id: SeqId,
        run_entries: &mut Vec<P3dJoinEntry>,
        scratch_res: &mut Vec<Residue>,
        mut visitor: impl FnMut(&[Residue], &PreparedJoinEntry<'_>) -> anyhow::Result<Option<R>>,
    ) -> anyhow::Result<Option<R>> {
        self.collect_candidate_p3d_entries_for_seq(p3d, seq_id, run_entries, scratch_res);
        if run_entries.is_empty() {
            return Ok(None);
        }
        let seq_acc_owned = self.reader.metadata().get_accession(seq_id).ok();
        let explicit_dom = seq_acc_owned
            .as_deref()
            .and_then(|a| AccessionDomainQuery::parse(a).domain_range_1based);
        let explicit_dom_s0 = explicit_dom.map_or(0, |(s1, _)| s1.get() - 1);
        let allow_chimeric_segments = explicit_dom.is_none()
            && (self.is_coindexed_p3d()
                || self.reader.entity_kind() == VaultEntityKind::FullLengthProtein);
        let view = p3d.index_view();
        let soa_3d = view.soa_3d();
        let mut slice_gaps = Vec::new();
        for &entry in &*run_entries {
            let Some(chain_entry) = view.chain_entry(entry.chain_id) else {
                continue;
            };
            let c_idx = entry.chain_id.get() as usize;
            let chain_gaps = soa_3d.chain_gap_runs(c_idx);
            let ref_segs = soa_3d.chain_ref_segments(c_idx);
            if allow_chimeric_segments && !ref_segs.is_empty() {
                let ctx = ChimericJoinEntryCtx {
                    entry,
                    span_len: chain_entry.span_len,
                    chain_gaps,
                    ref_segs,
                    seq_acc: seq_acc_owned.as_deref(),
                };
                if let Some(res) =
                    self.visit_chimeric_join_entry(p3d, ctx, scratch_res, &mut visitor)?
                {
                    return Ok(Some(res));
                }
                continue;
            }
            let Some((start_0based, eff_len)) =
                self.unpack_join_entry_residues(p3d, seq_id, entry, scratch_res)?
            else {
                continue;
            };
            let (span_start_0based, eff_gaps) = resolve_join_entry_span_and_slice_gaps(
                entry,
                explicit_dom_s0,
                chain_entry,
                chain_gaps,
                start_0based,
                eff_len,
                &mut slice_gaps,
            );
            let prep = PreparedJoinEntry {
                entry,
                start_0based,
                eff_gaps,
                eval_frame: ConstellationEvalFrame::Linear {
                    origin_0based: span_start_0based,
                },
            };
            if let Some(res) = visitor(scratch_res, &prep)? {
                return Ok(Some(res));
            }
        }
        Ok(None)
    }

    fn visit_chimeric_join_entry<R>(
        &self,
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        ctx: ChimericJoinEntryCtx<'_>,
        scratch_res: &mut Vec<Residue>,
        visitor: &mut impl FnMut(&[Residue], &PreparedJoinEntry<'_>) -> anyhow::Result<Option<R>>,
    ) -> anyhow::Result<Option<R>> {
        if !p3d.unpack_chain_residues_window(ctx.entry.chain_id, 0, ctx.span_len, scratch_res)? {
            return Ok(None);
        }
        if self.is_coindexed_p3d() {
            for (i, seg) in ctx.ref_segs.iter().enumerate() {
                if ctx.ref_segs[..i]
                    .iter()
                    .any(|prev| prev.ref_accession == seg.ref_accession)
                {
                    continue;
                }
                let acc_str = seg.ref_accession_str();
                if acc_str.is_empty() {
                    continue;
                }
                let prep = PreparedJoinEntry {
                    entry: ctx.entry,
                    start_0based: 0,
                    eff_gaps: ctx.chain_gaps,
                    eval_frame: ConstellationEvalFrame::RefSegments {
                        ref_segments: ctx.ref_segs,
                        target: RefSegmentTarget::ExactAccession(acc_str),
                    },
                };
                if let Some(res) = visitor(scratch_res, &prep)? {
                    return Ok(Some(res));
                }
            }
            return Ok(None);
        }
        let target = ctx.seq_acc.map_or(RefSegmentTarget::PrimaryAccession, |a| {
            RefSegmentTarget::AccessionOrPrimary(AccessionDomainQuery::parse(a).bare_accession)
        });
        let prep = PreparedJoinEntry {
            entry: ctx.entry,
            start_0based: 0,
            eff_gaps: ctx.chain_gaps,
            eval_frame: ConstellationEvalFrame::RefSegments {
                ref_segments: ctx.ref_segs,
                target,
            },
        };
        visitor(scratch_res, &prep)
    }

    /// Derives a proper $SO(3)$ chirality constraint for `spec` directly from a reference chain
    /// stored in the attached `.p3d` structure vault (`HA-11`, `INV-LANE1-CONSTELLATION-SO3-6`).
    ///
    /// Resolves `reference_accession` in `structures.p3d`, reconstructs its `state0` backbone,
    /// solves the distance constellation on that reference chain, and attaches the maximally
    /// non-coplanar 4-node handedness via [`pvault_3d::ConstellationSpec::with_reference_chirality_from_coords`].
    /// Returns an error if no `.p3d` vault is attached, `reference_accession` is absent, or the
    /// reference chain does not satisfy `spec`.
    pub fn derive_chiral_constellation_from_reference(
        &self,
        spec: &pvault_3d::ConstellationSpec,
        reference_accession: &str,
    ) -> anyhow::Result<pvault_3d::ConstellationSpec> {
        let Some(p3d) = self.structure_vault.as_ref() else {
            anyhow::bail!(
                "Cannot derive reference chirality for '{reference_accession}': no .p3d structure vault attached"
            );
        };
        let trimmed = reference_accession.trim();
        let cids = p3d.resolve_join(CrossTableJoinKey::ByAccession(trimmed));
        if cids.is_empty() {
            anyhow::bail!(
                "Reference structure '{trimmed}' was not found in the attached .p3d vault"
            );
        }
        let view = p3d.index_view();
        for cid in cids {
            let Some(entry) = view.chain_entry(cid) else {
                continue;
            };
            let Ok(loaded) = p3d.load_chain(cid) else {
                continue;
            };
            let Ok(atoms) = loaded.ensemble.state0.reconstruct_full(&loaded.residues) else {
                continue;
            };
            let frame = ConstellationEvalFrame::Linear {
                origin_0based: entry.span_start,
            };
            if let Some(chiral_spec) = spec.derive_chiral_from_atoms_in_frame(
                &loaded.residues,
                &atoms,
                frame,
                &loaded.ensemble.state0.gap_runs,
            )? {
                return Ok(chiral_spec);
            }
        }
        anyhow::bail!(
            "Reference structure '{trimmed}' did not match the requested 3D constellation geometry"
        );
    }

    fn seq_matches_positive_constellation(
        &self,
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        seq_id: SeqId,
        spec: &pvault_3d::ConstellationSpec,
        run_entries: &mut Vec<P3dJoinEntry>,
        scratch_res: &mut Vec<Residue>,
    ) -> anyhow::Result<bool> {
        let hit = self.visit_prepared_join_entries(
            p3d,
            seq_id,
            run_entries,
            scratch_res,
            |residues, prep| {
                if !spec.matches_stage1_in_frame(residues, prep.eval_frame, prep.eff_gaps) {
                    return Ok(None);
                }
                let Ok((state0, _, _)) = p3d.load_state0_frame(prep.entry.chain_id) else {
                    return Ok(None);
                };
                let s0 = usize::from(prep.start_0based);
                Ok(spec
                    .matches_stage2_frame_in_frame(residues, &state0, s0, prep.eval_frame)?
                    .then_some(()))
            },
        )?;
        Ok(hit.is_some())
    }
}
