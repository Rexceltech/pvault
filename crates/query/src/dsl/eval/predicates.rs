//! Single-Predicate 4-Tier Domain Evaluators (`pvault_query::dsl::eval::predicates`).

use core::num::NonZeroU32;
use pvault_core::types::{
    ClusterId, FamilyId, LengthBucket, Percentage, PfamTier, ProteinExistence, SeqId, TaxId,
};
use pvault_storage::metadata::{FamilyMappingMode, RoaringKeyRange};
use roaring::{MultiOps, RoaringBitmap};

use crate::backend::VaultStorage;
use crate::dsl::ast::{
    CompOp, FieldPredicate, NumericPredicate, PredicatePolarity, StringMatchPredicate,
};
use crate::service::VaultService;

impl<S: VaultStorage> VaultService<S> {
    pub(super) fn eval_field_predicate(
        &self,
        pred: &FieldPredicate,
        candidates: Option<&RoaringBitmap>,
    ) -> anyhow::Result<RoaringBitmap> {
        match pred {
            // Tier 0: Index & Bitmap Operations
            FieldPredicate::TaxId(np) => Ok(self.eval_tax_id_predicate(np, candidates)),
            FieldPredicate::Clade {
                selectors,
                polarity,
            } => self.eval_clade_predicate(selectors, *polarity, candidates),
            FieldPredicate::Species(sp) => Ok(self.eval_species_predicate(sp, candidates)),
            FieldPredicate::FamilyId(np) => Ok(self.eval_family_id_predicate(np, candidates)),
            FieldPredicate::FamilyName(sp) => Ok(self.eval_family_name_predicate(sp, candidates)),
            FieldPredicate::ClusterId(np) => Ok(self.eval_cluster_id_predicate(np, candidates)),
            FieldPredicate::SeqId(np) => Ok(self.eval_seq_id_predicate(np, candidates)),
            FieldPredicate::Accession(sp) => Ok(self.eval_accession_predicate(sp, candidates)),
            FieldPredicate::Gene(sp) => Ok(self.eval_gene_predicate(sp, candidates)),
            FieldPredicate::Pe(np) => Ok(self.eval_pe_predicate(np, candidates)),
            FieldPredicate::Reviewed(want) => Ok(self.eval_reviewed_predicate(*want, candidates)),
            FieldPredicate::Has3d(conf_filter) => {
                Ok(self.eval_has_3d_filter(candidates, *conf_filter))
            }
            FieldPredicate::Tier { tiers, polarity } => {
                Ok(self.eval_pfam_tier_predicate(tiers, *polarity, candidates))
            }

            // Tier 1: ClusterDir & CentroidEntropyArena (`O(K_active_clusters)`)
            FieldPredicate::ClusterSize(_)
            | FieldPredicate::CentroidLen(_)
            | FieldPredicate::ConservedPct(_) => {
                Ok(self.eval_tier1_cluster_predicate(pred, candidates))
            }

            // Tier 2: SeqDir (`RawSeqEntry`) + Auto-Injected Tier-0 LengthBucket Union
            FieldPredicate::SeqLen(np) => Ok(self.eval_seq_len_predicate(np, candidates)),
            FieldPredicate::PctId(_) | FieldPredicate::Cov(_) | FieldPredicate::IsCentroid(_) => {
                Ok(self.eval_tier2_seq_entry_predicate(pred, candidates))
            }

            // Tier 3B: .p3d 3D Structural, 3Di Motif, Secondary Structure & Hinge Dynamics
            FieldPredicate::StructureSource { .. }
            | FieldPredicate::StructureLicense { .. }
            | FieldPredicate::Structure3diMotif { .. }
            | FieldPredicate::Structure3d { .. } => {
                Ok(self.eval_fused_p3d_predicates(candidates, &[pred]))
            }

            // Tier 3A: 1D Biophysical Properties & PROSITE Sequence Motifs
            FieldPredicate::Biophysics1d { metric, pred } => {
                self.eval_fused_biophysics_and_motifs(candidates, &[(*metric, pred)], &[])
            }
            FieldPredicate::PrositeMotif {
                pattern, polarity, ..
            } => self.eval_fused_biophysics_and_motifs(
                candidates,
                &[],
                &[(pattern.as_ref(), *polarity)],
            ),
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
    fn eval_pfam_tier_predicate(
        &self,
        tiers: &[PfamTier],
        polarity: PredicatePolarity,
        candidates: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        let mut pos_bm = RoaringBitmap::new();
        for &t in tiers {
            if let Some(bm) = self.reader().pfam_tier_bitmap(t) {
                pos_bm |= bm.as_ref();
            }
        }
        self.apply_polarity_bitmap(candidates, pos_bm, polarity)
    }

    fn eval_clade_predicate(
        &self,
        selectors: &[pvault_storage::taxonomy::CladeSelector],
        polarity: PredicatePolarity,
        candidates: Option<&RoaringBitmap>,
    ) -> anyhow::Result<RoaringBitmap> {
        let meta = self.reader().metadata();
        let mut pos_bm = RoaringBitmap::new();
        for sel in selectors {
            let bm = meta.eval_clade_bitmap(sel)?;
            pos_bm |= bm.as_ref();
        }
        Ok(self.apply_polarity_bitmap(candidates, pos_bm, polarity))
    }

    #[inline]
    fn eval_reviewed_predicate(
        &self,
        want_reviewed: bool,
        candidates: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        let rev_bm = self.reader().metadata().bitmap_for_reviewed();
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
        let positive_np = match np {
            NumericPredicate::Compare {
                op: CompOp::Lt | CompOp::Le,
                val,
            } => NumericPredicate::Between {
                min: 1,
                max: if matches!(np, NumericPredicate::Compare { op: CompOp::Lt, .. }) {
                    val.saturating_sub(1)
                } else {
                    *val
                },
                polarity: PredicatePolarity::Positive,
            },
            other => other.clone(),
        };
        let pos_bm = ProteinExistence::ALL
            .into_iter()
            .filter(|pe| positive_np.matches_ord(pe.as_u8()))
            .map(|pe| meta.bitmap_for_pe(pe))
            .symmetric_difference();
        match candidates {
            Some(c) => c & &pos_bm,
            None => pos_bm,
        }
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
                    .map(|v| v.trim().to_ascii_uppercase())
                    .collect();
                norm.sort_unstable();
                norm.dedup();
                let u = norm
                    .iter()
                    .filter_map(|v| meta.bitmap_for_gene(v, kr))
                    .filter(|bm| !bm.is_empty())
                    .symmetric_difference();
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
                    .symmetric_difference();
                (u, *polarity)
            }
        };
        self.apply_polarity_bitmap(candidates, pos_bm, polarity)
    }

    #[inline]
    fn eval_tax_id_predicate(
        &self,
        np: &NumericPredicate<TaxId>,
        candidates: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        let meta = self.reader().metadata();
        let tax_bm = match np {
            NumericPredicate::Compare {
                op: CompOp::Eq,
                val,
            } => {
                let Some(bm) = meta.bitmap_for_tax_arc(*val) else {
                    return RoaringBitmap::new();
                };
                return match candidates {
                    Some(c) => c & bm.as_ref(),
                    None => std::sync::Arc::unwrap_or_clone(bm),
                };
            }
            NumericPredicate::Compare {
                op: CompOp::Ne,
                val,
            } => {
                let mut base = candidates
                    .cloned()
                    .unwrap_or_else(|| self.full_universe_bitmap());
                if let Some(ex) = meta.bitmap_for_tax_arc(*val) {
                    base -= ex.as_ref();
                }
                return base;
            }
            NumericPredicate::InSet {
                values,
                polarity: PredicatePolarity::Positive,
            } => {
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
            NumericPredicate::InSet {
                values,
                polarity: PredicatePolarity::Negated,
            } => {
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
            _ => {
                let kr = candidates.and_then(RoaringKeyRange::from_bitmap);
                (0..meta.tax_count())
                    .filter(|&idx| {
                        meta.tax_entry_by_index(idx)
                            .is_some_and(|(tid, _)| np.matches_ord(tid))
                            && kr.is_none_or(|range| {
                                meta.tax_bitmap_has_key_range_by_rank(idx, range)
                            })
                    })
                    .filter_map(|idx| meta.bitmap_for_tax_rank(idx))
                    .filter(|bm| !bm.is_empty())
                    .symmetric_difference()
            }
        };
        match candidates {
            Some(c) => c & &tax_bm,
            None => tax_bm,
        }
    }

    #[inline]
    fn eval_species_predicate(
        &self,
        sp: &StringMatchPredicate,
        candidates: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        let meta = self.reader().metadata();
        let (pos_bm, polarity) = match sp {
            StringMatchPredicate::Exact { pattern, polarity }
            | StringMatchPredicate::Contains {
                needle: pattern,
                polarity,
            }
            | StringMatchPredicate::Prefix {
                prefix: pattern,
                polarity,
            } => (meta.filter_by_species(pattern), *polarity),
            StringMatchPredicate::InSet { values, polarity } => {
                let u = values
                    .iter()
                    .map(|v| meta.filter_by_species(v))
                    .filter(|bm| !bm.is_empty())
                    .union();
                (u, *polarity)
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
        let total_fams =
            u32::try_from(meta.family_count().max(view.num_clusters())).unwrap_or(u32::MAX);
        let fam_bm = match np {
            NumericPredicate::Compare {
                op: CompOp::Eq,
                val,
            } => {
                if is_identity_cluster_family {
                    let Some(cid) = ClusterId::new(*val) else {
                        return RoaringBitmap::new();
                    };
                    let r = view.cluster_seq_id_range(cid);
                    if r.is_empty() {
                        return RoaringBitmap::new();
                    }
                    let mut bm = RoaringBitmap::new();
                    bm.insert_range(r);
                    return match candidates {
                        Some(c) => c & &bm,
                        None => bm,
                    };
                }
                let Some(bm) =
                    FamilyId::new(*val).and_then(|fid| reader.bitmap_for_family_arc(fid))
                else {
                    return RoaringBitmap::new();
                };
                return match candidates {
                    Some(c) => c & bm.as_ref(),
                    None => std::sync::Arc::unwrap_or_clone(bm),
                };
            }
            NumericPredicate::Compare {
                op: CompOp::Ne,
                val,
            } => {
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
                return base;
            }
            _ => self.eval_family_id_range_or_set(np, total_fams, is_identity_cluster_family),
        };
        match candidates {
            Some(c) => c & &fam_bm,
            None => fam_bm,
        }
    }

    fn eval_family_id_range_or_set(
        &self,
        np: &NumericPredicate<u32>,
        total_fams: u32,
        is_identity_cluster_family: bool,
    ) -> RoaringBitmap {
        let reader = self.reader();
        if is_identity_cluster_family {
            let view = reader.index_view();
            let mut u = RoaringBitmap::new();
            let mut run_start = 0u32;
            let mut run_end = 0u32;
            for raw_f in 0..total_fams {
                if np.matches_ord(raw_f)
                    && let Some(cid) = ClusterId::new(raw_f)
                {
                    let r = view.cluster_seq_id_range(cid);
                    if !r.is_empty() {
                        append_or_flush_seq_range(&mut u, &mut run_start, &mut run_end, r);
                    }
                }
            }
            if run_start < run_end {
                u.insert_range(run_start..run_end);
            }
            return u;
        }
        let arcs: Vec<std::sync::Arc<RoaringBitmap>> = (0..total_fams)
            .filter(|&raw_f| np.matches_ord(raw_f))
            .filter_map(FamilyId::new)
            .filter_map(|fid| reader.bitmap_for_family_arc(fid))
            .collect();
        arcs.iter()
            .map(std::sync::Arc::as_ref)
            .symmetric_difference()
    }

    #[inline]
    fn eval_family_name_predicate(
        &self,
        sp: &StringMatchPredicate,
        candidates: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        let reader = self.reader();
        let meta = reader.metadata();
        let (pos_bm, polarity) = match sp {
            StringMatchPredicate::Exact { pattern, polarity } => {
                let bm = reader
                    .resolve_family_name(pattern)
                    .and_then(|fid| reader.bitmap_for_family_arc(fid));
                if *polarity == PredicatePolarity::Positive
                    && let Some(c) = candidates
                {
                    return match bm {
                        Some(b) => c & b.as_ref(),
                        None => RoaringBitmap::new(),
                    };
                }
                (
                    bm.map_or_else(RoaringBitmap::new, std::sync::Arc::unwrap_or_clone),
                    *polarity,
                )
            }
            StringMatchPredicate::InSet { values, polarity } => {
                let mut fids: Vec<FamilyId> = values
                    .iter()
                    .filter_map(|v| reader.resolve_family_name(v))
                    .collect();
                fids.sort_unstable();
                fids.dedup();
                let u = match meta.family_mapping_mode() {
                    FamilyMappingMode::IdentityClusterCentroid
                    | FamilyMappingMode::ExplicitFamilyNames => {
                        let view = reader.index_view();
                        let mut bm = RoaringBitmap::new();
                        let mut run_start = 0u32;
                        let mut run_end = 0u32;
                        for fid in fids {
                            if let Some(cid) = ClusterId::new(fid.get()) {
                                let r = view.cluster_seq_id_range(cid);
                                if !r.is_empty() {
                                    append_or_flush_seq_range(
                                        &mut bm,
                                        &mut run_start,
                                        &mut run_end,
                                        r,
                                    );
                                }
                            }
                        }
                        if run_start < run_end {
                            bm.insert_range(run_start..run_end);
                        }
                        bm
                    }
                    FamilyMappingMode::GeneralDisjointBitmaps => {
                        let arcs: Vec<std::sync::Arc<RoaringBitmap>> = fids
                            .into_iter()
                            .filter_map(|fid| reader.bitmap_for_family_arc(fid))
                            .collect();
                        arcs.iter()
                            .map(std::sync::Arc::as_ref)
                            .symmetric_difference()
                    }
                };
                (u, *polarity)
            }
            StringMatchPredicate::Prefix {
                prefix: pat,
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
                    _ => StringMatchPredicate::Contains {
                        needle: pat.clone(),
                        polarity: PredicatePolarity::Positive,
                    },
                };
                (self.eval_family_name_substr(&positive_sp), *polarity)
            }
        };
        self.apply_polarity_bitmap(candidates, pos_bm, polarity)
    }

    fn eval_family_name_substr(&self, positive_sp: &StringMatchPredicate) -> RoaringBitmap {
        let reader = self.reader();
        let view = reader.index_view();
        let meta = reader.metadata();
        match meta.family_mapping_mode() {
            FamilyMappingMode::ExplicitFamilyNames => {
                let mut u = RoaringBitmap::new();
                let mut run_start = 0u32;
                let mut run_end = 0u32;
                let count = meta.family_count().min(view.num_clusters());
                for idx in 0..count {
                    if meta
                        .family_name_by_index(idx)
                        .is_some_and(|fname| positive_sp.matches_str(fname))
                        && let Some(cid) = u32::try_from(idx).ok().and_then(ClusterId::new)
                    {
                        let r = view.cluster_seq_id_range(cid);
                        if !r.is_empty() {
                            append_or_flush_seq_range(&mut u, &mut run_start, &mut run_end, r);
                        }
                    }
                }
                if run_start < run_end {
                    u.insert_range(run_start..run_end);
                }
                u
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
                arcs.iter()
                    .map(std::sync::Arc::as_ref)
                    .symmetric_difference()
            }
            FamilyMappingMode::IdentityClusterCentroid => {
                let mut u = RoaringBitmap::new();
                let mut run_start = 0u32;
                let mut run_end = 0u32;
                let num_clusters = view.num_clusters();
                for c_idx in 0..num_clusters {
                    if let Some(cid) = u32::try_from(c_idx).ok().and_then(ClusterId::new)
                        && let Some((_, fname)) = reader.family_for_cluster(cid)
                        && positive_sp.matches_str(&fname)
                    {
                        let r = view.cluster_seq_id_range(cid);
                        if !r.is_empty() {
                            append_or_flush_seq_range(&mut u, &mut run_start, &mut run_end, r);
                        }
                    }
                }
                if run_start < run_end {
                    u.insert_range(run_start..run_end);
                }
                u
            }
        }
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
        match np {
            NumericPredicate::Compare {
                op: CompOp::Eq,
                val,
            } => {
                let r = view.cluster_seq_id_range(*val);
                if !r.is_empty() {
                    cluster_bm.insert_range(r);
                }
            }
            NumericPredicate::InSet {
                values,
                polarity: PredicatePolarity::Positive,
            } => {
                let mut cids = values.clone();
                cids.sort_unstable();
                cids.dedup();
                let mut run_start = 0u32;
                let mut run_end = 0u32;
                for cid in cids {
                    let r = view.cluster_seq_id_range(cid);
                    if !r.is_empty() {
                        append_or_flush_seq_range(&mut cluster_bm, &mut run_start, &mut run_end, r);
                    }
                }
                if run_start < run_end {
                    cluster_bm.insert_range(run_start..run_end);
                }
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
        match np {
            NumericPredicate::Compare {
                op: CompOp::Eq,
                val,
            } => {
                if val.get() < num_seqs {
                    seq_bm.insert(val.get());
                }
            }
            NumericPredicate::Between {
                min,
                max,
                polarity: PredicatePolarity::Positive,
            } => {
                let lo = min.get().min(num_seqs);
                let hi = max.get().min(num_seqs.saturating_sub(1));
                if lo <= hi && num_seqs > 0 {
                    seq_bm.insert_range(lo..=hi);
                }
            }
            NumericPredicate::InSet {
                values,
                polarity: PredicatePolarity::Positive,
            } => {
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
    ) -> RoaringBitmap {
        let meta = self.reader().metadata();
        let resolve_acc_pattern = |pat: &str| -> RoaringBitmap {
            let mut bm = RoaringBitmap::new();
            if let Some(sid) = meta.lookup_accession(pat) {
                bm.insert(sid.get());
            }
            let lim = NonZeroU32::new(512).unwrap_or(NonZeroU32::MIN);
            for (sid, _) in meta.lookup_accession_stem(pat, lim) {
                bm.insert(sid.get());
            }
            bm
        };
        match sp {
            StringMatchPredicate::Exact { pattern, polarity } => {
                let pos_bm = resolve_acc_pattern(pattern);
                self.apply_polarity_bitmap(candidates, pos_bm, *polarity)
            }
            StringMatchPredicate::InSet { values, polarity } => {
                let pos_bm = values
                    .iter()
                    .map(|v| resolve_acc_pattern(v))
                    .filter(|bm| !bm.is_empty())
                    .union();
                self.apply_polarity_bitmap(candidates, pos_bm, *polarity)
            }
            StringMatchPredicate::Prefix { prefix, polarity } => {
                let lim = NonZeroU32::new(16_384).unwrap_or(NonZeroU32::MIN);
                let mut ids: Vec<u32> = meta
                    .scan_accession_prefix(&prefix.to_ascii_uppercase(), lim)
                    .into_iter()
                    .map(|(sid, _)| sid.get())
                    .collect();
                ids.sort_unstable();
                ids.dedup();
                let pos_bm = RoaringBitmap::from_sorted_iter(ids).unwrap_or_default();
                self.apply_polarity_bitmap(candidates, pos_bm, *polarity)
            }
            StringMatchPredicate::Contains { .. } => {
                let mut out = RoaringBitmap::new();
                let mut run_start = 0u32;
                let mut run_end = 0u32;
                let mut test_and_append = |raw_id: u32| {
                    if let Some(sid) = SeqId::new(raw_id)
                        && let Ok(acc) = meta.get_accession(sid)
                        && sp.matches_str(&acc)
                    {
                        append_or_flush_seq_range(
                            &mut out,
                            &mut run_start,
                            &mut run_end,
                            raw_id..raw_id.saturating_add(1),
                        );
                    }
                };
                if let Some(c) = candidates {
                    for raw_id in c {
                        test_and_append(raw_id);
                    }
                } else if let Some(ref umask) = self.universe_mask {
                    for raw_id in umask.as_ref() {
                        test_and_append(raw_id);
                    }
                } else {
                    for raw_id in 0..meta.num_seqs() {
                        test_and_append(raw_id);
                    }
                }
                if run_start < run_end {
                    out.insert_range(run_start..run_end);
                }
                out
            }
        }
    }

    #[inline]
    fn eval_tier1_cluster_predicate(
        &self,
        pred: &FieldPredicate,
        candidates: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        let reader = self.reader();
        let view = reader.index_view();
        match pred {
            FieldPredicate::ClusterSize(np) => reader
                .filter_by_cluster_predicate_opt(candidates, |_, cmeta| {
                    np.matches_ord(cmeta.member_count)
                }),
            FieldPredicate::CentroidLen(np) => reader
                .filter_by_cluster_predicate_opt(candidates, |_, cmeta| {
                    np.matches_ord(cmeta.centroid_len)
                }),
            FieldPredicate::ConservedPct(np) => {
                let _ent_guard = candidates
                    .is_none()
                    .then(|| reader.scoped_sequential_centroid_entropy());
                reader.filter_by_cluster_predicate_opt(candidates, |cid, _| {
                    view.cluster_conserved_pct(cid)
                        .is_some_and(|pct| np.matches_f32(pct))
                })
            }
            _ => RoaringBitmap::new(),
        }
    }

    #[inline]
    fn eval_seq_len_predicate(
        &self,
        np: &NumericPredicate<u16>,
        candidates: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        let reader = self.reader();
        let meta = reader.metadata();
        let coarse_opt = np
            .positive_bounds(0, u16::MAX)
            .and_then(|(min_len, max_len)| {
                let min_b = LengthBucket::from_len(min_len).as_usize();
                let max_b = LengthBucket::from_len(max_len).as_usize();
                if min_b == 0 && max_b + 1 == LengthBucket::COUNT {
                    return None;
                }
                let bucket_union = if min_b == max_b {
                    meta.bitmap_for_length_bucket(LengthBucket::ALL[min_b])
                        .clone()
                } else {
                    LengthBucket::ALL[min_b..=max_b]
                        .iter()
                        .map(|&b| meta.bitmap_for_length_bucket(b))
                        .symmetric_difference()
                };
                Some(match candidates {
                    Some(c) => c & &bucket_union,
                    None => bucket_union,
                })
            });
        let base_ref = coarse_opt.as_ref().or(candidates);
        reader.filter_by_seq_entry_predicate(base_ref, |_, e| np.matches_ord(e.seq_len))
    }

    #[inline]
    fn eval_tier2_seq_entry_predicate(
        &self,
        pred: &FieldPredicate,
        candidates: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        let reader = self.reader();
        match pred {
            FieldPredicate::PctId(np) => reader
                .filter_by_seq_entry_predicate(candidates, |_, e| {
                    Percentage::new(e.pct_id_to_centroid).is_some_and(|pct| np.matches_ord(pct))
                }),
            FieldPredicate::Cov(np) => reader.filter_by_seq_entry_predicate(candidates, |_, e| {
                Percentage::new(e.cov_to_centroid).is_some_and(|cov| np.matches_ord(cov))
            }),
            FieldPredicate::IsCentroid(want_centroid) => reader
                .filter_by_seq_entry_predicate(candidates, |_, e| {
                    (e.local_delta_len == 0) == *want_centroid
                }),
            _ => RoaringBitmap::new(),
        }
    }
}

#[inline]
fn append_or_flush_seq_range(
    bm: &mut RoaringBitmap,
    run_start: &mut u32,
    run_end: &mut u32,
    range: core::ops::Range<u32>,
) {
    if *run_start < *run_end && range.start == *run_end {
        *run_end = range.end;
    } else {
        if *run_start < *run_end {
            bm.insert_range(*run_start..*run_end);
        }
        *run_start = range.start;
        *run_end = range.end;
    }
}
