//! Single-Predicate 4-Tier Domain Evaluators (`pvault_query::dsl::eval::predicates`).

use core::num::NonZeroU32;
use pvault_core::types::{
    ClusterId, FamilyId, LengthBucket, Percentage, PfamTier, ProteinExistence, SeqId, TaxId,
};
use pvault_storage::metadata::RoaringKeyRange;
use roaring::RoaringBitmap;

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
        let mut pos_bm = RoaringBitmap::new();
        for pe in ProteinExistence::ALL {
            if positive_np.matches_ord(pe.as_u8()) {
                pos_bm |= meta.bitmap_for_pe(pe);
            }
        }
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
                let mut u = RoaringBitmap::new();
                for v in values {
                    if let Some(bm) = meta.bitmap_for_gene(v, kr) {
                        u |= bm;
                    }
                }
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
                let mut u = RoaringBitmap::new();
                for idx in 0..meta.gene_count() {
                    if let Some(gname) = meta.gene_name_at(idx)
                        && pos_sp.matches_str(gname)
                        && let Some(bm) = meta.bitmap_for_gene(gname, kr)
                    {
                        u |= bm;
                    }
                }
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
                let mut u = RoaringBitmap::new();
                for &tid in values {
                    if let Some(b) = meta.bitmap_for_tax_arc(tid) {
                        u |= b.as_ref();
                    }
                }
                u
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
                let mut u = RoaringBitmap::new();
                for idx in 0..meta.tax_count() {
                    if let Some((tid, _)) = meta.tax_entry_by_index(idx)
                        && np.matches_ord(tid)
                        && let Some(b) = meta.bitmap_for_tax_rank(idx)
                    {
                        u |= b;
                    }
                }
                u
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
                let mut u = RoaringBitmap::new();
                for v in values {
                    u |= meta.filter_by_species(v);
                }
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
        let total_fams =
            u32::try_from(meta.family_count().max(view.num_clusters())).unwrap_or(u32::MAX);
        let fam_bm = match np {
            NumericPredicate::Compare {
                op: CompOp::Eq,
                val,
            } => {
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
                if let Some(fid) = FamilyId::new(*val)
                    && let Some(ex) = reader.bitmap_for_family_arc(fid)
                {
                    base -= ex.as_ref();
                }
                return base;
            }
            _ => {
                let mut u = RoaringBitmap::new();
                for raw_f in 0..total_fams {
                    if np.matches_ord(raw_f)
                        && let Some(fid) = FamilyId::new(raw_f)
                        && let Some(b) = reader.bitmap_for_family_arc(fid)
                    {
                        u |= b.as_ref();
                    }
                }
                u
            }
        };
        match candidates {
            Some(c) => c & &fam_bm,
            None => fam_bm,
        }
    }

    #[inline]
    fn eval_family_name_predicate(
        &self,
        sp: &StringMatchPredicate,
        candidates: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        let reader = self.reader();
        let view = reader.index_view();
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
                let mut u = RoaringBitmap::new();
                for v in values {
                    if let Some(fid) = reader.resolve_family_name(v)
                        && let Some(b) = reader.bitmap_for_family_arc(fid)
                    {
                        u |= b.as_ref();
                    }
                }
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
                let mut u = RoaringBitmap::new();
                let num_clusters = view.num_clusters();
                for c_idx in 0..num_clusters {
                    if let Some(cid) = u32::try_from(c_idx).ok().and_then(ClusterId::new)
                        && let Some((fid, fname)) = reader.family_for_cluster(cid)
                        && positive_sp.matches_str(&fname)
                        && let Some(b) = reader.bitmap_for_family_arc(fid)
                    {
                        u |= b.as_ref();
                    }
                }
                (u, *polarity)
            }
        };
        self.apply_polarity_bitmap(candidates, pos_bm, polarity)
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
                if let Some(cm) = view.cluster_meta(*val) {
                    cluster_bm.insert_range(cm.seq_id_range());
                }
            }
            NumericPredicate::InSet {
                values,
                polarity: PredicatePolarity::Positive,
            } => {
                for &cid in values {
                    if let Some(cm) = view.cluster_meta(cid) {
                        cluster_bm.insert_range(cm.seq_id_range());
                    }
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
                for &sid in values {
                    if sid.get() < num_seqs {
                        seq_bm.insert(sid.get());
                    }
                }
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
                let mut pos_bm = RoaringBitmap::new();
                for v in values {
                    pos_bm |= resolve_acc_pattern(v);
                }
                self.apply_polarity_bitmap(candidates, pos_bm, *polarity)
            }
            StringMatchPredicate::Prefix { prefix, polarity } => {
                let lim = NonZeroU32::new(16_384).unwrap_or(NonZeroU32::MIN);
                let mut pos_bm = RoaringBitmap::new();
                for (sid, _) in meta.scan_accession_prefix(&prefix.to_ascii_uppercase(), lim) {
                    pos_bm.insert(sid.get());
                }
                self.apply_polarity_bitmap(candidates, pos_bm, *polarity)
            }
            StringMatchPredicate::Contains { .. } => {
                let base = candidates
                    .cloned()
                    .unwrap_or_else(|| self.full_universe_bitmap());
                let mut out = RoaringBitmap::new();
                for raw_id in base {
                    if let Some(sid) = SeqId::new(raw_id)
                        && let Ok(acc) = meta.get_accession(sid)
                        && sp.matches_str(&acc)
                    {
                        out.insert(raw_id);
                    }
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
                let mut bucket_union = RoaringBitmap::new();
                for b_idx in min_b..=max_b {
                    let bucket = LengthBucket::ALL[b_idx];
                    bucket_union |= meta.bitmap_for_length_bucket(bucket);
                }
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
