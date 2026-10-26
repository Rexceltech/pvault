//! Single-Predicate 4-Tier Domain Evaluators (`pvault_query::dsl::eval::predicates`).

use core::num::NonZeroU32;
use pvault_core::types::{ClusterId, FamilyId, LengthBucket, Percentage, SeqId, TaxId};
use roaring::RoaringBitmap;

use crate::backend::VaultStorage;
use crate::dsl::ast::{
    BiophysicsEvalMode, CompOp, FieldPredicate, NumericPredicate, PredicatePolarity,
    StringMatchPredicate,
};
use crate::reader::VaultSearchExt;
use crate::service::VaultService;

impl<S: VaultStorage> VaultService<S> {
    pub(super) fn eval_field_predicate(
        &self,
        pred: &FieldPredicate,
        candidates: Option<&RoaringBitmap>,
        biophysics_mode: BiophysicsEvalMode,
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
            FieldPredicate::Has3d(conf_filter) => {
                Ok(self.eval_has_3d_filter(candidates, *conf_filter))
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
            | FieldPredicate::Structure3diMotif { .. }
            | FieldPredicate::Structure3d { .. } => {
                Ok(self.eval_fused_p3d_predicates(candidates, &[pred]))
            }

            // Tier 3A: 1D Biophysical Properties & PROSITE Sequence Motifs
            FieldPredicate::Biophysics1d { metric, pred } => {
                let base = candidates
                    .cloned()
                    .unwrap_or_else(|| self.full_universe_bitmap());
                self.eval_fused_biophysics_and_motifs(
                    &base,
                    &[(*metric, pred)],
                    &[],
                    biophysics_mode,
                )
            }
            FieldPredicate::PrositeMotif {
                pattern, polarity, ..
            } => {
                let base = candidates
                    .cloned()
                    .unwrap_or_else(|| self.full_universe_bitmap());
                if matches!(biophysics_mode, BiophysicsEvalMode::CentroidFast)
                    && !pattern.strict_syncmer_anchors().is_empty()
                {
                    let hits = self.reader().scan_centroids_prosite(pattern, Some(&base));
                    return Ok(match polarity {
                        PredicatePolarity::Positive => hits,
                        PredicatePolarity::Negated => base - hits,
                    });
                }
                self.eval_fused_biophysics_and_motifs(
                    &base,
                    &[],
                    &[(pattern, *polarity)],
                    biophysics_mode,
                )
            }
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
            } => meta.bitmap_for_tax(*val).unwrap_or_default(),
            NumericPredicate::Compare {
                op: CompOp::Ne,
                val,
            } => {
                let mut base = candidates
                    .cloned()
                    .unwrap_or_else(|| self.full_universe_bitmap());
                if let Some(ex) = meta.bitmap_for_tax(*val) {
                    base -= ex;
                }
                return base;
            }
            NumericPredicate::InSet {
                values,
                polarity: PredicatePolarity::Positive,
            } => {
                let mut u = RoaringBitmap::new();
                for &tid in values {
                    if let Some(b) = meta.bitmap_for_tax(tid) {
                        u |= b;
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
                    if let Some(ex) = meta.bitmap_for_tax(tid) {
                        base -= ex;
                    }
                }
                return base;
            }
            _ => {
                let mut u = RoaringBitmap::new();
                for idx in 0..meta.tax_count() {
                    if let Some((tid, _)) = meta.tax_entry_by_index(idx)
                        && np.matches_ord(tid)
                        && let Some(b) = meta.bitmap_for_tax(tid)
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
            u32::try_from(meta.family_count().max(view.clusters().len())).unwrap_or(u32::MAX);
        let fam_bm = match np {
            NumericPredicate::Compare {
                op: CompOp::Eq,
                val,
            } => FamilyId::new(*val)
                .and_then(|fid| reader.bitmap_for_family(fid))
                .unwrap_or_default(),
            NumericPredicate::Compare {
                op: CompOp::Ne,
                val,
            } => {
                let mut base = candidates
                    .cloned()
                    .unwrap_or_else(|| self.full_universe_bitmap());
                if let Some(fid) = FamilyId::new(*val)
                    && let Some(ex) = reader.bitmap_for_family(fid)
                {
                    base -= ex;
                }
                return base;
            }
            _ => {
                let mut u = RoaringBitmap::new();
                for raw_f in 0..total_fams {
                    if np.matches_ord(raw_f)
                        && let Some(fid) = FamilyId::new(raw_f)
                        && let Some(b) = reader.bitmap_for_family(fid)
                    {
                        u |= b;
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
                    .and_then(|fid| reader.bitmap_for_family(fid))
                    .unwrap_or_default();
                (bm, *polarity)
            }
            StringMatchPredicate::InSet { values, polarity } => {
                let mut u = RoaringBitmap::new();
                for v in values {
                    if let Some(fid) = reader.resolve_family_name(v)
                        && let Some(b) = reader.bitmap_for_family(fid)
                    {
                        u |= b;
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
                let num_clusters = view.clusters().len();
                for c_idx in 0..num_clusters {
                    if let Some(cid) = u32::try_from(c_idx).ok().and_then(ClusterId::new)
                        && let Some((fid, fname)) = reader.family_for_cluster(cid)
                        && positive_sp.matches_str(&fname)
                        && let Some(b) = reader.bitmap_for_family(fid)
                    {
                        u |= b;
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
        let view = self.reader().index_view();
        let num_clusters = u32::try_from(view.clusters().len()).unwrap_or(u32::MAX);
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
                for raw_c in 0..num_clusters {
                    if let Some(cid) = ClusterId::new(raw_c)
                        && np.matches_ord(cid)
                        && let Some(cm) = view.cluster_meta(cid)
                    {
                        cluster_bm.insert_range(cm.seq_id_range());
                    }
                }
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
        let num_seqs = self.reader().metadata().num_seqs();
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
                let base = candidates
                    .cloned()
                    .unwrap_or_else(|| self.full_universe_bitmap());
                for raw_id in base {
                    if let Some(sid) = SeqId::new(raw_id)
                        && np.matches_ord(sid)
                    {
                        seq_bm.insert(raw_id);
                    }
                }
                return seq_bm;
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
        let base = candidates
            .cloned()
            .unwrap_or_else(|| self.full_universe_bitmap());
        match pred {
            FieldPredicate::ClusterSize(np) => reader
                .filter_by_cluster_predicate(&base, |_, cmeta| np.matches_ord(cmeta.member_count)),
            FieldPredicate::CentroidLen(np) => reader
                .filter_by_cluster_predicate(&base, |_, cmeta| np.matches_ord(cmeta.centroid_len)),
            FieldPredicate::ConservedPct(np) => {
                reader.filter_by_cluster_predicate(&base, |cid, _| {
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
        let view = reader.index_view();
        let meta = reader.metadata();
        let coarse = match np.positive_bounds(0, u16::MAX) {
            Some((min_len, max_len)) => {
                let min_b = LengthBucket::from_len(min_len).as_usize();
                let max_b = LengthBucket::from_len(max_len).as_usize();
                let mut bucket_union = RoaringBitmap::new();
                for b_idx in min_b..=max_b {
                    let bucket = LengthBucket::ALL[b_idx];
                    bucket_union |= meta.bitmap_for_length_bucket(bucket);
                }
                match candidates {
                    Some(c) => c & &bucket_union,
                    None => bucket_union,
                }
            }
            None => candidates
                .cloned()
                .unwrap_or_else(|| self.full_universe_bitmap()),
        };
        let mut out = RoaringBitmap::new();
        for raw_id in &coarse {
            if SeqId::new(raw_id)
                .and_then(|sid| view.seq_entry(sid))
                .is_some_and(|e| np.matches_ord(e.seq_len))
            {
                out.insert(raw_id);
            }
        }
        out
    }

    #[inline]
    fn eval_tier2_seq_entry_predicate(
        &self,
        pred: &FieldPredicate,
        candidates: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        let view = self.reader().index_view();
        let base = candidates
            .cloned()
            .unwrap_or_else(|| self.full_universe_bitmap());
        let mut out = RoaringBitmap::new();
        match pred {
            FieldPredicate::PctId(np) => {
                for raw_id in &base {
                    if SeqId::new(raw_id)
                        .and_then(|sid| view.seq_entry(sid))
                        .and_then(|e| Percentage::new(e.pct_id_to_centroid))
                        .is_some_and(|pct| np.matches_ord(pct))
                    {
                        out.insert(raw_id);
                    }
                }
            }
            FieldPredicate::Cov(np) => {
                for raw_id in &base {
                    if SeqId::new(raw_id)
                        .and_then(|sid| view.seq_entry(sid))
                        .and_then(|e| Percentage::new(e.cov_to_centroid))
                        .is_some_and(|cov| np.matches_ord(cov))
                    {
                        out.insert(raw_id);
                    }
                }
            }
            FieldPredicate::IsCentroid(want_centroid) => {
                for raw_id in &base {
                    if SeqId::new(raw_id)
                        .and_then(|sid| view.seq_entry(sid))
                        .is_some_and(|e| (e.local_delta_len == 0) == *want_centroid)
                    {
                        out.insert(raw_id);
                    }
                }
            }
            _ => {}
        }
        out
    }
}
