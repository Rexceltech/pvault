//! 4-Tier Cost-Ordered Filter Evaluator & `RoaringBitmap::select(rank)` Paginator (`pvault_query::dsl::eval`).
//!
//! Enforces:
//! - `INV-TIER-ORDER`: Conjunctions (`AND`) sort and evaluate children in strict ascending cost tier
//!   (`Tier 0 -> Tier 1 -> Tier 2 -> Tier 3B -> Tier 3A`), short-circuiting immediately when the
//!   running candidate `RoaringBitmap` becomes empty.
//! - `INV-BIOPHYS-GUARD`: Tier-3A exact-member evaluation checks `candidate.len() <= MAX_EXACT_BIOPHYSICS_CANDIDATES`
//!   (`262,144`) before touching `DeltaArena`, and groups candidates by cluster so each cluster's
//!   centroid and delta block are read at most once.
//! - `INV-FILTER-PAGINATION`: Materializes `[offset .. offset + limit)` via `RoaringBitmap::select(rank)`.

use bytes::Bytes;
use core::num::NonZeroU32;
use pvault_core::biophysics::{AaComposition, BiophysicsMetric};
use pvault_core::packed::packed_5bit_byte_len;
use pvault_core::search::PrositePattern;
use pvault_core::types::{
    ClusterId, ClusterMemberRole, FamilyId, LengthBucket, P3dChainId, Percentage, Residue,
    SeqHash64, SeqId, TaxId,
};
use roaring::RoaringBitmap;

use super::ast::{
    BiophysicsEvalMode, CompOp, EvalCostTier, FieldPredicate, FilterExpr, FilterPageRequest,
    FilteredSeqRecordDto, MAX_EXACT_BIOPHYSICS_CANDIDATES, NumericPredicate, PredicatePolarity,
    StringMatchPredicate, Structure3dMetric,
};
use crate::backend::VaultStorage;
use crate::p3d::CrossTableJoinKey;
use crate::reader::{CentroidProfile, VaultSearchExt};
use crate::service::{
    ConformationFilter, MetadataFilterReport, MetadataFilterSummaryDto, TaxonCountDto, VaultService,
};

impl FilterExpr {
    /// Returns `true` if this expression contains vault-local ordinal or handle predicates
    /// (`family_id`, `cluster_id`, `seq_id`, `@handle`, or raw `Bitmap`) that cannot be fan-out
    /// broadcast across heterogeneous multi-vault targets.
    #[must_use]
    pub fn has_vault_local_ordinals(&self) -> bool {
        match self {
            Self::All => false,
            Self::Handle(_) | Self::Bitmap(_) => true,
            Self::Pred(p) => matches!(
                p,
                FieldPredicate::FamilyId(_)
                    | FieldPredicate::ClusterId(_)
                    | FieldPredicate::SeqId(_)
            ),
            Self::ClustersOf(inner) | Self::Not(inner) => inner.has_vault_local_ordinals(),
            Self::And(children) | Self::Or(children) => {
                children.iter().any(Self::has_vault_local_ordinals)
            }
        }
    }
}

impl<S: VaultStorage> VaultService<S> {
    #[inline]
    fn full_universe_bitmap(&self) -> RoaringBitmap {
        let num_seqs = self.reader().metadata().num_seqs();
        let mut all = RoaringBitmap::new();
        all.insert_range(0..num_seqs);
        all
    }

    /// Evaluates a [`FilterExpr`] under the specified [`BiophysicsEvalMode`], returning the matching
    /// `RoaringBitmap` of sequence IDs.
    pub fn evaluate_filter_expr(
        &self,
        expr: &FilterExpr,
        biophysics_mode: BiophysicsEvalMode,
    ) -> anyhow::Result<RoaringBitmap> {
        self.eval_expr_with_candidates(expr, None, biophysics_mode)
    }

    fn eval_expr_with_candidates(
        &self,
        expr: &FilterExpr,
        candidates: Option<&RoaringBitmap>,
        biophysics_mode: BiophysicsEvalMode,
    ) -> anyhow::Result<RoaringBitmap> {
        if let Some(c) = candidates
            && c.is_empty()
        {
            return Ok(RoaringBitmap::new());
        }

        let num_seqs = self.reader().metadata().num_seqs();
        match expr {
            FilterExpr::All => Ok(candidates
                .cloned()
                .unwrap_or_else(|| self.full_universe_bitmap())),
            FilterExpr::Handle(h) => anyhow::bail!(
                "Unresolved MCP handle '@{h}': handle references require a stateful MCP session"
            ),
            FilterExpr::Bitmap(bm) => {
                let mut out = match candidates {
                    Some(c) => c & bm,
                    None => bm.clone(),
                };
                Self::clamp_bitmap_to_vault(&mut out, num_seqs);
                Ok(out)
            }
            FilterExpr::ClustersOf(inner) => {
                // `clusters_of(inner)` evaluates `inner` across the full vault so any matching member
                // expands its parent cluster, then intersects with `candidates` if present.
                let seed = self.eval_expr_with_candidates(inner, None, biophysics_mode)?;
                let expanded = self.expand_bitmap_to_clusters(&seed);
                Ok(match candidates {
                    Some(c) => c & &expanded,
                    None => expanded,
                })
            }
            FilterExpr::Not(inner) => {
                if let FilterExpr::Bitmap(ex_bm) = inner.as_ref() {
                    let mut out = match candidates {
                        Some(c) => c - ex_bm,
                        None => self.full_universe_bitmap() - ex_bm,
                    };
                    Self::clamp_bitmap_to_vault(&mut out, num_seqs);
                    return Ok(out);
                }
                let base = candidates
                    .cloned()
                    .unwrap_or_else(|| self.full_universe_bitmap());
                if let FilterExpr::ClustersOf(seed_expr) = inner.as_ref() {
                    let seed = self.eval_expr_with_candidates(seed_expr, None, biophysics_mode)?;
                    let mut out = base;
                    self.remove_clusters_containing(&mut out, &seed);
                    return Ok(out);
                }
                let matched_in_base =
                    self.eval_expr_with_candidates(inner, Some(&base), biophysics_mode)?;
                Ok(base - matched_in_base)
            }
            FilterExpr::And(children) => self.eval_fused_and(children, candidates, biophysics_mode),
            FilterExpr::Or(children) => {
                let mut union_bm = RoaringBitmap::new();
                for child in children {
                    let branch =
                        self.eval_expr_with_candidates(child, candidates, biophysics_mode)?;
                    union_bm |= branch;
                }
                Self::clamp_bitmap_to_vault(&mut union_bm, num_seqs);
                Ok(union_bm)
            }
            FilterExpr::Pred(pred) => self.eval_field_predicate(pred, candidates, biophysics_mode),
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Exhaustive 4-tier evaluation across all 26 FieldPredicate variants"
    )]
    fn eval_field_predicate(
        &self,
        pred: &FieldPredicate,
        candidates: Option<&RoaringBitmap>,
        biophysics_mode: BiophysicsEvalMode,
    ) -> anyhow::Result<RoaringBitmap> {
        let reader = self.reader();
        let view = reader.index_view();
        let meta = reader.metadata();
        let num_seqs = meta.num_seqs();

        match pred {
            // =========================================================================
            // TIER 0: Index & Bitmap Operations
            // =========================================================================
            FieldPredicate::TaxId(np) => {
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
                        return Ok(base);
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
                        return Ok(base);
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
                Ok(match candidates {
                    Some(c) => c & &tax_bm,
                    None => tax_bm,
                })
            }

            FieldPredicate::Species(sp) => {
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
                Ok(match (candidates, polarity) {
                    (Some(c), PredicatePolarity::Positive) => c & &pos_bm,
                    (None, PredicatePolarity::Positive) => pos_bm,
                    (Some(c), PredicatePolarity::Negated) => c - &pos_bm,
                    (None, PredicatePolarity::Negated) => self.full_universe_bitmap() - pos_bm,
                })
            }

            FieldPredicate::FamilyId(np) => {
                let total_fams = u32::try_from(meta.family_count().max(view.clusters().len()))
                    .unwrap_or(u32::MAX);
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
                        return Ok(base);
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
                Ok(match candidates {
                    Some(c) => c & &fam_bm,
                    None => fam_bm,
                })
            }

            FieldPredicate::FamilyName(sp) => {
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
                            StringMatchPredicate::Prefix { prefix, .. } => {
                                StringMatchPredicate::Prefix {
                                    prefix: prefix.clone(),
                                    polarity: PredicatePolarity::Positive,
                                }
                            }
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
                Ok(match (candidates, polarity) {
                    (Some(c), PredicatePolarity::Positive) => c & &pos_bm,
                    (None, PredicatePolarity::Positive) => pos_bm,
                    (Some(c), PredicatePolarity::Negated) => c - &pos_bm,
                    (None, PredicatePolarity::Negated) => self.full_universe_bitmap() - pos_bm,
                })
            }

            FieldPredicate::ClusterId(np) => {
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
                Ok(match candidates {
                    Some(c) => c & &cluster_bm,
                    None => cluster_bm,
                })
            }

            FieldPredicate::SeqId(np) => {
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
                        return Ok(seq_bm);
                    }
                }
                Ok(match candidates {
                    Some(c) => c & &seq_bm,
                    None => seq_bm,
                })
            }

            FieldPredicate::Accession(sp) => {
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
                        Ok(match (candidates, polarity) {
                            (Some(c), PredicatePolarity::Positive) => c & &pos_bm,
                            (None, PredicatePolarity::Positive) => pos_bm,
                            (Some(c), PredicatePolarity::Negated) => c - &pos_bm,
                            (None, PredicatePolarity::Negated) => {
                                self.full_universe_bitmap() - pos_bm
                            }
                        })
                    }
                    StringMatchPredicate::InSet { values, polarity } => {
                        let mut pos_bm = RoaringBitmap::new();
                        for v in values {
                            pos_bm |= resolve_acc_pattern(v);
                        }
                        Ok(match (candidates, polarity) {
                            (Some(c), PredicatePolarity::Positive) => c & &pos_bm,
                            (None, PredicatePolarity::Positive) => pos_bm,
                            (Some(c), PredicatePolarity::Negated) => c - &pos_bm,
                            (None, PredicatePolarity::Negated) => {
                                self.full_universe_bitmap() - pos_bm
                            }
                        })
                    }
                    StringMatchPredicate::Prefix { prefix, polarity } => {
                        let lim = NonZeroU32::new(16_384).unwrap_or(NonZeroU32::MIN);
                        let mut pos_bm = RoaringBitmap::new();
                        for (sid, _) in
                            meta.scan_accession_prefix(&prefix.to_ascii_uppercase(), lim)
                        {
                            pos_bm.insert(sid.get());
                        }
                        Ok(match (candidates, polarity) {
                            (Some(c), PredicatePolarity::Positive) => c & &pos_bm,
                            (None, PredicatePolarity::Positive) => pos_bm,
                            (Some(c), PredicatePolarity::Negated) => c - &pos_bm,
                            (None, PredicatePolarity::Negated) => {
                                self.full_universe_bitmap() - pos_bm
                            }
                        })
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
                        Ok(out)
                    }
                }
            }

            FieldPredicate::Has3d(conf_filter) => {
                Ok(self.eval_has_3d_filter(candidates, *conf_filter))
            }

            // =========================================================================
            // TIER 1: ClusterDir & CentroidEntropyArena (`O(K_active_clusters)`)
            // =========================================================================
            FieldPredicate::ClusterSize(np) => {
                let base = candidates
                    .cloned()
                    .unwrap_or_else(|| self.full_universe_bitmap());
                Ok(reader.filter_by_cluster_predicate(&base, |cid, cmeta| {
                    let _ = cid;
                    np.matches_ord(cmeta.member_count)
                }))
            }
            FieldPredicate::CentroidLen(np) => {
                let base = candidates
                    .cloned()
                    .unwrap_or_else(|| self.full_universe_bitmap());
                Ok(reader.filter_by_cluster_predicate(&base, |cid, cmeta| {
                    let _ = cid;
                    np.matches_ord(cmeta.centroid_len)
                }))
            }
            FieldPredicate::ConservedPct(np) => {
                let base = candidates
                    .cloned()
                    .unwrap_or_else(|| self.full_universe_bitmap());
                Ok(reader.filter_by_cluster_predicate(&base, |cid, _| {
                    view.cluster_conserved_pct(cid)
                        .is_some_and(|pct| np.matches_f32(pct))
                }))
            }

            // =========================================================================
            // TIER 2: SeqDir (`RawSeqEntry`) + Auto-Injected Tier-0 LengthBucket Union
            // =========================================================================
            FieldPredicate::SeqLen(np) => {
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
                Ok(out)
            }

            FieldPredicate::PctId(np) => {
                let base = candidates
                    .cloned()
                    .unwrap_or_else(|| self.full_universe_bitmap());
                let mut out = RoaringBitmap::new();
                for raw_id in &base {
                    if SeqId::new(raw_id)
                        .and_then(|sid| view.seq_entry(sid))
                        .and_then(|e| Percentage::new(e.pct_id_to_centroid))
                        .is_some_and(|pct| np.matches_ord(pct))
                    {
                        out.insert(raw_id);
                    }
                }
                Ok(out)
            }

            FieldPredicate::Cov(np) => {
                let base = candidates
                    .cloned()
                    .unwrap_or_else(|| self.full_universe_bitmap());
                let mut out = RoaringBitmap::new();
                for raw_id in &base {
                    if SeqId::new(raw_id)
                        .and_then(|sid| view.seq_entry(sid))
                        .and_then(|e| Percentage::new(e.cov_to_centroid))
                        .is_some_and(|cov| np.matches_ord(cov))
                    {
                        out.insert(raw_id);
                    }
                }
                Ok(out)
            }

            FieldPredicate::IsCentroid(want_centroid) => {
                let base = candidates
                    .cloned()
                    .unwrap_or_else(|| self.full_universe_bitmap());
                let mut out = RoaringBitmap::new();
                for raw_id in &base {
                    if SeqId::new(raw_id)
                        .and_then(|sid| view.seq_entry(sid))
                        .is_some_and(|e| (e.local_delta_len == 0) == *want_centroid)
                    {
                        out.insert(raw_id);
                    }
                }
                Ok(out)
            }

            // =========================================================================
            // TIER 3B: .p3d 3D Structural, 3Di Motif, Secondary Structure & Hinge Dynamics
            // =========================================================================
            FieldPredicate::StructureSource { .. }
            | FieldPredicate::Structure3diMotif { .. }
            | FieldPredicate::Structure3d { .. } => {
                Ok(self.eval_fused_p3d_predicates(candidates, &[pred]))
            }

            // =========================================================================
            // TIER 3A: 1D Biophysical Properties & PROSITE Sequence Motifs
            // =========================================================================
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
                    && matches!(polarity, PredicatePolarity::Positive)
                    && !pattern.strict_syncmer_anchors().is_empty()
                {
                    return Ok(reader.scan_centroids_prosite(pattern, Some(&base)));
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

    #[expect(
        clippy::too_many_lines,
        reason = "5-pass multi-predicate conjunction fusion across Tier 0, Tier 1+CentroidFast, Tier 2, Tier 3B, and Tier 3A ExactMember"
    )]
    fn eval_fused_and(
        &self,
        children: &[FilterExpr],
        candidates: Option<&RoaringBitmap>,
        biophysics_mode: BiophysicsEvalMode,
    ) -> anyhow::Result<RoaringBitmap> {
        let mut flat = Vec::with_capacity(children.len());
        collect_and_conjuncts(children, &mut flat);
        if flat.is_empty() {
            return Ok(candidates
                .cloned()
                .unwrap_or_else(|| self.full_universe_bitmap()));
        }
        if flat.len() == 1 {
            return self.eval_expr_with_candidates(flat[0], candidates, biophysics_mode);
        }

        let mut tier0_exprs: Vec<&FilterExpr> = Vec::new();
        let mut hoisted_len_bounds: Vec<(u16, u16)> = Vec::new();
        let mut has_3d_with_ensemble = false;

        let mut cluster_size_preds: Vec<&NumericPredicate<u32>> = Vec::new();
        let mut centroid_len_preds: Vec<&NumericPredicate<u16>> = Vec::new();
        let mut conserved_pct_preds: Vec<&NumericPredicate<f32>> = Vec::new();
        let mut anchored_centroid_motifs: Vec<&PrositePattern> = Vec::new();
        let mut centroid_biophys_preds: Vec<(BiophysicsMetric, &NumericPredicate<f32>)> =
            Vec::new();
        let mut centroid_motif_preds: Vec<(&PrositePattern, PredicatePolarity)> = Vec::new();
        let mut tier1_other_exprs: Vec<&FilterExpr> = Vec::new();

        let mut is_centroid_preds: Vec<bool> = Vec::new();
        let mut seq_len_preds: Vec<&NumericPredicate<u16>> = Vec::new();
        let mut pct_id_preds: Vec<&NumericPredicate<Percentage>> = Vec::new();
        let mut cov_preds: Vec<&NumericPredicate<Percentage>> = Vec::new();
        let mut tier2_other_exprs: Vec<&FilterExpr> = Vec::new();

        let mut p3d_preds: Vec<&FieldPredicate> = Vec::new();
        let mut tier3b_other_exprs: Vec<&FilterExpr> = Vec::new();

        let mut exact_biophys_preds: Vec<(BiophysicsMetric, &NumericPredicate<f32>)> = Vec::new();
        let mut exact_motif_preds: Vec<(&PrositePattern, PredicatePolarity)> = Vec::new();
        let mut tier3a_other_exprs: Vec<&FilterExpr> = Vec::new();

        for expr in flat {
            match expr {
                FilterExpr::Pred(p) => match p {
                    FieldPredicate::ClusterSize(np) => cluster_size_preds.push(np),
                    FieldPredicate::CentroidLen(np) => centroid_len_preds.push(np),
                    FieldPredicate::ConservedPct(np) => conserved_pct_preds.push(np),
                    FieldPredicate::IsCentroid(want) => is_centroid_preds.push(*want),
                    FieldPredicate::SeqLen(np) => {
                        if let Some(bounds) = np.positive_bounds(0, u16::MAX) {
                            hoisted_len_bounds.push(bounds);
                        }
                        seq_len_preds.push(np);
                    }
                    FieldPredicate::PctId(np) => pct_id_preds.push(np),
                    FieldPredicate::Cov(np) => cov_preds.push(np),
                    FieldPredicate::StructureSource { .. }
                    | FieldPredicate::Structure3diMotif { .. }
                    | FieldPredicate::Structure3d { .. } => {
                        p3d_preds.push(p);
                    }
                    FieldPredicate::Biophysics1d { metric, pred } => match biophysics_mode {
                        BiophysicsEvalMode::CentroidFast => {
                            centroid_biophys_preds.push((*metric, pred));
                        }
                        BiophysicsEvalMode::ExactMember => {
                            exact_biophys_preds.push((*metric, pred));
                        }
                    },
                    FieldPredicate::PrositeMotif {
                        pattern, polarity, ..
                    } => match biophysics_mode {
                        BiophysicsEvalMode::CentroidFast => {
                            if matches!(polarity, PredicatePolarity::Positive)
                                && !pattern.strict_syncmer_anchors().is_empty()
                            {
                                anchored_centroid_motifs.push(pattern);
                            } else {
                                centroid_motif_preds.push((pattern, *polarity));
                            }
                        }
                        BiophysicsEvalMode::ExactMember => {
                            exact_motif_preds.push((pattern, *polarity));
                        }
                    },
                    FieldPredicate::Has3d(ConformationFilter::With3dEnsemble) => {
                        has_3d_with_ensemble = true;
                    }
                    FieldPredicate::Has3d(ConformationFilter::Without3dEnsemble) => {
                        tier3b_other_exprs.push(expr);
                    }
                    _ => tier0_exprs.push(expr),
                },
                _ => match expr.max_cost_tier() {
                    EvalCostTier::Tier0IndexBitmap => tier0_exprs.push(expr),
                    EvalCostTier::Tier1ClusterDir => tier1_other_exprs.push(expr),
                    EvalCostTier::Tier2SeqDir => tier2_other_exprs.push(expr),
                    EvalCostTier::Tier3BStructure3D => tier3b_other_exprs.push(expr),
                    EvalCostTier::Tier3ABiophysics1D => tier3a_other_exprs.push(expr),
                },
            }
        }

        tier0_exprs.sort_by_key(|e| matches!(e, FilterExpr::Not(_)));
        centroid_biophys_preds.sort_by_key(|(m, _)| m.eval_priority());
        exact_biophys_preds.sort_by_key(|(m, _)| m.eval_priority());
        p3d_preds.sort_by_key(|p| p.p3d_eval_priority());

        let mut running: Option<RoaringBitmap> = candidates.cloned();

        // Pass 0: Tier-0 Bitmaps & Hoisted Coarse LengthBucket Unions
        for expr in tier0_exprs {
            let next = self.eval_expr_with_candidates(expr, running.as_ref(), biophysics_mode)?;
            if next.is_empty() {
                return Ok(next);
            }
            running = Some(next);
        }

        let meta = self.reader().metadata();
        for (min_len, max_len) in hoisted_len_bounds {
            let min_b = LengthBucket::from_len(min_len).as_usize();
            let max_b = LengthBucket::from_len(max_len).as_usize();
            let mut bucket_union = RoaringBitmap::new();
            for b_idx in min_b..=max_b {
                bucket_union |= meta.bitmap_for_length_bucket(LengthBucket::ALL[b_idx]);
            }
            let next = match running.take() {
                Some(mut cur) => {
                    cur &= &bucket_union;
                    cur
                }
                None => bucket_union,
            };
            if next.is_empty() {
                return Ok(next);
            }
            running = Some(next);
        }

        let has_pass1_or_pass2 = !anchored_centroid_motifs.is_empty()
            || !cluster_size_preds.is_empty()
            || !centroid_len_preds.is_empty()
            || !conserved_pct_preds.is_empty()
            || !centroid_biophys_preds.is_empty()
            || !centroid_motif_preds.is_empty()
            || !tier1_other_exprs.is_empty()
            || !is_centroid_preds.is_empty()
            || !seq_len_preds.is_empty()
            || !pct_id_preds.is_empty()
            || !cov_preds.is_empty()
            || !tier2_other_exprs.is_empty();
        if has_3d_with_ensemble && (p3d_preds.is_empty() || has_pass1_or_pass2) {
            let next =
                self.eval_has_3d_filter(running.as_ref(), ConformationFilter::With3dEnsemble);
            if next.is_empty() {
                return Ok(next);
            }
            running = Some(next);
        }

        // Pass 1: Fused Cluster-Level Pass (Syncmer-Anchored Centroid Motifs + Tier-1 + Tier-3A CentroidFast)
        for pat in anchored_centroid_motifs {
            let next = self.reader().scan_centroids_prosite(pat, running.as_ref());
            if next.is_empty() {
                return Ok(next);
            }
            running = Some(next);
        }
        if !cluster_size_preds.is_empty()
            || !centroid_len_preds.is_empty()
            || !conserved_pct_preds.is_empty()
            || !centroid_biophys_preds.is_empty()
            || !centroid_motif_preds.is_empty()
        {
            let base = running.unwrap_or_else(|| self.full_universe_bitmap());
            if base.is_empty() {
                return Ok(base);
            }
            let reader = self.reader();
            let view = reader.index_view();
            let arena = view.centroid_aa_arena();
            let next = reader.filter_by_cluster_predicate(&base, |cid, cmeta| {
                if !cluster_size_preds
                    .iter()
                    .all(|np| np.matches_ord(cmeta.member_count))
                {
                    return false;
                }
                if !centroid_len_preds
                    .iter()
                    .all(|np| np.matches_ord(cmeta.centroid_len))
                {
                    return false;
                }
                if !conserved_pct_preds.is_empty() {
                    let Some(pct) = view.cluster_conserved_pct(cid) else {
                        return false;
                    };
                    if !conserved_pct_preds.iter().all(|np| np.matches_f32(pct)) {
                        return false;
                    }
                }
                if !centroid_biophys_preds.is_empty() || !centroid_motif_preds.is_empty() {
                    let len = cmeta.centroid_len;
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "64-bit centroid_data_offset maps directly into 64-bit CentroidArena slice"
                    )]
                    let off = cmeta.centroid_data_offset as usize;
                    let aa_bytes = packed_5bit_byte_len(len as usize);
                    let Some(aa_slice) = arena.get(off..off + aa_bytes) else {
                        return false;
                    };
                    if !centroid_biophys_preds.is_empty() {
                        let Some(comp) = AaComposition::from_packed_5bit(aa_slice, len) else {
                            return false;
                        };
                        if !centroid_biophys_preds
                            .iter()
                            .all(|(metric, np)| np.matches_f32(comp.evaluate_metric(*metric)))
                        {
                            return false;
                        }
                    }
                    if !centroid_motif_preds
                        .iter()
                        .all(|(pat, pol)| pol.apply(pat.is_match_packed(aa_slice, len)))
                    {
                        return false;
                    }
                }
                true
            });
            if next.is_empty() {
                return Ok(next);
            }
            running = Some(next);
        }

        for expr in tier1_other_exprs {
            let next = self.eval_expr_with_candidates(expr, running.as_ref(), biophysics_mode)?;
            if next.is_empty() {
                return Ok(next);
            }
            running = Some(next);
        }

        // Pass 2: Fused Tier-2 SeqDir Pass (single RawSeqEntry lookup per candidate)
        if !is_centroid_preds.is_empty()
            || !seq_len_preds.is_empty()
            || !pct_id_preds.is_empty()
            || !cov_preds.is_empty()
        {
            let base = running.unwrap_or_else(|| self.full_universe_bitmap());
            if base.is_empty() {
                return Ok(base);
            }
            let view = self.reader().index_view();
            let mut out = RoaringBitmap::new();
            for raw_id in &base {
                let Some(sid) = SeqId::new(raw_id) else {
                    continue;
                };
                let Some(entry) = view.seq_entry(sid) else {
                    continue;
                };
                if !is_centroid_preds
                    .iter()
                    .all(|&want| (entry.local_delta_len == 0) == want)
                {
                    continue;
                }
                if !seq_len_preds.iter().all(|np| np.matches_ord(entry.seq_len)) {
                    continue;
                }
                if !pct_id_preds.is_empty() {
                    let Some(pct) = Percentage::new(entry.pct_id_to_centroid) else {
                        continue;
                    };
                    if !pct_id_preds.iter().all(|np| np.matches_ord(pct)) {
                        continue;
                    }
                }
                if !cov_preds.is_empty() {
                    let Some(cov) = Percentage::new(entry.cov_to_centroid) else {
                        continue;
                    };
                    if !cov_preds.iter().all(|np| np.matches_ord(cov)) {
                        continue;
                    }
                }
                out.insert(raw_id);
            }
            if out.is_empty() {
                return Ok(out);
            }
            running = Some(out);
        }

        for expr in tier2_other_exprs {
            let next = self.eval_expr_with_candidates(expr, running.as_ref(), biophysics_mode)?;
            if next.is_empty() {
                return Ok(next);
            }
            running = Some(next);
        }

        // Pass 3B: Fused Tier-3B .p3d Structure Pass
        if !p3d_preds.is_empty() {
            if running.as_ref().is_some_and(RoaringBitmap::is_empty) {
                return Ok(RoaringBitmap::new());
            }
            let next = self.eval_fused_p3d_predicates(running.as_ref(), &p3d_preds);
            if next.is_empty() {
                return Ok(next);
            }
            running = Some(next);
        }

        for expr in tier3b_other_exprs {
            let next = self.eval_expr_with_candidates(expr, running.as_ref(), biophysics_mode)?;
            if next.is_empty() {
                return Ok(next);
            }
            running = Some(next);
        }

        // Pass 3A: Fused Tier-3A ExactMember Biophysics & PROSITE Motif Pass
        if !exact_biophys_preds.is_empty() || !exact_motif_preds.is_empty() {
            let base = running.unwrap_or_else(|| self.full_universe_bitmap());
            if base.is_empty() {
                return Ok(base);
            }
            let next = self.eval_fused_biophysics_and_motifs(
                &base,
                &exact_biophys_preds,
                &exact_motif_preds,
                biophysics_mode,
            )?;
            if next.is_empty() {
                return Ok(next);
            }
            running = Some(next);
        }

        for expr in tier3a_other_exprs {
            let next = self.eval_expr_with_candidates(expr, running.as_ref(), biophysics_mode)?;
            if next.is_empty() {
                return Ok(next);
            }
            running = Some(next);
        }

        Ok(running.unwrap_or_else(|| self.full_universe_bitmap()))
    }

    fn eval_has_3d_filter(
        &self,
        candidates: Option<&RoaringBitmap>,
        conf_filter: ConformationFilter,
    ) -> RoaringBitmap {
        if candidates.is_some_and(RoaringBitmap::is_empty) {
            return RoaringBitmap::new();
        }
        let Some(p3d) = self.structure_vault() else {
            return match conf_filter {
                ConformationFilter::With3dEnsemble => RoaringBitmap::new(),
                ConformationFilter::Without3dEnsemble => candidates
                    .cloned()
                    .unwrap_or_else(|| self.full_universe_bitmap()),
            };
        };
        let is_large_proteome_p3d = p3d.index_view().chains().len() > 256;
        let cached_p3d = self.p3d_join_bitmaps();

        if is_large_proteome_p3d && let Some(join_idx) = cached_p3d {
            return match (candidates, conf_filter) {
                (Some(base), ConformationFilter::With3dEnsemble) => base & &join_idx.acc_matches,
                (None, ConformationFilter::With3dEnsemble) => join_idx.acc_matches.clone(),
                (Some(base), ConformationFilter::Without3dEnsemble) => base - &join_idx.acc_matches,
                (None, ConformationFilter::Without3dEnsemble) => {
                    self.full_universe_bitmap() - &join_idx.acc_matches
                }
            };
        }

        let owned_universe;
        let base = if let Some(b) = candidates {
            b
        } else {
            owned_universe = self.full_universe_bitmap();
            &owned_universe
        };

        let mut cluster_cache: Option<(ClusterId, CentroidProfile, Bytes)> = None;
        let mut seq_scratch: Vec<Residue> = Vec::new();
        let mut refined = RoaringBitmap::new();

        for raw_id in base {
            if let Some(seq_id) = SeqId::new(raw_id)
                && let Some(entry) = self.reader().seq_entry(seq_id)
            {
                let direct_3d = cached_p3d.is_some_and(|j| j.acc_matches.contains(raw_id))
                    || self
                        .reader()
                        .metadata()
                        .get_accession(seq_id)
                        .is_ok_and(|acc| {
                            !p3d.resolve_matching_chain_ids_for_accession(&acc, entry.seq_len)
                                .is_empty()
                        });
                let actual_3d = direct_3d
                    || (cached_p3d
                        .is_some_and(|j| j.chain_lengths.contains(u32::from(entry.seq_len)))
                        && self
                            .reader()
                            .decode_sequence_with_cluster_cache(
                                seq_id,
                                &mut cluster_cache,
                                &mut seq_scratch,
                            )
                            .is_ok()
                        && p3d.contains_join(CrossTableJoinKey::BySeqHash(SeqHash64::compute(
                            &seq_scratch,
                        ))));
                if conf_filter.matches(actual_3d) {
                    refined.insert(raw_id);
                }
            }
        }
        refined
    }

    fn eval_fused_p3d_predicates_cached_join(
        p3d: &crate::p3d::StructureVaultReader<crate::p3d::LocalP3dMmapStorage>,
        join_idx: &crate::service::P3dJoinIndex,
        base: Option<&RoaringBitmap>,
        p3d_preds: &[&FieldPredicate],
    ) -> RoaringBitmap {
        let Some(scope) = P3dCandidateScope::resolve(base, join_idx) else {
            return RoaringBitmap::new();
        };
        let num_chains = p3d.index_view().header().num_chains;
        if num_chains == 0 {
            return RoaringBitmap::new();
        }
        let split = P3dPredicateSplit::from_slice(p3d_preds);
        let hot_bitset = split
            .should_pre_evaluate_hot_bitset(num_chains, join_idx, &scope)
            .then(|| ChainPassBitset::from_hot_predicates(p3d, &split.hot_preds));
        let mut ss_cache = ChainColdSsCache::new(num_chains, !split.cold_ss_preds.is_empty());
        let seq_to_chain = &join_idx.seq_to_chain;

        match scope {
            P3dCandidateScope::AllAccMatches => {
                if let Some(bitset) = hot_bitset.as_ref()
                    && split.cold_ss_preds.is_empty()
                    && split.all_preds.len() == 1
                {
                    let mut last_matched: Option<u32> = None;
                    let matched_iter = seq_to_chain.iter().filter_map(|&(raw_id, cid)| {
                        if last_matched != Some(raw_id) && bitset.test(cid) {
                            last_matched = Some(raw_id);
                            Some(raw_id)
                        } else {
                            None
                        }
                    });
                    return RoaringBitmap::from_sorted_iter(matched_iter).unwrap_or_default();
                }

                let mut matched_ids = Vec::new();
                let mut cursor = 0usize;
                while cursor < seq_to_chain.len() {
                    let raw_id = seq_to_chain[cursor].0;
                    let start = cursor;
                    cursor += 1;
                    while cursor < seq_to_chain.len() && seq_to_chain[cursor].0 == raw_id {
                        cursor += 1;
                    }
                    let matched_chains = &seq_to_chain[start..cursor];
                    if split.matches_chain_run(
                        p3d,
                        matched_chains,
                        hot_bitset.as_ref(),
                        &mut ss_cache,
                    ) {
                        matched_ids.push(raw_id);
                    }
                }
                RoaringBitmap::from_sorted_iter(matched_ids).unwrap_or_default()
            }
            P3dCandidateScope::ConstrainedSubset { base: b, .. } => {
                let candidates_with_3d = b & &join_idx.acc_matches;
                let mut cursor = 0usize;
                let mut refined = RoaringBitmap::new();

                for raw_id in candidates_with_3d {
                    let rem = &seq_to_chain[cursor..];
                    if rem.is_empty() {
                        break;
                    }
                    let offset = if rem[0].0 == raw_id {
                        0
                    } else {
                        let mut step = 1usize;
                        let mut lo = 0usize;
                        while step < rem.len() && rem[step].0 < raw_id {
                            lo = step;
                            step <<= 1;
                        }
                        let hi = step.min(rem.len());
                        lo + rem[lo..hi].partition_point(|&(sid, _)| sid < raw_id)
                    };
                    cursor += offset;
                    let start = cursor;
                    while cursor < seq_to_chain.len() && seq_to_chain[cursor].0 == raw_id {
                        cursor += 1;
                    }
                    let matched_chains = &seq_to_chain[start..cursor];
                    if !matched_chains.is_empty()
                        && split.matches_chain_run(
                            p3d,
                            matched_chains,
                            hot_bitset.as_ref(),
                            &mut ss_cache,
                        )
                    {
                        refined.insert(raw_id);
                    }
                }
                refined
            }
        }
    }

    fn eval_fused_p3d_predicates(
        &self,
        candidates: Option<&RoaringBitmap>,
        p3d_preds: &[&FieldPredicate],
    ) -> RoaringBitmap {
        if candidates.is_some_and(RoaringBitmap::is_empty) || p3d_preds.is_empty() {
            return RoaringBitmap::new();
        }
        let Some(p3d) = self.structure_vault() else {
            return RoaringBitmap::new();
        };
        let num_chains = p3d.index_view().header().num_chains;
        let is_large_proteome_p3d = num_chains > 256;
        let cached_p3d = self.p3d_join_bitmaps();

        if is_large_proteome_p3d && let Some(join_idx) = cached_p3d {
            return Self::eval_fused_p3d_predicates_cached_join(
                p3d, join_idx, candidates, p3d_preds,
            );
        }

        let owned_universe;
        let base = if let Some(b) = candidates {
            b
        } else {
            owned_universe = self.full_universe_bitmap();
            &owned_universe
        };

        let split = P3dPredicateSplit::from_slice(p3d_preds);
        let mut ss_cache = ChainColdSsCache::new(num_chains, !split.cold_ss_preds.is_empty());
        let mut cluster_cache: Option<(ClusterId, CentroidProfile, Bytes)> = None;
        let mut seq_scratch: Vec<Residue> = Vec::new();
        let mut refined = RoaringBitmap::new();

        for raw_id in base {
            let Some(seq_id) = SeqId::new(raw_id) else {
                continue;
            };
            let Some(entry) = self.reader().seq_entry(seq_id) else {
                continue;
            };
            let mut chain_ids = Vec::new();
            if let Ok(acc) = self.reader().metadata().get_accession(seq_id) {
                chain_ids = p3d.resolve_matching_chain_ids_for_accession(&acc, entry.seq_len);
            }
            if chain_ids.is_empty()
                && cached_p3d.is_some_and(|j| j.chain_lengths.contains(u32::from(entry.seq_len)))
                && self
                    .reader()
                    .decode_sequence_with_cluster_cache(
                        seq_id,
                        &mut cluster_cache,
                        &mut seq_scratch,
                    )
                    .is_ok()
            {
                chain_ids = p3d.resolve_join(CrossTableJoinKey::BySeqHash(SeqHash64::compute(
                    &seq_scratch,
                )));
            }
            if chain_ids.is_empty() {
                continue;
            }
            let matched = if chain_ids.len() == 1 {
                let cid = chain_ids[0];
                p3d_preds
                    .iter()
                    .all(|pred| matches_p3d_chain_predicate(p3d, cid, pred, ss_cache.slot_mut(cid)))
            } else {
                p3d_preds.iter().all(|pred| {
                    chain_ids.iter().any(|&cid| {
                        matches_p3d_chain_predicate(p3d, cid, pred, ss_cache.slot_mut(cid))
                    })
                })
            };
            if matched {
                refined.insert(raw_id);
            }
        }
        refined
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Fused Tier-3A evaluator handles both CentroidFast and ExactMember (fast-path + motif-path) in one cohesive routine"
    )]
    fn eval_fused_biophysics_and_motifs(
        &self,
        base: &RoaringBitmap,
        biophys_preds: &[(BiophysicsMetric, &NumericPredicate<f32>)],
        motif_preds: &[(&PrositePattern, PredicatePolarity)],
        biophysics_mode: BiophysicsEvalMode,
    ) -> anyhow::Result<RoaringBitmap> {
        if base.is_empty() || (biophys_preds.is_empty() && motif_preds.is_empty()) {
            return Ok(RoaringBitmap::new());
        }
        let reader = self.reader();
        let view = reader.index_view();

        match biophysics_mode {
            BiophysicsEvalMode::CentroidFast => {
                let arena = view.centroid_aa_arena();
                Ok(reader.filter_by_cluster_predicate(base, |_, cmeta| {
                    let len = cmeta.centroid_len;
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "64-bit centroid_data_offset maps directly into 64-bit CentroidArena slice"
                    )]
                    let off = cmeta.centroid_data_offset as usize;
                    let aa_bytes = packed_5bit_byte_len(len as usize);
                    let Some(aa_slice) = arena.get(off..off + aa_bytes) else {
                        return false;
                    };
                    if !biophys_preds.is_empty() {
                        let Some(comp) = AaComposition::from_packed_5bit(aa_slice, len) else {
                            return false;
                        };
                        if !biophys_preds
                            .iter()
                            .all(|(metric, pred)| pred.matches_f32(comp.evaluate_metric(*metric)))
                        {
                            return false;
                        }
                    }
                    motif_preds
                        .iter()
                        .all(|(pat, pol)| pol.apply(pat.is_match_packed(aa_slice, len)))
                }))
            }
            BiophysicsEvalMode::ExactMember => {
                if base.len() > MAX_EXACT_BIOPHYSICS_CANDIDATES {
                    anyhow::bail!(
                        "Tier-3A exact-member biophysics/motif candidate set ({} sequences) exceeds MAX_EXACT_BIOPHYSICS_CANDIDATES ({}). Narrow your query with Tier 0-2 predicates (e.g. tax_id, family, len, conserved_pct) or use biophysics_mode='centroid' (--biophysics-mode centroid).",
                        base.len(),
                        MAX_EXACT_BIOPHYSICS_CANDIDATES
                    );
                }
                if motif_preds.is_empty() {
                    let mut cluster_cache: Option<(
                        ClusterId,
                        CentroidProfile,
                        AaComposition,
                        Bytes,
                    )> = None;
                    let mut out = RoaringBitmap::new();
                    for raw_id in base {
                        if let Some(seq_id) = SeqId::new(raw_id) {
                            let comp = reader.decode_aa_composition_with_cluster_cache(
                                seq_id,
                                &mut cluster_cache,
                            )?;
                            if biophys_preds.iter().all(|(metric, pred)| {
                                pred.matches_f32(comp.evaluate_metric(*metric))
                            }) {
                                out.insert(raw_id);
                            }
                        }
                    }
                    return Ok(out);
                }

                let arena = view.centroid_aa_arena();
                let mut seq_cluster_cache: Option<(ClusterId, CentroidProfile, Bytes)> = None;
                let mut seq_scratch: Vec<Residue> = Vec::with_capacity(512);
                let mut out = RoaringBitmap::new();

                for raw_id in base {
                    let Some(seq_id) = SeqId::new(raw_id) else {
                        continue;
                    };
                    let Some(cluster_id) = view.cluster_id_for_seq(seq_id) else {
                        continue;
                    };
                    let Some(cluster_meta) = view.cluster_meta(cluster_id) else {
                        continue;
                    };
                    let Some((_, role)) = view.resolve_cluster_member(cluster_meta, seq_id) else {
                        continue;
                    };

                    match role {
                        ClusterMemberRole::Centroid => {
                            let len = cluster_meta.centroid_len;
                            #[expect(
                                clippy::cast_possible_truncation,
                                reason = "64-bit centroid_data_offset maps directly into 64-bit CentroidArena slice"
                            )]
                            let off = cluster_meta.centroid_data_offset as usize;
                            let aa_bytes = packed_5bit_byte_len(len as usize);
                            let Some(aa_slice) = arena.get(off..off + aa_bytes) else {
                                continue;
                            };
                            if !biophys_preds.is_empty() {
                                let Some(comp) = AaComposition::from_packed_5bit(aa_slice, len)
                                else {
                                    continue;
                                };
                                if !biophys_preds.iter().all(|(metric, pred)| {
                                    pred.matches_f32(comp.evaluate_metric(*metric))
                                }) {
                                    continue;
                                }
                            }
                            if motif_preds
                                .iter()
                                .all(|(pat, pol)| pol.apply(pat.is_match_packed(aa_slice, len)))
                            {
                                out.insert(raw_id);
                            }
                        }
                        ClusterMemberRole::DeltaRecord { .. } => {
                            reader.decode_sequence_with_cluster_cache(
                                seq_id,
                                &mut seq_cluster_cache,
                                &mut seq_scratch,
                            )?;
                            if !biophys_preds.is_empty() {
                                let comp = AaComposition::from_residues(&seq_scratch);
                                if !biophys_preds.iter().all(|(metric, pred)| {
                                    pred.matches_f32(comp.evaluate_metric(*metric))
                                }) {
                                    continue;
                                }
                            }
                            if motif_preds
                                .iter()
                                .all(|(pat, pol)| pol.apply(pat.is_match(&seq_scratch)))
                            {
                                out.insert(raw_id);
                            }
                        }
                    }
                }
                Ok(out)
            }
        }
    }

    /// Materializes a slice `[offset .. offset + limit)` of sequence records from `bitmap`
    /// in $O(\text{limit})$ time via `RoaringBitmap::select(rank)`, enriching each record with
    /// 1D biophysical metrics (`pI`, `net_charge`, `gravy`, `cys_count`, `aromatic_pct`, `seq_entropy`).
    pub fn materialize_filter_page(
        &self,
        bitmap: &RoaringBitmap,
        page: FilterPageRequest,
    ) -> anyhow::Result<Vec<FilteredSeqRecordDto>> {
        if page.limit == 0 || page.offset >= bitmap.len() {
            return Ok(Vec::new());
        }
        let reader = self.reader();
        let view = reader.index_view();
        let meta = reader.metadata();
        let available = bitmap.len().saturating_sub(page.offset);
        let take_count = usize::try_from(available.min(u64::from(page.limit))).unwrap_or(0);
        let mut records = Vec::with_capacity(take_count);
        let mut cluster_cache: Option<(ClusterId, CentroidProfile, AaComposition, Bytes)> = None;

        let start_rank = u32::try_from(page.offset).unwrap_or(u32::MAX);
        for i in 0..take_count {
            let rank = start_rank.saturating_add(u32::try_from(i).unwrap_or(0));
            let Some(raw_id) = bitmap.select(rank) else {
                break;
            };
            let Some(seq_id) = SeqId::new(raw_id) else {
                continue;
            };
            let Some(entry) = view.seq_entry(seq_id) else {
                continue;
            };
            let Some(cluster_id) = view.cluster_id_for_seq(seq_id) else {
                continue;
            };
            let (accession, description) = meta
                .get_header(seq_id)
                .unwrap_or_else(|_| (format!("seq_{raw_id}"), String::new()));
            let tax_id = meta.seq_tax_id(seq_id).map(TaxId::get);
            let (family_id, family_name) = match reader.family_for_cluster(cluster_id) {
                Some((fid, fname)) => (Some(fid.get()), Some(fname.into_owned())),
                None => (None, None),
            };
            let comp = reader
                .decode_aa_composition_with_cluster_cache(seq_id, &mut cluster_cache)
                .unwrap_or_default();
            let has_3d = self.has_3d_for_seq(seq_id);

            records.push(FilteredSeqRecordDto {
                seq_id: raw_id,
                cluster_id: cluster_id.get(),
                is_centroid: entry.local_delta_len == 0,
                accession,
                description,
                tax_id,
                family_id,
                family_name,
                seq_len: entry.seq_len,
                pct_id_to_centroid: entry.pct_id_to_centroid,
                cov_to_centroid: entry.cov_to_centroid,
                has_3d,
                biophysics: comp.to_summary_dto(),
            });
        }
        Ok(records)
    }

    /// Computes a [`MetadataFilterReport`] (including `matched_seq_count`, `matched_cluster_count`,
    /// `length_bucket_histogram`, `top_tax_ids`, and paginated `records`) from a pre-evaluated `RoaringBitmap`.
    pub fn build_filter_report_from_bitmap(
        &self,
        bitmap: RoaringBitmap,
        page: FilterPageRequest,
    ) -> anyhow::Result<MetadataFilterReport> {
        let reader = self.reader();
        let meta_index = reader.metadata();
        let matched_seq_count = bitmap.len();
        let matched_cluster_count = reader.count_clusters_for_bitmap(&bitmap);

        let mut len_buckets = [0u32; LengthBucket::COUNT];
        for (b_idx, bucket) in LengthBucket::ALL.iter().enumerate() {
            let bucket_bm = meta_index.bitmap_for_length_bucket(*bucket);
            len_buckets[b_idx] =
                u32::try_from(bitmap.intersection_len(bucket_bm)).unwrap_or(u32::MAX);
        }

        let top_tax_pairs = meta_index.list_tax_counts_for_bitmap(&bitmap, 5);
        let mut top_tax = Vec::with_capacity(top_tax_pairs.len());
        for (tid, taxon_label, count) in top_tax_pairs {
            top_tax.push(TaxonCountDto {
                tax_id: tid.get(),
                taxon_label,
                count: u64::from(count),
            });
        }

        let records = self.materialize_filter_page(&bitmap, page)?;
        let next_end = page.offset.saturating_add(u64::from(page.limit));
        let has_more = page.limit > 0 && next_end < matched_seq_count;

        let summary = MetadataFilterSummaryDto {
            matched_seq_count,
            matched_cluster_count,
            offset: page.offset,
            limit: page.limit,
            has_more,
            length_bucket_histogram: len_buckets,
            top_tax_ids: top_tax,
            records,
        };

        Ok(MetadataFilterReport { bitmap, summary })
    }
}

fn collect_and_conjuncts<'a>(children: &'a [FilterExpr], out: &mut Vec<&'a FilterExpr>) {
    for child in children {
        if let FilterExpr::And(nested) = child {
            collect_and_conjuncts(nested, out);
        } else {
            out.push(child);
        }
    }
}

#[derive(Copy, Clone, Default)]
enum CachedMetric<T: Copy> {
    #[default]
    Uncomputed,
    Missing,
    Present(T),
}

#[derive(Copy, Clone, Default)]
struct ChainEvalCache {
    ss_pcts: CachedMetric<(f32, f32, f32)>,
    hinge_residues: CachedMetric<u32>,
    hinge_rmsd: CachedMetric<f32>,
}

/// Candidate sequence scope for cached cross-vault `.p3d` predicate refinement.
enum P3dCandidateScope<'a> {
    /// Candidate set covers every sequence in `join_idx.acc_matches` (`base` is `None` or a superset of `acc_matches`).
    AllAccMatches,
    /// Candidate set is a non-empty proper subset of `join_idx.acc_matches` with known intersection cardinality.
    ConstrainedSubset {
        base: &'a RoaringBitmap,
        intersection_len: u64,
    },
}

impl<'a> P3dCandidateScope<'a> {
    #[inline]
    fn resolve(
        base: Option<&'a RoaringBitmap>,
        join_idx: &crate::service::P3dJoinIndex,
    ) -> Option<Self> {
        let acc_len = join_idx.acc_matches.len();
        if acc_len == 0 || join_idx.seq_to_chain.is_empty() {
            return None;
        }
        match base {
            None => Some(Self::AllAccMatches),
            Some(b) => {
                if b.is_empty() {
                    return None;
                }
                let k = b.intersection_len(&join_idx.acc_matches);
                if k == 0 {
                    None
                } else if k == acc_len {
                    Some(Self::AllAccMatches)
                } else {
                    Some(Self::ConstrainedSubset {
                        base: b,
                        intersection_len: k,
                    })
                }
            }
        }
    }

    #[inline]
    fn candidate_count(&self, join_idx: &crate::service::P3dJoinIndex) -> u64 {
        match self {
            Self::AllAccMatches => join_idx.acc_matches.len(),
            Self::ConstrainedSubset {
                intersection_len, ..
            } => *intersection_len,
        }
    }
}

/// Hot `.p3d` index directory footprint inspected by a set of hot chain predicates.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum HotDirFootprint {
    /// Only `.p3d` Section 1 (`ChainDir`) is inspected (`Conformations`, `Resolution`).
    ChainDirOnly,
    /// Both `.p3d` Section 1 (`ChainDir`) and Section 2 (`ConformationDir`) are inspected (`StructureSource`, `Plddt`).
    ChainAndConformationDirs,
}

impl HotDirFootprint {
    #[inline]
    const fn touched_dirs(self) -> u64 {
        match self {
            Self::ChainDirOnly => 1,
            Self::ChainAndConformationDirs => 2,
        }
    }
}

/// Partition of `.p3d` predicates into hot-mmap predicates (`ChainDir` / `ConformationDir`)
/// and cold/arena per-chain predicates (`Structure3diMotif`, `HelixPct`, `SheetPct`, `CoilPct`, `HingeResidues`, `HingeRmsd`).
struct P3dPredicateSplit<'a> {
    all_preds: &'a [&'a FieldPredicate],
    hot_preds: Vec<&'a FieldPredicate>,
    cold_ss_preds: Vec<&'a FieldPredicate>,
    footprint: HotDirFootprint,
}

impl<'a> P3dPredicateSplit<'a> {
    fn from_slice(all_preds: &'a [&'a FieldPredicate]) -> Self {
        let mut hot_preds = Vec::with_capacity(all_preds.len());
        let mut cold_ss_preds = Vec::new();
        let mut touches_conf_dir = false;

        for &pred in all_preds {
            match pred {
                FieldPredicate::StructureSource { .. } => {
                    touches_conf_dir = true;
                    hot_preds.push(pred);
                }
                FieldPredicate::Structure3diMotif { .. } => {
                    cold_ss_preds.push(pred);
                }
                FieldPredicate::Structure3d { metric, .. } => match metric {
                    Structure3dMetric::Conformations | Structure3dMetric::Resolution => {
                        hot_preds.push(pred);
                    }
                    Structure3dMetric::Plddt => {
                        touches_conf_dir = true;
                        hot_preds.push(pred);
                    }
                    Structure3dMetric::HelixPct
                    | Structure3dMetric::SheetPct
                    | Structure3dMetric::CoilPct
                    | Structure3dMetric::HingeResidues
                    | Structure3dMetric::HingeRmsd => {
                        cold_ss_preds.push(pred);
                    }
                },
                _ => hot_preds.push(pred),
            }
        }

        let footprint = if touches_conf_dir {
            HotDirFootprint::ChainAndConformationDirs
        } else {
            HotDirFootprint::ChainDirOnly
        };

        Self {
            all_preds,
            hot_preds,
            cold_ss_preds,
            footprint,
        }
    }

    /// Algorithmic cache-line cost comparison deciding whether a linear sequential pre-evaluation pass
    /// over `0..num_chains` (`C_linear`) beats on-demand galloping + random chain probes (`C_ondemand`).
    #[inline]
    fn should_pre_evaluate_hot_bitset(
        &self,
        num_chains: u64,
        join_idx: &crate::service::P3dJoinIndex,
        scope: &P3dCandidateScope<'_>,
    ) -> bool {
        const RANDOM_VS_SEQ_WEIGHT: u64 = 8;
        if self.hot_preds.is_empty() || num_chains == 0 {
            return false;
        }
        let k = scope.candidate_count(join_idx);
        if k == 0 {
            return false;
        }
        let m = u64::try_from(join_idx.seq_to_chain.len()).unwrap_or(u64::MAX);
        let a = join_idx.acc_matches.len().max(1);
        let c_dirs = self.footprint.touched_dirs();
        let gallop_steps = match scope {
            P3dCandidateScope::AllAccMatches => 0,
            P3dCandidateScope::ConstrainedSubset { .. } => {
                u64::from((m / k.max(1) + 2).ilog2()) + 1
            }
        };
        let c_ondemand = k
            .saturating_mul(gallop_steps)
            .saturating_add(k.saturating_mul(RANDOM_VS_SEQ_WEIGHT * c_dirs * m) / a);
        let c_linear = (num_chains.saturating_mul(c_dirs)).div_ceil(2);
        c_ondemand >= c_linear
    }

    /// Evaluates `matched_chains` for a single sequence while preserving exact `INV-FUSION-SEMANTIC-EQUIVALENCE`
    /// ($\forall p \in \text{p3d\_preds}, \exists \text{cid} \in \text{matched\_chains}: p(\text{cid})$).
    #[inline]
    fn matches_chain_run(
        &self,
        p3d: &crate::p3d::StructureVaultReader<crate::p3d::LocalP3dMmapStorage>,
        matched_chains: &[(u32, P3dChainId)],
        hot_bitset: Option<&ChainPassBitset>,
        ss_cache: &mut ChainColdSsCache,
    ) -> bool {
        if let Some(bitset) = hot_bitset {
            let any_single_chain_matches_all = matched_chains.iter().any(|&(_, cid)| {
                bitset.test(cid)
                    && self.cold_ss_preds.iter().all(|pred| {
                        matches_p3d_chain_predicate(p3d, cid, pred, ss_cache.slot_mut(cid))
                    })
            });
            if any_single_chain_matches_all {
                return true;
            }
            if matched_chains.len() <= 1 || self.all_preds.len() <= 1 {
                return false;
            }
        } else if matched_chains.len() == 1 {
            let cid = matched_chains[0].1;
            return self.hot_preds.iter().all(|pred| {
                matches_p3d_chain_predicate(p3d, cid, pred, &mut ChainEvalCache::default())
            }) && self
                .cold_ss_preds
                .iter()
                .all(|pred| matches_p3d_chain_predicate(p3d, cid, pred, ss_cache.slot_mut(cid)));
        }

        self.hot_preds.iter().all(|pred| {
            matched_chains.iter().any(|&(_, cid)| {
                matches_p3d_chain_predicate(p3d, cid, pred, &mut ChainEvalCache::default())
            })
        }) && self.cold_ss_preds.iter().all(|pred| {
            matched_chains.iter().any(|&(_, cid)| {
                matches_p3d_chain_predicate(p3d, cid, pred, ss_cache.slot_mut(cid))
            })
        })
    }
}

/// L1/L2-resident dense bitset (`68.8 KiB` for `550,122` chains) recording which `P3dChainId`s
/// satisfy all hot-index `.p3d` predicates (`StructureSource`, `Conformations`, `Resolution`, `Plddt`).
struct ChainPassBitset {
    words: Vec<u64>,
}

impl ChainPassBitset {
    fn from_hot_predicates(
        p3d: &crate::p3d::StructureVaultReader<crate::p3d::LocalP3dMmapStorage>,
        hot_preds: &[&FieldPredicate],
    ) -> Self {
        let p3d_view = p3d.index_view();
        let num_chains = usize::try_from(p3d_view.header().num_chains).unwrap_or(0);
        let mut words = vec![0u64; num_chains.div_ceil(64)];
        let mut dummy_cache = ChainEvalCache::default();

        for raw_cid in 0..num_chains {
            let Ok(cid_u32) = u32::try_from(raw_cid) else {
                break;
            };
            let Some(cid) = P3dChainId::new(cid_u32) else {
                continue;
            };
            if hot_preds
                .iter()
                .all(|pred| matches_p3d_chain_predicate(p3d, cid, pred, &mut dummy_cache))
            {
                words[raw_cid >> 6] |= 1u64 << (raw_cid & 63);
            }
        }

        Self { words }
    }

    #[inline]
    fn test(&self, cid: P3dChainId) -> bool {
        let idx = cid.get() as usize;
        self.words
            .get(idx >> 6)
            .is_some_and(|&w| ((w >> (idx & 63)) & 1) != 0)
    }
}

/// Lazy per-chain cold metric memoizer (`0 B` when `cold_ss_preds` is empty).
struct ChainColdSsCache {
    entries: Vec<ChainEvalCache>,
    fallback: ChainEvalCache,
}

impl ChainColdSsCache {
    #[inline]
    fn new(num_chains: u64, enabled: bool) -> Self {
        let cap = usize::try_from(num_chains).unwrap_or(0);
        Self {
            entries: if enabled {
                vec![ChainEvalCache::default(); cap]
            } else {
                Vec::new()
            },
            fallback: ChainEvalCache::default(),
        }
    }

    #[inline]
    fn slot_mut(&mut self, cid: P3dChainId) -> &mut ChainEvalCache {
        let idx = cid.get() as usize;
        if let Some(slot) = self.entries.get_mut(idx) {
            slot
        } else {
            self.fallback = ChainEvalCache::default();
            &mut self.fallback
        }
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Exhaustive Tier-3B .p3d chain predicate dispatcher with lazy per-chain metric caching"
)]
fn matches_p3d_chain_predicate(
    p3d: &crate::p3d::StructureVaultReader<crate::p3d::LocalP3dMmapStorage>,
    cid: P3dChainId,
    pred: &FieldPredicate,
    cache: &mut ChainEvalCache,
) -> bool {
    let p3d_view = p3d.index_view();
    let Some(chain) = p3d_view.chain_entry(cid) else {
        return false;
    };
    match pred {
        FieldPredicate::StructureSource { sources, polarity } => {
            let Some(state0) = p3d_view.confs().get(chain.first_conf_id as usize) else {
                return false;
            };
            let Some(src) = state0.source() else {
                return false;
            };
            polarity.apply(sources.contains(&src))
        }
        FieldPredicate::Structure3diMotif {
            pattern, polarity, ..
        } => {
            let Ok((packed_3di, len)) = p3d.chain_3di_packed(cid) else {
                return false;
            };
            polarity.apply(pattern.is_match_packed_3di(packed_3di, len))
        }
        FieldPredicate::Structure3d {
            metric,
            pred: num_pred,
        } => match metric {
            Structure3dMetric::Conformations => num_pred.matches_f32(f32::from(chain.conf_count)),
            Structure3dMetric::Resolution => {
                if chain.resolution_hundredths == 0 {
                    return false;
                }
                let res_a = f32::from(chain.resolution_hundredths) / 100.0;
                num_pred.matches_f32(res_a)
            }
            Structure3dMetric::Plddt => {
                let Some(state0) = p3d_view.confs().get(chain.first_conf_id as usize) else {
                    return false;
                };
                num_pred.matches_f32(f32::from(state0.mean_plddt))
            }
            Structure3dMetric::HingeResidues => {
                if chain.conf_count < 2 {
                    return num_pred.matches_f32(0.0);
                }
                let count = match cache.hinge_residues {
                    CachedMetric::Present(c) => c,
                    CachedMetric::Missing => return false,
                    CachedMetric::Uncomputed => {
                        if let Ok(c) = p3d.chain_active_hinge_residues(cid) {
                            cache.hinge_residues = CachedMetric::Present(c);
                            c
                        } else {
                            cache.hinge_residues = CachedMetric::Missing;
                            return false;
                        }
                    }
                };
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "Active hinge residue count is bounded by chain length (<= 65535), which is exact in f32"
                )]
                num_pred.matches_f32(count as f32)
            }
            Structure3dMetric::HelixPct
            | Structure3dMetric::SheetPct
            | Structure3dMetric::CoilPct => {
                let (h, s, c) = match cache.ss_pcts {
                    CachedMetric::Present(pcts) => pcts,
                    CachedMetric::Missing => return false,
                    CachedMetric::Uncomputed => {
                        if let Some(pcts) = p3d.chain_secondary_structure_pcts(cid) {
                            cache.ss_pcts = CachedMetric::Present(pcts);
                            pcts
                        } else {
                            cache.ss_pcts = CachedMetric::Missing;
                            return false;
                        }
                    }
                };
                let val = match metric {
                    Structure3dMetric::HelixPct => h,
                    Structure3dMetric::SheetPct => s,
                    Structure3dMetric::CoilPct => c,
                    _ => unreachable!(),
                };
                num_pred.matches_f32(val)
            }
            Structure3dMetric::HingeRmsd => {
                if chain.conf_count < 2 {
                    return num_pred.matches_f32(0.0);
                }
                let rmsd = match cache.hinge_rmsd {
                    CachedMetric::Present(r) => r,
                    CachedMetric::Missing => return false,
                    CachedMetric::Uncomputed => {
                        if let Ok(r) = p3d.chain_hinge_backbone_rmsd(cid) {
                            cache.hinge_rmsd = CachedMetric::Present(r);
                            r
                        } else {
                            cache.hinge_rmsd = CachedMetric::Missing;
                            return false;
                        }
                    }
                };
                num_pred.matches_f32(rmsd)
            }
        },
        _ => false,
    }
}
