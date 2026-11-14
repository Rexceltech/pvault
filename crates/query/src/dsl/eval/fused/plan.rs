//! Cost-based conjunction planner and predicate classification (`pvault_query::dsl::eval::fused::plan`).

use crate::prosite::{MotifCompositionBounds, PrositePattern, PrositeQueryExt};
use pvault_core::biophysics::{
    BiophysicsMetric, CompiledBiophysPredicate, Q74_C_TERM, Q74_N_TERM, TerminalMetricKind,
    TerminusKind, TopologyComponentMask, member_cys_pct_q, quantize_u8_sign_preserving,
};
use pvault_core::column_stats::VaultColumnStats;
use pvault_core::types::{ClusterId, Percentage, RawClusterMeta, RawSeqEntry, SeqLenInterval};
use pvault_storage::format::PinnedIndexView;

use crate::dsl::ast::{
    CompOp, DiscreteBounds, EvalCostTier, FieldPredicate, FilterExpr, NumericPredicate,
    PredicatePolarity, StringMatchPredicate, TerminalWindowPredicate,
};
use crate::reader::{ClusterMetaBounds, MemberSimilarityBounds};
use crate::service::ConformationFilter;

/// Sub-cost ordering for Tier-0 index/bitmap predicates (`PERF-3`, `Option<Tier0SubCost>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Tier0SubCost {
    /// $O(1)$ precomputed bitmap or direct ID (`SeqId(Eq/Between/InSet)`, `ClusterId(Eq/Between/InSet)`,
    /// `TaxId(Eq/InSet)`, `FamilyId(Eq/InSet)`, `Reviewed`, `Pe`, `Tier`, `Handle`, `Bitmap`).
    PrecomputedBitmapOrId = 1,
    /// $O(\log B)$ single-key dictionary or bucket lookup (`Accession(Exact)`, `FamilyName(Exact)`).
    SingleKeyDictLookup = 2,
    /// Bounded multi-key or prefix range union (`TaxId(Range)`, `Clade`, `Accession(Prefix/InSet)`,
    /// `FamilyName(Prefix/InSet)`, `Gene(Exact/Prefix/InSet)`, `ClustersOf`).
    BoundedRangeUnion = 3,
    /// Linear dictionary scan (`Species(*)`, `FamilyName(Contains)`, `Gene(Contains)`).
    DictionaryLinearScan = 4,
    /// Full accession arena scan (`Accession(Contains)` — pushed last within Tier 0 so `running`
    /// is populated before scanning accession strings).
    AccessionArenaScan = 5,
    /// Cold 128-sequence `HeaderPage` scan (`Description(*)` / `DescriptionFused(*)` — pushed after
    /// `AccessionArenaScan` so all cheaper Tier-0 bitmaps prune candidate page ranges first).
    HeaderPageColdScan = 6,
}

const _: () = assert!(core::mem::size_of::<Option<Tier0SubCost>>() == 1);

impl Tier0SubCost {
    #[inline]
    pub(crate) fn of_expr(expr: &FilterExpr) -> Self {
        match expr {
            FilterExpr::All | FilterExpr::Empty | FilterExpr::Handle(_) | FilterExpr::Bitmap(_) => {
                Self::PrecomputedBitmapOrId
            }
            FilterExpr::ClustersOf(inner) => Self::of_expr(inner).max(Self::BoundedRangeUnion),
            FilterExpr::Not(inner) => Self::of_expr(inner),
            FilterExpr::And(children) | FilterExpr::Or(children) => children
                .iter()
                .map(Self::of_expr)
                .max()
                .unwrap_or(Self::PrecomputedBitmapOrId),
            FilterExpr::Pred(pred) => Self::of_pred(pred),
        }
    }

    #[inline]
    fn of_pred(pred: &FieldPredicate) -> Self {
        match pred {
            FieldPredicate::Reviewed(_)
            | FieldPredicate::Pe(_)
            | FieldPredicate::Tier { .. }
            | FieldPredicate::Has3d(_)
            | FieldPredicate::SeqId(
                NumericPredicate::Compare {
                    op: CompOp::Eq | CompOp::Lt | CompOp::Le | CompOp::Gt | CompOp::Ge,
                    ..
                }
                | NumericPredicate::Between {
                    polarity: PredicatePolarity::Positive,
                    ..
                }
                | NumericPredicate::InSet {
                    polarity: PredicatePolarity::Positive,
                    ..
                },
            )
            | FieldPredicate::ClusterId(
                NumericPredicate::Compare { op: CompOp::Eq, .. }
                | NumericPredicate::Between {
                    polarity: PredicatePolarity::Positive,
                    ..
                }
                | NumericPredicate::InSet {
                    polarity: PredicatePolarity::Positive,
                    ..
                },
            )
            | FieldPredicate::TaxId(
                NumericPredicate::Compare { op: CompOp::Eq, .. }
                | NumericPredicate::InSet {
                    polarity: PredicatePolarity::Positive,
                    ..
                },
            )
            | FieldPredicate::FamilyId(
                NumericPredicate::Compare { op: CompOp::Eq, .. }
                | NumericPredicate::InSet {
                    polarity: PredicatePolarity::Positive,
                    ..
                },
            ) => Self::PrecomputedBitmapOrId,
            FieldPredicate::Accession(StringMatchPredicate::Exact {
                polarity: PredicatePolarity::Positive,
                ..
            })
            | FieldPredicate::FamilyName(StringMatchPredicate::Exact {
                polarity: PredicatePolarity::Positive,
                ..
            }) => Self::SingleKeyDictLookup,
            FieldPredicate::FamilyName(StringMatchPredicate::Contains { .. })
            | FieldPredicate::Gene(StringMatchPredicate::Contains { .. })
            | FieldPredicate::Species(_) => Self::DictionaryLinearScan,
            FieldPredicate::Accession(StringMatchPredicate::Contains { .. }) => {
                Self::AccessionArenaScan
            }
            FieldPredicate::Description(_) | FieldPredicate::DescriptionFused(_) => {
                Self::HeaderPageColdScan
            }
            _ => Self::BoundedRangeUnion,
        }
    }
}

/// Cluster member role constraint inside a [`FusedAndPlan`] (`Option<CentroidRoleFilter>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum CentroidRoleFilter {
    /// Only cluster centroids (`is_centroid = true`, `local_delta_len == 0`).
    CentroidOnly = 1,
    /// Only non-centroid delta members (`is_centroid = false`, `local_delta_len > 0`).
    DeltaMemberOnly = 2,
    /// Conflicting `is_centroid = true AND is_centroid = false` in an unoptimized conjunction.
    Contradictory = 3,
}

const _: () = assert!(core::mem::size_of::<Option<CentroidRoleFilter>>() == 1);

impl CentroidRoleFilter {
    #[inline]
    pub(super) const fn from_bool(want_centroid: bool) -> Self {
        if want_centroid {
            Self::CentroidOnly
        } else {
            Self::DeltaMemberOnly
        }
    }

    #[inline]
    pub(super) const fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::CentroidOnly, Self::CentroidOnly) => Self::CentroidOnly,
            (Self::DeltaMemberOnly, Self::DeltaMemberOnly) => Self::DeltaMemberOnly,
            _ => Self::Contradictory,
        }
    }

    #[inline]
    pub(super) const fn matches_entry(self, entry: RawSeqEntry) -> bool {
        let is_centroid = entry.local_delta_len == 0;
        match self {
            Self::CentroidOnly => is_centroid,
            Self::DeltaMemberOnly => !is_centroid,
            Self::Contradictory => false,
        }
    }
}

/// Pre-fused cluster bounds classification for [`FusedAndPlan`] (`INV-FUSED-CLUSTER-BOUNDS-HOIST`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum ClusterBoundsStatus {
    /// All cluster predicates are fully represented by `cluster_bounds: ClusterMetaBounds`.
    ExactOnly = 0,
    /// At least one residual cluster predicate (`!=`, `NOT IN`, multi-value `IN`, or `conserved_pct`) must run.
    HasResidualPreds = 1,
    /// One or more discrete bounds (`cluster_size`, `centroid_len`, or `seq_len`) are unsatisfiable (`Empty`).
    Contradictory = 2,
}

/// Partitioned 5-pass execution plan for a flattened `FilterExpr::And` conjunction.
pub(crate) struct FusedAndPlan<'a> {
    pub(crate) tier0_exprs: Vec<&'a FilterExpr>,
    pub(crate) deferred_post_1d_exprs: Vec<&'a FilterExpr>,
    pub(crate) deferred_cold_desc_exprs: Vec<&'a FilterExpr>,
    pub(crate) hoisted_len_bounds: Vec<SeqLenInterval>,
    pub(crate) has_3d_with_ensemble: bool,

    pub(crate) cluster_bounds: ClusterMetaBounds,
    pub(crate) cluster_bounds_status: ClusterBoundsStatus,
    pub(crate) cluster_size_preds: Vec<&'a NumericPredicate<u32>>,
    pub(crate) centroid_len_preds: Vec<&'a NumericPredicate<u16>>,
    pub(crate) conserved_pct_preds: Vec<&'a NumericPredicate<f32>>,
    pub(crate) tier1_other_exprs: Vec<&'a FilterExpr>,

    pub(crate) role_filter: Option<CentroidRoleFilter>,
    pub(crate) member_bounds: MemberSimilarityBounds,
    pub(crate) has_residual_member_preds: bool,
    pub(crate) seq_len_preds: Vec<&'a NumericPredicate<u16>>,
    pub(crate) pct_id_preds: Vec<&'a NumericPredicate<Percentage>>,
    pub(crate) cov_preds: Vec<&'a NumericPredicate<Percentage>>,
    pub(crate) tier2_other_exprs: Vec<&'a FilterExpr>,

    pub(crate) p3d_preds: Vec<&'a FieldPredicate>,
    pub(crate) constellation_preds: Vec<(&'a pvault_3d::ConstellationSpec, PredicatePolarity)>,
    pub(crate) tier3b_other_exprs: Vec<&'a FilterExpr>,

    pub(crate) exact_biophys_preds: Vec<(BiophysicsMetric, &'a NumericPredicate<f32>)>,
    pub(crate) compiled_exact_biophys: Vec<CompiledBiophysPredicate>,
    pub(crate) terminal_biophys_preds: Vec<&'a TerminalWindowPredicate>,
    pub(crate) tm_helices_preds: Vec<&'a NumericPredicate<u8>>,
    pub(crate) coiled_coils_preds: Vec<&'a NumericPredicate<u8>>,
    pub(crate) longest_idr_preds: Vec<&'a NumericPredicate<u16>>,
    pub(crate) topology_mask: Option<TopologyComponentMask>,
    pub(crate) longest_idr_mask: Option<[u64; 4]>,
    pub(crate) exact_motif_preds: Vec<(&'a PrositePattern, PredicatePolarity)>,
    pub(crate) tier3a_other_exprs: Vec<&'a FilterExpr>,
}

static STATIC_HYDRO19_GE_1_6: NumericPredicate<f32> = NumericPredicate::Compare {
    op: CompOp::Ge,
    val: 1.6,
};

macro_rules! ge19_table {
    ($($k:expr),* $(,)?) => {
        [
            $(
                NumericPredicate::Compare {
                    op: CompOp::Ge,
                    val: $k * 19,
                }
            ),*
        ]
    };
}

static STATIC_SEQ_LEN_GE_19_BY_K: [NumericPredicate<u16>; 65] = ge19_table![
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49,
    50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64
];

fn expr_contains_cold_description(expr: &FilterExpr) -> bool {
    match expr {
        FilterExpr::Pred(
            FieldPredicate::Description(_)
            | FieldPredicate::DescriptionFused(_)
            | FieldPredicate::Accession(StringMatchPredicate::Contains { .. })
            | FieldPredicate::FamilyName(StringMatchPredicate::Contains { .. }),
        ) => true,
        FilterExpr::ClustersOf(inner) | FilterExpr::Not(inner) => {
            expr_contains_cold_description(inner)
        }
        FilterExpr::And(children) | FilterExpr::Or(children) => {
            children.iter().any(expr_contains_cold_description)
        }
        _ => false,
    }
}

fn is_negated_numeric_pred<T>(np: &NumericPredicate<T>) -> bool {
    matches!(
        np,
        NumericPredicate::Compare { op: CompOp::Ne, .. }
            | NumericPredicate::Between {
                polarity: PredicatePolarity::Negated,
                ..
            }
            | NumericPredicate::InSet {
                polarity: PredicatePolarity::Negated,
                ..
            }
    )
}

const fn is_negated_string_pred(sp: &StringMatchPredicate) -> bool {
    matches!(
        sp,
        StringMatchPredicate::Exact {
            polarity: PredicatePolarity::Negated,
            ..
        } | StringMatchPredicate::Prefix {
            polarity: PredicatePolarity::Negated,
            ..
        } | StringMatchPredicate::Contains {
            polarity: PredicatePolarity::Negated,
            ..
        } | StringMatchPredicate::InSet {
            polarity: PredicatePolarity::Negated,
            ..
        }
    )
}

pub(crate) fn is_complement_tier0_expr(expr: &FilterExpr) -> bool {
    match expr {
        FilterExpr::Not(_) => true,
        FilterExpr::Pred(p) => match p {
            FieldPredicate::Reviewed(false)
            | FieldPredicate::Has3d(ConformationFilter::Without3dEnsemble)
            | FieldPredicate::Clade {
                polarity: PredicatePolarity::Negated,
                ..
            }
            | FieldPredicate::Location {
                polarity: PredicatePolarity::Negated,
                ..
            }
            | FieldPredicate::Tier {
                polarity: PredicatePolarity::Negated,
                ..
            } => true,
            FieldPredicate::TaxId(np) => is_negated_numeric_pred(np),
            FieldPredicate::FamilyId(np) => is_negated_numeric_pred(np),
            FieldPredicate::SeqId(np) => is_negated_numeric_pred(np),
            FieldPredicate::ClusterId(np) => is_negated_numeric_pred(np),
            FieldPredicate::Pe(np) => is_negated_numeric_pred(np),
            FieldPredicate::Accession(sp)
            | FieldPredicate::FamilyName(sp)
            | FieldPredicate::Gene(sp)
            | FieldPredicate::Species(sp)
            | FieldPredicate::Ec(sp) => is_negated_string_pred(sp),
            _ => false,
        },
        _ => false,
    }
}

impl<'a> FusedAndPlan<'a> {
    #[cfg(test)]
    pub(super) fn from_flat_conjuncts(flat: Vec<&'a FilterExpr>) -> Self {
        Self::from_flat_conjuncts_with_stats(flat, None)
    }

    /// Partitions `flat` into the 5-pass plan, ordering compiled biophysical predicates by
    /// empirical survival from `stats` when available (`INV-HIST-PRED-ORDER-2`).
    pub(crate) fn from_flat_conjuncts_with_stats(
        flat: Vec<&'a FilterExpr>,
        stats: Option<&VaultColumnStats>,
    ) -> Self {
        let mut plan = Self {
            tier0_exprs: Vec::new(),
            deferred_post_1d_exprs: Vec::new(),
            deferred_cold_desc_exprs: Vec::new(),
            hoisted_len_bounds: Vec::new(),
            has_3d_with_ensemble: false,
            cluster_bounds: ClusterMetaBounds::FULL,
            cluster_bounds_status: ClusterBoundsStatus::ExactOnly,
            cluster_size_preds: Vec::new(),
            centroid_len_preds: Vec::new(),
            conserved_pct_preds: Vec::new(),
            tier1_other_exprs: Vec::new(),
            role_filter: None,
            member_bounds: MemberSimilarityBounds::FULL,
            has_residual_member_preds: false,
            seq_len_preds: Vec::new(),
            pct_id_preds: Vec::new(),
            cov_preds: Vec::new(),
            tier2_other_exprs: Vec::new(),
            p3d_preds: Vec::new(),
            constellation_preds: Vec::new(),
            tier3b_other_exprs: Vec::new(),
            exact_biophys_preds: Vec::new(),
            compiled_exact_biophys: Vec::new(),
            terminal_biophys_preds: Vec::new(),
            tm_helices_preds: Vec::new(),
            coiled_coils_preds: Vec::new(),
            longest_idr_preds: Vec::new(),
            topology_mask: None,
            longest_idr_mask: None,
            exact_motif_preds: Vec::new(),
            tier3a_other_exprs: Vec::new(),
        };

        for expr in flat {
            match expr {
                FilterExpr::Pred(p) => plan.push_field_predicate(expr, p),
                _ if expr_contains_cold_description(expr) => {
                    plan.deferred_cold_desc_exprs.push(expr);
                }
                FilterExpr::Not(_) | FilterExpr::ClustersOf(_) => match expr.max_cost_tier() {
                    EvalCostTier::Tier0IndexBitmap => plan.tier0_exprs.push(expr),
                    EvalCostTier::Tier1ClusterDir | EvalCostTier::Tier2SeqDir => {
                        plan.deferred_post_1d_exprs.push(expr);
                    }
                    EvalCostTier::Tier3BStructure3D => plan.tier3b_other_exprs.push(expr),
                    EvalCostTier::Tier3ABiophysics1D => plan.tier3a_other_exprs.push(expr),
                },
                _ => match expr.max_cost_tier() {
                    EvalCostTier::Tier0IndexBitmap => plan.tier0_exprs.push(expr),
                    EvalCostTier::Tier1ClusterDir => plan.tier1_other_exprs.push(expr),
                    EvalCostTier::Tier2SeqDir => plan.tier2_other_exprs.push(expr),
                    EvalCostTier::Tier3BStructure3D => plan.tier3b_other_exprs.push(expr),
                    EvalCostTier::Tier3ABiophysics1D => plan.tier3a_other_exprs.push(expr),
                },
            }
        }

        plan.finalize_cluster_and_len_bounds();
        plan.finalize_biophys_and_tier0_order(stats);
        plan
    }

    fn finalize_biophys_and_tier0_order(&mut self, stats: Option<&VaultColumnStats>) {
        self.tier0_exprs.sort_by_key(|e| {
            (
                is_complement_tier0_expr(e),
                Tier0SubCost::of_expr(e),
                tier0_cardinality_hint(e),
            )
        });
        self.deferred_cold_desc_exprs.sort_by_key(|e| {
            (
                is_complement_tier0_expr(e),
                Tier0SubCost::of_expr(e),
                tier0_cardinality_hint(e),
            )
        });
        self.exact_biophys_preds
            .sort_by_key(|(m, _)| m.eval_priority());
        self.terminal_biophys_preds
            .sort_by_key(|tp| (tp.window_len, tp.terminus as u8, tp.metric as u8));
        self.exact_motif_preds.sort_by_key(|(pat, pol)| {
            (
                matches!(pol, PredicatePolarity::Negated),
                pat.strict_syncmer_anchors().is_empty(),
                !pat.anchors().is_anchored(),
            )
        });
        let max_len_opt = self
            .hoisted_len_bounds
            .iter()
            .map(|iv| iv.max())
            .min()
            .filter(|&hi| hi < u16::MAX);
        let mut compiled = compile_biophys_and_motif_bounds_with_len(
            &self.exact_biophys_preds,
            &self.exact_motif_preds,
            &self.terminal_biophys_preds,
            max_len_opt,
            stats,
        );
        if let Some(mask) = self.topology_mask {
            compiled.push(CompiledBiophysPredicate::from_topology_mask(mask));
        }
        if let Some(mask) = self.longest_idr_mask {
            compiled.push(CompiledBiophysPredicate::from_longest_idr_mask(mask));
        }
        if self.topology_mask.is_some() || self.longest_idr_mask.is_some() {
            compiled.sort_by_cached_key(|cp| {
                (
                    cp.needs_seq_len(),
                    cp.est_survival_permille(stats),
                    cp.active_quantized_bins(),
                    cp.metric().eval_priority(),
                )
            });
        }
        self.compiled_exact_biophys = compiled;
        // When `tier0_exprs` contains only complement/negated expressions (`FilterExpr::Not(_)`
        // or negated leaf predicates like `reviewed = false`, `tax_id != ...`) and the plan has
        // positive Pass 1 / Pass 2 / `SoaBiophysView` predicates, defer those complement
        // expressions into `deferred_post_1d_exprs` so the positive 1D pass populates
        // `running: Some(cand)` first (`INV-DSL-NOT-CANDIDATE-PUSHDOWN`).
        if !self.tier0_exprs.is_empty()
            && self.tier0_exprs.iter().all(|e| is_complement_tier0_expr(e))
            && !self.has_3d_with_ensemble
            && (self.has_cluster_pass1()
                || self.has_seq_dir_pass2()
                || !self.compiled_exact_biophys.is_empty())
        {
            let mut moved = core::mem::take(&mut self.tier0_exprs);
            moved.append(&mut self.deferred_post_1d_exprs);
            self.deferred_post_1d_exprs = moved;
        }
        self.p3d_preds.sort_by_key(|p| p.p3d_eval_priority());
    }

    fn finalize_cluster_and_len_bounds(&mut self) {
        let mut bounds = ClusterMetaBounds::FULL;
        let mut has_residual = !self.conserved_pct_preds.is_empty();
        let mut contradictory = false;

        for np in &self.cluster_size_preds {
            match np.exact_discrete_bounds(0, u32::MAX) {
                DiscreteBounds::Interval { min, max } => {
                    bounds.min_members = bounds.min_members.max(min);
                    bounds.max_members = bounds.max_members.min(max);
                }
                DiscreteBounds::Empty => contradictory = true,
                DiscreteBounds::NonContiguous => has_residual = true,
            }
        }
        for np in &self.centroid_len_preds {
            match np.exact_discrete_bounds(0, u16::MAX) {
                DiscreteBounds::Interval { min, max } => {
                    bounds.min_centroid_len = bounds.min_centroid_len.max(min);
                    bounds.max_centroid_len = bounds.max_centroid_len.min(max);
                }
                DiscreteBounds::Empty => contradictory = true,
                DiscreteBounds::NonContiguous => has_residual = true,
            }
        }
        for np in &self.seq_len_preds {
            match np.exact_discrete_bounds(0, u16::MAX) {
                DiscreteBounds::Interval { min, max } => {
                    if self.only_centroids() {
                        bounds.min_centroid_len = bounds.min_centroid_len.max(min);
                        bounds.max_centroid_len = bounds.max_centroid_len.min(max);
                    }
                }
                DiscreteBounds::Empty => contradictory = true,
                DiscreteBounds::NonContiguous => {}
            }
        }
        if self.only_centroids()
            && (bounds.min_centroid_len > 0 || bounds.max_centroid_len < u16::MAX)
            && let Some(c_iv) = bounds.centroid_len_interval()
        {
            self.hoisted_len_bounds.push(c_iv);
        }
        let mut member_bounds = MemberSimilarityBounds::FULL;
        let mut has_residual_member = false;
        if matches!(self.role_filter, Some(CentroidRoleFilter::DeltaMemberOnly)) {
            member_bounds.exclude_centroids = true;
        }
        for np in &self.pct_id_preds {
            match np.exact_discrete_bounds() {
                DiscreteBounds::Interval { min, max } => {
                    member_bounds.min_pct_id = member_bounds.min_pct_id.max(min);
                    member_bounds.max_pct_id = member_bounds.max_pct_id.min(max);
                }
                DiscreteBounds::Empty => contradictory = true,
                DiscreteBounds::NonContiguous => has_residual_member = true,
            }
        }
        for np in &self.cov_preds {
            match np.exact_discrete_bounds() {
                DiscreteBounds::Interval { min, max } => {
                    member_bounds.min_cov = member_bounds.min_cov.max(min);
                    member_bounds.max_cov = member_bounds.max_cov.min(max);
                }
                DiscreteBounds::Empty => contradictory = true,
                DiscreteBounds::NonContiguous => has_residual_member = true,
            }
        }
        if member_bounds.is_empty() || (self.only_centroids() && !member_bounds.matches_centroid())
        {
            contradictory = true;
        }
        self.member_bounds = member_bounds;
        self.has_residual_member_preds = has_residual_member;

        if bounds.is_empty() {
            contradictory = true;
        }
        self.cluster_bounds = bounds;
        self.cluster_bounds_status = if contradictory {
            ClusterBoundsStatus::Contradictory
        } else if has_residual {
            ClusterBoundsStatus::HasResidualPreds
        } else {
            ClusterBoundsStatus::ExactOnly
        };
    }

    fn push_field_predicate(&mut self, expr: &'a FilterExpr, p: &'a FieldPredicate) {
        match p {
            FieldPredicate::ClusterSize(np) => self.cluster_size_preds.push(np),
            FieldPredicate::CentroidLen(np) => self.centroid_len_preds.push(np),
            FieldPredicate::ConservedPct(np) => self.conserved_pct_preds.push(np),
            FieldPredicate::IsCentroid(want) => {
                let next = CentroidRoleFilter::from_bool(*want);
                self.role_filter = Some(match self.role_filter {
                    Some(existing) => existing.merge(next),
                    None => next,
                });
            }
            FieldPredicate::SeqLen(np) => {
                if let DiscreteBounds::Interval { min, max } = np.exact_discrete_bounds(0, u16::MAX)
                    && let Some(iv) = SeqLenInterval::try_new(min, max)
                {
                    self.hoisted_len_bounds.push(iv);
                }
                self.seq_len_preds.push(np);
            }
            FieldPredicate::PctId(np) => self.pct_id_preds.push(np),
            FieldPredicate::Cov(np) => self.cov_preds.push(np),
            FieldPredicate::StructureSource { .. }
            | FieldPredicate::StructureLicense { .. }
            | FieldPredicate::StructureCofactor { .. }
            | FieldPredicate::Structure3diMotif { .. }
            | FieldPredicate::Structure3d { .. } => {
                self.p3d_preds.push(p);
            }
            FieldPredicate::StructureConstellation { spec, polarity, .. } => {
                self.has_3d_with_ensemble = true;
                self.constellation_preds.push((spec.as_ref(), *polarity));
            }
            FieldPredicate::Biophysics1d { metric, pred } => {
                self.exact_biophys_preds.push((*metric, pred));
            }
            FieldPredicate::TmHelices(np) => {
                self.push_tm_helices_predicate(np);
            }
            FieldPredicate::HasSignalPeptide(want) => {
                self.topology_mask
                    .get_or_insert(TopologyComponentMask::ALL)
                    .sp_mask2 &= if *want { 0b10 } else { 0b01 };
                if *want && let Some(iv) = SeqLenInterval::try_new(35, u16::MAX) {
                    self.hoisted_len_bounds.push(iv);
                }
            }
            FieldPredicate::CoiledCoils(np) => {
                self.push_coiled_coils_predicate(np);
            }
            FieldPredicate::LongestIdr(np) => {
                self.push_longest_idr_predicate(np);
            }
            FieldPredicate::TerminalBiophysics(tp) => {
                self.terminal_biophys_preds.push(tp);
            }
            FieldPredicate::PrositeMotif {
                pattern, polarity, ..
            } => {
                if matches!(polarity, PredicatePolarity::Positive) {
                    let cb = pattern.composition_bounds();
                    let max_l = cb.max_len.unwrap_or(u16::MAX);
                    if (cb.min_len > 1 || cb.max_len.is_some())
                        && let Some(iv) = SeqLenInterval::try_new(cb.min_len, max_l)
                    {
                        self.hoisted_len_bounds.push(iv);
                    }
                }
                self.exact_motif_preds.push((pattern, *polarity));
            }
            FieldPredicate::Has3d(ConformationFilter::With3dEnsemble) => {
                self.has_3d_with_ensemble = true;
            }
            FieldPredicate::Has3d(ConformationFilter::Without3dEnsemble) => {
                self.tier3b_other_exprs.push(expr);
            }
            FieldPredicate::Description(_)
            | FieldPredicate::DescriptionFused(_)
            | FieldPredicate::Accession(StringMatchPredicate::Contains { .. })
            | FieldPredicate::FamilyName(StringMatchPredicate::Contains { .. }) => {
                self.deferred_cold_desc_exprs.push(expr);
            }
            _ => self.tier0_exprs.push(expr),
        }
    }

    fn push_tm_helices_predicate(&mut self, np: &'a NumericPredicate<u8>) {
        let mut tm_mask = 0u16;
        for k in 0..15u8 {
            if np.matches_ord(k) {
                tm_mask |= 1u16 << k;
            }
        }
        let any_ge_15 = (15..=64u8).any(|k| np.matches_ord(k));
        let all_ge_15 = (15..=64u8).all(|k| np.matches_ord(k));
        if any_ge_15 {
            tm_mask |= 1u16 << 15;
        }
        self.topology_mask
            .get_or_insert(TopologyComponentMask::ALL)
            .tm_mask16 &= tm_mask;

        let matches_zero = np.matches_ord(0);
        if !matches_zero && let Some(min_k) = (1..=64u8).find(|&k| np.matches_ord(k)) {
            let req_len = u16::from(min_k).saturating_mul(19);
            if let Some(iv) = SeqLenInterval::try_new(req_len, u16::MAX) {
                self.hoisted_len_bounds.push(iv);
            }
            self.seq_len_preds
                .push(&STATIC_SEQ_LEN_GE_19_BY_K[usize::from(min_k)]);
            self.exact_biophys_preds.push((
                BiophysicsMetric::MaxHydropathyWindow19,
                &STATIC_HYDRO19_GE_1_6,
            ));
        }
        if any_ge_15 != all_ge_15 {
            self.tm_helices_preds.push(np);
        }
    }

    fn push_coiled_coils_predicate(&mut self, np: &'a NumericPredicate<u8>) {
        let mut cc_mask = 0u8;
        for k in 0..7u8 {
            if np.matches_ord(k) {
                cc_mask |= 1u8 << k;
            }
        }
        let any_ge_7 = (7..=64u8).any(|k| np.matches_ord(k));
        let all_ge_7 = (7..=64u8).all(|k| np.matches_ord(k));
        if any_ge_7 {
            cc_mask |= 1u8 << 7;
        }
        self.topology_mask
            .get_or_insert(TopologyComponentMask::ALL)
            .cc_mask8 &= cc_mask;

        if !np.matches_ord(0)
            && let Some(min_k) = (1..=64u8).find(|&k| np.matches_ord(k))
            && let Some(iv) = SeqLenInterval::try_new(u16::from(min_k).saturating_mul(28), u16::MAX)
        {
            self.hoisted_len_bounds.push(iv);
        }
        if any_ge_7 != all_ge_7 {
            self.coiled_coils_preds.push(np);
        }
    }

    fn push_longest_idr_predicate(&mut self, np: &'a NumericPredicate<u16>) {
        let mut mask = [0u64; 4];
        for k in 0..=254u8 {
            if np.matches_ord(u16::from(k)) {
                mask[(k >> 6) as usize] |= 1u64 << (k & 63);
            }
        }
        let (any_ge_255, all_ge_255) = longest_idr_sentinel_status(np);
        if any_ge_255 {
            mask[3] |= 1u64 << 63;
        }
        let dst_mask = self.longest_idr_mask.get_or_insert([u64::MAX; 4]);
        for (dst, src) in dst_mask.iter_mut().zip(mask) {
            *dst &= src;
        }
        if !np.matches_ord(0) {
            let min_k = (1..=254u16)
                .find(|&k| np.matches_ord(k))
                .or_else(|| any_ge_255.then_some(255));
            if let Some(mk) = min_k
                && let Some(iv) = SeqLenInterval::try_new(mk.max(20), u16::MAX)
            {
                self.hoisted_len_bounds.push(iv);
            }
        }
        if any_ge_255 != all_ge_255 {
            self.longest_idr_preds.push(np);
        }
    }

    #[inline]
    pub(super) const fn has_cluster_pass1(&self) -> bool {
        !self.cluster_size_preds.is_empty()
            || !self.centroid_len_preds.is_empty()
            || !self.conserved_pct_preds.is_empty()
    }

    #[inline]
    pub(super) const fn has_residual_cluster_pass1(&self) -> bool {
        matches!(
            self.cluster_bounds_status,
            ClusterBoundsStatus::HasResidualPreds
        )
    }

    #[inline]
    pub(super) const fn is_pure_cluster_pass1(&self) -> bool {
        self.has_cluster_pass1()
            && self.tier0_exprs.is_empty()
            && self.deferred_post_1d_exprs.is_empty()
            && self.deferred_cold_desc_exprs.is_empty()
            && !self.has_3d_with_ensemble
            && self.tier1_other_exprs.is_empty()
            && !self.has_seq_dir_pass2()
            && self.tier2_other_exprs.is_empty()
            && self.p3d_preds.is_empty()
            && self.constellation_preds.is_empty()
            && self.tier3b_other_exprs.is_empty()
            && self.exact_biophys_preds.is_empty()
            && self.topology_mask.is_none()
            && self.longest_idr_mask.is_none()
            && self.terminal_biophys_preds.is_empty()
            && self.tm_helices_preds.is_empty()
            && self.coiled_coils_preds.is_empty()
            && self.longest_idr_preds.is_empty()
            && self.exact_motif_preds.is_empty()
            && self.tier3a_other_exprs.is_empty()
    }

    #[inline]
    pub(super) const fn has_seq_dir_pass2(&self) -> bool {
        self.role_filter.is_some()
            || !self.seq_len_preds.is_empty()
            || !self.pct_id_preds.is_empty()
            || !self.cov_preds.is_empty()
    }

    #[inline]
    pub(super) fn fused_soa_seq_len_bounds(&self) -> Option<SeqLenInterval> {
        if self.hoisted_len_bounds.is_empty() {
            return None;
        }
        let mut merged = SeqLenInterval::FULL;
        for &iv in &self.hoisted_len_bounds {
            merged = merged.intersect(iv)?;
        }
        for np in &self.seq_len_preds {
            let DiscreteBounds::Interval { min, max } = np.exact_discrete_bounds(0, u16::MAX)
            else {
                return None;
            };
            merged = merged.intersect(SeqLenInterval::try_new(min, max)?)?;
        }
        if self.seq_len_preds.is_empty() && self.only_centroids() && !merged.has_upper_bound() {
            return None;
        }
        Some(merged)
    }

    #[inline]
    pub(crate) const fn is_pure_centroid_motif_scan(&self) -> bool {
        self.only_centroids()
            && !self.exact_motif_preds.is_empty()
            && self.deferred_post_1d_exprs.is_empty()
            && self.deferred_cold_desc_exprs.is_empty()
            && self.terminal_biophys_preds.is_empty()
            && self.tm_helices_preds.is_empty()
            && self.coiled_coils_preds.is_empty()
            && self.longest_idr_preds.is_empty()
            && self.exact_biophys_preds.is_empty()
            && self.topology_mask.is_none()
            && self.longest_idr_mask.is_none()
            && !self.has_cluster_pass1()
            && self.tier1_other_exprs.is_empty()
            && self.seq_len_preds.is_empty()
            && self.pct_id_preds.is_empty()
            && self.cov_preds.is_empty()
            && self.tier2_other_exprs.is_empty()
            && self.p3d_preds.is_empty()
            && self.constellation_preds.is_empty()
            && self.tier3b_other_exprs.is_empty()
    }

    #[inline]
    pub(super) const fn has_residual_seq_dir_pass2(&self, fuse_seq_len_into_soa: bool) -> bool {
        matches!(self.role_filter, Some(CentroidRoleFilter::Contradictory))
            || (!fuse_seq_len_into_soa && !self.seq_len_preds.is_empty())
            || self.has_residual_member_preds
    }

    #[inline]
    pub(super) const fn singleton_needs_residual_pred(&self, fuse_seq_len_into_soa: bool) -> bool {
        self.has_residual_cluster_pass1()
            || (!fuse_seq_len_into_soa && !self.seq_len_preds.is_empty())
    }

    #[inline]
    pub(super) const fn has_pass1_or_pass2(&self) -> bool {
        self.has_cluster_pass1()
            || !self.tier1_other_exprs.is_empty()
            || self.has_seq_dir_pass2()
            || !self.tier2_other_exprs.is_empty()
    }

    #[inline]
    pub(crate) const fn can_fuse_cluster_and_seq_dir(&self) -> bool {
        self.tier1_other_exprs.is_empty()
            && self.has_seq_dir_pass2()
            && (self.has_cluster_pass1() || self.member_bounds.is_active())
    }

    #[inline]
    pub(crate) const fn can_fuse_exact_biophys_with_pass1_or_pass2(
        &self,
        has_large_p3d: bool,
    ) -> bool {
        !self.compiled_exact_biophys.is_empty()
            && self.tier1_other_exprs.is_empty()
            && self.tier2_other_exprs.is_empty()
            && self.tier3b_other_exprs.is_empty()
            && (has_large_p3d || self.p3d_preds.is_empty())
            && (self.has_cluster_pass1()
                || self.has_seq_dir_pass2()
                || has_large_p3d
                || (self.exact_motif_preds.is_empty()
                    && self.terminal_biophys_preds.is_empty()
                    && self.tm_helices_preds.is_empty()
                    && self.coiled_coils_preds.is_empty()
                    && self.longest_idr_preds.is_empty()))
    }

    #[inline]
    pub(crate) const fn is_contradictory(&self) -> bool {
        matches!(self.role_filter, Some(CentroidRoleFilter::Contradictory))
            || matches!(
                self.cluster_bounds_status,
                ClusterBoundsStatus::Contradictory
            )
    }

    /// Estimates the fraction (permille, `0..=1000`) of sequences surviving the fused `SoaBiophysView`
    /// biophysical conjunction and fused `seq_len` bounds using correlated-column exponential backoff
    /// damping (`INV-HIST-CORRELATED-DAMPING`). Returns `None` when the plan has no fused 1D scan predicates.
    ///
    /// Used strictly for execution scheduling; never for result approximation.
    #[must_use]
    pub(crate) fn est_fused_1d_survival_permille(&self, stats: &VaultColumnStats) -> Option<u16> {
        let len_bounds = self.fused_soa_seq_len_bounds();
        if self.compiled_exact_biophys.is_empty() && len_bounds.is_none() {
            return None;
        }
        let mut groups: [Vec<u16>; CorrelationGroup::COUNT] = Default::default();
        if let Some(iv) = len_bounds {
            groups[CorrelationGroup::LengthMass as usize]
                .push(stats.estimate_seq_len_survival_permille(iv));
        }
        for cp in &self.compiled_exact_biophys {
            let g = CorrelationGroup::of_metric(cp.metric()) as usize;
            groups[g].push(cp.est_survival_permille(Some(stats)));
        }

        let mut overall_survival = 1.0_f64;
        for group in &mut groups {
            if group.is_empty() {
                continue;
            }
            group.sort_unstable();
            if group[0] == 0 {
                return Some(0);
            }
            let mut group_survival = 1.0_f64;
            let mut weight = 1.0_f64;
            for &pm in group.iter() {
                let s = f64::from(pm) / 1000.0;
                group_survival *= s.powf(weight);
                weight *= 0.5;
            }
            overall_survival *= group_survival;
        }
        let scaled = (overall_survival * 1000.0).round().clamp(0.0, 1000.0);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "scaled is rounded and clamped to finite [0.0, 1000.0] before u16 cast"
        )]
        Some(scaled as u16)
    }

    #[inline]
    pub(super) const fn only_centroids(&self) -> bool {
        matches!(self.role_filter, Some(CentroidRoleFilter::CentroidOnly))
    }

    #[inline]
    pub(super) const fn needs_member_deltas(&self) -> bool {
        matches!(
            self.role_filter,
            Some(CentroidRoleFilter::DeltaMemberOnly | CentroidRoleFilter::Contradictory)
        ) || !self.pct_id_preds.is_empty()
            || !self.cov_preds.is_empty()
    }

    #[inline]
    pub(super) fn can_match_any_singleton(&self) -> bool {
        let Some(p100) = Percentage::new(100) else {
            return false;
        };
        self.cluster_bounds
            .matches_singleton_bounds(self.fused_soa_seq_len_bounds())
            && self.cluster_size_preds.iter().all(|np| np.matches_ord(1))
            && self
                .conserved_pct_preds
                .iter()
                .all(|np| np.matches_f32(100.0))
            && !matches!(
                self.role_filter,
                Some(CentroidRoleFilter::DeltaMemberOnly | CentroidRoleFilter::Contradictory)
            )
            && self.pct_id_preds.iter().all(|np| np.matches_ord(p100))
            && self.cov_preds.iter().all(|np| np.matches_ord(p100))
    }

    #[inline]
    pub(super) fn matches_cluster_pass1(
        &self,
        view: &PinnedIndexView<'_>,
        cid: ClusterId,
        cmeta: &RawClusterMeta,
    ) -> bool {
        if !self
            .cluster_size_preds
            .iter()
            .all(|np| np.matches_ord(cmeta.member_count))
        {
            return false;
        }
        if !self
            .centroid_len_preds
            .iter()
            .all(|np| np.matches_ord(cmeta.centroid_len))
        {
            return false;
        }
        if !self.conserved_pct_preds.is_empty() {
            let Some(pct) = view.cluster_conserved_pct(cid) else {
                return false;
            };
            if !self
                .conserved_pct_preds
                .iter()
                .all(|np| np.matches_f32(pct))
            {
                return false;
            }
        }
        true
    }

    #[inline]
    pub(super) fn matches_seq_dir_pass2(&self, entry: RawSeqEntry) -> bool {
        if let Some(role) = self.role_filter
            && !role.matches_entry(entry)
        {
            return false;
        }
        if !self
            .hoisted_len_bounds
            .iter()
            .all(|iv| iv.contains(entry.seq_len))
        {
            return false;
        }
        if !self
            .seq_len_preds
            .iter()
            .all(|np| np.matches_ord(entry.seq_len))
        {
            return false;
        }
        if !self.pct_id_preds.is_empty() {
            let Some(pct) = Percentage::new(entry.pct_id_to_centroid) else {
                return false;
            };
            if !self.pct_id_preds.iter().all(|np| np.matches_ord(pct)) {
                return false;
            }
        }
        if !self.cov_preds.is_empty() {
            let Some(cov) = Percentage::new(entry.cov_to_centroid) else {
                return false;
            };
            if !self.cov_preds.iter().all(|np| np.matches_ord(cov)) {
                return false;
            }
        }
        true
    }
}

pub(super) fn compile_biophys_and_motif_bounds_with_len(
    biophys_preds: &[(BiophysicsMetric, &NumericPredicate<f32>)],
    motif_preds: &[(&PrositePattern, PredicatePolarity)],
    terminal_preds: &[&TerminalWindowPredicate],
    max_seq_len_opt: Option<u16>,
    stats: Option<&VaultColumnStats>,
) -> Vec<CompiledBiophysPredicate> {
    let mut compiled: Vec<CompiledBiophysPredicate> = biophys_preds
        .iter()
        .map(|&(m, p)| p.compile_biophys_predicate(m))
        .collect();

    let mut bounds = MotifCompositionBounds::default();
    let mut has_pos_motif = false;
    for &(pat, polarity) in motif_preds {
        if matches!(polarity, PredicatePolarity::Positive) {
            let b = *pat.composition_bounds();
            bounds = if has_pos_motif {
                bounds.max_with(b)
            } else {
                has_pos_motif = true;
                b
            };
        }
    }

    let eff_max_len = match (
        has_pos_motif.then_some(bounds.max_len).flatten(),
        max_seq_len_opt,
    ) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
    .filter(|&l| l > 0 && l < u16::MAX);

    if has_pos_motif {
        if bounds.min_cys > 0 {
            let min_cys_u8 = u8::try_from(bounds.min_cys.min(255)).unwrap_or(u8::MAX);
            compiled.push(CompiledBiophysPredicate::from_min_quantized_u8(
                BiophysicsMetric::CysCount,
                min_cys_u8,
            ));
        }
        if bounds.min_trp_tyr > 0 {
            let min_wy_u8 = u8::try_from(bounds.min_trp_tyr.min(255)).unwrap_or(u8::MAX);
            compiled.push(CompiledBiophysPredicate::from_min_quantized_u8(
                BiophysicsMetric::TrpTyrCount,
                min_wy_u8,
            ));
        }
        if bounds.min_pro > 0 {
            let min_pro_u8 = u8::try_from(bounds.min_pro.min(255)).unwrap_or(u8::MAX);
            compiled.push(CompiledBiophysPredicate::from_min_quantized_u8(
                BiophysicsMetric::ProCount,
                min_pro_u8,
            ));
        }
        if let Some(hydro_cp) = CompiledBiophysPredicate::from_coupled_hydro19_trp_tyr(
            bounds.min_max_hydro_19_tenths,
            bounds.min_max_hydro_19_no_wy_tenths,
            bounds.max_wy_hydro_drop_tenths,
        ) {
            compiled.push(hydro_cp);
        }

        if let Some(max_l) = eff_max_len {
            push_length_normalized_motif_bounds(&bounds, max_l, &mut compiled);
        }
    }

    if let Some(max_l) = eff_max_len {
        for &tp in terminal_preds {
            push_terminal_window_soa_bounds(tp, max_l, &mut compiled);
        }
        for &(pat, polarity) in motif_preds {
            if matches!(polarity, PredicatePolarity::Positive) && pat.anchors().is_anchored() {
                for synth_tp in pat.synthesized_terminal_predicates() {
                    push_terminal_window_soa_bounds(&synth_tp, max_l, &mut compiled);
                }
            }
        }
    }

    compiled.sort_by_cached_key(|cp| {
        (
            cp.needs_seq_len(),
            cp.est_survival_permille(stats),
            cp.active_quantized_bins(),
            cp.metric().eval_priority(),
        )
    });
    compiled
}

fn push_terminal_window_soa_bounds(
    tp: &TerminalWindowPredicate,
    max_l: u16,
    compiled: &mut Vec<CompiledBiophysPredicate>,
) {
    let max_l_f32 = f32::from(max_l);
    let w_m = f32::from(u16::from(tp.window_len).min(max_l));
    let r_m = (max_l_f32 - w_m).max(0.0);

    match tp.metric {
        TerminalMetricKind::Gravy => {
            let Some((g_min, g_max)) = tp.bounds.positive_bounds_f32(-4.5, 4.5) else {
                return;
            };
            if g_min > -4.45 {
                let num_min = w_m * g_min - 4.5 * r_m;
                let whole_min_opt = if num_min >= 0.0 {
                    Some(num_min / max_l_f32)
                } else if g_min > 0.0 {
                    let min_w_canon = ((w_m * g_min) / 4.5).ceil().max(1.0);
                    Some(num_min / (min_w_canon + r_m))
                } else {
                    None
                };
                if let Some(whole_min) = whole_min_opt {
                    let safe_min = whole_min - 0.05;
                    if safe_min > -4.45 {
                        let pred = NumericPredicate::Compare {
                            op: CompOp::Ge,
                            val: safe_min,
                        };
                        compiled.push(pred.compile_biophys_predicate(BiophysicsMetric::Gravy));
                    }
                }
            }
            if g_max < 4.45 {
                let num_max = w_m * g_max + 4.5 * r_m;
                let whole_max_opt = if num_max <= 0.0 {
                    Some(num_max / max_l_f32)
                } else if g_max < 0.0 {
                    let min_w_canon = ((w_m * (-g_max)) / 4.5).ceil().max(1.0);
                    Some(num_max / (min_w_canon + r_m))
                } else {
                    None
                };
                if let Some(whole_max) = whole_max_opt {
                    let safe_max = whole_max + 0.05;
                    if safe_max < 4.45 {
                        let pred = NumericPredicate::Compare {
                            op: CompOp::Le,
                            val: safe_max,
                        };
                        compiled.push(pred.compile_biophys_predicate(BiophysicsMetric::Gravy));
                    }
                }
            }
        }
        TerminalMetricKind::NetChargePh74 => {
            let abs_min = -(f32::from(tp.window_len)) + Q74_C_TERM;
            let abs_max = f32::from(tp.window_len) + Q74_N_TERM;
            let Some((q_min, q_max)) = tp.bounds.positive_bounds_f32(abs_min, abs_max) else {
                return;
            };
            if q_min > abs_min + 0.05 {
                let opp_min =
                    if tp.terminus == TerminusKind::NTerm && u16::from(tp.window_len) < max_l {
                        Q74_C_TERM
                    } else {
                        0.0
                    };
                let safe_min = q_min + opp_min - r_m - 0.51;
                if safe_min > -63.5 {
                    let pred = NumericPredicate::Compare {
                        op: CompOp::Ge,
                        val: safe_min,
                    };
                    compiled.push(pred.compile_biophys_predicate(BiophysicsMetric::NetChargePh74));
                }
            }
            if q_max < abs_max - 0.05 {
                let opp_max =
                    if tp.terminus == TerminusKind::CTerm && u16::from(tp.window_len) < max_l {
                        Q74_N_TERM
                    } else {
                        0.0
                    };
                let safe_max = q_max + opp_max + r_m + 0.51;
                if safe_max < 63.0 {
                    let pred = NumericPredicate::Compare {
                        op: CompOp::Le,
                        val: safe_max,
                    };
                    compiled.push(pred.compile_biophys_predicate(BiophysicsMetric::NetChargePh74));
                }
            }
        }
    }
}

fn push_length_normalized_motif_bounds(
    bounds: &MotifCompositionBounds,
    max_l: u16,
    compiled: &mut Vec<CompiledBiophysPredicate>,
) {
    let max_l_f32 = f32::from(max_l);
    if bounds.min_cys > 0 {
        let cys_u8 = u8::try_from(bounds.min_cys.min(255)).unwrap_or(u8::MAX);
        let min_cys_pct_q = member_cys_pct_q(cys_u8, max_l);
        if min_cys_pct_q > 0 {
            compiled.push(CompiledBiophysPredicate::from_min_quantized_u8(
                BiophysicsMetric::CysPct,
                min_cys_pct_q,
            ));
        }
    }
    if bounds.min_aromatic > 0 {
        let min_arom_pct = (f32::from(bounds.min_aromatic) * 100.0) / max_l_f32;
        let q = quantize_u8_sign_preserving(min_arom_pct, 2.0, 200);
        compiled.push(CompiledBiophysPredicate::from_min_quantized_u8(
            BiophysicsMetric::AromaticPct,
            q,
        ));
    }
    if bounds.min_charged_dekr > 0 {
        let min_fcr = f32::from(bounds.min_charged_dekr) / max_l_f32;
        let q = quantize_u8_sign_preserving(min_fcr, 200.0, 200);
        compiled.push(CompiledBiophysPredicate::from_min_quantized_u8(
            BiophysicsMetric::FractionChargedResidues,
            q,
        ));
    }
    if bounds.min_aliphatic > 0 {
        let min_ai = (f32::from(bounds.min_aliphatic) * 100.0) / max_l_f32;
        let q = quantize_u8_sign_preserving(min_ai, 0.5, 195);
        compiled.push(CompiledBiophysPredicate::from_min_quantized_u8(
            BiophysicsMetric::AliphaticIndex,
            q,
        ));
    }
    if bounds.min_trp_tyr > 0 || bounds.min_cys >= 2 {
        let min_ext =
            f32::from(bounds.min_trp_tyr) * 1_490.0 + f32::from(bounds.min_cys / 2) * 125.0;
        let max_mw = max_l_f32 * 186.213 + 18.015_24;
        let q = quantize_u8_sign_preserving(min_ext / max_mw, 50.0, 255);
        compiled.push(CompiledBiophysPredicate::from_min_quantized_u8(
            BiophysicsMetric::Uv280Extinction,
            q,
        ));
    }
    if bounds.min_distinct_canon_classes >= 2 {
        compiled.push(CompiledBiophysPredicate::from_min_quantized_u8(
            BiophysicsMetric::ShannonEntropyBits,
            1,
        ));
    }
}

fn longest_idr_sentinel_status(np: &NumericPredicate<u16>) -> (bool, bool) {
    match np {
        NumericPredicate::Compare { op, val } => match op {
            CompOp::Eq => (*val >= 255, false),
            CompOp::Ne => (true, *val < 255),
            CompOp::Lt => (*val > 255, false),
            CompOp::Le => (*val >= 255, *val == u16::MAX),
            CompOp::Gt => (*val < u16::MAX, *val < 255),
            CompOp::Ge => (true, *val <= 255),
        },
        NumericPredicate::Between {
            min,
            max,
            polarity: PredicatePolarity::Positive,
        } => (*min <= *max && *max >= 255, *min <= 255 && *max == u16::MAX),
        NumericPredicate::Between {
            min,
            max,
            polarity: PredicatePolarity::Negated,
        } => (
            !(*min <= 255 && *max == u16::MAX),
            *min > *max || *max < 255,
        ),
        NumericPredicate::InSet {
            values,
            polarity: PredicatePolarity::Positive,
        } => (values.iter().any(|&v| v >= 255), false),
        NumericPredicate::InSet {
            values,
            polarity: PredicatePolarity::Negated,
        } => (true, values.iter().all(|&v| v < 255)),
    }
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum CorrelationGroup {
    LengthMass = 0,
    HydrophobicityTm = 1,
    Electrostatics = 2,
    DisorderProline = 3,
    AromaticExtinction = 4,
    Sulfur = 5,
}

const _: () = assert!(core::mem::size_of::<Option<CorrelationGroup>>() == 1);

impl CorrelationGroup {
    const COUNT: usize = 6;

    const fn of_metric(metric: BiophysicsMetric) -> Self {
        match metric {
            BiophysicsMetric::MolecularWeightDa => Self::LengthMass,
            BiophysicsMetric::Gravy
            | BiophysicsMetric::MaxHydropathyWindow19
            | BiophysicsMetric::AliphaticIndex
            | BiophysicsMetric::Topology => Self::HydrophobicityTm,
            BiophysicsMetric::IsoelectricPoint
            | BiophysicsMetric::NetChargePh74
            | BiophysicsMetric::FractionChargedResidues => Self::Electrostatics,
            BiophysicsMetric::LongestIdr
            | BiophysicsMetric::ProCount
            | BiophysicsMetric::ProPct
            | BiophysicsMetric::ShannonEntropyBits => Self::DisorderProline,
            BiophysicsMetric::TrpTyrCount
            | BiophysicsMetric::AromaticPct
            | BiophysicsMetric::Uv280Extinction => Self::AromaticExtinction,
            BiophysicsMetric::CysCount | BiophysicsMetric::CysPct => Self::Sulfur,
        }
    }
}

fn tier0_cardinality_hint(expr: &FilterExpr) -> u64 {
    let FilterExpr::Pred(pred) = expr else {
        return u64::MAX / 2;
    };
    match pred {
        FieldPredicate::SeqId(np) => match np {
            NumericPredicate::Compare { op: CompOp::Eq, .. } => 1,
            NumericPredicate::InSet { values, .. } => u64::try_from(values.len()).unwrap_or(64),
            NumericPredicate::Between { min, max, .. } => {
                u64::from(max.get().saturating_sub(min.get())).saturating_add(1)
            }
            NumericPredicate::Compare { .. } => 10_000,
        },
        FieldPredicate::ClusterId(np) => match np {
            NumericPredicate::Compare { op: CompOp::Eq, .. } => 8,
            NumericPredicate::InSet { values, .. } => {
                u64::try_from(values.len()).unwrap_or(64).saturating_mul(8)
            }
            NumericPredicate::Between { min, max, .. } => {
                u64::from(max.get().saturating_sub(min.get()))
                    .saturating_add(1)
                    .saturating_mul(8)
            }
            NumericPredicate::Compare { .. } => 50_000,
        },
        FieldPredicate::FamilyId(np) => match np {
            NumericPredicate::Compare { op: CompOp::Eq, .. } => 16,
            NumericPredicate::InSet { values, .. } => {
                u64::try_from(values.len()).unwrap_or(64).saturating_mul(16)
            }
            _ => 50_000,
        },
        FieldPredicate::TaxId(np) => match np {
            NumericPredicate::Compare { op: CompOp::Eq, .. } => 32,
            NumericPredicate::InSet { values, .. } => {
                u64::try_from(values.len()).unwrap_or(64).saturating_mul(32)
            }
            _ => 100_000,
        },
        FieldPredicate::Accession(StringMatchPredicate::Exact { .. })
        | FieldPredicate::FamilyName(StringMatchPredicate::Exact { .. }) => 16,
        FieldPredicate::Gene(_)
        | FieldPredicate::Ec(_)
        | FieldPredicate::Species(_)
        | FieldPredicate::Clade { .. } => 1_024,
        FieldPredicate::Reviewed(_)
        | FieldPredicate::Has3d(_)
        | FieldPredicate::Pe(_)
        | FieldPredicate::Tier { .. }
        | FieldPredicate::Location { .. } => 100_000,
        _ => u64::MAX / 2,
    }
}

pub(crate) fn collect_and_conjuncts<'a>(children: &'a [FilterExpr], out: &mut Vec<&'a FilterExpr>) {
    for child in children {
        if let FilterExpr::And(nested) = child {
            collect_and_conjuncts(nested, out);
        } else {
            out.push(child);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsl::optimize_filter_expr;

    fn build_plan(expr: &FilterExpr) -> FusedAndPlan<'_> {
        let mut flat = Vec::new();
        collect_and_conjuncts(core::slice::from_ref(expr), &mut flat);
        FusedAndPlan::from_flat_conjuncts(flat)
    }

    #[test]
    fn centroid_biophys_plan_elides_residual_cluster_seq_and_singleton_closures() {
        let raw =
            FilterExpr::parse("is_centroid = true AND len = 100..300 AND cys = 0 AND gravy < -0.2")
                .expect("parse filter");
        let opt = optimize_filter_expr(&raw);
        let plan = build_plan(&opt.expr);
        assert!(plan.only_centroids());
        assert_eq!(plan.cluster_bounds.min_centroid_len, 100);
        assert_eq!(plan.cluster_bounds.max_centroid_len, 300);
        let seq_bounds = plan.fused_soa_seq_len_bounds().expect("fused seq len");
        assert_eq!(seq_bounds.min(), 100);
        assert_eq!(seq_bounds.max(), 300);
        assert!(!plan.has_residual_cluster_pass1());
        assert!(!plan.has_residual_seq_dir_pass2(true));
        assert!(!plan.needs_member_deltas());
        assert!(!plan.singleton_needs_residual_pred(true));
        assert!(plan.can_match_any_singleton());
    }

    #[test]
    fn strict_inequalities_and_non_contiguous_sets_classify_discrete_bounds_exact() {
        let strict_expr =
            FilterExpr::parse("cluster_size > 50 AND centroid_len < 300").expect("parse");
        let strict_plan = build_plan(&strict_expr);
        assert_eq!(strict_plan.cluster_bounds.min_members, 51);
        assert_eq!(strict_plan.cluster_bounds.max_centroid_len, 299);
        assert!(!strict_plan.has_residual_cluster_pass1());
        assert!(!strict_plan.can_match_any_singleton());

        let inset_expr = FilterExpr::parse("cluster_size IN (1, 50)").expect("parse");
        let inset_plan = build_plan(&inset_expr);
        assert!(inset_plan.has_residual_cluster_pass1());
        assert!(inset_plan.singleton_needs_residual_pred(true));
    }

    #[test]
    fn disjoint_centroid_and_member_len_rejects_singletons_without_contradicting_multi_clusters() {
        let expr =
            FilterExpr::parse("centroid_len <= 100 AND len >= 200 AND cys = 0").expect("parse");
        let plan = build_plan(&expr);
        assert!(!plan.is_contradictory());
        assert!(!plan.can_match_any_singleton());
    }

    #[test]
    fn correlated_selectivity_damping_and_tier0_cardinality_hint() {
        let stats = pvault_core::column_stats::VaultColumnStats::default();
        let single_expr = FilterExpr::parse("gravy >= 0.5").expect("parse");
        let multi_corr_expr =
            FilterExpr::parse("gravy >= 0.5 AND max_hydro_19 >= 1.5 AND aromatic_pct >= 10")
                .expect("parse");
        let p1 = build_plan(&single_expr);
        let p3 = build_plan(&multi_corr_expr);
        let s1 = p1.est_fused_1d_survival_permille(&stats).unwrap_or(1000);
        let s3 = p3.est_fused_1d_survival_permille(&stats).unwrap_or(1000);
        assert!(s3 <= s1, "monotonicity: {s3} <= {s1}");
        assert!(s3 <= 1000);

        let mixed =
            FilterExpr::parse("tax_id IN (9606, 10090) AND motif = 'C-x(2)-C' AND seq_id = 42")
                .expect("parse");
        let opt = optimize_filter_expr(&mixed);
        let mixed_plan = build_plan(&opt.expr);
        // Tier-0 exact seq_id must sort ahead of tax_id IN (...) and motif
        assert!(
            matches!(
                mixed_plan.tier0_exprs.first(),
                Some(FilterExpr::Pred(FieldPredicate::SeqId(_)))
            ),
            "expected seq_id first in tier0_exprs, got {:?}",
            mixed_plan.tier0_exprs
        );
    }
}
