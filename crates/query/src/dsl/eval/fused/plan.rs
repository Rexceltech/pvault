//! Cost-based conjunction planner and predicate classification (`pvault_query::dsl::eval::fused::plan`).

use crate::prosite::{MotifCompositionBounds, PrositePattern, PrositeQueryExt};
use pvault_core::biophysics::{
    BiophysicsMetric, CompiledBiophysPredicate, Q74_C_TERM, Q74_N_TERM, TerminalMetricKind,
    TerminusKind, TopologyComponentMask, member_cys_pct_q, quantize_u8_sign_preserving,
};
use pvault_core::column_stats::{CardinalityEstimate, VaultColumnStats, VaultShapePriors};
use pvault_core::types::{
    ClusterId, FamilyId, Percentage, ProteinExistence, RawClusterMeta, RawSeqEntry, SeqId,
    SeqLenInterval, TaxId,
};
use pvault_storage::format::PinnedIndexView;
use pvault_storage::metadata::{FamilyMappingMode, MetadataIndex};

use crate::dsl::ast::{
    CompOp, DiscreteBounds, EvalCostTier, FieldPredicate, FilterExpr, NumericPredicate,
    PredicatePolarity, StringMatchPredicate, TerminalWindowPredicate,
};
use crate::reader::{ClusterMetaBounds, MemberSimilarityBounds, TerminiScanFilter};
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
            | FieldPredicate::Location { .. }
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
            })
            | FieldPredicate::Ec(StringMatchPredicate::Exact {
                polarity: PredicatePolarity::Positive,
                ..
            })
            | FieldPredicate::Gene(StringMatchPredicate::Exact {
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

/// Coarse cost band for Pass-0 Tier-0 predicate ordering (`INV-TIER0-DIR-CARDINALITY-O1`).
///
/// Unifies `PrecomputedBitmapOrId` and `SingleKeyDictLookup` into `IndexedLookup` so sharp
/// dictionary lookups (`ec`, `gene`, `family`, `tax_id`, `location`) sort ahead of broad
/// `reviewed` / `pe` bitmaps by `cardinality_hint`, while `ExactZero` short-circuits Pass 0 first.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Tier0CostBand {
    ExactZero = 0,
    IndexedLookup = 1,
    BoundedRangeUnion = 2,
    DictionaryLinearScan = 3,
    AccessionArenaScan = 4,
    HeaderPageColdScan = 5,
}

const _: () = assert!(core::mem::size_of::<Option<Tier0CostBand>>() == 1);

impl Tier0CostBand {
    #[inline]
    #[must_use]
    pub(crate) const fn from_sub_cost(sub_cost: Tier0SubCost, is_exact_zero: bool) -> Self {
        if is_exact_zero {
            return Self::ExactZero;
        }
        match sub_cost {
            Tier0SubCost::PrecomputedBitmapOrId | Tier0SubCost::SingleKeyDictLookup => {
                Self::IndexedLookup
            }
            Tier0SubCost::BoundedRangeUnion => Self::BoundedRangeUnion,
            Tier0SubCost::DictionaryLinearScan => Self::DictionaryLinearScan,
            Tier0SubCost::AccessionArenaScan => Self::AccessionArenaScan,
            Tier0SubCost::HeaderPageColdScan => Self::HeaderPageColdScan,
        }
    }
}

/// Read-only zero-arena-fault directory advisor for Tier-0 sequence cardinality estimation
/// (`INV-TIER0-DIR-CARDINALITY-O1`, `INV-EXPLAIN-ZERO-SCAN`).
#[derive(Copy, Clone)]
pub(crate) struct Tier0IndexAdvisor<'a> {
    pub(crate) index_view: &'a PinnedIndexView<'a>,
    pub(crate) meta_idx: &'a MetadataIndex,
    pub(crate) priors: VaultShapePriors,
    pub(crate) universe_seqs: u64,
    pub(crate) p3d_acc_matches: Option<CardinalityEstimate>,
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
    pub(crate) termini_filter: TerminiScanFilter,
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
        Self::from_flat_conjuncts_with_context(flat, None, None)
    }

    /// Partitions `flat` into the 5-pass plan using both `VaultColumnStats` and `Tier0IndexAdvisor`
    /// (`INV-TIER0-DIR-CARDINALITY-O1`, `INV-HIST-PRED-ORDER-2`, `INV-TERMINUS-PREDICATE-GUARD-1`).
    pub(crate) fn from_flat_conjuncts_with_context(
        flat: Vec<&'a FilterExpr>,
        stats: Option<&VaultColumnStats>,
        tier0_advisor: Option<Tier0IndexAdvisor<'_>>,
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
            termini_filter: TerminiScanFilter::FULL,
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

        let total_seqs = tier0_advisor.map(|adv| adv.priors.num_seqs);
        plan.finalize_cluster_and_len_bounds(stats, total_seqs);
        plan.finalize_biophys_and_tier0_order(stats, tier0_advisor);
        plan
    }

    fn finalize_biophys_and_tier0_order(
        &mut self,
        stats: Option<&VaultColumnStats>,
        tier0_advisor: Option<Tier0IndexAdvisor<'_>>,
    ) {
        if self.tier0_exprs.len() > 1 {
            self.tier0_exprs
                .sort_by_cached_key(|e| tier0_sort_key(e, tier0_advisor));
        }
        if self.deferred_cold_desc_exprs.len() > 1 {
            self.deferred_cold_desc_exprs
                .sort_by_cached_key(|e| tier0_sort_key(e, tier0_advisor));
        }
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
                || !self.compiled_exact_biophys.is_empty()
                || self.termini_filter.is_active())
        {
            let mut moved = core::mem::take(&mut self.tier0_exprs);
            moved.append(&mut self.deferred_post_1d_exprs);
            self.deferred_post_1d_exprs = moved;
        }
        self.p3d_preds.sort_by_key(|p| p.p3d_eval_priority());
    }

    fn finalize_cluster_and_len_bounds(
        &mut self,
        stats: Option<&VaultColumnStats>,
        total_seqs: Option<u64>,
    ) {
        let mut bounds = ClusterMetaBounds::FULL;
        let mut has_residual = !self.conserved_pct_preds.is_empty();
        let mut contradictory = self.termini_filter.is_empty();
        if !contradictory
            && let (Some(st), Some(n)) = (stats, total_seqs)
            && n > 0
        {
            if self.termini_filter.is_impossible_for_vault(st, n) {
                contradictory = true;
            } else {
                self.termini_filter = self.termini_filter.simplify_with_vault_stats(st, n);
            }
        }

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
                self.push_has_signal_peptide_predicate(*want);
            }
            FieldPredicate::HasIntactNTerm(want) => {
                self.termini_filter = self.termini_filter.require_n_intact(*want);
            }
            FieldPredicate::HasIntactCTerm(want) => {
                self.termini_filter = self.termini_filter.require_c_intact(*want);
            }
            FieldPredicate::CoiledCoils(np) => {
                self.push_coiled_coils_predicate(np);
            }
            FieldPredicate::LongestIdr(np) => {
                self.push_longest_idr_predicate(np);
            }
            FieldPredicate::TerminalBiophysics(tp) => {
                match tp.terminus {
                    TerminusKind::NTerm => {
                        self.termini_filter = self.termini_filter.require_n_intact(true);
                    }
                    TerminusKind::CTerm => {
                        self.termini_filter = self.termini_filter.require_c_intact(true);
                    }
                }
                self.terminal_biophys_preds.push(tp);
            }
            FieldPredicate::PrositeMotif {
                pattern, polarity, ..
            } => {
                self.push_prosite_motif_predicate(pattern, *polarity);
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

    fn push_has_signal_peptide_predicate(&mut self, want: bool) {
        self.topology_mask
            .get_or_insert(TopologyComponentMask::ALL)
            .sp_mask2 &= if want { 0b10 } else { 0b01 };
        if want {
            self.termini_filter = self.termini_filter.require_n_intact(true);
            if let Some(iv) = SeqLenInterval::try_new(35, u16::MAX) {
                self.hoisted_len_bounds.push(iv);
            }
        }
    }

    fn push_prosite_motif_predicate(
        &mut self,
        pattern: &'a PrositePattern,
        polarity: PredicatePolarity,
    ) {
        if matches!(polarity, PredicatePolarity::Positive) {
            let (req_n, req_c) = pattern.required_termini_for_any_branch();
            if req_n {
                self.termini_filter = self.termini_filter.require_n_intact(true);
            }
            if req_c {
                self.termini_filter = self.termini_filter.require_c_intact(true);
            }
            let cb = pattern.composition_bounds();
            let max_l = cb.max_len.unwrap_or(u16::MAX);
            if (cb.min_len > 1 || cb.max_len.is_some())
                && let Some(iv) = SeqLenInterval::try_new(cb.min_len, max_l)
            {
                self.hoisted_len_bounds.push(iv);
            }
        }
        self.exact_motif_preds.push((pattern, polarity));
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
            && !self.termini_filter.is_active()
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
            && !self.termini_filter.is_active()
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

    /// Returns `true` iff this conjunction has intermediate 1D work (`Pass 1`, `Pass 2`,
    /// fused `SoaBiophysView` / terminus bit-planes, or `deferred_post_1d_exprs`) executing between Pass 0 and Pass 3B `.p3d`.
    #[inline]
    pub(crate) const fn has_pre_p3d_1d_work(&self) -> bool {
        self.has_pass1_or_pass2()
            || !self.compiled_exact_biophys.is_empty()
            || self.termini_filter.is_active()
            || !self.deferred_post_1d_exprs.is_empty()
    }

    /// Returns `true` iff `run_fused_pass3_remaining` will execute any post-Pass-2 operators
    /// (`deferred_post_1d_exprs`, deferred `.p3d`, `deferred_cold_desc_exprs`, or Pass 3A exact/constellation scans).
    #[inline]
    pub(crate) const fn has_pass3_remaining_work(
        &self,
        hoisted_p3d: bool,
        fuse_exact_biophys: bool,
    ) -> bool {
        !self.deferred_post_1d_exprs.is_empty()
            || (!hoisted_p3d && !self.p3d_preds.is_empty())
            || !self.tier3b_other_exprs.is_empty()
            || !self.deferred_cold_desc_exprs.is_empty()
            || (!fuse_exact_biophys
                && (!self.compiled_exact_biophys.is_empty() || self.termini_filter.is_active()))
            || !self.exact_motif_preds.is_empty()
            || !self.terminal_biophys_preds.is_empty()
            || !self.tm_helices_preds.is_empty()
            || !self.coiled_coils_preds.is_empty()
            || !self.longest_idr_preds.is_empty()
            || !self.tier3a_other_exprs.is_empty()
            || !self.constellation_preds.is_empty()
    }

    /// Estimates `64B` cache-line touches (`c_1d(n)`) for pre-`.p3d` 1D passes scanning `cand_seqs`
    /// out of `parent_num_seqs` (`INV-P3D-BIDIRECTIONAL-CROSSOVER`).
    #[inline]
    #[must_use]
    pub(crate) fn active_1d_cache_lines(&self, cand_seqs: u64, parent_num_seqs: u64) -> u64 {
        if cand_seqs == 0 || !self.has_pre_p3d_1d_work() {
            return 0;
        }
        let pass1 = u64::from(self.has_cluster_pass1() || !self.tier1_other_exprs.is_empty());
        let pass2 = u64::from(self.has_seq_dir_pass2() || !self.tier2_other_exprs.is_empty());
        let termini = u64::from(self.termini_filter.is_active());
        let soa = u64::try_from(self.compiled_exact_biophys.len().min(4)).unwrap_or(4);
        let post = u64::try_from(self.deferred_post_1d_exprs.len().min(4)).unwrap_or(4);
        let active_arrays = (pass1 + pass2 + termini + soa + post).max(1);
        let bytes_per_seq = pass1
            + pass2 * 4
            + termini
            + u64::try_from(self.compiled_exact_biophys.len().min(8)).unwrap_or(8)
            + post * 2;
        let full_scan_cap = parent_num_seqs
            .max(cand_seqs)
            .saturating_mul(bytes_per_seq.max(1))
            .div_ceil(64);
        cand_seqs.saturating_mul(active_arrays).min(full_scan_cap)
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
        (!self.compiled_exact_biophys.is_empty() || self.termini_filter.is_active())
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
        self.termini_filter.is_empty()
            || matches!(self.role_filter, Some(CentroidRoleFilter::Contradictory))
            || matches!(
                self.cluster_bounds_status,
                ClusterBoundsStatus::Contradictory
            )
    }

    /// Estimates the fraction (permille, `0..=1000`) of sequences surviving the fused 1D passes
    /// (`Pass 1 ClusterDir` + `Pass 2 SeqDir` + `SoaBiophysView` + terminus bit-planes) using
    /// `VaultShapePriors` and correlated-column exponential backoff damping (`INV-HIST-CORRELATED-DAMPING`).
    /// Returns `None` when the plan has no fused 1D scan predicates.
    ///
    /// Used strictly for execution scheduling; never for result approximation.
    #[must_use]
    pub(crate) fn est_fused_1d_survival_permille(&self, stats: &VaultColumnStats) -> Option<u16> {
        self.est_fused_1d_survival_permille_with_priors(stats, VaultShapePriors::default())
    }

    /// Estimates the fraction (permille, `0..=1000`) of sequences surviving Pass-1, Pass-2, and
    /// fused `SoaBiophysView` 1D predicates weighted by Section-0 `priors`.
    #[must_use]
    pub(crate) fn est_fused_1d_survival_permille_with_priors(
        &self,
        stats: &VaultColumnStats,
        priors: VaultShapePriors,
    ) -> Option<u16> {
        if self.is_contradictory() {
            return Some(0);
        }
        let len_bounds = self.fused_soa_seq_len_bounds();
        let has_any_1d = !self.compiled_exact_biophys.is_empty()
            || len_bounds.is_some()
            || self.termini_filter.is_active()
            || self.role_filter.is_some()
            || !self.cluster_size_preds.is_empty()
            || !self.centroid_len_preds.is_empty()
            || !self.seq_len_preds.is_empty()
            || !self.pct_id_preds.is_empty()
            || !self.cov_preds.is_empty();
        if !has_any_1d {
            return None;
        }

        let mut groups: [Vec<u16>; CorrelationGroup::COUNT] = Default::default();
        if let Some(iv) = len_bounds {
            groups[CorrelationGroup::LengthMass as usize]
                .push(stats.estimate_seq_len_survival_permille(iv));
        } else {
            for np in &self.seq_len_preds {
                groups[CorrelationGroup::LengthMass as usize].push(
                    stats.estimate_seq_len_pred_survival_permille(|lo, hi| {
                        numeric_pred_matches_u16_interval(np, lo, hi)
                    }),
                );
            }
        }
        for np in &self.centroid_len_preds {
            groups[CorrelationGroup::LengthMass as usize].push(
                stats.estimate_seq_len_pred_survival_permille(|lo, hi| {
                    numeric_pred_matches_u16_interval(np, lo, hi)
                }),
            );
        }
        self.push_cluster_structure_survival_groups(
            stats,
            priors,
            &mut groups[CorrelationGroup::ClusterStructure as usize],
        );
        for cp in &self.compiled_exact_biophys {
            let g = CorrelationGroup::of_metric(cp.metric()) as usize;
            groups[g].push(cp.est_survival_permille(Some(stats)));
        }
        let (req_n, req_c) = self.termini_filter.as_reqs();
        if let Some(want_n) = req_n {
            groups[CorrelationGroup::Termini as usize]
                .push(stats.estimate_intact_n_term_survival_permille(want_n));
        }
        if let Some(want_c) = req_c {
            groups[CorrelationGroup::Termini as usize]
                .push(stats.estimate_intact_c_term_survival_permille(want_c));
        }

        Some(combine_damped_correlation_groups(&mut groups))
    }

    fn push_cluster_structure_survival_groups(
        &self,
        stats: &VaultColumnStats,
        priors: VaultShapePriors,
        out: &mut Vec<u16>,
    ) {
        if let Some(role) = self.role_filter {
            let role_pm = match role {
                CentroidRoleFilter::CentroidOnly => {
                    VaultColumnStats::estimate_is_centroid_survival_permille(priors, true)
                }
                CentroidRoleFilter::DeltaMemberOnly => {
                    VaultColumnStats::estimate_is_centroid_survival_permille(priors, false)
                }
                CentroidRoleFilter::Contradictory => 0,
            };
            out.push(role_pm);
        }
        for np in &self.cluster_size_preds {
            out.push(
                stats.estimate_cluster_size_survival_permille(priors, |lo, hi| {
                    numeric_pred_matches_u32_interval(np, lo, hi)
                }),
            );
        }
        for np in &self.pct_id_preds {
            out.push(stats.estimate_pct_id_survival_permille(priors, |p| {
                Percentage::new(p).is_some_and(|pct| np.matches_ord(pct))
            }));
        }
        for np in &self.cov_preds {
            out.push(stats.estimate_cov_survival_permille(priors, |p| {
                Percentage::new(p).is_some_and(|pct| np.matches_ord(pct))
            }));
        }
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

pub(crate) fn compile_biophys_and_motif_bounds_with_len(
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

fn combine_damped_correlation_groups(groups: &mut [Vec<u16>; CorrelationGroup::COUNT]) -> u16 {
    let mut overall_survival = 1.0_f64;
    for group in groups {
        if group.is_empty() {
            continue;
        }
        group.sort_unstable();
        if group[0] == 0 {
            return 0;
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
    let scaled = (overall_survival * 1000.0).round().clamp(1.0, 1000.0);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "scaled is rounded and clamped to finite [1.0, 1000.0] before u16 cast"
    )]
    let out = scaled as u16;
    out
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
    ClusterStructure = 6,
    Termini = 7,
}

const _: () = assert!(core::mem::size_of::<Option<CorrelationGroup>>() == 1);

impl CorrelationGroup {
    const COUNT: usize = 8;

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

pub(crate) fn numeric_pred_matches_u16_interval(
    np: &NumericPredicate<u16>,
    lo: u16,
    hi: u16,
) -> bool {
    if lo > hi {
        return false;
    }
    match np {
        NumericPredicate::Compare { op, val } => match op {
            CompOp::Eq => *val >= lo && *val <= hi,
            CompOp::Ne => lo < hi || lo != *val,
            CompOp::Lt => lo < *val,
            CompOp::Le => lo <= *val,
            CompOp::Gt => hi > *val,
            CompOp::Ge => hi >= *val,
        },
        NumericPredicate::Between {
            min,
            max,
            polarity: PredicatePolarity::Positive,
        } => *min <= *max && lo <= *max && hi >= *min,
        NumericPredicate::Between {
            min,
            max,
            polarity: PredicatePolarity::Negated,
        } => *min > *max || lo < *min || hi > *max,
        NumericPredicate::InSet {
            values,
            polarity: PredicatePolarity::Positive,
        } => values.iter().any(|&v| v >= lo && v <= hi),
        NumericPredicate::InSet {
            values,
            polarity: PredicatePolarity::Negated,
        } => {
            let span = u32::from(hi) - u32::from(lo) + 1;
            if span > u32::try_from(values.len()).unwrap_or(u32::MAX) {
                return true;
            }
            (lo..=hi).any(|v| !values.contains(&v))
        }
    }
}

pub(crate) fn numeric_pred_matches_u32_interval(
    np: &NumericPredicate<u32>,
    lo: u32,
    hi: u32,
) -> bool {
    if lo > hi {
        return false;
    }
    match np {
        NumericPredicate::Compare { op, val } => match op {
            CompOp::Eq => *val >= lo && *val <= hi,
            CompOp::Ne => lo < hi || lo != *val,
            CompOp::Lt => lo < *val,
            CompOp::Le => lo <= *val,
            CompOp::Gt => hi > *val,
            CompOp::Ge => hi >= *val,
        },
        NumericPredicate::Between {
            min,
            max,
            polarity: PredicatePolarity::Positive,
        } => *min <= *max && lo <= *max && hi >= *min,
        NumericPredicate::Between {
            min,
            max,
            polarity: PredicatePolarity::Negated,
        } => *min > *max || lo < *min || hi > *max,
        NumericPredicate::InSet {
            values,
            polarity: PredicatePolarity::Positive,
        } => values.iter().any(|&v| v >= lo && v <= hi),
        NumericPredicate::InSet {
            values,
            polarity: PredicatePolarity::Negated,
        } => {
            let span = u64::from(hi) - u64::from(lo) + 1;
            if span > u64::try_from(values.len()).unwrap_or(u64::MAX) {
                return true;
            }
            (lo..=hi).any(|v| !values.contains(&v))
        }
    }
}

impl Tier0IndexAdvisor<'_> {
    #[inline]
    fn mean_cluster_size(&self) -> u64 {
        if self.priors.num_seqs == 0 {
            return 1;
        }
        self.priors
            .num_seqs
            .div_ceil(self.priors.num_clusters.max(1))
            .max(1)
    }

    #[inline]
    fn scale_parent_est(&self, est: CardinalityEstimate) -> CardinalityEstimate {
        est.scale_to_universe(self.universe_seqs, self.priors.num_seqs)
    }

    #[inline]
    fn exact_cluster_member_count(&self, raw_cid: u32) -> u64 {
        ClusterId::new(raw_cid)
            .and_then(|cid| self.index_view.cluster_meta(cid))
            .map_or(0, |m| u64::from(m.member_count))
    }

    fn estimate_seq_id_np(&self, np: &NumericPredicate<SeqId>) -> CardinalityEstimate {
        let n = self.priors.num_seqs;
        if n == 0 {
            return CardinalityEstimate::exact(0);
        }
        let max_valid = n - 1;
        let raw = match np {
            NumericPredicate::Compare { op, val } => {
                let v = u64::from(val.get());
                match op {
                    CompOp::Eq => CardinalityEstimate::exact(u64::from(v <= max_valid)),
                    CompOp::Ne => {
                        CardinalityEstimate::exact(n.saturating_sub(u64::from(v <= max_valid)))
                    }
                    CompOp::Lt => CardinalityEstimate::exact(v.min(n)),
                    CompOp::Le => CardinalityEstimate::exact(v.saturating_add(1).min(n)),
                    CompOp::Gt => CardinalityEstimate::exact(max_valid.saturating_sub(v)),
                    CompOp::Ge => CardinalityEstimate::exact(n.saturating_sub(v)),
                }
            }
            NumericPredicate::Between { min, max, polarity } => {
                let pos = if min > max || u64::from(min.get()) > max_valid {
                    0
                } else {
                    u64::from(max.get()).min(max_valid) - u64::from(min.get()) + 1
                };
                let est = CardinalityEstimate::exact(pos);
                match polarity {
                    PredicatePolarity::Positive => est,
                    PredicatePolarity::Negated => est.complement(n),
                }
            }
            NumericPredicate::InSet { values, polarity } => {
                let mut uniq: Vec<u32> = values
                    .iter()
                    .map(|s| s.get())
                    .filter(|&v| u64::from(v) <= max_valid)
                    .collect();
                uniq.sort_unstable();
                uniq.dedup();
                let est = CardinalityEstimate::exact(uniq.len() as u64);
                match polarity {
                    PredicatePolarity::Positive => est,
                    PredicatePolarity::Negated => est.complement(n),
                }
            }
        };
        self.scale_parent_est(raw)
    }

    fn estimate_cluster_id_np(&self, np: &NumericPredicate<ClusterId>) -> CardinalityEstimate {
        let n = self.priors.num_seqs;
        let raw = match np {
            NumericPredicate::Compare {
                op: CompOp::Eq,
                val,
            } => CardinalityEstimate::exact(self.exact_cluster_member_count(val.get())),
            NumericPredicate::Compare {
                op: CompOp::Ne,
                val,
            } => {
                CardinalityEstimate::exact(self.exact_cluster_member_count(val.get())).complement(n)
            }
            NumericPredicate::InSet { values, polarity } => {
                let mut uniq: Vec<u32> = values.iter().map(|c| c.get()).collect();
                uniq.sort_unstable();
                uniq.dedup();
                let sum: u64 = uniq
                    .into_iter()
                    .map(|cid| self.exact_cluster_member_count(cid))
                    .sum();
                let est = CardinalityEstimate::exact(sum.min(n));
                match polarity {
                    PredicatePolarity::Positive => est,
                    PredicatePolarity::Negated => est.complement(n),
                }
            }
            NumericPredicate::Between { min, max, polarity } => {
                let (lo, hi) = (min.get(), max.get());
                let est = if lo > hi || u64::from(lo) >= self.priors.num_clusters {
                    CardinalityEstimate::exact(0)
                } else if hi.saturating_sub(lo) <= 64 {
                    let sum: u64 = (lo..=hi)
                        .map(|cid| self.exact_cluster_member_count(cid))
                        .sum();
                    CardinalityEstimate::exact(sum.min(n))
                } else {
                    let clamped_hi = u64::from(hi).min(self.priors.num_clusters.saturating_sub(1));
                    let cnt = clamped_hi.saturating_sub(u64::from(lo)).saturating_add(1);
                    CardinalityEstimate::heuristic(
                        cnt.saturating_mul(self.mean_cluster_size()).min(n),
                    )
                };
                match polarity {
                    PredicatePolarity::Positive => est,
                    PredicatePolarity::Negated => est.complement(n),
                }
            }
            NumericPredicate::Compare { .. } => {
                CardinalityEstimate::heuristic((n / 2).max(u64::from(n > 0)))
            }
        };
        self.scale_parent_est(raw)
    }

    fn single_family_id_cardinality(&self, raw_fid: u32) -> CardinalityEstimate {
        match self.meta_idx.family_mapping_mode() {
            FamilyMappingMode::ExplicitFamilyNames | FamilyMappingMode::IdentityClusterCentroid => {
                CardinalityEstimate::exact(self.exact_cluster_member_count(raw_fid))
            }
            FamilyMappingMode::GeneralDisjointBitmaps => {
                let Some(fid) = FamilyId::new(raw_fid) else {
                    return CardinalityEstimate::exact(0);
                };
                self.meta_idx.family_bitmap_cardinality_estimate(fid)
            }
        }
    }

    fn estimate_family_id_np(&self, np: &NumericPredicate<u32>) -> CardinalityEstimate {
        let n = self.priors.num_seqs;
        let raw = match np {
            NumericPredicate::Compare {
                op: CompOp::Eq,
                val,
            } => self.single_family_id_cardinality(*val),
            NumericPredicate::Compare {
                op: CompOp::Ne,
                val,
            } => self.single_family_id_cardinality(*val).complement(n),
            NumericPredicate::InSet { values, polarity } => {
                let mut uniq = values.clone();
                uniq.sort_unstable();
                uniq.dedup();
                let mut sum = 0u64;
                let mut all_exact = true;
                for fid in uniq {
                    let est = self.single_family_id_cardinality(fid);
                    sum = sum.saturating_add(est.count);
                    all_exact &= est.is_exact;
                }
                let pos = if all_exact {
                    CardinalityEstimate::exact(sum.min(n))
                } else {
                    CardinalityEstimate::heuristic(sum.min(n))
                };
                match polarity {
                    PredicatePolarity::Positive => pos,
                    PredicatePolarity::Negated => pos.complement(n),
                }
            }
            _ => CardinalityEstimate::heuristic((n / 2).max(u64::from(n > 0))),
        };
        self.scale_parent_est(raw)
    }

    fn estimate_family_name_sp(&self, sp: &StringMatchPredicate) -> CardinalityEstimate {
        let n = self.priors.num_seqs;
        if self.meta_idx.family_mapping_mode() == FamilyMappingMode::IdentityClusterCentroid {
            let (count_keys, polarity) = match sp {
                StringMatchPredicate::Exact { polarity, .. } => (1u64, *polarity),
                StringMatchPredicate::InSet { values, polarity } => {
                    if values.is_empty() {
                        return match polarity {
                            PredicatePolarity::Positive => CardinalityEstimate::exact(0),
                            PredicatePolarity::Negated => {
                                CardinalityEstimate::exact(self.universe_seqs)
                            }
                        };
                    }
                    (values.len() as u64, *polarity)
                }
                StringMatchPredicate::Prefix { polarity, .. }
                | StringMatchPredicate::Contains { polarity, .. } => (16u64, *polarity),
            };
            let pos = CardinalityEstimate::heuristic(
                count_keys
                    .saturating_mul(self.mean_cluster_size())
                    .max(1)
                    .min(n.max(1)),
            );
            let eff = match polarity {
                PredicatePolarity::Positive => pos,
                PredicatePolarity::Negated => pos.complement(n),
            };
            return self.scale_parent_est(eff);
        }

        let resolve_name = |name: &str| -> CardinalityEstimate {
            let fids = self.meta_idx.resolve_all_family_names(name);
            if fids.is_empty() {
                return CardinalityEstimate::exact(0);
            }
            let mut sum = 0u64;
            let mut all_exact = true;
            for fid in fids {
                let est = self.single_family_id_cardinality(fid.get());
                sum = sum.saturating_add(est.count);
                all_exact &= est.is_exact;
            }
            if all_exact {
                CardinalityEstimate::exact(sum.min(n))
            } else {
                CardinalityEstimate::heuristic(sum.min(n))
            }
        };

        let raw = match sp {
            StringMatchPredicate::Exact { pattern, polarity } => {
                let pos = resolve_name(pattern);
                match polarity {
                    PredicatePolarity::Positive => pos,
                    PredicatePolarity::Negated => pos.complement(n),
                }
            }
            StringMatchPredicate::InSet { values, polarity } => {
                let mut sum = 0u64;
                let mut all_zero_exact = true;
                for v in values {
                    let est = resolve_name(v);
                    sum = sum.saturating_add(est.count);
                    all_zero_exact &= est.is_exact_zero();
                }
                let pos = if all_zero_exact {
                    CardinalityEstimate::exact(0)
                } else {
                    CardinalityEstimate::heuristic(sum.max(1).min(n))
                };
                match polarity {
                    PredicatePolarity::Positive => pos,
                    PredicatePolarity::Negated => pos.complement(n),
                }
            }
            StringMatchPredicate::Prefix { polarity, .. }
            | StringMatchPredicate::Contains { polarity, .. } => {
                let pos = CardinalityEstimate::heuristic(
                    self.mean_cluster_size().saturating_mul(16).min(n.max(1)),
                );
                match polarity {
                    PredicatePolarity::Positive => pos,
                    PredicatePolarity::Negated => pos.complement(n),
                }
            }
        };
        self.scale_parent_est(raw)
    }

    fn estimate_tax_id_np(&self, np: &NumericPredicate<TaxId>) -> CardinalityEstimate {
        let n = self.priors.num_seqs;
        let raw = match np {
            NumericPredicate::Compare {
                op: CompOp::Eq,
                val,
            } => self.meta_idx.tax_cardinality_estimate(*val),
            NumericPredicate::Compare {
                op: CompOp::Ne,
                val,
            } => self.meta_idx.tax_cardinality_estimate(*val).complement(n),
            NumericPredicate::InSet { values, polarity } => {
                let mut uniq = values.clone();
                uniq.sort_unstable();
                uniq.dedup();
                let mut sum = 0u64;
                let mut all_exact = true;
                for tid in uniq {
                    let est = self.meta_idx.tax_cardinality_estimate(tid);
                    sum = sum.saturating_add(est.count);
                    all_exact &= est.is_exact;
                }
                let pos = if all_exact {
                    CardinalityEstimate::exact(sum.min(n))
                } else {
                    CardinalityEstimate::heuristic(sum.min(n))
                };
                match polarity {
                    PredicatePolarity::Positive => pos,
                    PredicatePolarity::Negated => pos.complement(n),
                }
            }
            _ => CardinalityEstimate::heuristic((n / 4).max(u64::from(n > 0))),
        };
        self.scale_parent_est(raw)
    }

    fn estimate_dict_string_sp(
        &self,
        sp: &StringMatchPredicate,
        lookup: impl Fn(&str) -> CardinalityEstimate,
        prefix_fallback: u64,
    ) -> CardinalityEstimate {
        let n = self.priors.num_seqs;
        let raw = match sp {
            StringMatchPredicate::Exact { pattern, polarity } => {
                let pos = lookup(pattern);
                match polarity {
                    PredicatePolarity::Positive => pos,
                    PredicatePolarity::Negated => pos.complement(n),
                }
            }
            StringMatchPredicate::InSet { values, polarity } => {
                let mut sum = 0u64;
                let mut all_zero_exact = true;
                for v in values {
                    let est = lookup(v);
                    sum = sum.saturating_add(est.count);
                    all_zero_exact &= est.is_exact_zero();
                }
                let pos = if all_zero_exact {
                    CardinalityEstimate::exact(0)
                } else {
                    CardinalityEstimate::heuristic(sum.max(1).min(n))
                };
                match polarity {
                    PredicatePolarity::Positive => pos,
                    PredicatePolarity::Negated => pos.complement(n),
                }
            }
            StringMatchPredicate::Prefix { polarity, .. }
            | StringMatchPredicate::Contains { polarity, .. } => {
                let pos = CardinalityEstimate::heuristic(prefix_fallback.min(n.max(1)));
                match polarity {
                    PredicatePolarity::Positive => pos,
                    PredicatePolarity::Negated => pos.complement(n),
                }
            }
        };
        self.scale_parent_est(raw)
    }

    fn estimate_clade_selectors(
        &self,
        selectors: &[pvault_storage::taxonomy::CladeSelector],
        polarity: PredicatePolarity,
    ) -> CardinalityEstimate {
        let n = self.priors.num_seqs;
        if selectors.is_empty() {
            return match polarity {
                PredicatePolarity::Positive => CardinalityEstimate::exact(0),
                PredicatePolarity::Negated => CardinalityEstimate::exact(self.universe_seqs),
            };
        }
        let mut sum = 0u64;
        let mut all_exact_zero = true;
        let mut single_exact = selectors.len() == 1;
        let mut any_resolved = false;
        for sel in selectors {
            if let Some(est) = self.meta_idx.clade_cardinality_estimate(sel) {
                any_resolved = true;
                sum = sum.saturating_add(est.count);
                all_exact_zero &= est.is_exact_zero();
                single_exact &= est.is_exact;
            } else {
                all_exact_zero = false;
                single_exact = false;
            }
        }
        if !any_resolved {
            return CardinalityEstimate::heuristic(
                (self.universe_seqs / 4).max(u64::from(self.universe_seqs > 0)),
            );
        }
        let pos = if all_exact_zero {
            CardinalityEstimate::exact(0)
        } else if single_exact {
            CardinalityEstimate::exact(sum.min(n))
        } else {
            CardinalityEstimate::heuristic(sum.max(1).min(n))
        };
        let eff = match polarity {
            PredicatePolarity::Positive => pos,
            PredicatePolarity::Negated => pos.complement(n),
        };
        self.scale_parent_est(eff)
    }

    fn estimate_tier0_field_pred(
        &self,
        expr: &FilterExpr,
        pred: &FieldPredicate,
    ) -> CardinalityEstimate {
        let n = self.priors.num_seqs;
        match pred {
            FieldPredicate::SeqId(np) => self.estimate_seq_id_np(np),
            FieldPredicate::ClusterId(np) => self.estimate_cluster_id_np(np),
            FieldPredicate::FamilyId(np) => self.estimate_family_id_np(np),
            FieldPredicate::FamilyName(sp) => self.estimate_family_name_sp(sp),
            FieldPredicate::TaxId(np) => self.estimate_tax_id_np(np),
            FieldPredicate::Reviewed(want) => {
                let pos = CardinalityEstimate::exact(self.meta_idx.reviewed_cardinality());
                self.scale_parent_est(if *want { pos } else { pos.complement(n) })
            }
            FieldPredicate::Pe(np) => {
                let sum: u64 = (0u8..=5)
                    .filter(|&lvl| np.matches_ord(lvl))
                    .filter_map(ProteinExistence::from_u8)
                    .map(|pe| self.meta_idx.pe_cardinality(pe))
                    .sum();
                self.scale_parent_est(CardinalityEstimate::exact(sum.min(n)))
            }
            FieldPredicate::Location {
                locations,
                polarity,
            } => {
                let mut uniq = locations.clone();
                uniq.sort_unstable_by_key(|l| l.as_usize());
                uniq.dedup();
                let sum: u64 = uniq
                    .iter()
                    .map(|&loc| self.meta_idx.location_cardinality(loc))
                    .sum();
                let pos = if uniq.len() <= 1 || sum == 0 {
                    CardinalityEstimate::exact(sum.min(n))
                } else {
                    CardinalityEstimate::heuristic(sum.min(n))
                };
                let eff = match polarity {
                    PredicatePolarity::Positive => pos,
                    PredicatePolarity::Negated => pos.complement(n),
                };
                self.scale_parent_est(eff)
            }
            FieldPredicate::Ec(sp) => self.estimate_dict_string_sp(
                sp,
                |s| self.meta_idx.ec_cardinality_estimate(s),
                1_024,
            ),
            FieldPredicate::Gene(sp) => self.estimate_dict_string_sp(
                sp,
                |s| self.meta_idx.gene_cardinality_estimate(s),
                512,
            ),
            FieldPredicate::Clade {
                selectors,
                polarity,
            } => self.estimate_clade_selectors(selectors, *polarity),
            FieldPredicate::Has3d(conf) => match self.p3d_acc_matches {
                Some(acc_est) => match conf {
                    ConformationFilter::With3dEnsemble => acc_est,
                    ConformationFilter::Without3dEnsemble => acc_est.complement(self.universe_seqs),
                },
                None => CardinalityEstimate::heuristic(
                    (self.universe_seqs / 4).max(u64::from(self.universe_seqs > 0)),
                ),
            },
            FieldPredicate::Accession(StringMatchPredicate::Exact {
                polarity: PredicatePolarity::Positive,
                ..
            }) => CardinalityEstimate::heuristic(1.min(self.universe_seqs)),
            FieldPredicate::Accession(StringMatchPredicate::InSet {
                values,
                polarity: PredicatePolarity::Positive,
            }) => {
                if values.is_empty() {
                    CardinalityEstimate::exact(0)
                } else {
                    CardinalityEstimate::heuristic((values.len() as u64).min(self.universe_seqs))
                }
            }
            _ => CardinalityEstimate::heuristic(
                static_tier0_cardinality_fallback(expr).min(self.universe_seqs.max(1)),
            ),
        }
    }

    /// Estimates sequence cardinality for a Tier-0 `FilterExpr` without faulting `MADV_RANDOM`
    /// bitmap arena pages (`INV-TIER0-DIR-CARDINALITY-O1`, `INV-EXPLAIN-ZERO-SCAN`).
    #[must_use]
    pub(crate) fn estimate_tier0_cardinality(&self, expr: &FilterExpr) -> CardinalityEstimate {
        match expr {
            FilterExpr::Empty => CardinalityEstimate::exact(0),
            FilterExpr::All => CardinalityEstimate::exact(self.universe_seqs),
            FilterExpr::Bitmap(bm) => self.scale_parent_est(CardinalityEstimate::exact(bm.len())),
            FilterExpr::Not(inner) => self
                .estimate_tier0_cardinality(inner)
                .complement(self.universe_seqs),
            FilterExpr::ClustersOf(inner) => {
                let seed = self.estimate_tier0_cardinality(inner);
                if seed.is_exact_zero() {
                    CardinalityEstimate::exact(0)
                } else {
                    CardinalityEstimate::heuristic(
                        seed.count
                            .saturating_mul(self.mean_cluster_size())
                            .max(1)
                            .min(self.universe_seqs),
                    )
                }
            }
            FilterExpr::Pred(pred) => self.estimate_tier0_field_pred(expr, pred),
            _ => CardinalityEstimate::heuristic(
                static_tier0_cardinality_fallback(expr).min(self.universe_seqs.max(1)),
            ),
        }
    }
}

#[must_use]
pub(crate) fn estimate_tier0_expr_cardinality(
    expr: &FilterExpr,
    advisor: Option<Tier0IndexAdvisor<'_>>,
) -> CardinalityEstimate {
    if let Some(adv) = advisor {
        return adv.estimate_tier0_cardinality(expr);
    }
    CardinalityEstimate::heuristic(static_tier0_cardinality_fallback(expr))
}

#[inline]
#[must_use]
pub(crate) fn tier0_sort_key(
    expr: &FilterExpr,
    advisor: Option<Tier0IndexAdvisor<'_>>,
) -> (bool, bool, Tier0CostBand, u64, Tier0SubCost) {
    let est = estimate_tier0_expr_cardinality(expr, advisor);
    let sub_cost = Tier0SubCost::of_expr(expr);
    let band = Tier0CostBand::from_sub_cost(sub_cost, est.is_exact_zero());
    (
        !est.is_exact_zero(),
        is_complement_tier0_expr(expr),
        band,
        est.count,
        sub_cost,
    )
}

fn static_tier0_cardinality_fallback(expr: &FilterExpr) -> u64 {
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
