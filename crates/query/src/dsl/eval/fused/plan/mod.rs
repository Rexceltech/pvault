//! Cost-based conjunction planner and predicate classification (`pvault_query::dsl::eval::fused::plan`).

mod advisor;
pub(crate) mod bands_and_bounds;

#[cfg(test)]
mod tests;

pub(crate) use advisor::{
    Tier0IndexAdvisor, Tier0SubCost, estimate_tier0_expr_cardinality, tier0_sort_key,
};
pub(in crate::dsl::eval::fused) use bands_and_bounds::{
    CorrelationGroup, combine_damped_correlation_groups, is_stats_populated_for_metric,
};
pub(crate) use bands_and_bounds::{
    SYNTHETIC_MOTIF_SOA_MAX_SURVIVAL_PERMILLE, TopologyBoundContext,
    compile_biophys_and_motif_bounds_with_len, is_complement_tier0_expr,
    numeric_pred_matches_u16_interval, numeric_pred_matches_u32_interval, p3d_pred_implies_has_3d,
};

use crate::prosite::PrositePattern;
use pvault_core::biophysics::{
    BiophysicsMetric, CompiledBiophysPredicate, TerminusKind, TopologyComponentMask,
    inferred_len_bounds_for_mw,
};
use pvault_core::column_stats::{VaultColumnStats, VaultShapePriors};
use pvault_core::predicates::{ChargeSentinelSide, SentinelOverlap, is_continuous_float_metric};
use pvault_core::types::{ClusterId, Percentage, RawClusterMeta, RawSeqEntry, SeqLenInterval};
use pvault_storage::format::PinnedIndexView;

use self::bands_and_bounds::{expr_contains_cold_description, longest_idr_sentinel_status};
use crate::dsl::ast::{
    CanonicalFilterField, ConformationFilter, DiscreteBounds, EvalCostTier, FieldPredicate,
    FilterExpr, FloatPrecisionPolicy, NumericPredicate, PredicatePolarity, StringMatchPredicate,
    TerminalWindowPredicate,
};
use crate::dsl::eval::sort::PVOVF1_NON_OVERFLOW_MAX_MW_DA;
use crate::reader::{ClusterMetaBounds, MemberSimilarityBounds, TerminiScanFilter};

/// Kind of saturation-sentinel predicate tracked for `PVOVF1` RAM evaluation or pre-`PVOVF1`
/// `.pvpack` fallback (`INV-OVF-MW-SENTINEL-COMPLETENESS-3`).
#[derive(Clone, Debug)]
pub(crate) enum OverflowPredKind<'a> {
    Biophys {
        metric: BiophysicsMetric,
        pred: &'a NumericPredicate<f32>,
        charge_side: ChargeSentinelSide,
    },
    TmHelices(&'a NumericPredicate<u8>),
    CoiledCoils(&'a NumericPredicate<u8>),
    LongestIdr(&'a NumericPredicate<u16>),
}

/// Sentinel-overlapping predicate entry scheduled either via `PVOVF1` (0 `.pvpack` I/O) or
/// pre-`PVOVF1` Pass 3A `.pvpack` fallback.
#[derive(Clone, Debug)]
pub(crate) struct OverflowPredEntry<'a> {
    pub(crate) kind: OverflowPredKind<'a>,
    pub(crate) overlap: SentinelOverlap,
    /// `true` iff `SoaBiophysView` evaluates this predicate inline against `PVOVF1` during
    /// Pass 1/2 (`MolecularWeightDa`, `ProPct`, `CysPct`), so no post-Pass-1/2 `PVOVF1` RAM
    /// refinement pass is needed.
    pub(crate) resolved_inline_in_soa_with_pvovf1: bool,
}

/// Closed discriminant for Pass 3A floating-point boundary refinement (`INV-DSL-FLOAT-PRECISION-1`,
/// `INV-MW-EXACT-PARITY-1`).
#[derive(Clone, Debug)]
pub(crate) enum FloatBoundaryKind {
    /// 8-bit `SoaBiophysView` continuous float or RAM-exact percentage (`CysPct`/`ProPct`) LUT masks.
    QuantizedByteLut {
        possible_lut: [u64; 4],
        definite_lut: [u64; 4],
        boundary_lut: [u64; 4],
    },
    /// Molecular weight (`mw`, `FloatPrecisionPolicy::ClusterApproxMw`): bounded per-row in RAM via
    /// sound Dalton intervals (`exact_mw_sound_interval`) and verified against exact `dto.mw_da`.
    ClusterApproxMw,
}

/// Combined per-metric boundary-refinement specification for RAM-exact percentage (`CysPct`/`ProPct`),
/// `Exact`-mode continuous quantized float columns, and `Exact`-mode `MolecularWeightDa`
/// (`INV-DSL-FLOAT-PRECISION-1`, `INV-MW-EXACT-PARITY-1`).
#[derive(Clone, Debug)]
pub(crate) struct FloatBoundarySpec<'a> {
    pub(crate) metric: BiophysicsMetric,
    pub(crate) preds: Vec<&'a NumericPredicate<f32>>,
    pub(crate) kind: FloatBoundaryKind,
}

impl FloatBoundarySpec<'_> {
    #[inline]
    pub(crate) const fn lut_contains(lut: &[u64; 4], idx: u8) -> bool {
        (lut[(idx >> 6) as usize] & (1u64 << (idx & 63))) != 0
    }
}

/// Closed sequence-length pre-gate derived strictly for `FilterFloatPrecision::Exact` `mw`
/// predicates via `inferred_len_bounds_for_mw` (`INV-MW-EXACT-NO-ZONE-PRUNE-3`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum ExactMwLenBounds {
    #[default]
    Unconstrained,
    Interval(SeqLenInterval),
    Contradictory,
}

impl ExactMwLenBounds {
    #[inline]
    pub(crate) const fn is_contradictory(self) -> bool {
        matches!(self, Self::Contradictory)
    }

    #[inline]
    pub(crate) const fn interval(self) -> Option<SeqLenInterval> {
        match self {
            Self::Interval(iv) => Some(iv),
            Self::Unconstrained | Self::Contradictory => None,
        }
    }

    #[inline]
    fn intersect_interval(self, next: Option<SeqLenInterval>) -> Self {
        let Some(iv) = next else {
            return Self::Contradictory;
        };
        match self {
            Self::Unconstrained => Self::Interval(iv),
            Self::Interval(prev) => prev
                .intersect(iv)
                .map_or(Self::Contradictory, Self::Interval),
            Self::Contradictory => Self::Contradictory,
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

/// Immutable vault-level capability flags captured once during [`FusedAndPlan`] construction.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct VaultPlanCapabilities {
    pub(crate) has_pvovf1: bool,
    pub(crate) curated_signal_peptide: bool,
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
    pub(crate) compiled_possible_biophys: Option<Vec<CompiledBiophysPredicate>>,
    pub(crate) overflow_entries: Vec<OverflowPredEntry<'a>>,
    pub(crate) float_boundary_specs: Vec<FloatBoundarySpec<'a>>,
    pub(crate) exact_mw_len_bounds: ExactMwLenBounds,
    pub(crate) vault_caps: VaultPlanCapabilities,
    pub(crate) min_tm_implied_seq_len: u16,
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

/// Cohesive `Copy` flag bundle governing remaining Pass 3 execution checks.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct Pass3ExecFlags {
    pub hoisted_p3d: bool,
    pub fuse_exact_biophys: bool,
    pub widen_floats: bool,
}

impl<'a> FusedAndPlan<'a> {
    /// Partitions `flat` into the 5-pass plan using both `VaultColumnStats` and `Tier0IndexAdvisor`
    /// (`INV-TIER0-DIR-CARDINALITY-O1`, `INV-HIST-PRED-ORDER-2`, `INV-TERMINUS-PREDICATE-GUARD-1`).
    pub(crate) fn from_flat_conjuncts_with_context(
        flat: Vec<&'a FilterExpr>,
        stats: Option<&VaultColumnStats>,
        tier0_advisor: Option<Tier0IndexAdvisor<'_>>,
    ) -> Self {
        let vault_caps = VaultPlanCapabilities {
            has_pvovf1: tier0_advisor.is_some_and(|adv| {
                adv.index_view
                    .soa_biophys()
                    .is_some_and(|soa| soa.overflow().is_some())
            }),
            curated_signal_peptide: tier0_advisor.is_none_or(|adv| {
                (adv.index_view.header().flags
                    & pvault_storage::format::VAULT_FLAG_CURATED_SIGNAL_PEPTIDE)
                    != 0
            }),
        };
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
            compiled_possible_biophys: None,
            overflow_entries: Vec::new(),
            float_boundary_specs: Vec::new(),
            exact_mw_len_bounds: ExactMwLenBounds::Unconstrained,
            vault_caps,
            min_tm_implied_seq_len: 0,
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
                FilterExpr::Not(_)
                | FilterExpr::ClustersOf(_)
                | FilterExpr::Chain(_)
                | FilterExpr::Protein(_) => match expr.max_cost_tier() {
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
                !pat.has_all_branches_syncmer_plan(),
                !pat.anchors().is_anchored(),
            )
        });
        let max_len_opt = self
            .hoisted_len_bounds
            .iter()
            .map(|iv| iv.max())
            .min()
            .filter(|&hi| hi < u16::MAX);
        let topo_ctx = TopologyBoundContext {
            user_topology_mask: self.topology_mask,
            n_term_non_intact: self.termini_filter.n_term.as_req_opt() == Some(false),
            curated_signal_peptide: self.vault_caps.curated_signal_peptide,
        };
        let mut synthetic_compiled = compile_biophys_and_motif_bounds_with_len(
            &[],
            &self.exact_motif_preds,
            &self.terminal_biophys_preds,
            max_len_opt,
            topo_ctx,
            stats,
        );
        if let Some(mask) = self.longest_idr_mask {
            synthetic_compiled.push(CompiledBiophysPredicate::from_longest_idr_mask(mask));
        }

        let mut compiled_broad =
            Vec::with_capacity(self.exact_biophys_preds.len() + synthetic_compiled.len());
        let mut compiled_possible_user = Vec::with_capacity(self.exact_biophys_preds.len());
        self.compile_user_biophys_hybrid_specs(&mut compiled_broad, &mut compiled_possible_user);

        compiled_broad.extend(synthetic_compiled.iter().cloned());
        Self::sort_compiled_biophys(&mut compiled_broad, stats);
        self.compiled_exact_biophys = compiled_broad;

        if !self.float_boundary_specs.is_empty() {
            compiled_possible_user.extend(synthetic_compiled);
            Self::sort_compiled_biophys(&mut compiled_possible_user, stats);
            self.compiled_possible_biophys = Some(compiled_possible_user);
        }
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

    fn sort_compiled_biophys(
        compiled: &mut [CompiledBiophysPredicate],
        stats: Option<&VaultColumnStats>,
    ) {
        compiled.sort_by_cached_key(|cp| {
            (
                cp.needs_seq_len(),
                cp.est_survival_permille(stats),
                cp.active_quantized_bins(),
                cp.metric().eval_priority(),
            )
        });
    }

    fn push_mw_exact_boundary_spec(&mut self, np: &'a NumericPredicate<f32>) {
        if let Some((lo_da, hi_da)) = np.positive_bounds_f32(0.0, f32::MAX) {
            let (min_l, max_l) = inferred_len_bounds_for_mw(lo_da, hi_da);
            self.exact_mw_len_bounds = self
                .exact_mw_len_bounds
                .intersect_interval(SeqLenInterval::try_new(min_l, max_l));
        }
        if let Some(existing) = self
            .float_boundary_specs
            .iter_mut()
            .find(|s| s.metric == BiophysicsMetric::MolecularWeightDa)
        {
            existing.preds.push(np);
        } else {
            self.float_boundary_specs.push(FloatBoundarySpec {
                metric: BiophysicsMetric::MolecularWeightDa,
                preds: vec![np],
                kind: FloatBoundaryKind::ClusterApproxMw,
            });
        }
    }

    fn push_quantized_byte_boundary_spec(
        &mut self,
        metric: BiophysicsMetric,
        np: &'a NumericPredicate<f32>,
        p_lut: [u64; 4],
        d_lut: [u64; 4],
    ) {
        if let Some(existing) = self
            .float_boundary_specs
            .iter_mut()
            .find(|s| s.metric == metric)
        {
            existing.preds.push(np);
            if let FloatBoundaryKind::QuantizedByteLut {
                possible_lut,
                definite_lut,
                ..
            } = &mut existing.kind
            {
                for w in 0..4 {
                    possible_lut[w] &= p_lut[w];
                    definite_lut[w] &= d_lut[w];
                }
            }
        } else {
            self.float_boundary_specs.push(FloatBoundarySpec {
                metric,
                preds: vec![np],
                kind: FloatBoundaryKind::QuantizedByteLut {
                    possible_lut: p_lut,
                    definite_lut: d_lut,
                    boundary_lut: [0; 4],
                },
            });
        }
    }

    fn compile_user_biophys_hybrid_specs(
        &mut self,
        compiled_broad: &mut Vec<CompiledBiophysPredicate>,
        compiled_possible_user: &mut Vec<CompiledBiophysPredicate>,
    ) {
        let mw_uses_cluster_approx = CanonicalFilterField::Mw
            .capabilities()
            .float_precision_policy
            == FloatPrecisionPolicy::ClusterApproxMw;

        for i in 0..self.exact_biophys_preds.len() {
            let (metric, np) = self.exact_biophys_preds[i];
            let hybrid = np.compile_biophys_hybrid(metric);
            // `CysPct` and `ProPct` are RAM-exact in BOTH `Quantized` and `Exact` modes, so always
            // widen their `SoaBiophysView` pre-scan to `possible` for `apply_ram_pct_float_spec`.
            if matches!(metric, BiophysicsMetric::CysPct | BiophysicsMetric::ProPct) {
                compiled_broad.push(hybrid.possible.clone());
            } else {
                compiled_broad.push(hybrid.quantized_with_sentinels.clone());
            }
            if metric == BiophysicsMetric::MolecularWeightDa && mw_uses_cluster_approx {
                // Exclude cluster-approximate `MwDecaIntervals` from `compiled_possible_biophys`
                // (`INV-MW-EXACT-NO-ZONE-PRUNE-3`) so Range A delta members are never pruned via
                // `cluster_mean_res_mass_q` or `zone_min_mw`/`zone_max_mw`.
                self.push_mw_exact_boundary_spec(np);
            } else {
                compiled_possible_user.push(hybrid.possible.clone());
            }

            if hybrid.sentinel_overlap != SentinelOverlap::None {
                self.overflow_entries.push(OverflowPredEntry {
                    kind: OverflowPredKind::Biophys {
                        metric,
                        pred: np,
                        charge_side: hybrid.charge_sentinel_side,
                    },
                    overlap: hybrid.sentinel_overlap,
                    resolved_inline_in_soa_with_pvovf1: matches!(
                        metric,
                        BiophysicsMetric::MolecularWeightDa
                    ),
                });
            } else if !self.vault_caps.has_pvovf1
                && matches!(metric, BiophysicsMetric::ProPct | BiophysicsMetric::CysPct)
            {
                // Pre-`PVOVF1` fallback: rows with `pro == 255` or `cys == 255` carry clamped
                // percentages and require `.pvpack` exact verification in Pass 3A.
                self.overflow_entries.push(OverflowPredEntry {
                    kind: OverflowPredKind::Biophys {
                        metric,
                        pred: np,
                        charge_side: ChargeSentinelSide::Neither,
                    },
                    overlap: SentinelOverlap::Mixed,
                    resolved_inline_in_soa_with_pvovf1: true,
                });
            }

            if is_continuous_float_metric(metric)
                && let Some(p_lut) = hybrid.possible.lut256()
            {
                self.push_quantized_byte_boundary_spec(metric, np, p_lut, hybrid.definite_lut);
            }
        }

        self.float_boundary_specs
            .retain_mut(|spec| match &mut spec.kind {
                FloatBoundaryKind::ClusterApproxMw => true,
                FloatBoundaryKind::QuantizedByteLut {
                    possible_lut,
                    definite_lut,
                    boundary_lut,
                } => {
                    let mut has_boundary = false;
                    for w in 0..4 {
                        let b = possible_lut[w] & !definite_lut[w];
                        boundary_lut[w] = b;
                        has_boundary |= b != 0;
                    }
                    has_boundary
                }
            });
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
        if self.only_centroids() && self.min_tm_implied_seq_len > 0 {
            bounds.min_centroid_len = bounds.min_centroid_len.max(self.min_tm_implied_seq_len);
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
            FieldPredicate::IsCentroid(bp) => {
                let next = CentroidRoleFilter::from_bool(bp.effective_value());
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
                if *polarity == PredicatePolarity::Positive {
                    self.has_3d_with_ensemble = true;
                }
                self.constellation_preds.push((spec.as_ref(), *polarity));
            }
            FieldPredicate::Biophysics1d { metric, pred } => {
                self.exact_biophys_preds.push((*metric, pred));
            }
            FieldPredicate::TmHelices(np) => {
                self.push_tm_helices_predicate(np);
            }
            FieldPredicate::HasSignalPeptide(bp) => {
                self.push_has_signal_peptide_predicate(bp.effective_value());
            }
            FieldPredicate::HasIntactNTerm(bp) => {
                self.termini_filter = self.termini_filter.require_n_intact(bp.effective_value());
            }
            FieldPredicate::HasIntactCTerm(bp) => {
                self.termini_filter = self.termini_filter.require_c_intact(bp.effective_value());
            }
            FieldPredicate::CoiledCoils(np) => {
                self.push_coiled_coils_predicate(np);
            }
            FieldPredicate::LongestIdr(np) => {
                self.push_longest_idr_predicate(np);
            }
            FieldPredicate::TerminalBiophysics(tp) => {
                if tp.polarity.is_positive() {
                    match tp.terminus {
                        TerminusKind::NTerm => {
                            self.termini_filter = self.termini_filter.require_n_intact(true);
                        }
                        TerminusKind::CTerm => {
                            self.termini_filter = self.termini_filter.require_c_intact(true);
                        }
                    }
                }
                self.terminal_biophys_preds.push(tp);
            }
            FieldPredicate::PrositeMotif {
                pattern, polarity, ..
            } => {
                self.push_prosite_motif_predicate(pattern, *polarity);
            }
            FieldPredicate::Has3d(cf) => match cf.effective_filter() {
                ConformationFilter::With3dEnsemble => {
                    self.has_3d_with_ensemble = true;
                }
                ConformationFilter::Without3dEnsemble => {
                    self.tier3b_other_exprs.push(expr);
                }
            },
            FieldPredicate::Description(_)
            | FieldPredicate::DescriptionFused(_)
            | FieldPredicate::Accession(
                StringMatchPredicate::Contains { .. } | StringMatchPredicate::Suffix { .. },
            )
            | FieldPredicate::FamilyName(
                StringMatchPredicate::Contains { .. } | StringMatchPredicate::Suffix { .. },
            ) => {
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
        let any_below_15 = tm_mask != 0;
        let any_ge_15 = (15..=u8::MAX).any(|k| np.matches_ord(k));
        let all_ge_15 = (15..=u8::MAX).all(|k| np.matches_ord(k));
        if any_ge_15 {
            tm_mask |= 1u16 << 15;
        }
        self.topology_mask
            .get_or_insert(TopologyComponentMask::ALL)
            .tm_mask16 &= tm_mask;

        let matches_zero = np.matches_ord(0);
        if !matches_zero && let Some(min_k) = (1..=u8::MAX).find(|&k| np.matches_ord(k)) {
            let req_len = u16::from(min_k).saturating_mul(19);
            if let Some(iv) = SeqLenInterval::try_new(req_len, u16::MAX) {
                self.hoisted_len_bounds.push(iv);
            }
            self.min_tm_implied_seq_len = self.min_tm_implied_seq_len.max(req_len);
        }
        if any_ge_15 != all_ge_15 {
            self.overflow_entries.push(OverflowPredEntry {
                kind: OverflowPredKind::TmHelices(np),
                overlap: if any_below_15 {
                    SentinelOverlap::Mixed
                } else {
                    SentinelOverlap::SentinelOnly
                },
                resolved_inline_in_soa_with_pvovf1: false,
            });
            if !self.vault_caps.has_pvovf1 {
                self.tm_helices_preds.push(np);
            }
        }
    }

    fn push_coiled_coils_predicate(&mut self, np: &'a NumericPredicate<u8>) {
        let mut cc_mask = 0u8;
        for k in 0..7u8 {
            if np.matches_ord(k) {
                cc_mask |= 1u8 << k;
            }
        }
        let any_below_7 = cc_mask != 0;
        let any_ge_7 = (7..=u8::MAX).any(|k| np.matches_ord(k));
        let all_ge_7 = (7..=u8::MAX).all(|k| np.matches_ord(k));
        if any_ge_7 {
            cc_mask |= 1u8 << 7;
        }
        self.topology_mask
            .get_or_insert(TopologyComponentMask::ALL)
            .cc_mask8 &= cc_mask;

        if !np.matches_ord(0)
            && let Some(min_k) = (1..=u8::MAX).find(|&k| np.matches_ord(k))
            && let Some(iv) = SeqLenInterval::try_new(
                pvault_core::biophysics::min_seq_len_for_coiled_coils(min_k),
                u16::MAX,
            )
        {
            self.hoisted_len_bounds.push(iv);
        }
        if any_ge_7 != all_ge_7 {
            self.overflow_entries.push(OverflowPredEntry {
                kind: OverflowPredKind::CoiledCoils(np),
                overlap: if any_below_7 {
                    SentinelOverlap::Mixed
                } else {
                    SentinelOverlap::SentinelOnly
                },
                resolved_inline_in_soa_with_pvovf1: false,
            });
            if !self.vault_caps.has_pvovf1 {
                self.coiled_coils_preds.push(np);
            }
        }
    }

    fn push_longest_idr_predicate(&mut self, np: &'a NumericPredicate<u16>) {
        let mut mask = [0u64; 4];
        for k in 0..=254u8 {
            if np.matches_ord(u16::from(k)) {
                mask[(k >> 6) as usize] |= 1u64 << (k & 63);
            }
        }
        let any_below_255 = (mask[0] | mask[1] | mask[2] | mask[3]) != 0;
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
            self.overflow_entries.push(OverflowPredEntry {
                kind: OverflowPredKind::LongestIdr(np),
                overlap: if any_below_255 {
                    SentinelOverlap::Mixed
                } else {
                    SentinelOverlap::SentinelOnly
                },
                resolved_inline_in_soa_with_pvovf1: false,
            });
            if !self.vault_caps.has_pvovf1 {
                self.longest_idr_preds.push(np);
            }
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
    pub(crate) fn has_positive_p3d_pred(&self) -> bool {
        self.p3d_preds.iter().any(|p| p3d_pred_implies_has_3d(p))
    }

    #[inline]
    pub(crate) fn implies_has_3d(&self) -> bool {
        self.has_3d_with_ensemble || self.has_positive_p3d_pred()
    }

    #[inline]
    pub(crate) fn has_ram_pct_boundary_specs(&self) -> bool {
        self.float_boundary_specs.iter().any(|s| {
            matches!(
                s.metric,
                BiophysicsMetric::CysPct | BiophysicsMetric::ProPct
            )
        })
    }

    #[inline]
    pub(crate) fn has_pvovf1_sentinel_only(&self) -> bool {
        self.vault_caps.has_pvovf1
            && self
                .overflow_entries
                .iter()
                .any(|e| e.overlap == SentinelOverlap::SentinelOnly)
    }

    #[inline]
    pub(crate) fn has_pvovf1_sentinel_only_for_precision(&self, exact_floats: bool) -> bool {
        if !self.vault_caps.has_pvovf1 {
            return false;
        }
        if !exact_floats {
            return self.has_pvovf1_sentinel_only();
        }
        let non_mw_sentinel = self.overflow_entries.iter().any(|e| {
            e.overlap == SentinelOverlap::SentinelOnly
                && !matches!(
                    e.kind,
                    OverflowPredKind::Biophys {
                        metric: BiophysicsMetric::MolecularWeightDa,
                        ..
                    }
                )
        });
        non_mw_sentinel
            || self.exact_biophys_preds.iter().any(|&(m, pred)| {
                m == BiophysicsMetric::MolecularWeightDa
                    && !pred.cell_overlap(0.0, PVOVF1_NON_OVERFLOW_MAX_MW_DA).0
                    && pred
                        .cell_overlap(
                            PVOVF1_NON_OVERFLOW_MAX_MW_DA,
                            pvault_core::biophysics::MAX_SEQ_MW_DA,
                        )
                        .0
            })
    }

    #[inline]
    pub(crate) fn has_pvovf1_mixed_post_scan(&self) -> bool {
        self.vault_caps.has_pvovf1
            && self.overflow_entries.iter().any(|e| {
                e.overlap == SentinelOverlap::Mixed && !e.resolved_inline_in_soa_with_pvovf1
            })
    }

    #[inline]
    pub(crate) fn has_legacy_biophys_sentinels(&self) -> bool {
        !self.vault_caps.has_pvovf1
            && self
                .overflow_entries
                .iter()
                .any(|e| matches!(e.kind, OverflowPredKind::Biophys { .. }))
    }

    /// Returns the active [`CompiledBiophysPredicate`] slice for Pass 1/2 (or Pass 3A pre-gate):
    /// - When `!widen_floats && !strip_pvovf1_sentinel_only`, borrows `&self.compiled_exact_biophys`
    ///   with zero allocation.
    /// - When `widen_floats`, borrows `&self.compiled_possible_biophys` whenever present (even when
    ///   empty because `MolecularWeightDa` was excluded under `INV-MW-EXACT-NO-ZONE-PRUNE-3`).
    /// - When `strip_pvovf1_sentinel_only`, drops compiled predicates whose column was already
    ///   completely resolved by the pre-Pass-1/2 `PVOVF1` `SentinelOnly` direct slice scan.
    #[must_use]
    pub(crate) fn active_compiled_biophys(
        &self,
        widen_floats: bool,
        strip_pvovf1_sentinel_only: bool,
    ) -> std::borrow::Cow<'_, [CompiledBiophysPredicate]> {
        let base: &[CompiledBiophysPredicate] =
            if widen_floats && let Some(ref widened) = self.compiled_possible_biophys {
                widened.as_slice()
            } else {
                &self.compiled_exact_biophys
            };
        if !strip_pvovf1_sentinel_only {
            return std::borrow::Cow::Borrowed(base);
        }
        let filtered: Vec<CompiledBiophysPredicate> = base
            .iter()
            .filter(|cp| !self.is_metric_fully_resolved_by_pvovf1_sentinel_only(cp.metric()))
            .cloned()
            .collect();
        std::borrow::Cow::Owned(filtered)
    }

    fn is_metric_fully_resolved_by_pvovf1_sentinel_only(&self, metric: BiophysicsMetric) -> bool {
        if metric == BiophysicsMetric::Topology {
            return false;
        }
        if metric == BiophysicsMetric::LongestIdr {
            if self.longest_idr_mask != Some([0, 0, 0, 1u64 << 63]) {
                return false;
            }
            let mut any_idr = false;
            for entry in &self.overflow_entries {
                if matches!(entry.kind, OverflowPredKind::LongestIdr(_)) {
                    any_idr = true;
                    if entry.overlap != SentinelOverlap::SentinelOnly {
                        return false;
                    }
                }
            }
            return any_idr;
        }
        let mut any_pred = false;
        for &(m, _) in &self.exact_biophys_preds {
            if m == metric {
                any_pred = true;
            }
        }
        if !any_pred {
            return false;
        }
        let mut resolved_count = 0usize;
        let total_for_metric = self
            .exact_biophys_preds
            .iter()
            .filter(|&&(m, _)| m == metric)
            .count();
        for entry in &self.overflow_entries {
            if let OverflowPredKind::Biophys { metric: em, .. } = entry.kind
                && em == metric
                && entry.overlap == SentinelOverlap::SentinelOnly
            {
                resolved_count += 1;
            }
        }
        resolved_count == total_for_metric
    }

    #[inline]
    pub(super) const fn has_seq_dir_pass2(&self) -> bool {
        self.role_filter.is_some()
            || !self.seq_len_preds.is_empty()
            || self.min_tm_implied_seq_len > 0
            || !self.pct_id_preds.is_empty()
            || !self.cov_preds.is_empty()
    }

    #[inline]
    pub(super) fn enforced_len_bounds(&self) -> Option<SeqLenInterval> {
        if self.hoisted_len_bounds.is_empty() {
            return None;
        }
        let mut merged = SeqLenInterval::FULL;
        for &iv in &self.hoisted_len_bounds {
            merged = merged.intersect(iv)?;
        }
        (merged != SeqLenInterval::FULL).then_some(merged)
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
        if self.seq_len_preds.is_empty()
            && self.min_tm_implied_seq_len == 0
            && self.only_centroids()
            && !merged.has_upper_bound()
        {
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
            && self.overflow_entries.is_empty()
            && self.float_boundary_specs.is_empty()
            && self.exact_biophys_preds.is_empty()
            && !self.termini_filter.is_active()
            && self.topology_mask.is_none()
            && self.longest_idr_mask.is_none()
            && !self.has_cluster_pass1()
            && self.tier1_other_exprs.is_empty()
            && self.seq_len_preds.is_empty()
            && self.min_tm_implied_seq_len == 0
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
            || (!fuse_seq_len_into_soa
                && (!self.seq_len_preds.is_empty() || self.min_tm_implied_seq_len > 0))
            || self.has_residual_member_preds
    }

    #[inline]
    pub(super) const fn singleton_needs_residual_pred(&self, fuse_seq_len_into_soa: bool) -> bool {
        self.has_residual_cluster_pass1()
            || (!fuse_seq_len_into_soa
                && (!self.seq_len_preds.is_empty() || self.min_tm_implied_seq_len > 0))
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
    pub(crate) fn has_pass3_remaining_work(&self, flags: Pass3ExecFlags) -> bool {
        !self.deferred_post_1d_exprs.is_empty()
            || (!flags.hoisted_p3d && !self.p3d_preds.is_empty())
            || !self.tier3b_other_exprs.is_empty()
            || !self.deferred_cold_desc_exprs.is_empty()
            || (!flags.fuse_exact_biophys
                && (!self.compiled_exact_biophys.is_empty() || self.termini_filter.is_active()))
            || !self.exact_motif_preds.is_empty()
            || !self.terminal_biophys_preds.is_empty()
            || !self.tm_helices_preds.is_empty()
            || !self.coiled_coils_preds.is_empty()
            || !self.longest_idr_preds.is_empty()
            || self.has_ram_pct_boundary_specs()
            || (flags.widen_floats && !self.float_boundary_specs.is_empty())
            || self.has_legacy_biophys_sentinels()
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

pub(crate) fn collect_and_conjuncts<'a>(children: &'a [FilterExpr], out: &mut Vec<&'a FilterExpr>) {
    for child in children {
        if let FilterExpr::And(nested) = child {
            collect_and_conjuncts(nested, out);
        } else {
            out.push(child);
        }
    }
}
