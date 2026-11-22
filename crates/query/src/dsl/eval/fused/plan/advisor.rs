//! Zero-arena-fault Tier-0 cardinality estimation and cost-band ordering (`pvault_query::dsl::eval::fused::plan::advisor`).

use pvault_core::column_stats::{CardinalityEstimate, VaultShapePriors};
use pvault_core::types::{ClusterId, FamilyId, ProteinExistence, SeqId, TaxId};
use pvault_storage::format::PinnedIndexView;
use pvault_storage::metadata::{FamilyMappingMode, MetadataIndex};

use super::bands_and_bounds::is_complement_tier0_expr;
use crate::dsl::ast::{
    BoundKind, ConformationFilter, FieldPredicate, FilterExpr, NumericPredicate, PositiveCompOp,
    PositiveNumericPredicate, PredicatePolarity, StringMatchPredicate,
};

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
            FilterExpr::ClustersOf(inner)
            | FilterExpr::Chain(inner)
            | FilterExpr::Protein(inner) => Self::of_expr(inner).max(Self::BoundedRangeUnion),
            FilterExpr::Not(inner) => Self::of_expr(inner),
            FilterExpr::And(children) | FilterExpr::Or(children) => children
                .iter()
                .map(Self::of_expr)
                .max()
                .unwrap_or(Self::PrecomputedBitmapOrId),
            FilterExpr::Pred(pred) => Self::of_pred(pred),
            FilterExpr::Abs(abs) => {
                let lowered = crate::dsl::optimizer::abs::lower_abs_predicate(
                    abs,
                    crate::dsl::optimizer::OptimizerUniverseScope::VaultSeq,
                );
                Self::of_expr(&lowered)
            }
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
            | FieldPredicate::SeqId(NumericPredicate {
                polarity: PredicatePolarity::Positive,
                ..
            })
            | FieldPredicate::ClusterId(NumericPredicate {
                pred:
                    PositiveNumericPredicate::Compare {
                        op: PositiveCompOp::Eq,
                        ..
                    }
                    | PositiveNumericPredicate::Interval { .. }
                    | PositiveNumericPredicate::InSet { .. },
                polarity: PredicatePolarity::Positive,
            })
            | FieldPredicate::TaxId(NumericPredicate {
                pred:
                    PositiveNumericPredicate::Compare {
                        op: PositiveCompOp::Eq,
                        ..
                    }
                    | PositiveNumericPredicate::InSet { .. },
                polarity: PredicatePolarity::Positive,
            })
            | FieldPredicate::FamilyId(NumericPredicate {
                pred:
                    PositiveNumericPredicate::Compare {
                        op: PositiveCompOp::Eq,
                        ..
                    }
                    | PositiveNumericPredicate::InSet { .. },
                polarity: PredicatePolarity::Positive,
            }) => Self::PrecomputedBitmapOrId,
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
            FieldPredicate::FamilyName(
                StringMatchPredicate::Contains { .. }
                | StringMatchPredicate::Suffix { .. }
                | StringMatchPredicate::AnyNonEmpty { .. },
            )
            | FieldPredicate::Gene(
                StringMatchPredicate::Contains { .. }
                | StringMatchPredicate::Suffix { .. }
                | StringMatchPredicate::AnyNonEmpty { .. },
            )
            | FieldPredicate::Ec(
                StringMatchPredicate::Contains { .. }
                | StringMatchPredicate::Suffix { .. }
                | StringMatchPredicate::AnyNonEmpty { .. },
            )
            | FieldPredicate::Species(_) => Self::DictionaryLinearScan,
            FieldPredicate::Accession(
                StringMatchPredicate::Contains { .. } | StringMatchPredicate::Suffix { .. },
            ) => Self::AccessionArenaScan,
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
        let pos = match &np.pred {
            PositiveNumericPredicate::Compare { op, val } => {
                let v = u64::from(val.get());
                match op {
                    PositiveCompOp::Eq => CardinalityEstimate::exact(u64::from(v <= max_valid)),
                    PositiveCompOp::Lt => CardinalityEstimate::exact(v.min(n)),
                    PositiveCompOp::Le => CardinalityEstimate::exact(v.saturating_add(1).min(n)),
                    PositiveCompOp::Gt => CardinalityEstimate::exact(max_valid.saturating_sub(v)),
                    PositiveCompOp::Ge => CardinalityEstimate::exact(n.saturating_sub(v)),
                }
            }
            PositiveNumericPredicate::Interval { lo, hi } => {
                let eff_lo = match lo.kind {
                    BoundKind::Included => u64::from(lo.value.get()),
                    BoundKind::Excluded => u64::from(lo.value.get()).saturating_add(1),
                };
                let eff_hi = match hi.kind {
                    BoundKind::Included => u64::from(hi.value.get()),
                    BoundKind::Excluded => {
                        if hi.value.get() == 0 {
                            return self.scale_parent_est(match np.polarity {
                                PredicatePolarity::Positive => CardinalityEstimate::exact(0),
                                PredicatePolarity::Negated => CardinalityEstimate::exact(n),
                            });
                        }
                        u64::from(hi.value.get() - 1)
                    }
                };
                let count = if eff_lo > eff_hi || eff_lo > max_valid {
                    0
                } else {
                    eff_hi.min(max_valid) - eff_lo + 1
                };
                CardinalityEstimate::exact(count)
            }
            PositiveNumericPredicate::InSet { values } => {
                let mut uniq: Vec<u32> = values
                    .iter()
                    .map(|s| s.get())
                    .filter(|&v| u64::from(v) <= max_valid)
                    .collect();
                uniq.sort_unstable();
                uniq.dedup();
                CardinalityEstimate::exact(uniq.len() as u64)
            }
        };
        let raw = match np.polarity {
            PredicatePolarity::Positive => pos,
            PredicatePolarity::Negated => pos.complement(n),
        };
        self.scale_parent_est(raw)
    }

    fn estimate_cluster_id_np(&self, np: &NumericPredicate<ClusterId>) -> CardinalityEstimate {
        let n = self.priors.num_seqs;
        let pos = match &np.pred {
            PositiveNumericPredicate::Compare {
                op: PositiveCompOp::Eq,
                val,
            } => CardinalityEstimate::exact(self.exact_cluster_member_count(val.get())),
            PositiveNumericPredicate::InSet { values } => {
                let mut uniq: Vec<u32> = values.iter().map(|c| c.get()).collect();
                uniq.sort_unstable();
                uniq.dedup();
                let sum: u64 = uniq
                    .into_iter()
                    .map(|cid| self.exact_cluster_member_count(cid))
                    .sum();
                CardinalityEstimate::exact(sum.min(n))
            }
            PositiveNumericPredicate::Interval { lo, hi } => {
                let eff_lo = match lo.kind {
                    BoundKind::Included => lo.value.get(),
                    BoundKind::Excluded => lo.value.get().saturating_add(1),
                };
                let eff_hi_opt = match hi.kind {
                    BoundKind::Included => Some(hi.value.get()),
                    BoundKind::Excluded => hi.value.get().checked_sub(1),
                };
                match eff_hi_opt {
                    None => CardinalityEstimate::exact(0),
                    Some(eff_hi) => {
                        if eff_lo > eff_hi || u64::from(eff_lo) >= self.priors.num_clusters {
                            CardinalityEstimate::exact(0)
                        } else if eff_hi.saturating_sub(eff_lo) <= 64 {
                            let sum: u64 = (eff_lo..=eff_hi)
                                .map(|cid| self.exact_cluster_member_count(cid))
                                .sum();
                            CardinalityEstimate::exact(sum.min(n))
                        } else {
                            let clamped_hi =
                                u64::from(eff_hi).min(self.priors.num_clusters.saturating_sub(1));
                            let cnt = clamped_hi
                                .saturating_sub(u64::from(eff_lo))
                                .saturating_add(1);
                            CardinalityEstimate::heuristic(
                                cnt.saturating_mul(self.mean_cluster_size()).min(n),
                            )
                        }
                    }
                }
            }
            PositiveNumericPredicate::Compare { .. } => {
                CardinalityEstimate::heuristic((n / 2).max(u64::from(n > 0)))
            }
        };
        let raw = match np.polarity {
            PredicatePolarity::Positive => pos,
            PredicatePolarity::Negated => pos.complement(n),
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
        let pos = match &np.pred {
            PositiveNumericPredicate::Compare {
                op: PositiveCompOp::Eq,
                val,
            } => self.single_family_id_cardinality(*val),
            PositiveNumericPredicate::InSet { values } => {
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
                if all_exact {
                    CardinalityEstimate::exact(sum.min(n))
                } else {
                    CardinalityEstimate::heuristic(sum.min(n))
                }
            }
            _ => CardinalityEstimate::heuristic((n / 2).max(u64::from(n > 0))),
        };
        let raw = match np.polarity {
            PredicatePolarity::Positive => pos,
            PredicatePolarity::Negated => pos.complement(n),
        };
        self.scale_parent_est(raw)
    }

    fn estimate_identity_cluster_family_name_sp(
        &self,
        sp: &StringMatchPredicate,
    ) -> CardinalityEstimate {
        let n = self.priors.num_seqs;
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
            | StringMatchPredicate::Suffix { polarity, .. }
            | StringMatchPredicate::Contains { polarity, .. } => (16u64, *polarity),
            StringMatchPredicate::AnyNonEmpty { polarity } => {
                let est = match polarity {
                    PredicatePolarity::Positive => CardinalityEstimate::heuristic(n),
                    PredicatePolarity::Negated => CardinalityEstimate::heuristic(0),
                };
                return self.scale_parent_est(est);
            }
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
        self.scale_parent_est(eff)
    }

    fn estimate_family_name_sp(&self, sp: &StringMatchPredicate) -> CardinalityEstimate {
        if self.meta_idx.family_mapping_mode() == FamilyMappingMode::IdentityClusterCentroid {
            return self.estimate_identity_cluster_family_name_sp(sp);
        }
        let n = self.priors.num_seqs;

        let is_domain_slice_with_genes = self.index_view.entity_kind()
            == pvault_core::types::VaultEntityKind::DomainSlice
            && self.meta_idx.gene_count() > 0;

        let resolve_name = |name: &str| -> CardinalityEstimate {
            let fids = self.meta_idx.resolve_all_family_names(name);
            if fids.is_empty() {
                if is_domain_slice_with_genes {
                    let gene_est = self.meta_idx.gene_cardinality_estimate(name);
                    if gene_est.count > 0 {
                        // `gene_bm.len() <= family_bm.len()` when some members lack gene tokens.
                        return CardinalityEstimate::heuristic(gene_est.count.min(n));
                    }
                }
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
            | StringMatchPredicate::Suffix { polarity, .. }
            | StringMatchPredicate::Contains { polarity, .. } => {
                let pos = CardinalityEstimate::heuristic(
                    self.mean_cluster_size().saturating_mul(16).min(n.max(1)),
                );
                match polarity {
                    PredicatePolarity::Positive => pos,
                    PredicatePolarity::Negated => pos.complement(n),
                }
            }
            StringMatchPredicate::AnyNonEmpty { polarity } => {
                let pos = CardinalityEstimate::heuristic((n / 2).max(u64::from(n > 0)));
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
        let pos = match &np.pred {
            PositiveNumericPredicate::Compare {
                op: PositiveCompOp::Eq,
                val,
            } => self.meta_idx.tax_cardinality_estimate(*val),
            PositiveNumericPredicate::InSet { values } => {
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
                if all_exact {
                    CardinalityEstimate::exact(sum.min(n))
                } else {
                    CardinalityEstimate::heuristic(sum.min(n))
                }
            }
            _ => CardinalityEstimate::heuristic((n / 4).max(u64::from(n > 0))),
        };
        let raw = match np.polarity {
            PredicatePolarity::Positive => pos,
            PredicatePolarity::Negated => pos.complement(n),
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
            | StringMatchPredicate::Suffix { polarity, .. }
            | StringMatchPredicate::Contains { polarity, .. } => {
                let pos = CardinalityEstimate::heuristic(prefix_fallback.min(n.max(1)));
                match polarity {
                    PredicatePolarity::Positive => pos,
                    PredicatePolarity::Negated => pos.complement(n),
                }
            }
            StringMatchPredicate::AnyNonEmpty { polarity } => {
                let pos = CardinalityEstimate::heuristic((n / 2).max(u64::from(n > 0)));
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
            FieldPredicate::Reviewed(bp) => {
                let pos = CardinalityEstimate::exact(self.meta_idx.reviewed_cardinality());
                self.scale_parent_est(if bp.effective_value() {
                    pos
                } else {
                    pos.complement(n)
                })
            }
            FieldPredicate::Pe(np) => {
                let (pos_pred, polarity) = np.split_negation();
                let sum: u64 = ProteinExistence::ALL
                    .into_iter()
                    .filter(|pe| pos_pred.matches_ord(pe.as_u8()))
                    .map(|pe| self.meta_idx.pe_cardinality(pe))
                    .sum();
                let pos = CardinalityEstimate::exact(sum.min(n));
                self.scale_parent_est(if polarity.is_negated() {
                    pos.complement(n)
                } else {
                    pos
                })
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
                Some(acc_est) => match conf.effective_filter() {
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
        FieldPredicate::SeqId(np) => match &np.pred {
            PositiveNumericPredicate::Compare {
                op: PositiveCompOp::Eq,
                ..
            } => 1,
            PositiveNumericPredicate::InSet { values } => u64::try_from(values.len()).unwrap_or(64),
            PositiveNumericPredicate::Interval { lo, hi } => {
                u64::from(hi.value.get().saturating_sub(lo.value.get())).saturating_add(1)
            }
            PositiveNumericPredicate::Compare { .. } => 10_000,
        },
        FieldPredicate::ClusterId(np) => match &np.pred {
            PositiveNumericPredicate::Compare {
                op: PositiveCompOp::Eq,
                ..
            } => 8,
            PositiveNumericPredicate::InSet { values } => {
                u64::try_from(values.len()).unwrap_or(64).saturating_mul(8)
            }
            PositiveNumericPredicate::Interval { lo, hi } => {
                u64::from(hi.value.get().saturating_sub(lo.value.get()))
                    .saturating_add(1)
                    .saturating_mul(8)
            }
            PositiveNumericPredicate::Compare { .. } => 50_000,
        },
        FieldPredicate::FamilyId(np) => match &np.pred {
            PositiveNumericPredicate::Compare {
                op: PositiveCompOp::Eq,
                ..
            } => 16,
            PositiveNumericPredicate::InSet { values } => {
                u64::try_from(values.len()).unwrap_or(64).saturating_mul(16)
            }
            _ => 50_000,
        },
        FieldPredicate::TaxId(np) => match &np.pred {
            PositiveNumericPredicate::Compare {
                op: PositiveCompOp::Eq,
                ..
            } => 32,
            PositiveNumericPredicate::InSet { values } => {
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
