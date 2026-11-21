//! Unified Bit-Parallel PROSITE & ELM (`SLiM`) Motif Compiler and SIMD Teddy Scanner (`pvault_query::prosite`).
//!
//! Re-exports the pure-Rust core motif engine from [`pvault_core::prosite`] (`INV-WASM-1D-BIOPHYSICS-PARITY-1`)
//! and adds storage/DSL query extensions (`PrositeQueryExt`, `query_prosite_candidate_clusters`).

pub use pvault_core::predicates::{
    CompOp, NumericPredicate, PositiveCompOp, PositiveNumericPredicate, PredicatePolarity,
    TerminalWindowPredicate,
};
pub use pvault_core::prosite::*;

/// Storage and DSL query extensions for [`PrositePattern`].
pub trait PrositeQueryExt {
    /// Synthesizes sound (`0` false-negative) N- or C-terminal biophysical lower-bound predicates
    /// (`n_term_gravy(W)`, `n_term_charge(W)`, `c_term_gravy(W)`, `c_term_charge(W)`) implied by
    /// an N-anchored (`<...` / `^...`) or C-anchored (`...>` / `...$`) amino acid motif at its
    /// natural clamped window length $W = \text{max\_len.clamp}(8, 64)$ (`INV-TERMINAL-SOA-SOUNDNESS`).
    fn synthesized_terminal_predicates(&self) -> Vec<TerminalWindowPredicate>;

    /// Synthesizes sound (`0` false-negative) N- or C-terminal biophysical lower-bound predicates
    /// for a specific `window_len` (`8..=64`) implied by this anchored motif (`INV-TERMINAL-SOA-SOUNDNESS`).
    fn synthesized_terminal_predicates_for_window(
        &self,
        window_len: u8,
    ) -> Vec<TerminalWindowPredicate>;

    /// Evaluates this compiled [`PrositePattern`] directly over a 5-bit packed `.p3d` residue slice
    /// without unpacking into a `Vec<Residue>`.
    fn matches_p3d_residue_slice(&self, slice: pvault_storage::p3d::P3dResidueSlice<'_>) -> bool;

    /// Evaluates this compiled [`PrositePattern`] directly over a 5-bit packed `.p3d` residue slice
    /// gated by the `.pvault` sequence's [`pvault_core::types::SequenceTermini`] (`INV-TERMINUS-PREDICATE-GUARD-1`).
    fn matches_p3d_residue_slice_with_termini(
        &self,
        slice: pvault_storage::p3d::P3dResidueSlice<'_>,
        termini: pvault_core::types::SequenceTermini,
    ) -> bool;
}

impl PrositeQueryExt for PrositePattern {
    #[inline]
    fn synthesized_terminal_predicates(&self) -> Vec<TerminalWindowPredicate> {
        self.synthesized_terminal_bounds()
            .into_iter()
            .map(
                |(terminus, metric, window_len, val)| TerminalWindowPredicate {
                    terminus,
                    metric,
                    window_len,
                    bounds: PositiveNumericPredicate::Compare {
                        op: PositiveCompOp::Ge,
                        val,
                    },
                    polarity: PredicatePolarity::Positive,
                },
            )
            .collect()
    }

    #[inline]
    fn synthesized_terminal_predicates_for_window(
        &self,
        window_len: u8,
    ) -> Vec<TerminalWindowPredicate> {
        self.synthesized_terminal_bounds_for_window(window_len)
            .into_iter()
            .map(
                |(terminus, metric, window_len, val)| TerminalWindowPredicate {
                    terminus,
                    metric,
                    window_len,
                    bounds: PositiveNumericPredicate::Compare {
                        op: PositiveCompOp::Ge,
                        val,
                    },
                    polarity: PredicatePolarity::Positive,
                },
            )
            .collect()
    }

    #[inline]
    fn matches_p3d_residue_slice(&self, slice: pvault_storage::p3d::P3dResidueSlice<'_>) -> bool {
        self.matches_p3d_residue_slice_with_termini(
            slice,
            pvault_core::types::SequenceTermini::BOTH_INTACT,
        )
    }

    #[inline]
    fn matches_p3d_residue_slice_with_termini(
        &self,
        slice: pvault_storage::p3d::P3dResidueSlice<'_>,
        termini: pvault_core::types::SequenceTermini,
    ) -> bool {
        match slice {
            pvault_storage::p3d::P3dResidueSlice::FullChainPacked { packed_5bit, len } => {
                self.is_match_packed_with_termini(packed_5bit, len, termini)
            }
            pvault_storage::p3d::P3dResidueSlice::SubChainWindow {
                packed_5bit,
                chain_len,
                start_0based,
                slice_len,
            } => {
                let end_0based = u32::from(start_0based).saturating_add(u32::from(slice_len));
                if slice_len == 0 || end_0based > u32::from(chain_len) {
                    return false;
                }
                self.is_match_packed_subwindow_with_termini(
                    packed_5bit,
                    start_0based,
                    slice_len,
                    termini,
                )
            }
        }
    }
}

/// $O(1)$ pre-scan check estimating whether every branch of `pattern` passes the syncmer
/// postings-cardinality selectivity gate on `index` (`INV-MOTIF-SYNCMER-SELECTIVITY-BAILOUT-7`).
#[inline]
#[must_use]
fn branch_syncmer_plan_within_gate(
    view: pvault_storage::syncmer_index::SyncmerIndexView<'_>,
    plan: &pvault_core::prosite::BranchSyncmerPlan,
    num_clusters: usize,
) -> bool {
    match plan {
        pvault_core::prosite::BranchSyncmerPlan::None => false,
        pvault_core::prosite::BranchSyncmerPlan::Conjunctive(anchors) => {
            pvault_storage::syncmer_index::prosite_strict_anchors_within_selectivity_gate(
                view,
                anchors,
                num_clusters,
            )
        }
        pvault_core::prosite::BranchSyncmerPlan::Disjunctive(anchors) => {
            pvault_storage::syncmer_index::prosite_disjunctive_anchors_within_selectivity_gate(
                view,
                anchors,
                num_clusters,
            )
        }
    }
}

pub(crate) fn pattern_uses_syncmer_shortlist_o1(
    index: &pvault_storage::format::PinnedIndexView<'_>,
    pattern: &PrositePattern,
) -> bool {
    let Some(view) = index.syncmer_index() else {
        return false;
    };
    let branches = pattern.branches();
    let num_clusters = index.num_clusters();
    !branches.is_empty()
        && branches
            .iter()
            .all(|b| branch_syncmer_plan_within_gate(view, b.syncmer_plan(), num_clusters))
}

/// Exact context-free `SyncmerIndex` prefilter for [`PrositePattern`]
/// (supporting single-branch and multi-branch `(A|B)` PROSITE and ELM patterns).
///
/// Returns `Some(sorted_cluster_indices)` when **every** branch of `pattern` has a sound
/// Tier 1A conjunctive or Tier 1B disjunctive Open Syncmer anchor plan (`BranchSyncmerPlan`)
/// passing the selectivity gate (`INV-MOTIF-SYNCMER-SELECTIVITY-BAILOUT-7`,
/// `INV-MOTIF-DISJUNCTIVE-SYNCMER-HITTING-SET-8`). Returns `None` when any branch requires a
/// sequential scan.
#[must_use]
pub fn query_prosite_candidate_clusters(
    view: pvault_storage::syncmer_index::SyncmerIndexView<'_>,
    pattern: &PrositePattern,
    index: &pvault_storage::format::PinnedIndexView<'_>,
    candidate_seqs: Option<&roaring::RoaringBitmap>,
) -> Option<Vec<usize>> {
    let branches = pattern.branches();
    let num_clusters = index.num_clusters();
    if branches.is_empty()
        || !branches
            .iter()
            .all(|b| branch_syncmer_plan_within_gate(view, b.syncmer_plan(), num_clusters))
    {
        return None;
    }

    let mut all_candidates = Vec::new();
    for branch in branches {
        let sync_cids = match branch.syncmer_plan() {
            pvault_core::prosite::BranchSyncmerPlan::None => return None,
            pvault_core::prosite::BranchSyncmerPlan::Conjunctive(anchors) => {
                pvault_storage::syncmer_index::query_prosite_strict_anchor_clusters(
                    view,
                    anchors,
                    branch.min_len(),
                    index,
                    candidate_seqs,
                )?
            }
            pvault_core::prosite::BranchSyncmerPlan::Disjunctive(anchors) => {
                pvault_storage::syncmer_index::query_prosite_disjunctive_anchor_clusters(
                    view,
                    anchors,
                    branch.min_len(),
                    index,
                    candidate_seqs,
                )?
            }
        };
        all_candidates.extend(sync_cids);
    }

    if branches.len() > 1 {
        all_candidates.sort_unstable();
        all_candidates.dedup();
        if num_clusters >= pvault_storage::syncmer_index::PROSITE_SYNCMER_BAILOUT_MIN_CLUSTERS
            && all_candidates.len()
                > num_clusters
                    / pvault_storage::syncmer_index::PROSITE_SYNCMER_POST_INTERSECT_MAX_DIVISOR
        {
            return None;
        }
    }
    Some(all_candidates)
}

#[cfg(test)]
mod tests;
