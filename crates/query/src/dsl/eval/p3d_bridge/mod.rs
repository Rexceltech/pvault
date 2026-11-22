//! Cross-Vault `.p3d` Structure Predicate & Cached Join Evaluators (`pvault_query::dsl::eval::p3d_bridge`).

mod bitset;
mod chain_scope;
pub(crate) mod constellation_window;
mod join_eval;

pub(crate) use bitset::P3dPredicateSplit;

use std::borrow::Cow;

use pvault_core::types::{Residue, SeqId};
use pvault_storage::metadata::MonotonicRunBitmap;
use roaring::RoaringBitmap;

use crate::dsl::ast::ConformationFilter;
use crate::dsl::eval::context::{DslEval, DslVaultEnv};
use crate::p3d_join::P3dJoinIndex;
use pvault_storage::backend::VaultStorage;

/// Pre-condition guarantee on `base` passed to [`P3dCandidateScope::resolve`] (`INV-P3D-KNOWN-ACC-SUBSET-12`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(in crate::dsl::eval) enum P3dBaseGuarantee {
    /// `base` is an arbitrary candidate bitmap that must be intersected with `p3d_acc_matches_for_universe`.
    Arbitrary,
    /// `base` was already intersected with `p3d_acc_matches_for_universe` (or produced by `eval_has_3d_filter`
    /// with `With3dEnsemble`) and subsequently narrowed strictly by conjunctive intersections.
    KnownAccMatchesSubset,
}

/// Candidate sequence scope for cached cross-vault `.p3d` predicate refinement.
pub(super) enum P3dCandidateScope<'a> {
    /// Candidate set covers every sequence in `join_idx.acc_matches` (`base` is `None` or a superset of `acc_matches`).
    AllAccMatches,
    /// Candidate set is a non-empty proper subset of `join_idx.acc_matches`, already intersected with `acc_matches`.
    ConstrainedWith3d(Cow<'a, RoaringBitmap>),
}

impl<'a> P3dCandidateScope<'a> {
    #[inline]
    pub(super) fn resolve<S: VaultStorage, E: DslVaultEnv<S> + ?Sized>(
        svc: DslEval<'a, S, E>,
        base: Option<&'a RoaringBitmap>,
        join_idx: &'a P3dJoinIndex,
        guarantee: P3dBaseGuarantee,
    ) -> Option<Self> {
        let acc_len = join_idx.acc_matches.len();
        if acc_len == 0 || join_idx.seq_to_chain.is_empty() {
            return None;
        }
        let is_universe_cands = match (base, svc.universe_mask()) {
            (None, _) => true,
            (Some(b), Some(u)) => core::ptr::eq(b, u),
            (Some(_), None) => false,
        };
        if is_universe_cands {
            if svc.universe_mask().is_none() {
                return Some(Self::AllAccMatches);
            }
            let univ_acc = svc.p3d_acc_matches_for_universe(join_idx);
            let k = univ_acc.len();
            return if k == 0 {
                None
            } else if k == acc_len {
                Some(Self::AllAccMatches)
            } else {
                Some(Self::ConstrainedWith3d(Cow::Borrowed(univ_acc)))
            };
        }
        let b = base?;
        let k = b.len();
        if k == 0 {
            return None;
        }
        if matches!(guarantee, P3dBaseGuarantee::KnownAccMatchesSubset) {
            return if k == acc_len {
                Some(Self::AllAccMatches)
            } else {
                Some(Self::ConstrainedWith3d(Cow::Borrowed(b)))
            };
        }
        let intersected = b & svc.p3d_acc_matches_for_universe(join_idx);
        let k = intersected.len();
        if k == 0 {
            None
        } else if k == acc_len {
            Some(Self::AllAccMatches)
        } else {
            Some(Self::ConstrainedWith3d(Cow::Owned(intersected)))
        }
    }

    #[inline]
    pub(super) fn candidate_count(&self, join_idx: &P3dJoinIndex) -> u64 {
        match self {
            Self::AllAccMatches => join_idx.acc_matches.len(),
            Self::ConstrainedWith3d(bm) => bm.len(),
        }
    }
}

impl<S: VaultStorage, E: DslVaultEnv<S> + ?Sized> DslEval<'_, S, E> {
    pub(crate) fn eval_has_3d_filter(
        self,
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
        if self.is_coindexed_p3d() {
            return match conf_filter {
                ConformationFilter::With3dEnsemble => candidates
                    .cloned()
                    .unwrap_or_else(|| self.full_universe_bitmap()),
                ConformationFilter::Without3dEnsemble => RoaringBitmap::new(),
            };
        }
        if self.requires_p3d_join_sidecar() {
            let Some(join_idx) = self.p3d_join_bitmaps() else {
                return match conf_filter {
                    ConformationFilter::With3dEnsemble => RoaringBitmap::new(),
                    ConformationFilter::Without3dEnsemble => candidates
                        .cloned()
                        .unwrap_or_else(|| self.full_universe_bitmap()),
                };
            };
            let is_universe_cands = match (candidates, self.universe_mask()) {
                (None, _) => true,
                (Some(c), Some(u)) => core::ptr::eq(c, u),
                (Some(_), None) => false,
            };
            let univ_acc = self.p3d_acc_matches_for_universe(join_idx);
            return match (candidates, conf_filter) {
                (_, ConformationFilter::With3dEnsemble) if is_universe_cands => univ_acc.clone(),
                (Some(base), ConformationFilter::With3dEnsemble) => base & univ_acc,
                (None, ConformationFilter::With3dEnsemble) => univ_acc.clone(),
                (Some(base), ConformationFilter::Without3dEnsemble) => base - univ_acc,
                (None, ConformationFilter::Without3dEnsemble) => {
                    self.full_universe_bitmap() - univ_acc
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

        let mut run_entries = Vec::new();
        let mut scratch_seq: Vec<Residue> = Vec::new();
        let mut scratch_chain: Vec<Residue> = Vec::new();
        let mut refined = MonotonicRunBitmap::new();

        for raw_id in base {
            if let Some(seq_id) = SeqId::new(raw_id) {
                self.certify_exempt_p3d_entries_for_seq(
                    p3d,
                    seq_id,
                    &mut run_entries,
                    &mut scratch_seq,
                    &mut scratch_chain,
                );
                if conf_filter.matches(!run_entries.is_empty()) {
                    refined.push_monotonic(raw_id);
                }
            }
        }
        refined.into_bitmap()
    }
}
