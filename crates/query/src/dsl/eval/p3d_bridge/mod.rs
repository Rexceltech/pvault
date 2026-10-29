//! Cross-Vault `.p3d` Structure Predicate & Cached Join Evaluators (`pvault_query::dsl::eval::p3d_bridge`).

mod bitset;
mod join_eval;

use bytes::Bytes;
use pvault_core::types::{ClusterId, Residue, SeqHash64, SeqId};
use roaring::RoaringBitmap;

use crate::backend::VaultStorage;
use crate::p3d::CrossTableJoinKey;
use crate::reader::CentroidProfile;
use crate::service::{ConformationFilter, VaultService};

/// Candidate sequence scope for cached cross-vault `.p3d` predicate refinement.
pub(super) enum P3dCandidateScope<'a> {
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
    pub(super) fn resolve(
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
    pub(super) fn candidate_count(&self, join_idx: &crate::service::P3dJoinIndex) -> u64 {
        match self {
            Self::AllAccMatches => join_idx.acc_matches.len(),
            Self::ConstrainedSubset {
                intersection_len, ..
            } => *intersection_len,
        }
    }
}

impl<S: VaultStorage> VaultService<S> {
    pub(in crate::dsl::eval) fn eval_has_3d_filter(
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
        if self.is_coindexed_p3d() {
            return match conf_filter {
                ConformationFilter::With3dEnsemble => candidates
                    .cloned()
                    .unwrap_or_else(|| self.full_universe_bitmap()),
                ConformationFilter::Without3dEnsemble => RoaringBitmap::new(),
            };
        }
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
}
