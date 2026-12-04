//! Parent-Mediated Centroid Projection (`INV-3`, `pvault_core::epistasis::parent_projection`).

use super::MIN_BATCH_PARENT_IDENTITY_PCT;
use super::batch_eval::pct_id_from_counts;
use crate::search::align_dp::{AlignerScratch, align_query_to_centroid_pairs_into};
use crate::types::{PreGotohProjectionKind, Residue, classify_pre_gotoh_projection};

/// Closed 1-byte policy controlling homology floors for parent-mediated batch projection
/// (`INV-3`: identical identity and coverage floors across both the `O(L)` zero-DP fast-path
/// and the general indel-safe `cand <-> parent` path).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ParentMediatedProjectionMode {
    /// Used by `ForcedVariantParent` and `ParentAnchored` top-defect re-anchoring (`>= 75%`
    /// aligned-pair identity to parent, permitting large engineered truncations/indels).
    StrictParentAnchored = 1,
    /// Used by `ContextualParent` and `Auto` (`>= 90%` aligned-pair identity to parent,
    /// cleanly falling back to direct centroid alignment for divergent natural orthologs).
    ContextualOrAuto = 2,
}

const _: () = assert!(core::mem::size_of::<ParentMediatedProjectionMode>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ParentMediatedProjectionMode>>() == 1);

impl ParentMediatedProjectionMode {
    #[inline]
    #[must_use]
    pub const fn min_pair_id_pct(self) -> f32 {
        match self {
            Self::StrictParentAnchored => 75.0,
            Self::ContextualOrAuto => MIN_BATCH_PARENT_IDENTITY_PCT,
        }
    }
}

/// Fixed parent-to-centroid column map hoisted once per batch evaluator so `ParentAnchored`
/// candidates project strictly through the parent's alignment frame instead of independently
/// re-aligning to a diverged cluster centroid (`INV-3`).
#[derive(Clone, Debug)]
pub struct ParentCentroidProjection {
    parent_slice: Vec<Residue>,
    parent_pairs: Vec<(u16, u16)>,
    parent_to_col: Vec<Option<u16>>,
    is_one_to_one_to_centroid: bool,
}

impl ParentCentroidProjection {
    /// Builds a [`Self`] from already-computed monotonic `(p_idx, c_idx)` pairs for `parent_slice`.
    #[must_use]
    pub fn from_pairs(
        parent_slice: &[Residue],
        c_len: usize,
        pairs: &[(u16, u16)],
    ) -> Option<Self> {
        if parent_slice.is_empty() || c_len == 0 || pairs.is_empty() {
            return None;
        }
        let mut parent_to_col = vec![None; parent_slice.len()];
        let mut parent_pairs = Vec::with_capacity(pairs.len());
        let mut one_to_one = parent_slice.len() == c_len && pairs.len() == c_len;
        for (idx, &(p_u16, c_u16)) in pairs.iter().enumerate() {
            let p_idx = usize::from(p_u16);
            let c_idx = usize::from(c_u16);
            if p_idx < parent_slice.len() && c_idx < c_len {
                parent_to_col[p_idx] = Some(c_u16);
                parent_pairs.push((p_u16, c_u16));
                if one_to_one && (p_idx != idx || c_idx != idx) {
                    one_to_one = false;
                }
            } else {
                one_to_one = false;
            }
        }
        if parent_pairs.is_empty() {
            return None;
        }
        Some(Self {
            parent_slice: parent_slice.to_vec(),
            parent_pairs,
            parent_to_col,
            is_one_to_one_to_centroid: one_to_one,
        })
    }

    /// Builds a [`Self`] from `pairs` when non-empty, or a `1:1` prefix mapping when `pairs` is
    /// empty (matching the `ExactIdentity`/`UngappedSubstitutions` fast-path of `scan_construct_mutations_into_scratch`).
    #[must_use]
    pub fn from_pairs_or_one_to_one(
        parent_slice: &[Residue],
        c_len: usize,
        pairs: &[(u16, u16)],
    ) -> Option<Self> {
        if pairs.is_empty() {
            let n = parent_slice.len().min(c_len);
            let one_to_one: Vec<(u16, u16)> = (0..n)
                .filter_map(|i| u16::try_from(i).ok().map(|v| (v, v)))
                .collect();
            Self::from_pairs(parent_slice, c_len, &one_to_one)
        } else {
            Self::from_pairs(parent_slice, c_len, pairs)
        }
    }

    /// Builds a [`Self`] directly by aligning cassette-stripped `parent_slice` onto `centroid`.
    #[must_use]
    pub fn build(parent_slice: &[Residue], centroid: &[Residue]) -> Option<Self> {
        let c_len = centroid.len();
        if parent_slice.is_empty() || c_len == 0 {
            return None;
        }
        let mut pairs = Vec::with_capacity(parent_slice.len().min(c_len));
        match classify_pre_gotoh_projection(parent_slice, centroid) {
            Some(
                PreGotohProjectionKind::ExactIdentity
                | PreGotohProjectionKind::UngappedSubstitutions,
            ) => {
                let n = parent_slice.len().min(c_len);
                for idx in 0..n {
                    if let Ok(i_u16) = u16::try_from(idx) {
                        pairs.push((i_u16, i_u16));
                    }
                }
            }
            Some(PreGotohProjectionKind::UniqueSubstring {
                src_start,
                dst_start,
                len,
            }) => {
                for off in 0..len {
                    if let (Ok(p_u16), Ok(c_u16)) = (
                        u16::try_from(src_start + off),
                        u16::try_from(dst_start + off),
                    ) {
                        pairs.push((p_u16, c_u16));
                    }
                }
            }
            None => {
                let mut aligner = AlignerScratch::new();
                align_query_to_centroid_pairs_into(
                    parent_slice,
                    centroid,
                    None,
                    &mut aligner,
                    &mut pairs,
                );
            }
        }
        Self::from_pairs(parent_slice, c_len, &pairs)
    }

    /// Returns the forward-order monotonic `(p_idx, c_idx)` aligned pairs for the parent.
    #[inline]
    #[must_use]
    pub fn parent_pairs(&self) -> &[(u16, u16)] {
        &self.parent_pairs
    }

    /// Returns the cassette-stripped parent residue slice backing this projection.
    #[inline]
    #[must_use]
    pub fn parent_slice(&self) -> &[Residue] {
        &self.parent_slice
    }
}

/// Cohesive parameters for [`project_candidate_via_parent_to_centroid_pairs_into`].
#[derive(Copy, Clone)]
pub struct ParentMediatedProjectionRequest<'a> {
    pub cand_slice: &'a [Residue],
    pub parent: &'a ParentCentroidProjection,
    pub mode: ParentMediatedProjectionMode,
    pub min_aligned_cols: u16,
}

/// Outcome of [`project_candidate_via_parent_to_centroid_pairs_into`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ParentMediatedProjectionOutcome {
    /// Candidate failed homology or coverage floors; caller should fall back to direct
    /// `cand <-> centroid` alignment.
    FallbackToDirectCentroid = 0,
    /// Candidate projected cleanly onto `parent_to_col` via Path 1 (`O(L)` zero-DP fast-path)
    /// and the parent itself maps 1:1 onto the centroid (`cand_idx == col_idx`).
    ProjectedOneToOneToCentroid = 1,
    /// Candidate projected cleanly onto `parent_to_col` into `out_pairs` (Path 1 or Path 2).
    ProjectedIntoPairs = 2,
}

fn try_project_via_parent_fast_path(
    req: ParentMediatedProjectionRequest<'_>,
    out_pairs: &mut Vec<(u16, u16)>,
) -> Option<ParentMediatedProjectionOutcome> {
    let cand_slice = req.cand_slice;
    let parent_slice = &req.parent.parent_slice;
    if cand_slice.len() != parent_slice.len() {
        return None;
    }
    let min_cols = usize::from(req.min_aligned_cols);
    let min_id_pct = req.mode.min_pair_id_pct();
    let exact = match classify_pre_gotoh_projection(cand_slice, parent_slice) {
        Some(PreGotohProjectionKind::ExactIdentity) => cand_slice.len(),
        Some(PreGotohProjectionKind::UngappedSubstitutions) => cand_slice
            .iter()
            .zip(parent_slice.iter())
            .filter(|&(a, b)| a == b)
            .count(),
        Some(PreGotohProjectionKind::UniqueSubstring { .. }) | None => return None,
    };
    if pct_id_from_counts(exact, cand_slice.len()) < min_id_pct
        || req.parent.parent_pairs.len() < min_cols
    {
        return Some(ParentMediatedProjectionOutcome::FallbackToDirectCentroid);
    }
    if req.parent.is_one_to_one_to_centroid {
        return Some(ParentMediatedProjectionOutcome::ProjectedOneToOneToCentroid);
    }
    out_pairs.clear();
    out_pairs.extend_from_slice(&req.parent.parent_pairs);
    Some(ParentMediatedProjectionOutcome::ProjectedIntoPairs)
}

fn compose_cand_parent_pairs_onto_centroid(
    parent_to_col: &[Option<u16>],
    cand_parent_pairs: &[(u16, u16)],
    mapped_to_centroid: usize,
    out_pairs: &mut Vec<(u16, u16)>,
) -> ParentMediatedProjectionOutcome {
    out_pairs.clear();
    out_pairs.reserve(mapped_to_centroid);
    let mut prev_mapped: Option<(u16, u16, u16)> = None;
    for &(q_u16, p_u16) in cand_parent_pairs {
        let Some(c_u16) = parent_to_col.get(usize::from(p_u16)).copied().flatten() else {
            continue;
        };
        if let Some((prev_q, prev_p, prev_c)) = prev_mapped
            && p_u16 == prev_p.saturating_add(1)
            && c_u16 > prev_c.saturating_add(1)
        {
            let gap_q = q_u16.saturating_sub(prev_q.saturating_add(1));
            let gap_c = c_u16.saturating_sub(prev_c.saturating_add(1));
            if gap_q > 0 && gap_q == gap_c {
                for off in 1..=gap_q {
                    out_pairs.push((prev_q.saturating_add(off), prev_c.saturating_add(off)));
                }
            }
        }
        out_pairs.push((q_u16, c_u16));
        prev_mapped = Some((q_u16, p_u16, c_u16));
    }
    if out_pairs.is_empty() {
        ParentMediatedProjectionOutcome::FallbackToDirectCentroid
    } else {
        ParentMediatedProjectionOutcome::ProjectedIntoPairs
    }
}

/// Composes explicit deterministic `(q_local, p_local)` candidate-to-parent pairs directly onto
/// `parent`'s fixed `parent -> centroid` column map with zero Gotoh DP (`Bug 1.6`).
///
/// Always returns [`ParentMediatedProjectionOutcome::ProjectedIntoPairs`] (leaving `out_pairs`
/// with only the exact surviving centroid-mapped pairs, even if fewer than `min_aligned_cols`,
/// so extreme deletions fail closed as `UnalignedOutlier` rather than triggering Gotoh fallback).
pub fn project_explicit_cand_parent_pairs_to_centroid_into(
    parent: &ParentCentroidProjection,
    explicit_cand_parent_pairs: &[(u16, u16)],
    out_pairs: &mut Vec<(u16, u16)>,
) -> ParentMediatedProjectionOutcome {
    let mapped_to_centroid = explicit_cand_parent_pairs
        .iter()
        .filter(|&&(_, p_u16)| {
            parent
                .parent_to_col
                .get(usize::from(p_u16))
                .copied()
                .flatten()
                .is_some()
        })
        .count();
    let _ = compose_cand_parent_pairs_onto_centroid(
        &parent.parent_to_col,
        explicit_cand_parent_pairs,
        mapped_to_centroid,
        out_pairs,
    );
    ParentMediatedProjectionOutcome::ProjectedIntoPairs
}

/// Projects `req.cand_slice` onto the cluster centroid strictly through `req.parent`'s fixed
/// `parent -> centroid` map using the dual-path kernel (`INV-3`):
/// 1. `O(L)` zero-DP fast-path for BLOSUM62-certified `ExactIdentity` / `UngappedSubstitutions`
///    satisfying `mode.min_pair_id_pct()` and `min_aligned_cols`.
/// 2. General indel-safe path aligning `cand_slice <-> parent_slice` directly and composing
///    `(q, p) -> (q, parent_to_col[p])` (with exact-length restoration filling) under the exact
///    same identity and coverage floors.
pub fn project_candidate_via_parent_to_centroid_pairs_into(
    req: ParentMediatedProjectionRequest<'_>,
    aligner: &mut AlignerScratch,
    cand_parent_pairs_buf: &mut Vec<(u16, u16)>,
    out_pairs: &mut Vec<(u16, u16)>,
) -> ParentMediatedProjectionOutcome {
    let cand_slice = req.cand_slice;
    let parent_slice = &req.parent.parent_slice;
    if cand_slice.is_empty() || parent_slice.is_empty() {
        return ParentMediatedProjectionOutcome::FallbackToDirectCentroid;
    }
    // Path 1: O(L) zero-DP fast-path with uniform identity & coverage floors.
    if let Some(outcome) = try_project_via_parent_fast_path(req, out_pairs) {
        return outcome;
    }

    // Path 2: General indel-safe direct `cand <-> parent` alignment composed onto `parent_to_col`.
    align_query_to_centroid_pairs_into(
        cand_slice,
        parent_slice,
        None,
        aligner,
        cand_parent_pairs_buf,
    );
    if cand_parent_pairs_buf.is_empty() {
        return ParentMediatedProjectionOutcome::FallbackToDirectCentroid;
    }
    let mut exact_matches = 0usize;
    let mut mapped_to_centroid = 0usize;
    for &(q_u16, p_u16) in cand_parent_pairs_buf.iter() {
        let q_idx = usize::from(q_u16);
        let p_idx = usize::from(p_u16);
        if cand_slice
            .get(q_idx)
            .zip(parent_slice.get(p_idx))
            .is_some_and(|(a, b)| a == b)
        {
            exact_matches += 1;
        }
        if req
            .parent
            .parent_to_col
            .get(p_idx)
            .copied()
            .flatten()
            .is_some()
        {
            mapped_to_centroid += 1;
        }
    }
    if pct_id_from_counts(exact_matches, cand_parent_pairs_buf.len()) < req.mode.min_pair_id_pct()
        || mapped_to_centroid < usize::from(req.min_aligned_cols)
    {
        return ParentMediatedProjectionOutcome::FallbackToDirectCentroid;
    }
    compose_cand_parent_pairs_onto_centroid(
        &req.parent.parent_to_col,
        cand_parent_pairs_buf,
        mapped_to_centroid,
        out_pairs,
    )
}
