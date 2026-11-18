//! Canonical Sequence-Verified 3D-Atom <-> MSA-Column Scene Projection (`pvault_3d::projection`,
//! `INV-SCENE-PROJ-NO-LEN-SHORTCUT-1`).
//!
//! Consolidates 3D structure-to-cluster-MSA coordinate mapping across native and `wasm32`
//! callers without ever assuming `0..L` identity from bare length coincidence
//! (`brick_len == m`, `n == m`, or `poly_span_len == m`) when authentic sequence residues
//! are present.

use crate::nerf::PolymerGapRun;
use pvault_core::types::{
    CanonicalPos1, CanonicalSpan0, CentroidCol, CentroidCol0, ClusterId, FrameProjection,
    ModelAtom, ModelAtomIdx0, Residue, canonicalize_polymer_gap_runs, polymer_offset_0based_slice,
    polymer_span_len_slice,
};

const MIN_FRAME_PROJECTION_SUBSTRING_LEN: usize = 12;

/// Canonical domain-brick coordinate descriptor for scene-to-MSA projection.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SceneDomainBrick {
    pub cluster_id: Option<ClusterId>,
    pub canonical_span0: Option<CanonicalSpan0>,
}

/// Borrowed input specification for [`project_3d_scene_to_msa`].
#[derive(Copy, Clone, Debug)]
pub struct SceneMsaProjectionSpec<'a> {
    pub atom_count: usize,
    pub msa_col_count: usize,
    pub atom_residues: &'a [Residue],
    pub has_authentic_atom_seq: bool,
    pub centroid_residues: &'a [Residue],
    pub consensus_fallback_residues: &'a [Residue],
    pub gapped_centroid_ascii: &'a str,
    pub target_aligned_cols: &'a str,
    pub domain_start_1based: Option<CanonicalPos1>,
    pub active_profile_domain_start_1based: Option<CanonicalPos1>,
    pub active_cluster_id: Option<ClusterId>,
    pub domain_bricks: &'a [SceneDomainBrick],
    pub polymer_gap_runs: &'a [PolymerGapRun],
}

/// Bidirectional `0-based` mapping between `ModelAtomIdx0` (`0..atom_count`) and
/// `CentroidCol0` (`0..msa_col_count`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SceneAtomMsaMap {
    pub atom_to_msa: Vec<Option<CentroidCol0>>,
    pub msa_to_atom: Vec<Option<ModelAtomIdx0>>,
}

impl SceneAtomMsaMap {
    #[inline]
    #[must_use]
    pub fn empty(atom_count: usize, msa_col_count: usize) -> Self {
        Self {
            atom_to_msa: vec![None; atom_count],
            msa_to_atom: vec![None; msa_col_count],
        }
    }

    fn from_atom_to_msa(atom_to_msa: Vec<Option<CentroidCol0>>, msa_col_count: usize) -> Self {
        let mut msa_to_atom = vec![None; msa_col_count];
        for (atom_idx, col_opt) in atom_to_msa.iter().copied().enumerate() {
            if let Some(col) = col_opt {
                let c_usize = col.as_usize();
                if c_usize < msa_col_count
                    && msa_to_atom[c_usize].is_none()
                    && let Some(atom_id) = ModelAtomIdx0::try_from_usize(atom_idx)
                {
                    msa_to_atom[c_usize] = Some(atom_id);
                }
            }
        }
        Self {
            atom_to_msa,
            msa_to_atom,
        }
    }
}

/// Projects 3D modeled atoms (`0..spec.atom_count`) onto cluster MSA columns
/// (`0..spec.msa_col_count`), enforcing sequence homology verification via [`FrameProjection`]
/// whenever authentic sequence residues exist (`INV-SCENE-PROJ-NO-LEN-SHORTCUT-1`).
#[must_use]
pub fn project_3d_scene_to_msa(raw_spec: &SceneMsaProjectionSpec<'_>) -> SceneAtomMsaMap {
    let n = raw_spec.atom_count;
    let m = raw_spec.msa_col_count;
    if n == 0 || m == 0 {
        return SceneAtomMsaMap::empty(n, m);
    }
    let canon_gaps = canonicalize_polymer_gap_runs(raw_spec.polymer_gap_runs, n);
    let spec = SceneMsaProjectionSpec {
        polymer_gap_runs: canon_gaps.as_ref(),
        ..*raw_spec
    };

    if let Some(cols) = scan_gapped_non_gap_cols(spec.gapped_centroid_ascii, n, m) {
        return SceneAtomMsaMap::from_atom_to_msa(cols, m);
    }
    if n != m
        && let Some(cols) = scan_gapped_non_gap_cols(spec.target_aligned_cols, n, m)
    {
        return SceneAtomMsaMap::from_atom_to_msa(cols, m);
    }
    if let Some(cid) = spec.active_cluster_id
        && let Some(brick_cols) = project_matching_bricks(&spec, cid)
    {
        return SceneAtomMsaMap::from_atom_to_msa(brick_cols, m);
    }

    let has_seq = spec.has_authentic_atom_seq
        && spec.atom_residues.len() >= n
        && spec.centroid_residues.len() == m;
    if !has_seq && spec.polymer_gap_runs.is_empty() && n == m {
        let cols = (0..n).map(CentroidCol0::try_from_usize).collect();
        return SceneAtomMsaMap::from_atom_to_msa(cols, m);
    }

    let poly_span_len = polymer_span_len_slice(spec.polymer_gap_runs, n);
    let cols = if poly_span_len <= m {
        project_cropped_or_equal_subdomain(&spec, has_seq, poly_span_len)
    } else {
        project_full_chain_over_domain(&spec, has_seq)
    };
    SceneAtomMsaMap::from_atom_to_msa(cols, m)
}

fn scan_gapped_non_gap_cols(
    gapped_ascii: &str,
    expected_n: usize,
    m: usize,
) -> Option<Vec<Option<CentroidCol0>>> {
    if gapped_ascii.len() != m || !gapped_ascii.bytes().any(|b| b == b'-' || b == b'.') {
        return None;
    }
    let mut non_gap_cols = Vec::with_capacity(expected_n);
    for (col_idx, b) in gapped_ascii.bytes().enumerate() {
        if b != b'-' && b != b'.' && !b.is_ascii_whitespace() {
            non_gap_cols.push(CentroidCol0::try_from_usize(col_idx));
        }
    }
    (non_gap_cols.len() == expected_n).then_some(non_gap_cols)
}

fn find_unique_residue_subslice(haystack: &[Residue], needle: &[Residue]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    let mut found: Option<usize> = None;
    for (idx, win) in haystack.windows(needle.len()).enumerate() {
        if win == needle {
            if found.is_some() {
                return None;
            }
            found = Some(idx);
        }
    }
    found
}

fn align_residues_to_msa_cols(
    struct_slice: &[Residue],
    centroid_ref: &[Residue],
) -> Vec<Option<CentroidCol0>> {
    let n = struct_slice.len();
    let m = centroid_ref.len();
    if n == 0 || m == 0 {
        return vec![None; n];
    }
    if n.min(m) < MIN_FRAME_PROJECTION_SUBSTRING_LEN
        && struct_slice.iter().copied().all(Residue::is_canonical)
        && centroid_ref.iter().copied().all(Residue::is_canonical)
    {
        if n <= m {
            if let Some(sub_off) = find_unique_residue_subslice(centroid_ref, struct_slice) {
                return (0..n)
                    .map(|r| {
                        let col = sub_off + r;
                        (col < m)
                            .then(|| CentroidCol0::try_from_usize(col))
                            .flatten()
                    })
                    .collect();
            }
        } else if let Some(sub_off) = find_unique_residue_subslice(struct_slice, centroid_ref) {
            return (0..n)
                .map(|r| {
                    r.checked_sub(sub_off)
                        .filter(|&c| c < m)
                        .and_then(CentroidCol0::try_from_usize)
                })
                .collect();
        }
    }
    let proj = FrameProjection::<ModelAtom, CentroidCol>::build(struct_slice, centroid_ref);
    (0..n).map(|r| proj.project_raw_0based(r)).collect()
}

fn modeled_range_for_canonical_window(
    n: usize,
    struct_start0: usize,
    gap_runs: &[PolymerGapRun],
    win_start0: usize,
    win_len: usize,
) -> (usize, usize) {
    let win_end0 = win_start0.saturating_add(win_len);
    let mut local_s = n;
    let mut local_e = 0;
    for r in 0..n {
        let abs_pos0 = struct_start0.saturating_add(polymer_offset_0based_slice(gap_runs, r));
        if abs_pos0 >= win_end0 {
            break;
        }
        if abs_pos0 >= win_start0 {
            if local_s == n {
                local_s = r;
            }
            local_e = r + 1;
        }
    }
    (local_s, local_e)
}

fn verify_one_to_one_offset_projection(
    seq_slice: &[Residue],
    centroid_ref: &[Residue],
    local_s: usize,
    local_e: usize,
    struct_start0: usize,
    brick_start0: usize,
    gap_runs: &[PolymerGapRun],
) -> Option<Vec<Option<CentroidCol0>>> {
    let m = centroid_ref.len();
    let mut modeled_ref = Vec::with_capacity(local_e - local_s);
    let mut cols = Vec::with_capacity(local_e - local_s);
    for r in local_s..local_e {
        let abs_pos0 = struct_start0.saturating_add(polymer_offset_0based_slice(gap_runs, r));
        let col = abs_pos0.checked_sub(brick_start0)?;
        if col >= m {
            return None;
        }
        modeled_ref.push(centroid_ref[col]);
        cols.push(CentroidCol0::try_from_usize(col));
    }
    FrameProjection::<ModelAtom, CentroidCol>::build(seq_slice, &modeled_ref)
        .is_one_to_one()
        .then_some(cols)
}

fn project_matching_bricks(
    spec: &SceneMsaProjectionSpec<'_>,
    cid: ClusterId,
) -> Option<Vec<Option<CentroidCol0>>> {
    let n = spec.atom_count;
    let m = spec.msa_col_count;
    let struct_start0 = spec
        .domain_start_1based
        .map_or(0, |p| p.to_0based().as_usize());
    let poly_span_len = polymer_span_len_slice(spec.polymer_gap_runs, n);
    let has_seq = spec.has_authentic_atom_seq
        && spec.atom_residues.len() >= n
        && spec.centroid_residues.len() == m;

    let mut matched_any = false;
    let mut out = vec![None; n];
    for brick in spec.domain_bricks {
        if brick.cluster_id != Some(cid) {
            continue;
        }
        matched_any = true;
        let (brick_start0, brick_len) = brick
            .canonical_span0
            .map_or((0, poly_span_len.max(1)), |s| {
                (s.start().as_usize(), s.len())
            });
        let (local_s, local_e) = modeled_range_for_canonical_window(
            n,
            struct_start0,
            spec.polymer_gap_runs,
            brick_start0,
            brick_len,
        );
        if local_s >= local_e {
            continue;
        }
        if has_seq {
            if brick_len == m
                && let Some(verified) = verify_one_to_one_offset_projection(
                    &spec.atom_residues[local_s..local_e],
                    spec.centroid_residues,
                    local_s,
                    local_e,
                    struct_start0,
                    brick_start0,
                    spec.polymer_gap_runs,
                )
            {
                out[local_s..local_e].copy_from_slice(&verified);
                continue;
            }
            let mapped = align_residues_to_msa_cols(
                &spec.atom_residues[local_s..local_e],
                spec.centroid_residues,
            );
            out[local_s..local_e].copy_from_slice(&mapped);
        } else if brick_len == m {
            for (r, slot) in out.iter_mut().enumerate().take(local_e).skip(local_s) {
                let abs_pos0 = struct_start0
                    .saturating_add(polymer_offset_0based_slice(spec.polymer_gap_runs, r));
                let msa_idx = abs_pos0.saturating_sub(brick_start0);
                if msa_idx < m {
                    *slot = CentroidCol0::try_from_usize(msa_idx);
                }
            }
        } else if spec.has_authentic_atom_seq
            && spec.atom_residues.len() >= local_e
            && spec.consensus_fallback_residues.len() == m
        {
            let mapped = align_residues_to_msa_cols(
                &spec.atom_residues[local_s..local_e],
                spec.consensus_fallback_residues,
            );
            out[local_s..local_e].copy_from_slice(&mapped);
        }
    }
    matched_any.then_some(out)
}

fn project_cropped_or_equal_subdomain(
    spec: &SceneMsaProjectionSpec<'_>,
    has_seq: bool,
    poly_span_len: usize,
) -> Vec<Option<CentroidCol0>> {
    let n = spec.atom_count;
    let m = spec.msa_col_count;
    let struct_start0 = spec
        .domain_start_1based
        .map_or(0, |p| p.to_0based().as_usize());

    if has_seq {
        for base_col0 in [struct_start0, 0] {
            if (spec.domain_start_1based.is_some()
                || n >= MIN_FRAME_PROJECTION_SUBSTRING_LEN
                || !spec.polymer_gap_runs.is_empty())
                && base_col0.saturating_add(poly_span_len) <= m
            {
                let modeled_ref: Vec<Residue> = (0..n)
                    .map(|r| {
                        spec.centroid_residues
                            [base_col0 + polymer_offset_0based_slice(spec.polymer_gap_runs, r)]
                    })
                    .collect();
                if FrameProjection::<ModelAtom, CentroidCol>::build(
                    &spec.atom_residues[..n],
                    &modeled_ref,
                )
                .is_one_to_one()
                {
                    return (0..n)
                        .map(|r| {
                            CentroidCol0::try_from_usize(
                                base_col0 + polymer_offset_0based_slice(spec.polymer_gap_runs, r),
                            )
                        })
                        .collect();
                }
            }
            if struct_start0 == 0 || poly_span_len != m {
                break;
            }
        }
        let mapped = align_residues_to_msa_cols(&spec.atom_residues[..n], spec.centroid_residues);
        if mapped.iter().any(Option::is_some) || n >= MIN_FRAME_PROJECTION_SUBSTRING_LEN {
            return mapped;
        }
    }
    if struct_start0.saturating_add(poly_span_len) <= m {
        return (0..n)
            .map(|r| {
                CentroidCol0::try_from_usize(
                    struct_start0 + polymer_offset_0based_slice(spec.polymer_gap_runs, r),
                )
            })
            .collect();
    }
    if poly_span_len == m {
        return (0..n)
            .map(|r| {
                CentroidCol0::try_from_usize(polymer_offset_0based_slice(spec.polymer_gap_runs, r))
            })
            .collect();
    }
    if spec.has_authentic_atom_seq
        && spec.atom_residues.len() >= n
        && spec.consensus_fallback_residues.len() == m
    {
        return align_residues_to_msa_cols(
            &spec.atom_residues[..n],
            spec.consensus_fallback_residues,
        );
    }
    vec![None; n]
}

fn project_full_chain_over_domain(
    spec: &SceneMsaProjectionSpec<'_>,
    has_seq: bool,
) -> Vec<Option<CentroidCol0>> {
    let n = spec.atom_count;
    let m = spec.msa_col_count;
    let struct_start1 = spec.domain_start_1based.map_or(1, CanonicalPos1::get);
    let prof_start1 = spec
        .active_profile_domain_start_1based
        .map_or(struct_start1, CanonicalPos1::get);
    let dom_offset0 = usize::from(prof_start1.saturating_sub(struct_start1));
    let (dom_s, dom_e) =
        modeled_range_for_canonical_window(n, 0, spec.polymer_gap_runs, dom_offset0, m);

    if has_seq {
        if dom_s < dom_e {
            let modeled_ref: Vec<Residue> = (dom_s..dom_e)
                .filter_map(|r| {
                    let c = polymer_offset_0based_slice(spec.polymer_gap_runs, r)
                        .checked_sub(dom_offset0)?;
                    spec.centroid_residues.get(c).copied()
                })
                .collect();
            if modeled_ref.len() == dom_e - dom_s
                && FrameProjection::<ModelAtom, CentroidCol>::build(
                    &spec.atom_residues[dom_s..dom_e],
                    &modeled_ref,
                )
                .is_one_to_one()
            {
                return (0..n)
                    .map(|r| {
                        polymer_offset_0based_slice(spec.polymer_gap_runs, r)
                            .checked_sub(dom_offset0)
                            .filter(|&c| c < m)
                            .and_then(CentroidCol0::try_from_usize)
                    })
                    .collect();
            }
        }
        let mapped = align_residues_to_msa_cols(&spec.atom_residues[..n], spec.centroid_residues);
        if mapped.iter().any(Option::is_some) || n >= MIN_FRAME_PROJECTION_SUBSTRING_LEN {
            return mapped;
        }
    }
    (0..n)
        .map(|r| {
            polymer_offset_0based_slice(spec.polymer_gap_runs, r)
                .checked_sub(dom_offset0)
                .filter(|&c| c < m)
                .and_then(CentroidCol0::try_from_usize)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{SceneDomainBrick, SceneMsaProjectionSpec, project_3d_scene_to_msa};
    use pvault_core::types::{CanonicalSpan0, CentroidCol0, ClusterId, ModelAtomIdx0, Residue};

    fn parse_seq(raw: &str) -> Vec<Residue> {
        raw.bytes().filter_map(Residue::from_ascii).collect()
    }

    #[test]
    fn shifted_equal_length_98aa_never_shortcuts_to_diagonal_identity() {
        // 98-aa centroid [1..=98] with Met1 intact vs 98-aa 3D chain [2..=99] (Met1 cleaved, extra C-term G).
        let base_97 = "SYEIKNVADGYADIKGVNTFDVVWGKVRGPAYFKLQPGDTVTVEADKIGPEAYQKLIKDGKVTFEVKPGSKFTIEAKDGPAAYKKLVKDGKVTFEVK";
        assert_eq!(base_97.len(), 97);
        let centroid_98 = parse_seq(&format!("M{base_97}"));
        let chain_98 = parse_seq(&format!("{base_97}G"));
        assert_eq!(centroid_98.len(), 98);
        assert_eq!(chain_98.len(), 98);

        let cid = ClusterId::new(7).expect("cid");
        let bricks = [SceneDomainBrick {
            cluster_id: Some(cid),
            canonical_span0: CanonicalSpan0::from_raw(0, 98),
        }];

        // Test BOTH with a matching equal-length brick AND without bricks (`n == m == 98`).
        for brick_slice in [&bricks[..], &[][..]] {
            let map = project_3d_scene_to_msa(&SceneMsaProjectionSpec {
                atom_count: 98,
                msa_col_count: 98,
                atom_residues: &chain_98,
                has_authentic_atom_seq: true,
                centroid_residues: &centroid_98,
                consensus_fallback_residues: &[],
                gapped_centroid_ascii: "",
                target_aligned_cols: "",
                domain_start_1based: None,
                active_profile_domain_start_1based: None,
                active_cluster_id: Some(cid),
                domain_bricks: brick_slice,
                polymer_gap_runs: &[],
            });

            // Atom 0 ('S') must align to MSA col 1 ('S'), NOT col 0 ('M')!
            assert_eq!(map.atom_to_msa[0], CentroidCol0::new(1));
            assert_eq!(map.atom_to_msa[96], CentroidCol0::new(97));
            // Trailing extra 'G' at atom 97 is an overhang outside centroid [1..=98].
            assert_eq!(map.atom_to_msa[97], None);
            // MSA col 0 ('M') is unmodeled in the cleaved 3D chain.
            assert_eq!(map.msa_to_atom[0], None);
            assert_eq!(map.msa_to_atom[1], ModelAtomIdx0::new(0));
        }
    }
}
