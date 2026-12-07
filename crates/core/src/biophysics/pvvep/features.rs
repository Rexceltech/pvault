//! Exact `fp32` Zero-WT-Leakage Node Featurization, Unified `k`-Neighbor Dual-Graph Builder,
//! and On-Device 25-Pair Gaussian RBF / `SE(3)` Frame / Backbone Torsion Geometry
//! (`pvault_core::biophysics::pvvep::features`, `INV-VEP-RUST-ZERO-LEAK-1`, `INV-VEP-RUST-GRAPH-1`).

use super::types::{
    NUM_AA_CHANNELS, NUM_PHYLO_SHELLS, NUM_TIER_SCALAR_CHANNELS, PvvepApcMiCsr, PvvepError,
    PvvepModalityRegime, PvvepProteinInput, PvvepStructureModality, STATE3DI_UNMODELED_CODE,
    VEP_BASE_NODE_DIM, VEP_DEFAULT_K_NEIGHBORS, VEP_DEFAULT_MAX_REL_POS, VEP_DEFAULT_NUM_RBF,
    VEP_DUAL_3D_NEIGHBORS, VEP_DUAL_APCMI_NEIGHBORS, VEP_EDGE_SCALAR_DIM, VEP_MSA_APCMI_NEIGHBORS,
    VEP_MSA_LOCAL_NEIGHBORS, VEP_NODE_IN_DIM, VEP_NUM_PAIR_ATOMS, VEP_SE3_EDGE_DIM,
    compute_vep_edge_in_dim, unpack_dssp_3di_u8,
};
use crate::simd::blis_gemm::exp_neg_f32;
use core::cmp::Ordering;
use std::collections::BinaryHeap;

pub(super) const FRAME_EPS: f32 = 1.0e-6;

/// Exact Dauparas et al. (2022) 25 atom-pair source indices over `(N=0, CA=1, C=2, O=3, CB=4)`,
/// matching `features.py::PAIR_25_SRC_ATOM` bit-for-bit.
pub const PAIR_25_SRC_ATOM: [usize; VEP_NUM_PAIR_ATOMS] = [
    1, 0, 2, 3, 4, 1, 1, 1, 1, 0, 0, 0, 4, 4, 3, 0, 2, 3, 4, 2, 3, 4, 2, 3, 2,
];

/// Exact Dauparas et al. (2022) 25 atom-pair destination indices over `(N=0, CA=1, C=2, O=3, CB=4)`,
/// matching `features.py::PAIR_25_DST_ATOM` bit-for-bit.
pub const PAIR_25_DST_ATOM: [usize; VEP_NUM_PAIR_ATOMS] = [
    1, 0, 2, 3, 4, 0, 2, 3, 4, 2, 3, 4, 2, 3, 2, 1, 1, 1, 1, 0, 0, 0, 4, 4, 3,
];

/// Typed neighbor-budget configuration for unified `k`-neighbor dual-graph construction.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DualGraphConfig {
    pub k_neighbors: usize,
    pub dual_3d_k: usize,
    pub dual_apcmi_k: usize,
    pub msa_local_k: usize,
    pub msa_apcmi_k: usize,
    pub num_rbf: usize,
    pub max_rel_pos: usize,
}

impl DualGraphConfig {
    /// Constructs a canonical dual-graph configuration matching `features.py::DualGraphConfig::for_k`.
    #[inline]
    #[must_use]
    pub const fn for_k(k_neighbors: usize, num_rbf: usize, max_rel_pos: usize) -> Self {
        if k_neighbors == VEP_DEFAULT_K_NEIGHBORS {
            Self {
                k_neighbors,
                dual_3d_k: VEP_DUAL_3D_NEIGHBORS,
                dual_apcmi_k: VEP_DUAL_APCMI_NEIGHBORS,
                msa_local_k: VEP_MSA_LOCAL_NEIGHBORS,
                msa_apcmi_k: VEP_MSA_APCMI_NEIGHBORS,
                num_rbf,
                max_rel_pos,
            }
        } else {
            let dual_3d = {
                let v = (k_neighbors * 3) / 4;
                if v < 1 { 1 } else { v }
            };
            let msa_loc = {
                let v = (k_neighbors * 3) / 8;
                if v < 1 { 1 } else { v }
            };
            Self {
                k_neighbors,
                dual_3d_k: dual_3d,
                dual_apcmi_k: k_neighbors.saturating_sub(dual_3d),
                msa_local_k: msa_loc,
                msa_apcmi_k: k_neighbors.saturating_sub(msa_loc),
                num_rbf,
                max_rel_pos,
            }
        }
    }
}

impl Default for DualGraphConfig {
    fn default() -> Self {
        Self::for_k(
            VEP_DEFAULT_K_NEIGHBORS,
            VEP_DEFAULT_NUM_RBF,
            VEP_DEFAULT_MAX_REL_POS,
        )
    }
}

/// Flat contiguous 1D dual-graph tensors `[L * K]` matching `features.py::build_dual_graph_numpy`.
#[derive(Clone, Debug)]
pub struct DualGraphTensors {
    pub seq_len: usize,
    pub k_neighbors: usize,
    /// Neighbor destination indices in `0..seq_len` (`0` on masked slots).
    pub nbr_idx: Vec<u32>,
    /// Valid edge mask (`false` on padded slots).
    pub edge_mask: Vec<bool>,
    /// True iff `use_3d && edge_mask && coord_mask[i] && coord_mask[j]`.
    pub has_3d_edge: Vec<bool>,
    /// Exact reciprocal edge slot `t` in `0..K` where `nbr_idx[j, t] == i`, or `-1` if non-reciprocal.
    pub rev_edge_slot: Vec<i16>,
    /// Positive APC-MI coevolution scalar attached to each matching edge (`0.0` otherwise).
    pub apc_mi_val: Vec<f32>,
}

#[inline]
pub(super) fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub(super) fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0].mul_add(b[0], a[1].mul_add(b[1], a[2] * b[2]))
}

#[inline]
pub(super) fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub(super) fn dist_sq3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx.mul_add(dx, dy.mul_add(dy, dz * dz))
}

/// Exact Dauparas et al. (2022) virtual $C_\beta$ coordinate matching `features.py`.
#[inline]
#[must_use]
pub fn dauparas_virtual_cb_xyz(n: [f32; 3], ca: [f32; 3], c_xyz: [f32; 3]) -> [f32; 3] {
    let b = sub3(ca, n);
    let c = sub3(c_xyz, ca);
    let a = cross3(b, c);
    [
        (-0.582_734_3_f32).mul_add(
            a[0],
            0.568_028_3_f32.mul_add(b[0], (-0.540_674_7_f32).mul_add(c[0], ca[0])),
        ),
        (-0.582_734_3_f32).mul_add(
            a[1],
            0.568_028_3_f32.mul_add(b[1], (-0.540_674_7_f32).mul_add(c[1], ca[1])),
        ),
        (-0.582_734_3_f32).mul_add(
            a[2],
            0.568_028_3_f32.mul_add(b[2], (-0.540_674_7_f32).mul_add(c[2], ca[2])),
        ),
    ]
}

#[inline]
pub(super) fn nan_to_num(v: f32, nan_val: f32, posinf_val: f32, neginf_val: f32) -> f32 {
    if v.is_nan() {
        nan_val
    } else if v.is_infinite() {
        if v.is_sign_positive() {
            posinf_val
        } else {
            neginf_val
        }
    } else {
        v
    }
}

fn write_3d_base_node_block(
    l: usize,
    s3d: &super::types::PvvepStruct3dInput<'_>,
    clean_coord_mask: &[bool],
    dst_node_in: &mut [f32],
) {
    if !clean_coord_mask.iter().any(|&m| m) {
        return;
    }
    let mod_idx = s3d.modality.index().min(2);
    let exp_res =
        if s3d.modality == PvvepStructureModality::Experimental && s3d.resolution_hundredths > 0 {
            (f32::from(s3d.resolution_hundredths) / 400.0_f32).min(1.0_f32)
        } else {
            0.0_f32
        };

    for i in 0..l {
        if !clean_coord_mask[i] {
            continue;
        }
        let row = &mut dst_node_in[i * VEP_NODE_IN_DIM..(i + 1) * VEP_NODE_IN_DIM];
        let (dssp_code, s3di_code) = if let Some(packed_slice) = s3d.dssp_3di_u8 {
            let (d, s) = unpack_dssp_3di_u8(packed_slice[i]);
            (usize::from(d), usize::from(s.min(STATE3DI_UNMODELED_CODE)))
        } else {
            (0usize, usize::from(STATE3DI_UNMODELED_CODE))
        };
        row[dssp_code] = 1.0_f32;
        row[4 + s3di_code] = 1.0_f32;

        if let Some(hse) = s3d.hse_up_down {
            row[26] = nan_to_num(hse[i * 2], 0.0, 1.0, 0.0).clamp(0.0, 1.0);
            row[27] = nan_to_num(hse[i * 2 + 1], 0.0, 1.0, 0.0).clamp(0.0, 1.0);
        }

        if s3d.modality == PvvepStructureModality::AlphaFold
            && let Some(plddt) = s3d.plddt
        {
            let p = nan_to_num(plddt[i], 0.0, 100.0, 0.0);
            row[28] = (p / 100.0_f32).clamp(0.0, 1.0);
            row[29] = 1.0_f32;
        }

        row[30 + mod_idx] = 1.0_f32;
        row[33] = exp_res;
        row[34] = 1.0_f32;
    }
}

fn write_msa_base_node_block(
    l: usize,
    msa: &super::types::PvvepPhyloMsaInput<'_>,
    dst_node_in: &mut [f32],
) {
    let neff_clean = nan_to_num(msa.tier_neff, 0.0, 1.0e4, 0.0).max(0.0);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "log1p(neff)/6 clamped to [0, 2] fits cleanly in f32"
    )]
    let tier_log1p_scaled = (f64::from(neff_clean).ln_1p() / 6.0).min(2.0) as f32;
    let shell_log_scaled: [f32; NUM_PHYLO_SHELLS] = core::array::from_fn(|sh| {
        let v = nan_to_num(msa.shell_log1p_neff[sh], 0.0, 12.0, 0.0).max(0.0);
        (v / 6.0_f32).min(2.0_f32)
    });
    let inv_255 = 1.0_f32 / 255.0_f32;

    for i in 0..l {
        let row = &mut dst_node_in[i * VEP_NODE_IN_DIM..(i + 1) * VEP_NODE_IN_DIM];
        row[107] = 1.0_f32; // has_msa_protein
        if !msa.has_msa_col[i] {
            continue;
        }
        for sh in 0..NUM_PHYLO_SHELLS {
            if let Some(prof) = msa.shell_profiles_u8[sh] {
                let src = &prof[i * NUM_AA_CHANNELS..(i + 1) * NUM_AA_CHANNELS];
                let dst_off = 35 + sh * NUM_AA_CHANNELS;
                let mut sum_u32 = 0u32;
                for a in 0..NUM_AA_CHANNELS {
                    let b = src[a];
                    sum_u32 += u32::from(b);
                    row[dst_off + a] = f32::from(b) * inv_255;
                }
                if sum_u32 > 0 {
                    row[95 + sh] = 1.0_f32;
                }
            }
            row[98 + sh] = shell_log_scaled[sh];
        }
        row[101] = tier_log1p_scaled;
        if let Some(sc) = msa.tier_scalars {
            let s_base = i * NUM_TIER_SCALAR_CHANNELS;
            for c in 0..NUM_TIER_SCALAR_CHANNELS {
                row[102 + c] = nan_to_num(sc[s_base + c], 0.0, 5.0, 0.0).clamp(-5.0, 5.0);
            }
        }
        row[106] = 1.0_f32; // has_msa_col
    }
}

/// Populates flat `[L * 126]` encoder node input buffer's first `117` base channels matching
/// `features.py::build_compact_sample_numpy` bit-for-bit (zero WT/B-factor/PVTOPO leakage).
///
/// Leaves columns `[117..126)` zeroed for [`compute_backbone_torsions_and_frames`].
pub fn build_base_node_features_into(
    input: &PvvepProteinInput<'_>,
    regime: PvvepModalityRegime,
    clean_coord_mask: &[bool],
    dst_node_in: &mut Vec<f32>,
) -> Result<(), PvvepError> {
    let l = input.seq_len;
    dst_node_in.clear();
    dst_node_in.resize(l * VEP_NODE_IN_DIM, 0.0_f32);

    if regime.uses_3d()
        && let Some(ref s3d) = input.struct_3d
    {
        write_3d_base_node_block(l, s3d, clean_coord_mask, dst_node_in);
    }
    if regime.uses_msa()
        && let Some(ref msa) = input.phylo_msa
    {
        write_msa_base_node_block(l, msa, dst_node_in);
    }

    // Block 3: Full-sequence 1D positional encodings + modality regime one-hot (9 channels: [108..117))
    let denom = (input.orig_len.saturating_sub(1).max(1)) as f32;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "log1p(orig_len)/8 is strictly in [0, 3] and fits in f32"
    )]
    let log_len_feat = ((input.orig_len as f64).ln_1p() / 8.0) as f32;
    let reg_slot = 114 + regime.index();

    for i in 0..l {
        let row = &mut dst_node_in[i * VEP_NODE_IN_DIM..(i + 1) * VEP_NODE_IN_DIM];
        let pos_orig = (input.crop_start + i) as f32;
        let dist_c = denom - pos_orig;
        row[108] = (-pos_orig / 10.0_f32).exp();
        row[109] = (-pos_orig / 40.0_f32).exp();
        row[110] = (-dist_c / 10.0_f32).exp();
        row[111] = (-dist_c / 40.0_f32).exp();
        row[112] = pos_orig / denom;
        row[113] = log_len_feat;
        row[reg_slot] = 1.0_f32;
    }

    let _ = VEP_BASE_NODE_DIM;
    Ok(())
}

/// Ordered candidate for deterministic bounded max-heap 3D Cα k-NN (ties broken by smaller `idx`).
#[derive(Copy, Clone, Debug)]
pub(super) struct CaKnnCandidate {
    pub(super) dist_sq: f32,
    pub(super) idx: u32,
}

impl PartialEq for CaKnnCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.idx == other.idx && self.dist_sq.to_bits() == other.dist_sq.to_bits()
    }
}

impl Eq for CaKnnCandidate {}

impl PartialOrd for CaKnnCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for CaKnnCandidate {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist_sq
            .total_cmp(&other.dist_sq)
            .then_with(|| self.idx.cmp(&other.idx))
    }
}

fn fill_local_seq_candidates(i: usize, seq_len: usize, max_k: usize, out: &mut Vec<u32>) {
    out.clear();
    if seq_len <= 1 || max_k == 0 {
        return;
    }
    let mut radius = 1usize;
    while out.len() < max_k && radius < seq_len {
        if let Some(left) = i.checked_sub(radius) {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "seq_len <= MAX_VEP_SEQ_LEN = 2048 fits losslessly in u32"
            )]
            out.push(left as u32);
            if out.len() >= max_k {
                break;
            }
        }
        let right = i + radius;
        if right < seq_len {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "seq_len <= MAX_VEP_SEQ_LEN = 2048 fits losslessly in u32"
            )]
            out.push(right as u32);
        }
        radius += 1;
    }
}

fn extract_row_apcmi(
    csr: Option<PvvepApcMiCsr<'_>>,
    crop_start: usize,
    seq_len: usize,
    row_i: usize,
    max_k: usize,
    out: &mut Vec<(u32, f32)>,
) {
    out.clear();
    let Some(c) = csr else {
        return;
    };
    let eff_crop = if c.is_window_local { 0 } else { crop_start };
    let global_r = eff_crop + row_i;
    if global_r + 1 >= c.row_offsets.len() {
        return;
    }
    let e0 = c.row_offsets[global_r].saturating_sub(c.base_offset) as usize;
    let e1 = c.row_offsets[global_r + 1].saturating_sub(c.base_offset) as usize;
    if e1 <= e0 || e1 > c.edge_dst.len() || e1 > c.edge_val.len() {
        return;
    }
    for e in e0..e1 {
        let dst_raw = usize::from(c.edge_dst[e]);
        if dst_raw < eff_crop {
            continue;
        }
        let dst_local = dst_raw - eff_crop;
        if dst_local >= seq_len || dst_local == row_i {
            continue;
        }
        let val = c.edge_val[e];
        if !val.is_finite() || val <= 0.0 {
            continue;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "dst_local < seq_len <= 2048 fits losslessly in u32"
        )]
        out.push((dst_local as u32, val.clamp(0.0, 10.0)));
    }
    // Descending APC-MI value, ascending dst_local (matches np.lexsort((dst_k, -val_k))).
    out.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    // Deduplicate dst_local preserving highest value.
    let mut write = 0usize;
    for read in 0..out.len() {
        let cand = out[read];
        if out[..write].iter().any(|&(d, _)| d == cand.0) {
            continue;
        }
        out[write] = cand;
        write += 1;
        if write >= max_k {
            break;
        }
    }
    out.truncate(write);
}

#[expect(
    clippy::too_many_arguments,
    reason = "Matches _merge_candidate_lists_vectorized priority pool inputs"
)]
fn merge_row_neighbors(
    self_idx: u32,
    k_total: usize,
    primary: &[u32],
    primary_cap: usize,
    secondary: &[u32],
    secondary_cap: usize,
    fallback: &[u32],
    nbr_row: &mut [u32],
    mask_row: &mut [bool],
) {
    let mut count = 0usize;
    let push_unique = |cand: u32, count: &mut usize, nbr: &mut [u32], mask: &mut [bool]| -> bool {
        if *count >= k_total || cand == self_idx {
            return false;
        }
        if nbr[..*count].contains(&cand) {
            return false;
        }
        nbr[*count] = cand;
        mask[*count] = true;
        *count += 1;
        true
    };

    // 1. primary[..primary_cap]
    let p_head_len = primary.len().min(primary_cap);
    for &c in &primary[..p_head_len] {
        push_unique(c, &mut count, nbr_row, mask_row);
    }
    // 2. up to secondary_cap unique entries from secondary (deduped against p_head)
    let mut sec_added = 0usize;
    for &c in secondary {
        if sec_added >= secondary_cap || count >= k_total {
            break;
        }
        if push_unique(c, &mut count, nbr_row, mask_row) {
            sec_added += 1;
        }
    }
    // 3. primary[primary_cap..]
    if p_head_len < primary.len() {
        for &c in &primary[p_head_len..] {
            if count >= k_total {
                break;
            }
            push_unique(c, &mut count, nbr_row, mask_row);
        }
    }
    // 4. fallback (local sequence neighbors)
    for &c in fallback {
        if count >= k_total {
            break;
        }
        push_unique(c, &mut count, nbr_row, mask_row);
    }
}

fn fill_3d_ca_knn_row(
    i: usize,
    ca: &[[f32; 3]],
    modeled_indices: &[usize],
    k: usize,
    heap: &mut BinaryHeap<CaKnnCandidate>,
    heap_sorted: &mut Vec<CaKnnCandidate>,
    knn_cand: &mut Vec<u32>,
) {
    knn_cand.clear();
    let ca_i = ca[i];
    heap.clear();
    for &j in modeled_indices {
        if j == i {
            continue;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "j < seq_len <= 2048 fits losslessly in u32"
        )]
        let cand = CaKnnCandidate {
            dist_sq: dist_sq3(ca_i, ca[j]),
            idx: j as u32,
        };
        if heap.len() < k {
            heap.push(cand);
        } else if let Some(mut worst) = heap.peek_mut()
            && cand < *worst
        {
            *worst = cand;
        }
    }
    heap_sorted.clear();
    heap_sorted.extend(heap.drain());
    heap_sorted.sort_unstable();
    knn_cand.extend(heap_sorted.iter().map(|c| c.idx));
}

fn fill_reciprocal_edge_slots(
    seq_len: usize,
    k: usize,
    nbr_idx: &[u32],
    edge_mask: &[bool],
    rev_edge_slot: &mut [i16],
) {
    for i in 0..seq_len {
        let row_i = i * k;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "i < seq_len <= 2048 fits losslessly in u32"
        )]
        let i_u32 = i as u32;
        for s in 0..k {
            if !edge_mask[row_i + s] {
                continue;
            }
            let j = nbr_idx[row_i + s] as usize;
            let row_j = j * k;
            for t in 0..k {
                if edge_mask[row_j + t] && nbr_idx[row_j + t] == i_u32 {
                    #[expect(
                        clippy::cast_possible_truncation,
                        clippy::cast_possible_wrap,
                        reason = "t < k <= PVVEP_MAX_K_NEIGHBORS = 128 fits losslessly in i16"
                    )]
                    {
                        rev_edge_slot[row_i + s] = t as i16;
                    }
                    break;
                }
            }
        }
    }
}

#[derive(Default)]
struct DualGraphRowScratch {
    seq_cand: Vec<u32>,
    apc_cand: Vec<(u32, f32)>,
    apc_dst_only: Vec<u32>,
    knn_cand: Vec<u32>,
    heap: BinaryHeap<CaKnnCandidate>,
    heap_sorted: Vec<CaKnnCandidate>,
}

impl DualGraphRowScratch {
    fn with_capacity(k: usize) -> Self {
        Self {
            seq_cand: Vec::with_capacity(k),
            apc_cand: Vec::with_capacity(k),
            apc_dst_only: Vec::with_capacity(k),
            knn_cand: Vec::with_capacity(k),
            heap: BinaryHeap::with_capacity(k + 1),
            heap_sorted: Vec::with_capacity(k),
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Populates one residue's neighbor row and attributes using reusable candidate buffers"
)]
fn populate_dual_graph_row(
    i: usize,
    seq_len: usize,
    crop_start: usize,
    regime: PvvepModalityRegime,
    ca_coords: Option<&[[f32; 3]]>,
    coord_mask: &[bool],
    modeled_indices: &[usize],
    apc_csr: Option<PvvepApcMiCsr<'_>>,
    graph_cfg: DualGraphConfig,
    scratch: &mut DualGraphRowScratch,
    nbr_row: &mut [u32],
    mask_row: &mut [bool],
    apc_row: &mut [f32],
    h3d_row: &mut [bool],
) {
    let k = graph_cfg.k_neighbors;
    let use_msa = regime.uses_msa();
    let any_modeled_3d = !modeled_indices.is_empty();

    fill_local_seq_candidates(i, seq_len, k, &mut scratch.seq_cand);
    if use_msa {
        extract_row_apcmi(apc_csr, crop_start, seq_len, i, k, &mut scratch.apc_cand);
    } else {
        scratch.apc_cand.clear();
    }
    scratch.apc_dst_only.clear();
    scratch
        .apc_dst_only
        .extend(scratch.apc_cand.iter().map(|&(d, _)| d));

    #[expect(
        clippy::cast_possible_truncation,
        reason = "i < seq_len <= 2048 fits losslessly in u32"
    )]
    let self_u32 = i as u32;

    if any_modeled_3d && let Some(ca) = ca_coords {
        if coord_mask[i] {
            fill_3d_ca_knn_row(
                i,
                ca,
                modeled_indices,
                k,
                &mut scratch.heap,
                &mut scratch.heap_sorted,
                &mut scratch.knn_cand,
            );
        } else {
            scratch.knn_cand.clear();
        }
        let (p_cap, s_list, s_cap) = if regime == PvvepModalityRegime::Dual3dMsa {
            (
                graph_cfg.dual_3d_k,
                scratch.apc_dst_only.as_slice(),
                graph_cfg.dual_apcmi_k,
            )
        } else {
            (k, &[][..], 0)
        };
        merge_row_neighbors(
            self_u32,
            k,
            &scratch.knn_cand,
            p_cap,
            s_list,
            s_cap,
            &scratch.seq_cand,
            nbr_row,
            mask_row,
        );
    } else {
        let sec_cap = if use_msa { graph_cfg.msa_apcmi_k } else { 0 };
        merge_row_neighbors(
            self_u32,
            k,
            &scratch.seq_cand,
            graph_cfg.msa_local_k,
            &scratch.apc_dst_only,
            sec_cap,
            &scratch.seq_cand,
            nbr_row,
            mask_row,
        );
    }

    for s in 0..k {
        if !mask_row[s] {
            continue;
        }
        let j = nbr_row[s];
        if use_msa && let Some(&(_, v)) = scratch.apc_cand.iter().find(|&&(d, _)| d == j) {
            apc_row[s] = v;
        }
        if any_modeled_3d && coord_mask[i] && coord_mask[j as usize] {
            h3d_row[s] = true;
        }
    }
}

/// Constructs deterministic `k`-neighbor dual-graph tensors matching `features.py::build_dual_graph_numpy`
/// with zero $O(L^2)$ matrix allocation and exact reciprocal-slot involution (`INV-VEP-RUST-GRAPH-1`).
#[must_use]
pub fn build_dual_graph(
    seq_len: usize,
    crop_start: usize,
    regime: PvvepModalityRegime,
    ca_coords: Option<&[[f32; 3]]>,
    coord_mask: &[bool],
    apc_csr: Option<PvvepApcMiCsr<'_>>,
    graph_cfg: DualGraphConfig,
) -> DualGraphTensors {
    let k = graph_cfg.k_neighbors;
    let total_edges = seq_len * k;
    let mut nbr_idx = vec![0u32; total_edges];
    let mut edge_mask = vec![false; total_edges];
    let mut has_3d_edge = vec![false; total_edges];
    let mut rev_edge_slot = vec![-1i16; total_edges];
    let mut apc_mi_val = vec![0.0_f32; total_edges];
    if seq_len <= 1 {
        return DualGraphTensors {
            seq_len,
            k_neighbors: k,
            nbr_idx,
            edge_mask,
            has_3d_edge,
            rev_edge_slot,
            apc_mi_val,
        };
    }

    let any_modeled_3d = regime.uses_3d() && ca_coords.is_some() && coord_mask.iter().any(|&m| m);
    let modeled_indices: Vec<usize> = if any_modeled_3d {
        coord_mask
            .iter()
            .enumerate()
            .filter_map(|(idx, &m)| m.then_some(idx))
            .collect()
    } else {
        Vec::new()
    };

    let mut row_scratch = DualGraphRowScratch::with_capacity(k);
    for i in 0..seq_len {
        let row_off = i * k;
        populate_dual_graph_row(
            i,
            seq_len,
            crop_start,
            regime,
            ca_coords,
            coord_mask,
            &modeled_indices,
            apc_csr,
            graph_cfg,
            &mut row_scratch,
            &mut nbr_idx[row_off..row_off + k],
            &mut edge_mask[row_off..row_off + k],
            &mut apc_mi_val[row_off..row_off + k],
            &mut has_3d_edge[row_off..row_off + k],
        );
    }

    fill_reciprocal_edge_slots(seq_len, k, &nbr_idx, &edge_mask, &mut rev_edge_slot);
    DualGraphTensors {
        seq_len,
        k_neighbors: k,
        nbr_idx,
        edge_mask,
        has_3d_edge,
        rev_edge_slot,
        apc_mi_val,
    }
}

#[inline]
pub(super) fn dihedral_sin_cos(
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    p3: [f32; 3],
) -> (f32, f32) {
    let b0 = sub3(p0, p1);
    let b1 = sub3(p2, p1);
    let b2 = sub3(p3, p2);
    let inv_b1 = (dot3(b1, b1) + FRAME_EPS).sqrt().recip();
    let b1_u = [b1[0] * inv_b1, b1[1] * inv_b1, b1[2] * inv_b1];

    let d0 = dot3(b0, b1_u);
    let v = [
        b0[0] - d0 * b1_u[0],
        b0[1] - d0 * b1_u[1],
        b0[2] - d0 * b1_u[2],
    ];
    let d2 = dot3(b2, b1_u);
    let w = [
        b2[0] - d2 * b1_u[0],
        b2[1] - d2 * b1_u[1],
        b2[2] - d2 * b1_u[2],
    ];

    let x = dot3(v, w);
    let y = dot3(cross3(b1_u, v), w);
    let inv_n = (x.mul_add(x, y * y) + FRAME_EPS).sqrt().recip();
    (y * inv_n, x * inv_n)
}

/// Computes virtual $C_\beta$, 5-atom coordinates `[N, CA, C, O, CB]`, local `SE(3)` residue
/// frames `[e1, e2, e3]`, and writes the 9-dim backbone torsions (`sin/cos phi, psi, omega + masks`)
/// directly into columns `[117..126)` of `node_in` (`[L * 126]`).
pub fn compute_backbone_torsions_and_frames(
    seq_len: usize,
    coord_n_ca_c_o: Option<&[f32]>,
    clean_coord_mask: &[bool],
    atoms5_out: &mut Vec<[[f32; 3]; 5]>,
    frames_out: &mut Vec<[[f32; 3]; 3]>,
    node_in: &mut [f32],
) {
    atoms5_out.clear();
    atoms5_out.resize(seq_len, [[0.0_f32; 3]; 5]);
    frames_out.clear();
    frames_out.resize(seq_len, [[0.0_f32; 3]; 3]);

    let Some(coords) = coord_n_ca_c_o else {
        return;
    };
    if !clean_coord_mask.iter().any(|&m| m) {
        return;
    }

    for i in 0..seq_len {
        if !clean_coord_mask[i] {
            continue;
        }
        let base = i * 12;
        let n = [coords[base], coords[base + 1], coords[base + 2]];
        let ca = [coords[base + 3], coords[base + 4], coords[base + 5]];
        let c = [coords[base + 6], coords[base + 7], coords[base + 8]];
        let o = [coords[base + 9], coords[base + 10], coords[base + 11]];
        let cb = dauparas_virtual_cb_xyz(n, ca, c);
        atoms5_out[i] = [n, ca, c, o, cb];

        let u1 = sub3(c, ca);
        let inv_u1 = (dot3(u1, u1) + FRAME_EPS).sqrt().recip();
        let e1 = [u1[0] * inv_u1, u1[1] * inv_u1, u1[2] * inv_u1];

        let u2 = sub3(n, ca);
        let proj = dot3(u2, e1);
        let v2 = [
            u2[0] - proj * e1[0],
            u2[1] - proj * e1[1],
            u2[2] - proj * e1[2],
        ];
        let inv_v2 = (dot3(v2, v2) + FRAME_EPS).sqrt().recip();
        let e2 = [v2[0] * inv_v2, v2[1] * inv_v2, v2[2] * inv_v2];
        let e3 = cross3(e1, e2);
        frames_out[i] = [e1, e2, e3];
    }

    // Backbone torsions [117..126): [sin_phi, cos_phi, sin_psi, cos_psi, sin_omg, cos_omg, m_phi, m_psi, m_omg]
    if seq_len >= 2 {
        for i in 0..(seq_len - 1) {
            if !(clean_coord_mask[i] && clean_coord_mask[i + 1]) {
                continue;
            }
            let a_prev = &atoms5_out[i];
            let a_next = &atoms5_out[i + 1];

            // phi_{i+1}: C_i, N_{i+1}, CA_{i+1}, C_{i+1}
            let (s_phi, c_phi) = dihedral_sin_cos(a_prev[2], a_next[0], a_next[1], a_next[2]);
            let next_t = (i + 1) * VEP_NODE_IN_DIM + VEP_BASE_NODE_DIM;
            node_in[next_t] = s_phi;
            node_in[next_t + 1] = c_phi;
            node_in[next_t + 6] = 1.0_f32;

            // psi_i: N_i, CA_i, C_i, N_{i+1}
            let (s_psi, c_psi) = dihedral_sin_cos(a_prev[0], a_prev[1], a_prev[2], a_next[0]);
            let prev_t = i * VEP_NODE_IN_DIM + VEP_BASE_NODE_DIM;
            node_in[prev_t + 2] = s_psi;
            node_in[prev_t + 3] = c_psi;
            node_in[prev_t + 7] = 1.0_f32;

            // omega_{i+1}: CA_i, C_i, N_{i+1}, CA_{i+1}
            let (s_omg, c_omg) = dihedral_sin_cos(a_prev[1], a_prev[2], a_next[0], a_next[1]);
            node_in[next_t + 4] = s_omg;
            node_in[next_t + 5] = c_omg;
            node_in[next_t + 8] = 1.0_f32;
        }
    }
}

#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "Hot inner helper computing 25-pair Gaussian RBFs + 15-dim SE(3) edge geometry"
)]
pub(super) fn write_edge_3d_rbf_and_se3(
    a_i: &[[f32; 3]; 5],
    f_i: &[[f32; 3]; 3],
    a_j: &[[f32; 3]; 5],
    f_j: &[[f32; 3]; 3],
    num_rbf: usize,
    rbf_neg_mu_inv_sigma: &[f32],
    rbf_inv_sigma: f32,
    row: &mut [f32],
) {
    let rbf_dim = VEP_NUM_PAIR_ATOMS * num_rbf;
    let (nm_chunks, nm_rem) = rbf_neg_mu_inv_sigma.as_chunks::<8>();
    for p in 0..VEP_NUM_PAIR_ATOMS {
        let d2 = dist_sq3(a_i[PAIR_25_SRC_ATOM[p]], a_j[PAIR_25_DST_ATOM[p]]);
        let scaled_d = (d2 + FRAME_EPS).sqrt() * rbf_inv_sigma;
        let pair_dst = &mut row[p * num_rbf..(p + 1) * num_rbf];
        let (oc, or) = pair_dst.as_chunks_mut::<8>();
        let n8 = oc.len().min(nm_chunks.len());
        for (out_v, nm_v) in oc[..n8].iter_mut().zip(&nm_chunks[..n8]) {
            for m in 0..8 {
                let z = scaled_d + nm_v[m];
                out_v[m] = exp_neg_f32(-(z * z));
            }
        }
        for (out_v, &nm) in or.iter_mut().zip(nm_rem) {
            let z = scaled_d + nm;
            *out_v = exp_neg_f32(-(z * z));
        }
    }

    let ca_i = a_i[1];
    let d_ca = sub3(a_j[1], ca_i);
    let inv_dca = (dot3(d_ca, d_ca) + FRAME_EPS).sqrt().recip();
    let d_ca_u = [d_ca[0] * inv_dca, d_ca[1] * inv_dca, d_ca[2] * inv_dca];

    let d_cb = sub3(a_j[4], ca_i);
    let inv_dcb = (dot3(d_cb, d_cb) + FRAME_EPS).sqrt().recip();
    let d_cb_u = [d_cb[0] * inv_dcb, d_cb[1] * inv_dcb, d_cb[2] * inv_dcb];

    let se3 = &mut row[rbf_dim..rbf_dim + VEP_SE3_EDGE_DIM];
    se3[0] = dot3(f_i[0], d_ca_u);
    se3[1] = dot3(f_i[1], d_ca_u);
    se3[2] = dot3(f_i[2], d_ca_u);
    se3[3] = dot3(f_i[0], d_cb_u);
    se3[4] = dot3(f_i[1], d_cb_u);
    se3[5] = dot3(f_i[2], d_cb_u);
    for a in 0..3 {
        for b in 0..3 {
            se3[6 + a * 3 + b] = dot3(f_i[a], f_j[b]);
        }
    }
}

/// Computes L2-resident edge feature tile for residues `q0..q1` into `dst_tile`.
///
/// Returns `(has_any_3d, stride)` where:
/// - If `has_any_3d == true`: `dst_tile` has full stride `edge_in_dim` (`25*num_rbf + 15 + 2*max_rel_pos+1 + 4`).
/// - If `has_any_3d == false`: `dst_tile` packs ONLY the non-zero trailing `tail_dim = (2*max_rel_pos+1) + 4`
///   columns (`0.0 ULP` exact identity with `edge_proj.as_packed_col_block(25*num_rbf + 15, tail_dim)`).
#[expect(
    clippy::too_many_arguments,
    reason = "Tiled zero-allocation edge featurizer borrowing precomputed geometry and graph slices"
)]
pub fn compute_edge_feature_tile(
    q_range: core::ops::Range<usize>,
    graph: &DualGraphTensors,
    atoms5: &[[[f32; 3]; 5]],
    frames: &[[[f32; 3]; 3]],
    num_rbf: usize,
    max_rel_pos: usize,
    rbf_neg_mu_inv_sigma: &[f32],
    rbf_inv_sigma: f32,
    dst_tile: &mut Vec<f32>,
) -> (bool, usize) {
    let k = graph.k_neighbors;
    let q0 = q_range.start;
    let q1 = q_range.end;
    let tile_edges = (q1 - q0) * k;

    let geom_dim = VEP_NUM_PAIR_ATOMS * num_rbf + VEP_SE3_EDGE_DIM;
    let n_pos_bins = 2 * max_rel_pos + 1;
    let tail_dim = n_pos_bins + VEP_EDGE_SCALAR_DIM;
    let full_dim = compute_vep_edge_in_dim(num_rbf, max_rel_pos);

    let tile_has_3d = graph.has_3d_edge[q0 * k..q1 * k].iter().any(|&v| v);
    let stride = if tile_has_3d { full_dim } else { tail_dim };
    dst_tile.clear();
    dst_tile.resize(tile_edges * stride, 0.0_f32);

    #[expect(
        clippy::cast_possible_wrap,
        reason = "max_rel_pos <= 256 fits losslessly in isize"
    )]
    let max_rel_isize = max_rel_pos as isize;

    for q in q0..q1 {
        let a_i = &atoms5[q];
        let f_i = &frames[q];
        #[expect(
            clippy::cast_possible_wrap,
            reason = "q < seq_len <= 2048 fits losslessly in isize"
        )]
        let q_isize = q as isize;

        for s in 0..k {
            let global_e = q * k + s;
            let local_e = (q - q0) * k + s;
            let row = &mut dst_tile[local_e * stride..(local_e + 1) * stride];
            let em = graph.edge_mask[global_e];
            let safe_j = if em {
                graph.nbr_idx[global_e] as usize
            } else {
                0
            };
            let h3d = graph.has_3d_edge[global_e];

            let tail_off = if tile_has_3d {
                if h3d {
                    write_edge_3d_rbf_and_se3(
                        a_i,
                        f_i,
                        &atoms5[safe_j],
                        &frames[safe_j],
                        num_rbf,
                        rbf_neg_mu_inv_sigma,
                        rbf_inv_sigma,
                        row,
                    );
                }
                geom_dim
            } else {
                0usize
            };

            if em {
                #[expect(
                    clippy::cast_possible_wrap,
                    reason = "safe_j < seq_len <= 2048 fits losslessly in isize"
                )]
                let diff = (safe_j as isize - q_isize).clamp(-max_rel_isize, max_rel_isize);
                #[expect(
                    clippy::cast_sign_loss,
                    reason = "diff + max_rel_isize is strictly in [0, 2*max_rel_pos]"
                )]
                let bin = (diff + max_rel_isize) as usize;
                row[tail_off + bin] = 1.0_f32;

                let sc_off = tail_off + n_pos_bins;
                let apc = graph.apc_mi_val[global_e];
                row[sc_off] = apc;
                row[sc_off + 1] = if apc > 0.0_f32 { 1.0_f32 } else { 0.0_f32 };
                row[sc_off + 2] = if h3d { 1.0_f32 } else { 0.0_f32 };
                row[sc_off + 3] = if graph.rev_edge_slot[global_e] >= 0 {
                    1.0_f32
                } else {
                    0.0_f32
                };
            }
        }
    }

    (tile_has_3d, stride)
}
