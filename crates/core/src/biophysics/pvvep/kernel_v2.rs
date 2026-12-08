//! L2-Tiled Pure-Safe-Rust BLIS AVX2 `PVVEP02` Independent Dual-Tower Forward Engine,
//! Per-Tower WT-Free Centered Conditional-Logit RMS Normalization, Per-Residue Convex / Global
//! Late Fusion, Multi-Mutant Scoring, and Affine Durbin Profile-HMM Indel Scorer
//! (`pvault_core::biophysics::pvvep::kernel_v2`).

use super::features::{
    CaKnnCandidate, DualGraphConfig, DualGraphTensors, FRAME_EPS, build_dual_graph, cross3,
    dauparas_virtual_cb_xyz, dihedral_sin_cos, dist_sq3, dot3, nan_to_num, sub3,
    write_edge_3d_rbf_and_se3,
};
use super::format::{PvvepLayerNormView, PvvepLayerView, PvvepLinearView};
use super::format_v2::{
    Pvvep02CladeSkipView, Pvvep02CouplingHeadView, Pvvep02EvoConfig, Pvvep02EvoMemberView,
    Pvvep02FusionConfig, Pvvep02GemmeSkipView, Pvvep02PssmPriorView, Pvvep02PssmSkipView,
    Pvvep02Struct3dConfig, Pvvep02Struct3dMemberView, Pvvep02WeightsView,
};
use super::kernel::{
    EDGE_TILE_RESIDUES, OVERSIZED_SCRATCH_SEQ_LEN, RECIP_PAIR_BATCH, add_row_in_place_8,
    add_two_rows_in_place_8, collect_canonical_reciprocal_pairs, fma_gate_val_accum_8,
    log_sigmoid_f64, symmetrize_and_double_center_20x20,
};
use super::types::{
    CofactorPocketBits, MAX_VEP_SEQ_LEN, NUM_AA_CHANNELS, NUM_PHYLO_SHELLS,
    NUM_TIER_SCALAR_CHANNELS, PVVEP02_EVO_CLADE_DEPTH_DIM, PVVEP02_EVO_CLADE_JUMP_DIM,
    PVVEP02_EVO_EDGE_SCALAR_DIM, PVVEP02_EVO_GEMME_CLAMP_ABS, PVVEP02_EVO_MSA_ALL_DIM,
    PVVEP02_EVO_MSA_SHELL_DIM, PVVEP02_EVO_NODE_IN_DIM, PVVEP02_EVO_SKIP_GATE_IN_DIM,
    PVVEP02_INDEL_SS_CA_BRIDGE_VALID_BIT, PVVEP02_INDEL_SS_CLASS_MAX,
    PVVEP02_NUM_CLOSURE_3D_CHANNELS, PVVEP02_NUM_COFACTOR_GEOM_CHANNELS,
    PVVEP02_NUM_INDEL_HMM_CHANNELS, PVVEP02_STRUCT3D_BASE_NODE_DIM,
    PVVEP02_STRUCT3D_EDGE_SCALAR_DIM, PVVEP02_STRUCT3D_NODE_IN_DIM, Pvvep02EvoCladeExtra,
    Pvvep02FusionMode, Pvvep02Struct3dExtra, PvvepError, PvvepModalityRegime, PvvepPhyloMsaInput,
    PvvepProteinInput, PvvepStructureModality, STATE3DI_UNMODELED_CODE, VEP_DEFAULT_NUM_RBF,
    VEP_NUM_PAIR_ATOMS, VEP_SE3_EDGE_DIM, f16_bits_to_f32, unpack_dssp_3di_u8,
};
use crate::simd::blis_gemm::{
    gelu_in_place, layer_norm_in_place_eps, matmul_nt_packed, sigmoid_f32, sigmoid_in_place,
};
use core::num::NonZeroU8;
use std::collections::BinaryHeap;

const S3D_OFF_COORD_MASK: usize = 34;
const S3D_OFF_POS: usize = 35;
const S3D_OFF_COFACTOR: usize = 41;
const S3D_OFF_CLOSURE_SS: usize = 53;
const S3D_OFF_IS_PARTNER: usize = 66;
const S3D_COFACTOR_BITS_DIM: usize = 10;
const S3D_SS_CLASS_DIM: usize = (PVVEP02_INDEL_SS_CLASS_MAX as usize) + 1;

/// Complete single-tower `PVVEP02` Potts, affine Durbin Profile-HMM, and 20-AA insertion outputs (`f32`).
///
/// For `Struct3dTowerV2`, `graph` and `j_ij` are strictly quarantined to query-only edges `[0..K_q)`.
#[derive(Clone, Debug)]
pub struct Pvvep02TowerOutput {
    pub seq_len: usize,
    pub k_neighbors: usize,
    /// Zero-sum site fields `[L, 20]`.
    pub h_i: Vec<[f32; NUM_AA_CHANNELS]>,
    /// Exact reciprocal-symmetric double-centered zero-sum couplings flattened `[L * K * 400]`.
    pub j_ij: Vec<f32>,
    /// 4-state affine Durbin Profile-HMM logits `[L, 4]` = `[M->D, D->D, M->I, I->I]`.
    pub indel_hmm_logits: Vec<[f32; PVVEP02_NUM_INDEL_HMM_CHANNELS]>,
    /// 20-AA insertion emission logits `[L, 20]`.
    pub ins_aa_logits: Vec<[f32; NUM_AA_CHANNELS]>,
    /// Underlying query-only Potts neighbor topology (`K = k_neighbors`, all `nbr_idx < seq_len`).
    pub graph: DualGraphTensors,
}

/// Precomputed `v3.1` hybrid Prod Rust GEMME + `EvoTowerV2/V3` blend payload attached to
/// [`Pvvep02FusedOutput`] iff `fusion_gemme_alpha > 0.0`, `evo` is `Some`, and valid non-zero
/// `prod_gemme_delta_e` was provided.
#[derive(Clone, Debug)]
pub struct Pvvep02GemmeBlend {
    /// Active hybrid blend weight `alpha in (0.0, 1.0]`.
    pub alpha: f32,
    /// Site-weighted WT-free centered RMS scale of `prod_gemme_delta_e`.
    pub sigma_gemme: f32,
    /// Site-weighted WT-free centered RMS scale of `de_evo_blend`.
    pub sigma_evo_eff: f32,
    /// Blended Evo + Prod GEMME single-mutant matrix `[L, 20]` (`WT->WT = 0.0`).
    pub de_evo_blend: Vec<[f32; NUM_AA_CHANNELS]>,
}

/// Fused independent dual-tower `PVVEP02` output bundling both tower Potts/HMM models, per-tower
/// WT-free centered conditional-logit RMS scales, and per-residue fusion weights `(alpha_3d, beta_evo)`.
#[derive(Clone, Debug)]
pub struct Pvvep02FusedOutput {
    pub seq_len: usize,
    pub fusion_mode: Pvvep02FusionMode,
    pub rms_min_scale: f32,
    pub struct3d: Option<Pvvep02TowerOutput>,
    pub evo: Option<Pvvep02TowerOutput>,
    /// WT-free centered conditional-logit RMS scale for `Struct3dTowerV2` (`None` if absent).
    pub sigma_3d: Option<f32>,
    /// WT-free centered conditional-logit RMS scale for `EvoTowerV2` (`None` if absent).
    pub sigma_evo: Option<f32>,
    /// Per-residue `Struct3dTowerV2` fusion weight `[L]`.
    pub alpha_3d: Vec<f32>,
    /// Per-residue `EvoTowerV2` fusion weight `[L]`.
    pub beta_evo: Vec<f32>,
    /// Optional `v3.1` hybrid Prod Rust GEMME + `EvoTower` blend (`None` when `fusion_gemme_alpha == 0.0`
    /// or `prod_gemme_delta_e` is absent/all-zero).
    pub gemme_blend: Option<Pvvep02GemmeBlend>,
}

/// Reusable flat 1D scratch workspace eliminating per-layer jagged allocations across repeated
/// `PVVEP02` `Struct3dTowerV2` and `EvoTowerV2` inferences.
#[derive(Clone, Debug, Default)]
pub struct Pvvep02Scratch {
    // Geometry & graph preparation
    q_cmask: Vec<bool>,
    p_cmask: Vec<bool>,
    all_cmask: Vec<bool>,
    q_ca: Vec<[f32; 3]>,
    p_ca: Vec<[f32; 3]>,
    all_coords: Vec<f32>,
    torsion_pair_contig: Vec<bool>,
    atoms5: Vec<[[f32; 3]; 5]>,
    frames: Vec<[[f32; 3]; 3]>,
    node_in: Vec<f32>,
    rbf_neg_mu_inv_sigma: Vec<f32>,
    edge_tile: Vec<f32>,
    // Struct3d combined [L_q * K_tot] graph buffers
    s3d_nbr_idx: Vec<u32>,
    s3d_edge_mask: Vec<bool>,
    s3d_has_3d_edge: Vec<bool>,
    s3d_rev_edge_slot: Vec<i16>,
    s3d_same_chain: Vec<bool>,
    partner_heap: BinaryHeap<CaKnnCandidate>,
    partner_sorted: Vec<CaKnnCandidate>,
    // Evo local-seq flags
    evo_is_local_seq: Vec<bool>,
    // MPNN working buffers
    h: Vec<f32>,
    h_partner_tail: Vec<f32>,
    e: Vec<f32>,
    h_n: Vec<f32>,
    dh: Vec<f32>,
    m_self: Vec<f32>,
    m_nbr: Vec<f32>,
    e_n_tile: Vec<f32>,
    m_tile: Vec<f32>,
    m_mid_tile: Vec<f32>,
    m_val_tile: Vec<f32>,
    m_gate_tile: Vec<f32>,
    ffn_hidden: Vec<f32>,
    ctx_buf: Vec<f32>,
    gc1_buf: Vec<f32>,
    gc2_buf: Vec<f32>,
    // Output head buffers
    h_raw_buf: Vec<f32>,
    indel_hmm_buf: Vec<f32>,
    ins_aa_buf: Vec<f32>,
    skip_gate_in: Vec<f32>,
    skip_gate_mid: Vec<f32>,
    skip_gate_out: Vec<f32>,
    recip_pairs: Vec<(u32, u16, u32, u16)>,
    j_e_batch: Vec<f32>,
    j_mid_batch: Vec<f32>,
    j_raw_batch: Vec<f32>,
    j_pair_plus: Vec<f32>,
    j_pair_minus: Vec<f32>,
    j_c_sym_batch: Vec<f32>,
    j_c_anti_batch: Vec<f32>,
    // Multi-member f64 accumulators (allocated strictly when num_members > 1)
    h_acc: Vec<f64>,
    j_acc: Vec<f64>,
    indel_hmm_acc: Vec<f64>,
    ins_aa_acc: Vec<f64>,
}

impl Pvvep02Scratch {
    /// Creates an empty reusable `PVVEP02` scratch workspace.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Shrinks/releases giant-protein (`L > 512`) working slabs to cap steady-state multi-thread
    /// Rayon worker RSS without perturbing normal `L <= 512` buffer reuse.
    pub fn release_oversized(&mut self, last_seq_len: usize) {
        if last_seq_len <= OVERSIZED_SCRATCH_SEQ_LEN {
            return;
        }
        self.e = Vec::new();
        self.j_acc = Vec::new();
        self.h_acc = Vec::new();
        self.indel_hmm_acc = Vec::new();
        self.ins_aa_acc = Vec::new();
        self.ffn_hidden = Vec::new();
        self.recip_pairs = Vec::new();
        self.node_in = Vec::new();
    }
}

#[derive(Copy, Clone)]
struct MpnnLayerDims {
    hidden_dim: usize,
    msg_dim: usize,
    ffn_dim: usize,
    j_head_hidden: usize,
    global_ctx_bottleneck: usize,
    ln_eps: f32,
}

fn validate_seq_bounds(input: &PvvepProteinInput<'_>) -> Result<(), PvvepError> {
    let l = input.seq_len;
    if l == 0 {
        return Err(PvvepError::EmptySequence);
    }
    if l > MAX_VEP_SEQ_LEN {
        return Err(PvvepError::SequenceTooLong {
            len: l,
            max: MAX_VEP_SEQ_LEN,
        });
    }
    if input
        .crop_start
        .checked_add(l)
        .is_none_or(|end| end > input.orig_len)
    {
        return Err(PvvepError::InvalidCropBounds {
            crop_start: input.crop_start,
            seq_len: l,
            orig_len: input.orig_len,
        });
    }
    Ok(())
}

fn check_slice_len(field: &'static str, actual: usize, expected: usize) -> Result<(), PvvepError> {
    if actual != expected {
        return Err(PvvepError::FeatureShapeMismatch {
            field,
            actual,
            expected,
        });
    }
    Ok(())
}

fn validate_s3d_inputs(
    input: &PvvepProteinInput<'_>,
    extra: Option<&Pvvep02Struct3dExtra<'_>>,
) -> Result<(), PvvepError> {
    validate_seq_bounds(input)?;
    let l = input.seq_len;
    if let Some(s3d) = input.struct_3d {
        check_slice_len("struct_3d.coord_n_ca_c_o", s3d.coord_n_ca_c_o.len(), l * 12)?;
        check_slice_len("struct_3d.coord_mask", s3d.coord_mask.len(), l)?;
        if let Some(d) = s3d.dssp_3di_u8 {
            check_slice_len("struct_3d.dssp_3di_u8", d.len(), l)?;
        }
        if let Some(hse) = s3d.hse_up_down {
            check_slice_len("struct_3d.hse_up_down", hse.len(), l * 2)?;
        }
        if let Some(plddt) = s3d.plddt {
            check_slice_len("struct_3d.plddt", plddt.len(), l)?;
        }
    }
    if let Some(ex) = extra {
        if let Some(m) = ex.cofactor_class_mask_u16 {
            check_slice_len("struct3d_extra.cofactor_class_mask_u16", m.len(), l)?;
        }
        if let Some(g) = ex.cofactor_geom_f16 {
            check_slice_len(
                "struct3d_extra.cofactor_geom_f16",
                g.len(),
                l * PVVEP02_NUM_COFACTOR_GEOM_CHANNELS,
            )?;
        }
        if let Some(cl) = ex.closure_3d_f16 {
            check_slice_len(
                "struct3d_extra.closure_3d_f16",
                cl.len(),
                l * PVVEP02_NUM_CLOSURE_3D_CHANNELS,
            )?;
        }
        if let Some(ss) = ex.indel_ss_class_u8 {
            check_slice_len("struct3d_extra.indel_ss_class_u8", ss.len(), l)?;
        }
        if let Some(p) = ex.partners {
            let p_len = p.partner_meta_u32.len();
            check_slice_len("partners.coord_mask_u8", p.coord_mask_u8.len(), p_len)?;
            check_slice_len(
                "partners.coords_n_ca_c_o_f32",
                p.coords_n_ca_c_o_f32.len(),
                p_len * 12,
            )?;
        }
    }
    Ok(())
}

fn validate_evo_inputs(
    input: &PvvepProteinInput<'_>,
    clade_extra: Option<&Pvvep02EvoCladeExtra<'_>>,
) -> Result<(), PvvepError> {
    validate_seq_bounds(input)?;
    let l = input.seq_len;
    if let Some(msa) = input.phylo_msa {
        if msa.has_msa_col.len() != l {
            return Err(PvvepError::FeatureShapeMismatch {
                field: "phylo_msa.has_msa_col",
                actual: msa.has_msa_col.len(),
                expected: l,
            });
        }
        for prof in msa.shell_profiles_u8.iter().flatten() {
            if prof.len() != l * NUM_AA_CHANNELS {
                return Err(PvvepError::FeatureShapeMismatch {
                    field: "phylo_msa.shell_profiles_u8",
                    actual: prof.len(),
                    expected: l * NUM_AA_CHANNELS,
                });
            }
        }
        if let Some(sc) = msa.tier_scalars
            && sc.len() != l * NUM_TIER_SCALAR_CHANNELS
        {
            return Err(PvvepError::FeatureShapeMismatch {
                field: "phylo_msa.tier_scalars",
                actual: sc.len(),
                expected: l * NUM_TIER_SCALAR_CHANNELS,
            });
        }
    }
    if let Some(ce) = clade_extra {
        if let Some(j) = ce.evo_clade_jump_u8
            && j.len() != l * PVVEP02_EVO_CLADE_JUMP_DIM
        {
            return Err(PvvepError::FeatureShapeMismatch {
                field: "evo_clade_extra.evo_clade_jump_u8",
                actual: j.len(),
                expected: l * PVVEP02_EVO_CLADE_JUMP_DIM,
            });
        }
        if let Some(d) = ce.evo_clade_depth_u8
            && d.len() != l * PVVEP02_EVO_CLADE_DEPTH_DIM
        {
            return Err(PvvepError::FeatureShapeMismatch {
                field: "evo_clade_extra.evo_clade_depth_u8",
                actual: d.len(),
                expected: l * PVVEP02_EVO_CLADE_DEPTH_DIM,
            });
        }
        if let Some(epi) = ce.gemme_epi_wtfree_f16
            && epi.len() != l * NUM_AA_CHANNELS
        {
            return Err(PvvepError::FeatureShapeMismatch {
                field: "evo_clade_extra.gemme_epi_wtfree_f16",
                actual: epi.len(),
                expected: l * NUM_AA_CHANNELS,
            });
        }
        if let Some(ind) = ce.gemme_ind_wtfree_f16
            && ind.len() != l * NUM_AA_CHANNELS
        {
            return Err(PvvepError::FeatureShapeMismatch {
                field: "evo_clade_extra.gemme_ind_wtfree_f16",
                actual: ind.len(),
                expected: l * NUM_AA_CHANNELS,
            });
        }
        if let Some(g) = ce.prod_gemme_delta_e
            && g.len() != l * NUM_AA_CHANNELS
        {
            return Err(PvvepError::FeatureShapeMismatch {
                field: "evo_clade_extra.prod_gemme_delta_e",
                actual: g.len(),
                expected: l * NUM_AA_CHANNELS,
            });
        }
    }
    Ok(())
}

fn prepare_rbf_grid_v2(num_rbf: usize, d_min: f32, d_max: f32, dst: &mut Vec<f32>) -> f32 {
    dst.clear();
    let span = d_max - d_min;
    let denom = (num_rbf - 1) as f32;
    let inv_sigma = (num_rbf as f32) / span;
    for m in 0..num_rbf {
        let mu = d_min + (m as f32) * (span / denom);
        dst.push(-mu * inv_sigma);
    }
    inv_sigma
}

/// Computes virtual $C_\beta$, 5-atom coordinates, local `SE(3)` frames, and seam-free backbone
/// torsions over `total_nodes = L_q + P` guarded strictly by `torsion_pair_contig`, writing the
/// 9-dim torsions into `[67..76)` of `node_in` (`[total_nodes * 76]`).
fn compute_s3d_v2_torsions_and_frames(
    total_nodes: usize,
    all_coords: &[f32],
    all_cmask: &[bool],
    torsion_pair_contig: &[bool],
    atoms5_out: &mut Vec<[[f32; 3]; 5]>,
    frames_out: &mut Vec<[[f32; 3]; 3]>,
    node_in: &mut [f32],
) {
    atoms5_out.clear();
    atoms5_out.resize(total_nodes, [[0.0_f32; 3]; 5]);
    frames_out.clear();
    frames_out.resize(total_nodes, [[0.0_f32; 3]; 3]);

    if !all_cmask.iter().any(|&m| m) {
        return;
    }

    for i in 0..total_nodes {
        if !all_cmask[i] {
            continue;
        }
        let base = i * 12;
        let n = [all_coords[base], all_coords[base + 1], all_coords[base + 2]];
        let ca = [
            all_coords[base + 3],
            all_coords[base + 4],
            all_coords[base + 5],
        ];
        let c = [
            all_coords[base + 6],
            all_coords[base + 7],
            all_coords[base + 8],
        ];
        let o = [
            all_coords[base + 9],
            all_coords[base + 10],
            all_coords[base + 11],
        ];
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

    if total_nodes >= 2 {
        for i in 0..(total_nodes - 1) {
            if !(torsion_pair_contig[i] && all_cmask[i] && all_cmask[i + 1]) {
                continue;
            }
            let a_prev = &atoms5_out[i];
            let a_next = &atoms5_out[i + 1];

            let (s_phi, c_phi) = dihedral_sin_cos(a_prev[2], a_next[0], a_next[1], a_next[2]);
            let next_t = (i + 1) * PVVEP02_STRUCT3D_NODE_IN_DIM + PVVEP02_STRUCT3D_BASE_NODE_DIM;
            node_in[next_t] = s_phi;
            node_in[next_t + 1] = c_phi;
            node_in[next_t + 6] = 1.0_f32;

            let (s_psi, c_psi) = dihedral_sin_cos(a_prev[0], a_prev[1], a_prev[2], a_next[0]);
            let prev_t = i * PVVEP02_STRUCT3D_NODE_IN_DIM + PVVEP02_STRUCT3D_BASE_NODE_DIM;
            node_in[prev_t + 2] = s_psi;
            node_in[prev_t + 3] = c_psi;
            node_in[prev_t + 7] = 1.0_f32;

            let (s_omg, c_omg) = dihedral_sin_cos(a_prev[1], a_prev[2], a_next[0], a_next[1]);
            node_in[next_t + 4] = s_omg;
            node_in[next_t + 5] = c_omg;
            node_in[next_t + 8] = 1.0_f32;
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Tiled zero-allocation Struct3dTowerV2 edge featurizer (`483`-dim)"
)]
fn compute_s3d_v2_edge_tile(
    q_range: core::ops::Range<usize>,
    k_tot: usize,
    total_nodes: usize,
    nbr_idx: &[u32],
    edge_mask: &[bool],
    has_3d_edge: &[bool],
    rev_edge_slot: &[i16],
    same_chain: &[bool],
    atoms5: &[[[f32; 3]; 5]],
    frames: &[[[f32; 3]; 3]],
    num_rbf: usize,
    max_rel_pos: usize,
    rbf_neg_mu_inv_sigma: &[f32],
    rbf_inv_sigma: f32,
    dst_tile: &mut Vec<f32>,
) -> (bool, usize) {
    let q0 = q_range.start;
    let q1 = q_range.end;
    let tile_edges = (q1 - q0) * k_tot;

    let geom_dim = VEP_NUM_PAIR_ATOMS * num_rbf + VEP_SE3_EDGE_DIM;
    let n_pos_bins = 2 * max_rel_pos + 1;
    let tail_dim = n_pos_bins + PVVEP02_STRUCT3D_EDGE_SCALAR_DIM;
    let full_dim = geom_dim + tail_dim;

    let tile_has_3d = has_3d_edge[q0 * k_tot..q1 * k_tot].iter().any(|&v| v);
    let stride = if tile_has_3d { full_dim } else { tail_dim };
    dst_tile.clear();
    dst_tile.resize(tile_edges * stride, 0.0_f32);

    let max_node = total_nodes.saturating_sub(1);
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

        for s in 0..k_tot {
            let global_e = q * k_tot + s;
            let local_e = (q - q0) * k_tot + s;
            let row = &mut dst_tile[local_e * stride..(local_e + 1) * stride];
            let em = edge_mask[global_e];
            let safe_j = if em {
                (nbr_idx[global_e] as usize).min(max_node)
            } else {
                0
            };
            let h3d = em && has_3d_edge[global_e];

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
                let sc = same_chain[global_e];
                let bin = if sc {
                    #[expect(
                        clippy::cast_possible_wrap,
                        reason = "safe_j < 2304 fits losslessly in isize"
                    )]
                    let diff = (safe_j as isize - q_isize).clamp(-max_rel_isize, max_rel_isize);
                    #[expect(
                        clippy::cast_sign_loss,
                        reason = "diff + max_rel_isize is strictly in [0, 2*max_rel_pos]"
                    )]
                    {
                        (diff + max_rel_isize) as usize
                    }
                } else {
                    2 * max_rel_pos
                };
                row[tail_off + bin] = 1.0_f32;

                let sc_off = tail_off + n_pos_bins;
                row[sc_off] = if h3d { 1.0_f32 } else { 0.0_f32 };
                row[sc_off + 1] = if sc && rev_edge_slot[global_e] >= 0 {
                    1.0_f32
                } else {
                    0.0_f32
                };
                row[sc_off + 2] = if sc { 1.0_f32 } else { 0.0_f32 };
            }
        }
    }

    (tile_has_3d, stride)
}

fn compute_evo_v2_edge_tile(
    q_range: core::ops::Range<usize>,
    graph: &DualGraphTensors,
    is_local_seq: &[bool],
    max_rel_pos: usize,
    dst_tile: &mut Vec<f32>,
) -> usize {
    let k = graph.k_neighbors;
    let q0 = q_range.start;
    let q1 = q_range.end;
    let tile_edges = (q1 - q0) * k;
    let n_pos_bins = 2 * max_rel_pos + 1;
    let stride = n_pos_bins + PVVEP02_EVO_EDGE_SCALAR_DIM;
    dst_tile.clear();
    dst_tile.resize(tile_edges * stride, 0.0_f32);

    #[expect(
        clippy::cast_possible_wrap,
        reason = "max_rel_pos <= 256 fits losslessly in isize"
    )]
    let max_rel_isize = max_rel_pos as isize;

    for q in q0..q1 {
        #[expect(
            clippy::cast_possible_wrap,
            reason = "q < seq_len <= 2048 fits losslessly in isize"
        )]
        let q_isize = q as isize;
        for s in 0..k {
            let global_e = q * k + s;
            let local_e = (q - q0) * k + s;
            let row = &mut dst_tile[local_e * stride..(local_e + 1) * stride];
            if !graph.edge_mask[global_e] {
                continue;
            }
            let safe_j = graph.nbr_idx[global_e] as usize;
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
            row[bin] = 1.0_f32;

            let apc = graph.apc_mi_val[global_e];
            row[n_pos_bins] = apc;
            row[n_pos_bins + 1] = if apc > 0.0_f32 { 1.0_f32 } else { 0.0_f32 };
            row[n_pos_bins + 2] = if is_local_seq[global_e] {
                1.0_f32
            } else {
                0.0_f32
            };
            row[n_pos_bins + 3] = if graph.rev_edge_slot[global_e] >= 0 {
                1.0_f32
            } else {
                0.0_f32
            };
        }
    }

    stride
}

#[expect(
    clippy::too_many_arguments,
    reason = "Unified dual-mask & standard MPNN node-message tile kernel (query [0..l_q), neighbors [0..n_tot))"
)]
fn run_v2_mpnn_node_message_tile(
    q0: usize,
    q1: usize,
    k_tot: usize,
    n_tot: usize,
    layer: &PvvepLayerView<'_>,
    dims: MpnnLayerDims,
    nbr_idx: &[u32],
    edge_mask: &[bool],
    scratch: &mut Pvvep02Scratch,
) {
    let d = dims.hidden_dim;
    let m = dims.msg_dim;
    let max_node = n_tot.saturating_sub(1);
    let tile_edges = (q1 - q0) * k_tot;

    let e_n_buf = &mut scratch.e_n_tile[..tile_edges * d];
    e_n_buf.copy_from_slice(&scratch.e[q0 * k_tot * d..q1 * k_tot * d]);
    for local_e in 0..tile_edges {
        layer_norm_in_place_eps(
            &mut e_n_buf[local_e * d..(local_e + 1) * d],
            layer.norm_edge.weight,
            layer.norm_edge.bias,
            dims.ln_eps,
        );
    }

    let m_buf = &mut scratch.m_tile[..tile_edges * m];
    matmul_nt_packed(
        e_n_buf,
        layer.w1_edge.as_packed(),
        None,
        m_buf,
        tile_edges,
        false,
    );
    for q in q0..q1 {
        let ms = &scratch.m_self[q * m..(q + 1) * m];
        for s in 0..k_tot {
            let global_e = q * k_tot + s;
            let local_e = (q - q0) * k_tot + s;
            let safe_j = if edge_mask[global_e] {
                (nbr_idx[global_e] as usize).min(max_node)
            } else {
                0
            };
            let mn = &scratch.m_nbr[safe_j * m..(safe_j + 1) * m];
            add_two_rows_in_place_8(&mut m_buf[local_e * m..(local_e + 1) * m], ms, mn);
        }
    }
    gelu_in_place(m_buf);

    let mid_buf = &mut scratch.m_mid_tile[..tile_edges * m];
    matmul_nt_packed(
        m_buf,
        layer.w2.as_packed(),
        layer.w2.bias,
        mid_buf,
        tile_edges,
        false,
    );
    gelu_in_place(mid_buf);

    let val_buf = &mut scratch.m_val_tile[..tile_edges * d];
    let gate_buf = &mut scratch.m_gate_tile[..tile_edges * d];
    matmul_nt_packed(
        mid_buf,
        layer.w3.as_packed(),
        layer.w3.bias,
        val_buf,
        tile_edges,
        false,
    );
    matmul_nt_packed(
        mid_buf,
        layer.w_gate.as_packed(),
        layer.w_gate.bias,
        gate_buf,
        tile_edges,
        false,
    );
    sigmoid_in_place(gate_buf);

    for q in q0..q1 {
        let dh_q = &mut scratch.dh[..d];
        dh_q.fill(0.0_f32);
        let mut deg = 0u32;
        for s in 0..k_tot {
            let global_e = q * k_tot + s;
            if !edge_mask[global_e] {
                continue;
            }
            deg += 1;
            let local_e = (q - q0) * k_tot + s;
            fma_gate_val_accum_8(
                dh_q,
                &gate_buf[local_e * d..(local_e + 1) * d],
                &val_buf[local_e * d..(local_e + 1) * d],
            );
        }
        let inv_deg = (deg.max(1) as f32).recip();
        let h_q = &mut scratch.h[q * d..(q + 1) * d];
        for (hv, &dv) in h_q.iter_mut().zip(dh_q.iter()) {
            *hv = dv.mul_add(inv_deg, *hv);
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Unified dual-mask & standard MPNN node-message pass"
)]
fn run_v2_mpnn_node_message(
    layer: &PvvepLayerView<'_>,
    dims: MpnnLayerDims,
    l_q: usize,
    n_tot: usize,
    k_tot: usize,
    nbr_idx: &[u32],
    edge_mask: &[bool],
    scratch: &mut Pvvep02Scratch,
) {
    let d = dims.hidden_dim;
    let m = dims.msg_dim;
    let eps = dims.ln_eps;

    scratch.h_n.clear();
    scratch.h_n.extend_from_slice(&scratch.h[..n_tot * d]);
    for node in 0..n_tot {
        layer_norm_in_place_eps(
            &mut scratch.h_n[node * d..(node + 1) * d],
            layer.norm_node.weight,
            layer.norm_node.bias,
            eps,
        );
    }

    scratch.m_self.resize(l_q * m, 0.0_f32);
    scratch.m_nbr.resize(n_tot * m, 0.0_f32);
    matmul_nt_packed(
        &scratch.h_n[..l_q * d],
        layer.w1_self.as_packed(),
        layer.w1_self.bias,
        &mut scratch.m_self[..l_q * m],
        l_q,
        false,
    );
    matmul_nt_packed(
        &scratch.h_n[..n_tot * d],
        layer.w1_nbr.as_packed(),
        None,
        &mut scratch.m_nbr[..n_tot * m],
        n_tot,
        false,
    );

    let max_tile_edges = EDGE_TILE_RESIDUES.min(l_q) * k_tot;
    scratch.e_n_tile.resize(max_tile_edges * d, 0.0_f32);
    scratch.m_tile.resize(max_tile_edges * m, 0.0_f32);
    scratch.m_mid_tile.resize(max_tile_edges * m, 0.0_f32);
    scratch.m_val_tile.resize(max_tile_edges * d, 0.0_f32);
    scratch.m_gate_tile.resize(max_tile_edges * d, 0.0_f32);
    scratch.dh.resize(d, 0.0_f32);

    let mut q0 = 0usize;
    while q0 < l_q {
        let q1 = (q0 + EDGE_TILE_RESIDUES).min(l_q);
        run_v2_mpnn_node_message_tile(
            q0, q1, k_tot, n_tot, layer, dims, nbr_idx, edge_mask, scratch,
        );
        q0 = q1;
    }
}

fn run_v2_mpnn_global_ctx_and_ffn(
    layer: &PvvepLayerView<'_>,
    dims: MpnnLayerDims,
    l_q: usize,
    n_tot: usize,
    scratch: &mut Pvvep02Scratch,
) {
    let d = dims.hidden_dim;
    let ffn = dims.ffn_dim;
    let gb = dims.global_ctx_bottleneck;
    let eps = dims.ln_eps;

    scratch.ctx_buf.resize(d * 2, 0.0_f32);
    {
        let (mean_s, max_s) = scratch.ctx_buf[..d * 2].split_at_mut(d);
        mean_s.fill(0.0_f32);
        max_s.copy_from_slice(&scratch.h[..d]);
        for q in 0..l_q {
            let h_q = &scratch.h[q * d..(q + 1) * d];
            for c in 0..d {
                mean_s[c] += h_q[c];
                if h_q[c] > max_s[c] {
                    max_s[c] = h_q[c];
                }
            }
        }
        let inv_l = (l_q as f32).recip();
        for v in mean_s.iter_mut() {
            *v *= inv_l;
        }
    }
    scratch.gc1_buf.resize(gb, 0.0_f32);
    scratch.gc2_buf.resize(d * 2, 0.0_f32);
    matmul_nt_packed(
        &scratch.ctx_buf[..d * 2],
        layer.global_ctx_fc1.as_packed(),
        layer.global_ctx_fc1.bias,
        &mut scratch.gc1_buf[..gb],
        1,
        false,
    );
    layer_norm_in_place_eps(
        &mut scratch.gc1_buf[..gb],
        layer.global_ctx_ln.weight,
        layer.global_ctx_ln.bias,
        eps,
    );
    gelu_in_place(&mut scratch.gc1_buf[..gb]);
    matmul_nt_packed(
        &scratch.gc1_buf[..gb],
        layer.global_ctx_fc2.as_packed(),
        layer.global_ctx_fc2.bias,
        &mut scratch.gc2_buf[..d * 2],
        1,
        false,
    );
    for v in scratch.gc2_buf.iter_mut().take(d) {
        *v = 2.0_f32 * sigmoid_f32(*v);
    }
    let (gamma_s, beta_s) = scratch.gc2_buf[..d * 2].split_at(d);
    for q in 0..l_q {
        let h_q = &mut scratch.h[q * d..(q + 1) * d];
        for c in 0..d {
            h_q[c] = h_q[c].mul_add(gamma_s[c], beta_s[c]);
        }
    }

    scratch.h_n.clear();
    scratch.h_n.extend_from_slice(&scratch.h[..l_q * d]);
    for q in 0..l_q {
        layer_norm_in_place_eps(
            &mut scratch.h_n[q * d..(q + 1) * d],
            layer.norm_ffn.weight,
            layer.norm_ffn.bias,
            eps,
        );
    }
    scratch.ffn_hidden.resize(l_q * ffn, 0.0_f32);
    scratch.dh.resize(l_q * d, 0.0_f32);
    matmul_nt_packed(
        &scratch.h_n[..l_q * d],
        layer.ffn1.as_packed(),
        layer.ffn1.bias,
        &mut scratch.ffn_hidden[..l_q * ffn],
        l_q,
        false,
    );
    gelu_in_place(&mut scratch.ffn_hidden[..l_q * ffn]);
    matmul_nt_packed(
        &scratch.ffn_hidden[..l_q * ffn],
        layer.ffn2.as_packed(),
        layer.ffn2.bias,
        &mut scratch.dh[..l_q * d],
        l_q,
        false,
    );
    add_row_in_place_8(&mut scratch.h[..l_q * d], &scratch.dh[..l_q * d]);

    // Explicitly restore static partner embeddings [l_q..n_tot) BEFORE edge update
    if n_tot > l_q {
        scratch.h[l_q * d..n_tot * d].copy_from_slice(&scratch.h_partner_tail[..(n_tot - l_q) * d]);
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Unified dual-mask & standard MPNN edge update pass"
)]
fn run_v2_mpnn_edge_update(
    layer: &PvvepLayerView<'_>,
    dims: MpnnLayerDims,
    l_q: usize,
    n_tot: usize,
    k_tot: usize,
    nbr_idx: &[u32],
    edge_mask: &[bool],
    scratch: &mut Pvvep02Scratch,
) {
    let d = dims.hidden_dim;
    let m = dims.msg_dim;
    let eps = dims.ln_eps;
    let max_node = n_tot.saturating_sub(1);

    scratch.h_n.clear();
    scratch.h_n.extend_from_slice(&scratch.h[..n_tot * d]);
    for node in 0..n_tot {
        layer_norm_in_place_eps(
            &mut scratch.h_n[node * d..(node + 1) * d],
            layer.norm_edge_node.weight,
            layer.norm_edge_node.bias,
            eps,
        );
    }
    matmul_nt_packed(
        &scratch.h_n[..l_q * d],
        layer.e1_self.as_packed(),
        layer.e1_self.bias,
        &mut scratch.m_self[..l_q * m],
        l_q,
        false,
    );
    matmul_nt_packed(
        &scratch.h_n[..n_tot * d],
        layer.e1_nbr.as_packed(),
        None,
        &mut scratch.m_nbr[..n_tot * m],
        n_tot,
        false,
    );

    let mut q0 = 0usize;
    while q0 < l_q {
        let q1 = (q0 + EDGE_TILE_RESIDUES).min(l_q);
        let tile_edges = (q1 - q0) * k_tot;
        let e_n_buf = &mut scratch.e_n_tile[..tile_edges * d];
        e_n_buf.copy_from_slice(&scratch.e[q0 * k_tot * d..q1 * k_tot * d]);
        for local_e in 0..tile_edges {
            layer_norm_in_place_eps(
                &mut e_n_buf[local_e * d..(local_e + 1) * d],
                layer.norm_edge.weight,
                layer.norm_edge.bias,
                eps,
            );
        }

        let m_buf = &mut scratch.m_tile[..tile_edges * m];
        matmul_nt_packed(
            e_n_buf,
            layer.e1_edge.as_packed(),
            None,
            m_buf,
            tile_edges,
            false,
        );
        for q in q0..q1 {
            let es = &scratch.m_self[q * m..(q + 1) * m];
            for s in 0..k_tot {
                let global_e = q * k_tot + s;
                let local_e = (q - q0) * k_tot + s;
                let safe_j = if edge_mask[global_e] {
                    (nbr_idx[global_e] as usize).min(max_node)
                } else {
                    0
                };
                let en = &scratch.m_nbr[safe_j * m..(safe_j + 1) * m];
                add_two_rows_in_place_8(&mut m_buf[local_e * m..(local_e + 1) * m], es, en);
            }
        }
        gelu_in_place(m_buf);

        let de_buf = &mut scratch.m_val_tile[..tile_edges * d];
        matmul_nt_packed(
            m_buf,
            layer.e2.as_packed(),
            layer.e2.bias,
            de_buf,
            tile_edges,
            false,
        );

        for q in q0..q1 {
            for s in 0..k_tot {
                let global_e = q * k_tot + s;
                let local_e = (q - q0) * k_tot + s;
                let dst = &mut scratch.e[global_e * d..(global_e + 1) * d];
                if edge_mask[global_e] {
                    add_row_in_place_8(dst, &de_buf[local_e * d..(local_e + 1) * d]);
                } else {
                    dst.fill(0.0_f32);
                }
            }
        }
        q0 = q1;
    }
}

fn run_v2_mpnn_edge_update_recip_batch(
    p0: usize,
    p1: usize,
    active_k: usize,
    layer: &PvvepLayerView<'_>,
    dims: MpnnLayerDims,
    scratch: &mut Pvvep02Scratch,
) {
    let d = dims.hidden_dim;
    let m = dims.msg_dim;
    let eps = dims.ln_eps;
    let bp = p1 - p0;
    let rows = bp * 2;

    let e_n_buf = &mut scratch.e_n_tile[..rows * d];
    for idx in 0..bp {
        let (i_u32, s_u16, j_u32, t_u16) = scratch.recip_pairs[p0 + idx];
        let e_fwd = (i_u32 as usize) * active_k + usize::from(s_u16);
        let e_rev = (j_u32 as usize) * active_k + usize::from(t_u16);

        let dst_fwd = &mut e_n_buf[(2 * idx) * d..(2 * idx + 1) * d];
        dst_fwd.copy_from_slice(&scratch.e[e_fwd * d..(e_fwd + 1) * d]);
        layer_norm_in_place_eps(dst_fwd, layer.norm_edge.weight, layer.norm_edge.bias, eps);

        let dst_rev = &mut e_n_buf[(2 * idx + 1) * d..(2 * idx + 2) * d];
        dst_rev.copy_from_slice(&scratch.e[e_rev * d..(e_rev + 1) * d]);
        layer_norm_in_place_eps(dst_rev, layer.norm_edge.weight, layer.norm_edge.bias, eps);
    }

    let m_buf = &mut scratch.m_tile[..rows * m];
    matmul_nt_packed(e_n_buf, layer.e1_edge.as_packed(), None, m_buf, rows, false);
    for idx in 0..bp {
        let (i_u32, _, j_u32, _) = scratch.recip_pairs[p0 + idx];
        let i = i_u32 as usize;
        let j = j_u32 as usize;
        add_two_rows_in_place_8(
            &mut m_buf[(2 * idx) * m..(2 * idx + 1) * m],
            &scratch.m_self[i * m..(i + 1) * m],
            &scratch.m_nbr[j * m..(j + 1) * m],
        );
        add_two_rows_in_place_8(
            &mut m_buf[(2 * idx + 1) * m..(2 * idx + 2) * m],
            &scratch.m_self[j * m..(j + 1) * m],
            &scratch.m_nbr[i * m..(i + 1) * m],
        );
    }
    gelu_in_place(m_buf);

    let de_buf = &mut scratch.m_val_tile[..rows * d];
    matmul_nt_packed(
        m_buf,
        layer.e2.as_packed(),
        layer.e2.bias,
        de_buf,
        rows,
        false,
    );
    for idx in 0..bp {
        let (i_u32, s_u16, j_u32, t_u16) = scratch.recip_pairs[p0 + idx];
        let e_fwd = (i_u32 as usize) * active_k + usize::from(s_u16);
        let e_rev = (j_u32 as usize) * active_k + usize::from(t_u16);
        add_row_in_place_8(
            &mut scratch.e[e_fwd * d..(e_fwd + 1) * d],
            &de_buf[(2 * idx) * d..(2 * idx + 1) * d],
        );
        add_row_in_place_8(
            &mut scratch.e[e_rev * d..(e_rev + 1) * d],
            &de_buf[(2 * idx + 1) * d..(2 * idx + 2) * d],
        );
    }
}

/// Runs final-layer factored edge update strictly over canonical reciprocal query-only edges
/// `(i, s) <-> (j, t)` in `scratch.recip_pairs` (non-reciprocal and partner edges are never
/// read by `head_j1`, so skipping them is bit-identical to updating all edges).
fn run_v2_mpnn_edge_update_recip_only(
    layer: &PvvepLayerView<'_>,
    dims: MpnnLayerDims,
    l_q: usize,
    active_k: usize,
    scratch: &mut Pvvep02Scratch,
) {
    let n_pairs = scratch.recip_pairs.len();
    if n_pairs == 0 {
        return;
    }
    let d = dims.hidden_dim;
    let m = dims.msg_dim;
    let eps = dims.ln_eps;

    scratch.h_n.clear();
    scratch.h_n.extend_from_slice(&scratch.h[..l_q * d]);
    for node in 0..l_q {
        layer_norm_in_place_eps(
            &mut scratch.h_n[node * d..(node + 1) * d],
            layer.norm_edge_node.weight,
            layer.norm_edge_node.bias,
            eps,
        );
    }
    scratch.m_self.resize(l_q * m, 0.0_f32);
    scratch.m_nbr.resize(l_q * m, 0.0_f32);
    matmul_nt_packed(
        &scratch.h_n[..l_q * d],
        layer.e1_self.as_packed(),
        layer.e1_self.bias,
        &mut scratch.m_self[..l_q * m],
        l_q,
        false,
    );
    matmul_nt_packed(
        &scratch.h_n[..l_q * d],
        layer.e1_nbr.as_packed(),
        None,
        &mut scratch.m_nbr[..l_q * m],
        l_q,
        false,
    );

    let max_rows = RECIP_PAIR_BATCH.min(n_pairs) * 2;
    if scratch.e_n_tile.len() < max_rows * d {
        scratch.e_n_tile.resize(max_rows * d, 0.0_f32);
    }
    if scratch.m_tile.len() < max_rows * m {
        scratch.m_tile.resize(max_rows * m, 0.0_f32);
    }
    if scratch.m_val_tile.len() < max_rows * d {
        scratch.m_val_tile.resize(max_rows * d, 0.0_f32);
    }

    let mut p0 = 0usize;
    while p0 < n_pairs {
        let p1 = (p0 + RECIP_PAIR_BATCH).min(n_pairs);
        run_v2_mpnn_edge_update_recip_batch(p0, p1, active_k, layer, dims, scratch);
        p0 = p1;
    }
}

/// Runs one BLIS `EdgeGatedMpnnLayer` (supporting both standard `n_tot == l_q` for `EvoTowerV2`
/// and dual-mask static partner retention `n_tot == l_q + P` for `Struct3dTowerV2`).
#[expect(
    clippy::too_many_arguments,
    reason = "Unified dual-mask MPNN layer shared across Struct3dTowerV2 and EvoTowerV2"
)]
fn run_v2_mpnn_layer(
    layer: &PvvepLayerView<'_>,
    dims: MpnnLayerDims,
    l_q: usize,
    n_tot: usize,
    k_tot: usize,
    nbr_idx: &[u32],
    edge_mask: &[bool],
    scratch: &mut Pvvep02Scratch,
) {
    run_v2_mpnn_node_message(layer, dims, l_q, n_tot, k_tot, nbr_idx, edge_mask, scratch);
    run_v2_mpnn_global_ctx_and_ffn(layer, dims, l_q, n_tot, scratch);
    run_v2_mpnn_edge_update(layer, dims, l_q, n_tot, k_tot, nbr_idx, edge_mask, scratch);
}

/// Evaluates `out_edge_ln -> head_j1 -> gelu -> head_j2` strictly over canonical reciprocal
/// query-only pairs `(i < j)` in `scratch.recip_pairs`, optionally scaling by James–Stein
/// factor `j_scale`. `e_row_stride_k` is `active_k` (`K_q` for monomers/Evo, `K_tot` with partners),
/// while `out_k` is `K_q` (`j_ij` stride).
#[expect(
    clippy::too_many_arguments,
    reason = "Reciprocal-pair batched Potts J_ij head shared across Struct3dTowerV2 and EvoTowerV2"
)]
fn eval_v2_reciprocal_j_head(
    out_edge_ln: PvvepLayerNormView<'_>,
    head_j1: PvvepLinearView<'_>,
    head_j2: PvvepLinearView<'_>,
    dims: MpnnLayerDims,
    e_row_stride_k: usize,
    out_k: usize,
    j_scale: Option<f32>,
    accumulate_f64: bool,
    scratch: &mut Pvvep02Scratch,
    j_out_f32: &mut [f32],
) {
    let n_pairs = scratch.recip_pairs.len();
    if n_pairs == 0 || j_scale.is_some_and(|s| s == 0.0_f32) {
        return;
    }
    let d = dims.hidden_dim;
    let jh = dims.j_head_hidden;
    let eps = dims.ln_eps;
    let max_rows = RECIP_PAIR_BATCH.min(n_pairs) * 2;
    scratch.j_e_batch.resize(max_rows * d, 0.0_f32);
    scratch.j_mid_batch.resize(max_rows * jh, 0.0_f32);
    scratch.j_raw_batch.resize(max_rows * 400, 0.0_f32);
    let mut sym = [[0.0_f32; 20]; 20];

    let mut p0 = 0usize;
    while p0 < n_pairs {
        let p1 = (p0 + RECIP_PAIR_BATCH).min(n_pairs);
        let bp = p1 - p0;
        let rows = bp * 2;

        for idx in 0..bp {
            let (i_u32, s_u16, j_u32, t_u16) = scratch.recip_pairs[p0 + idx];
            let e_fwd = (i_u32 as usize) * e_row_stride_k + usize::from(s_u16);
            let e_rev = (j_u32 as usize) * e_row_stride_k + usize::from(t_u16);

            let dst_fwd = &mut scratch.j_e_batch[(2 * idx) * d..(2 * idx + 1) * d];
            dst_fwd.copy_from_slice(&scratch.e[e_fwd * d..(e_fwd + 1) * d]);
            layer_norm_in_place_eps(dst_fwd, out_edge_ln.weight, out_edge_ln.bias, eps);

            let dst_rev = &mut scratch.j_e_batch[(2 * idx + 1) * d..(2 * idx + 2) * d];
            dst_rev.copy_from_slice(&scratch.e[e_rev * d..(e_rev + 1) * d]);
            layer_norm_in_place_eps(dst_rev, out_edge_ln.weight, out_edge_ln.bias, eps);
        }

        matmul_nt_packed(
            &scratch.j_e_batch[..rows * d],
            head_j1.as_packed(),
            head_j1.bias,
            &mut scratch.j_mid_batch[..rows * jh],
            rows,
            false,
        );
        gelu_in_place(&mut scratch.j_mid_batch[..rows * jh]);
        matmul_nt_packed(
            &scratch.j_mid_batch[..rows * jh],
            head_j2.as_packed(),
            head_j2.bias,
            &mut scratch.j_raw_batch[..rows * 400],
            rows,
            false,
        );

        for idx in 0..bp {
            let (i_u32, s_u16, j_u32, t_u16) = scratch.recip_pairs[p0 + idx];
            let a_raw = &scratch.j_raw_batch[(2 * idx) * 400..(2 * idx + 1) * 400];
            let b_raw = &scratch.j_raw_batch[(2 * idx + 1) * 400..(2 * idx + 2) * 400];
            symmetrize_and_double_center_20x20(a_raw, b_raw, &mut sym);

            let off_fwd = ((i_u32 as usize) * out_k + usize::from(s_u16)) * 400;
            let off_rev = ((j_u32 as usize) * out_k + usize::from(t_u16)) * 400;
            if accumulate_f64 {
                for a in 0..20 {
                    for b in 0..20 {
                        let s_val = j_scale.map_or(sym[a][b], |s| sym[a][b] * s);
                        let v = f64::from(s_val);
                        scratch.j_acc[off_fwd + a * 20 + b] += v;
                        scratch.j_acc[off_rev + b * 20 + a] += v;
                    }
                }
            } else {
                for a in 0..20 {
                    for b in 0..20 {
                        let v = j_scale.map_or(sym[a][b], |s| sym[a][b] * s);
                        j_out_f32[off_fwd + a * 20 + b] = v;
                        j_out_f32[off_rev + b * 20 + a] = v;
                    }
                }
            }
        }
        p0 = p1;
    }
}

/// Reconstructs one canonical pair `J_ij = U_dc @ C @ U_dc^T` on stack into `j_out_f32` or `j_acc`.
#[expect(
    clippy::too_many_arguments,
    reason = "Zero-alloc stack-only low-rank bilinear reconstruction per canonical pair"
)]
fn reconstruct_low_rank_pair_into_j(
    r: usize,
    u_dc: &[f32],
    c_sym_row: &[f32],
    c_anti_row: Option<&[f32]>,
    off_fwd: usize,
    off_rev: usize,
    j_scale: Option<f32>,
    accumulate_f64: bool,
    j_acc: &mut [f64],
    j_out_f32: &mut [f32],
) {
    let mut c_mat = [[0.0_f32; NUM_AA_CHANNELS]; NUM_AA_CHANNELS];
    let mut pos = 0usize;
    for a in 0..r {
        for b in a..r {
            let v = c_sym_row[pos];
            c_mat[a][b] = v;
            c_mat[b][a] = v;
            pos += 1;
        }
    }
    if let Some(anti_row) = c_anti_row {
        let mut pos_a = 0usize;
        for a in 0..r {
            for b in (a + 1)..r {
                let v = anti_row[pos_a];
                c_mat[a][b] += v;
                c_mat[b][a] -= v;
                pos_a += 1;
            }
        }
    }

    let mut tmp = [[0.0_f32; NUM_AA_CHANNELS]; NUM_AA_CHANNELS];
    for a in 0..NUM_AA_CHANNELS {
        let u_row = &u_dc[a * r..(a + 1) * r];
        for k in 0..r {
            let mut acc = 0.0_f32;
            for m in 0..r {
                acc = u_row[m].mul_add(c_mat[m][k], acc);
            }
            tmp[a][k] = acc;
        }
    }

    for a in 0..NUM_AA_CHANNELS {
        for b in 0..NUM_AA_CHANNELS {
            let ub = &u_dc[b * r..(b + 1) * r];
            let mut acc = 0.0_f32;
            for k in 0..r {
                acc = tmp[a][k].mul_add(ub[k], acc);
            }
            let s_val = j_scale.map_or(acc, |s| acc * s);
            if accumulate_f64 {
                let v = f64::from(s_val);
                j_acc[off_fwd + a * NUM_AA_CHANNELS + b] += v;
                j_acc[off_rev + b * NUM_AA_CHANNELS + a] += v;
            } else {
                j_out_f32[off_fwd + a * NUM_AA_CHANNELS + b] = s_val;
                j_out_f32[off_rev + b * NUM_AA_CHANNELS + a] = s_val;
            }
        }
    }
}

/// Evaluates `v3.0` low-rank reciprocal bilinear coupling head (`U_dc C_ij U_dc^T`) strictly over
/// canonical reciprocal pairs `(i < j)` in `scratch.recip_pairs` using stack `[20x20]` temporaries,
/// preserving exact `J_ji = J_ij^T` reciprocity and exact double-centering by construction.
fn split_recip_pair_midpoints(
    j_mid_batch: &[f32],
    bp: usize,
    jh: usize,
    has_anti: bool,
    j_pair_plus: &mut [f32],
    j_pair_minus: &mut [f32],
) {
    for idx in 0..bp {
        let u_fwd = &j_mid_batch[(2 * idx) * jh..(2 * idx + 1) * jh];
        let u_rev = &j_mid_batch[(2 * idx + 1) * jh..(2 * idx + 2) * jh];
        let plus = &mut j_pair_plus[idx * jh..(idx + 1) * jh];
        for c in 0..jh {
            plus[c] = f32::midpoint(u_fwd[c], u_rev[c]);
        }
        if has_anti {
            let minus = &mut j_pair_minus[idx * jh..(idx + 1) * jh];
            for c in 0..jh {
                minus[c] = 0.5_f32 * (u_fwd[c] - u_rev[c]);
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Reciprocal-pair batched low-rank bilinear Potts J_ij head for EvoTowerV3"
)]
fn eval_v2_reciprocal_j_head_low_rank(
    out_edge_ln: PvvepLayerNormView<'_>,
    head_j1: PvvepLinearView<'_>,
    rank: NonZeroU8,
    u_dc: &[f32],
    head_c_sym: PvvepLinearView<'_>,
    head_c_anti: Option<PvvepLinearView<'_>>,
    dims: MpnnLayerDims,
    e_row_stride_k: usize,
    out_k: usize,
    j_scale: Option<f32>,
    accumulate_f64: bool,
    scratch: &mut Pvvep02Scratch,
    j_out_f32: &mut [f32],
) {
    let n_pairs = scratch.recip_pairs.len();
    if n_pairs == 0 || j_scale.is_some_and(|s| s == 0.0_f32) {
        return;
    }
    let (d, jh, eps) = (dims.hidden_dim, dims.j_head_hidden, dims.ln_eps);
    let r = usize::from(rank.get());
    let (sym_dim, anti_dim) = (r * (r + 1) / 2, r * (r - 1) / 2);

    let max_bp = RECIP_PAIR_BATCH.min(n_pairs);
    scratch.j_e_batch.resize(max_bp * 2 * d, 0.0_f32);
    scratch.j_mid_batch.resize(max_bp * 2 * jh, 0.0_f32);
    scratch.j_pair_plus.resize(max_bp * jh, 0.0_f32);
    scratch.j_c_sym_batch.resize(max_bp * sym_dim, 0.0_f32);
    if anti_dim > 0 {
        scratch.j_pair_minus.resize(max_bp * jh, 0.0_f32);
        scratch.j_c_anti_batch.resize(max_bp * anti_dim, 0.0_f32);
    }

    let mut p0 = 0usize;
    while p0 < n_pairs {
        let p1 = (p0 + RECIP_PAIR_BATCH).min(n_pairs);
        let bp = p1 - p0;
        let rows = bp * 2;

        for idx in 0..bp {
            let (i_u32, s_u16, j_u32, t_u16) = scratch.recip_pairs[p0 + idx];
            let e_fwd = (i_u32 as usize) * e_row_stride_k + usize::from(s_u16);
            let e_rev = (j_u32 as usize) * e_row_stride_k + usize::from(t_u16);
            let dst_fwd = &mut scratch.j_e_batch[(2 * idx) * d..(2 * idx + 1) * d];
            dst_fwd.copy_from_slice(&scratch.e[e_fwd * d..(e_fwd + 1) * d]);
            layer_norm_in_place_eps(dst_fwd, out_edge_ln.weight, out_edge_ln.bias, eps);
            let dst_rev = &mut scratch.j_e_batch[(2 * idx + 1) * d..(2 * idx + 2) * d];
            dst_rev.copy_from_slice(&scratch.e[e_rev * d..(e_rev + 1) * d]);
            layer_norm_in_place_eps(dst_rev, out_edge_ln.weight, out_edge_ln.bias, eps);
        }

        matmul_nt_packed(
            &scratch.j_e_batch[..rows * d],
            head_j1.as_packed(),
            head_j1.bias,
            &mut scratch.j_mid_batch[..rows * jh],
            rows,
            false,
        );
        gelu_in_place(&mut scratch.j_mid_batch[..rows * jh]);
        split_recip_pair_midpoints(
            &scratch.j_mid_batch,
            bp,
            jh,
            anti_dim > 0,
            &mut scratch.j_pair_plus,
            &mut scratch.j_pair_minus,
        );

        matmul_nt_packed(
            &scratch.j_pair_plus[..bp * jh],
            head_c_sym.as_packed(),
            head_c_sym.bias,
            &mut scratch.j_c_sym_batch[..bp * sym_dim],
            bp,
            false,
        );
        let has_anti = head_c_anti.is_some() && anti_dim > 0;
        if let Some(c_anti_lin) = head_c_anti
            && anti_dim > 0
        {
            matmul_nt_packed(
                &scratch.j_pair_minus[..bp * jh],
                c_anti_lin.as_packed(),
                None,
                &mut scratch.j_c_anti_batch[..bp * anti_dim],
                bp,
                false,
            );
        }

        for idx in 0..bp {
            let (i_u32, s_u16, j_u32, t_u16) = scratch.recip_pairs[p0 + idx];
            let off_fwd = ((i_u32 as usize) * out_k + usize::from(s_u16)) * 400;
            let off_rev = ((j_u32 as usize) * out_k + usize::from(t_u16)) * 400;
            let c_sym_row = &scratch.j_c_sym_batch[idx * sym_dim..(idx + 1) * sym_dim];
            let c_anti_row =
                has_anti.then(|| &scratch.j_c_anti_batch[idx * anti_dim..(idx + 1) * anti_dim]);
            reconstruct_low_rank_pair_into_j(
                r,
                u_dc,
                c_sym_row,
                c_anti_row,
                off_fwd,
                off_rev,
                j_scale,
                accumulate_f64,
                &mut scratch.j_acc,
                j_out_f32,
            );
        }
        p0 = p1;
    }
}

/// Single source of truth for per-column active-tier `N_eff` (`INV-V21-NEFF-PARITY`).
///
/// Matches `model_v2.py::_compute_active_tier_neff_torch`:
/// `expm1(6.0 * clamp(nf[66], 0.0, 2.0))` when `nf[71] > 0.5`, else `0.0`.
#[inline]
fn compute_active_tier_neff_col(nf: &[f32]) -> f32 {
    if nf[71] > 0.5_f32 {
        let raw_log = if nf[66].is_finite() {
            nf[66].clamp(0.0_f32, 2.0_f32)
        } else {
            0.0_f32
        };
        (6.0_f32 * raw_log).exp_m1()
    } else {
        0.0_f32
    }
}

/// Single source of truth for protein-level active-tier `N_eff = max_i neff_col[i]` (`0.0` on orphans).
#[inline]
fn compute_active_tier_neff_prot(seq_len: usize, node_in_dim: usize, node_in: &[f32]) -> f32 {
    let mut neff_prot = 0.0_f32;
    for q in 0..seq_len {
        let nf = &node_in[q * node_in_dim..(q + 1) * node_in_dim];
        let nc = compute_active_tier_neff_col(nf);
        if nc > neff_prot {
            neff_prot = nc;
        }
    }
    neff_prot
}

fn eval_evo_skip_gate_mlp(
    seq_len: usize,
    node_in_dim: usize,
    hidden: usize,
    out_dim: usize,
    fc1: PvvepLinearView<'_>,
    fc2: PvvepLinearView<'_>,
    scratch: &mut Pvvep02Scratch,
) {
    scratch
        .skip_gate_in
        .resize(seq_len * PVVEP02_EVO_SKIP_GATE_IN_DIM, 0.0_f32);
    scratch.skip_gate_mid.resize(seq_len * hidden, 0.0_f32);
    scratch.skip_gate_out.resize(seq_len * out_dim, 0.0_f32);
    for q in 0..seq_len {
        let nf = &scratch.node_in[q * node_in_dim..(q + 1) * node_in_dim];
        let gi = &mut scratch.skip_gate_in
            [q * PVVEP02_EVO_SKIP_GATE_IN_DIM..(q + 1) * PVVEP02_EVO_SKIP_GATE_IN_DIM];
        gi[0] = nf[63];
        gi[1] = nf[64];
        gi[2] = nf[65];
        gi[3] = nf[66];
        gi[4] = nf[67];
        gi[5] = nf[69];
    }
    matmul_nt_packed(
        &scratch.skip_gate_in[..seq_len * PVVEP02_EVO_SKIP_GATE_IN_DIM],
        fc1.as_packed(),
        fc1.bias,
        &mut scratch.skip_gate_mid[..seq_len * hidden],
        seq_len,
        false,
    );
    gelu_in_place(&mut scratch.skip_gate_mid[..seq_len * hidden]);
    matmul_nt_packed(
        &scratch.skip_gate_mid[..seq_len * hidden],
        fc2.as_packed(),
        fc2.bias,
        &mut scratch.skip_gate_out[..seq_len * out_dim],
        seq_len,
        false,
    );
}

/// Stack-allocates row-stochastic `20x20` BLOSUM62 transition matrix `softmax(logits, dim=-1)`.
#[inline]
fn precompute_blosum_transition_matrix(
    b_logits: &[f32],
) -> [f32; NUM_AA_CHANNELS * NUM_AA_CHANNELS] {
    let mut s_mat = [0.0_f32; NUM_AA_CHANNELS * NUM_AA_CHANNELS];
    for a in 0..NUM_AA_CHANNELS {
        let row_in = &b_logits[a * NUM_AA_CHANNELS..(a + 1) * NUM_AA_CHANNELS];
        let row_out = &mut s_mat[a * NUM_AA_CHANNELS..(a + 1) * NUM_AA_CHANNELS];
        let mut rmax = f32::NEG_INFINITY;
        for &v in row_in {
            if v > rmax {
                rmax = v;
            }
        }
        let mut rsum = 0.0_f32;
        for b in 0..NUM_AA_CHANNELS {
            let e = (row_in[b] - rmax).exp();
            row_out[b] = e;
            rsum += e;
        }
        let inv_rsum = rsum.recip();
        for v in row_out.iter_mut() {
            *v *= inv_rsum;
        }
    }
    s_mat
}

/// Blends `p_norm` with `p_norm @ s_mat` via depth-adaptive `lam = k_pssm / (neff_q + k_pssm)`.
#[inline]
fn blend_pssm_blosum(
    p_norm: &[f32; NUM_AA_CHANNELS],
    k_pssm: f32,
    neff_q: f32,
    s_mat: &[f32; NUM_AA_CHANNELS * NUM_AA_CHANNELS],
) -> [f32; NUM_AA_CHANNELS] {
    let lam = k_pssm / (neff_q + k_pssm);
    let one_minus_lam = 1.0_f32 - lam;
    let mut ps = [0.0_f32; NUM_AA_CHANNELS];
    for a in 0..NUM_AA_CHANNELS {
        let pa = p_norm[a];
        let s_row = &s_mat[a * NUM_AA_CHANNELS..(a + 1) * NUM_AA_CHANNELS];
        for b in 0..NUM_AA_CHANNELS {
            ps[b] = pa.mul_add(s_row[b], ps[b]);
        }
    }
    for b in 0..NUM_AA_CHANNELS {
        ps[b] = one_minus_lam.mul_add(p_norm[b], lam * ps[b]);
    }
    ps
}

struct PrecomputedCtmc<'a> {
    k_ctmc: f32,
    eigvecs_v: &'a [f32],
    eigvals_lambda: &'a [f32],
    pi_sqrt: [f32; NUM_AA_CHANNELS],
    pi_inv_sqrt: [f32; NUM_AA_CHANNELS],
}

/// Zero-alloc stack-only per-site reversible CTMC transition `p_smooth = max((p_norm * pi^{-1/2} V exp(t_i lam) V^T) * pi^{1/2}, 0)`.
#[inline]
fn apply_reversible_ctmc_prior(
    p_norm: &[f32; NUM_AA_CHANNELS],
    neff_col: f32,
    gap_frac_raw: f32,
    ctmc: &PrecomputedCtmc<'_>,
) -> [f32; NUM_AA_CHANNELS] {
    let gap_frac = if gap_frac_raw.is_finite() {
        gap_frac_raw.clamp(0.0_f32, 1.0_f32)
    } else {
        0.0_f32
    };
    let neff_site = neff_col * (1.0_f32 - gap_frac);
    let t_i = ctmc.k_ctmc / (neff_site + ctmc.k_ctmc);

    // c = V^T @ (p_norm * pi^{-1/2}), i.e. c[k] = sum_a u[a] * V[a, k]
    let mut c = [0.0_f32; NUM_AA_CHANNELS];
    for a in 0..NUM_AA_CHANNELS {
        let ua = p_norm[a] * ctmc.pi_inv_sqrt[a];
        let v_row = &ctmc.eigvecs_v[a * NUM_AA_CHANNELS..(a + 1) * NUM_AA_CHANNELS];
        for k in 0..NUM_AA_CHANNELS {
            c[k] = ua.mul_add(v_row[k], c[k]);
        }
    }
    for k in 0..NUM_AA_CHANNELS {
        c[k] *= (t_i * ctmc.eigvals_lambda[k]).exp();
    }

    // p_smooth[b] = max((sum_k c[k] * V[b, k]) * pi^{1/2}[b], 0.0)
    let mut p_smooth = [0.0_f32; NUM_AA_CHANNELS];
    for b in 0..NUM_AA_CHANNELS {
        let v_row = &ctmc.eigvecs_v[b * NUM_AA_CHANNELS..(b + 1) * NUM_AA_CHANNELS];
        let mut yb = 0.0_f32;
        for k in 0..NUM_AA_CHANNELS {
            yb = c[k].mul_add(v_row[k], yb);
        }
        p_smooth[b] = (yb * ctmc.pi_sqrt[b]).max(0.0_f32);
    }
    p_smooth
}

#[expect(
    clippy::large_enum_variant,
    reason = "Short-lived stack-only enum precomputed once per protein to keep inference strictly zero-alloc"
)]
enum PrecomputedPssmPrior<'a> {
    None,
    Blosum {
        k_pssm: f32,
        s_mat: [f32; NUM_AA_CHANNELS * NUM_AA_CHANNELS],
    },
    Ctmc(PrecomputedCtmc<'a>),
}

fn prepare_pssm_prior_state(pssm_prior: Pvvep02PssmPriorView<'_>) -> PrecomputedPssmPrior<'_> {
    match pssm_prior {
        Pvvep02PssmPriorView::None => PrecomputedPssmPrior::None,
        Pvvep02PssmPriorView::BlosumLogits { logits, k_pssm } => PrecomputedPssmPrior::Blosum {
            k_pssm,
            s_mat: precompute_blosum_transition_matrix(logits),
        },
        Pvvep02PssmPriorView::ReversibleCtmc {
            eigvecs_v,
            eigvals_lambda,
            pi,
            k_ctmc,
        } => {
            let mut pi_sqrt = [0.0_f32; NUM_AA_CHANNELS];
            let mut pi_inv_sqrt = [0.0_f32; NUM_AA_CHANNELS];
            for a in 0..NUM_AA_CHANNELS {
                let sq = pi[a].max(1.0e-6_f32).sqrt();
                pi_sqrt[a] = sq;
                pi_inv_sqrt[a] = sq.recip();
            }
            PrecomputedPssmPrior::Ctmc(PrecomputedCtmc {
                k_ctmc,
                eigvecs_v,
                eigvals_lambda,
                pi_sqrt,
                pi_inv_sqrt,
            })
        }
    }
}

/// Adds `EvoTowerV2/V3` depth- & `t_jet`-gated 3-shell log-profile PSSM skip directly into `h_raw`
/// (`[L * 20]`) strictly in `f32`, with optional `v2.1` BLOSUM62 or `v3.0` per-site reversible
/// CTMC transition prior (`model_v2.py::_compute_pssm_skip_logits`), zeroed on masked cols.
fn add_evo_pssm_skip_in_place(
    seq_len: usize,
    pssm: Pvvep02PssmSkipView<'_>,
    pssm_prior: Pvvep02PssmPriorView<'_>,
    cfg: Pvvep02EvoConfig,
    scratch: &mut Pvvep02Scratch,
) {
    let node_in_dim = cfg.node_in_dim;
    eval_evo_skip_gate_mlp(
        seq_len,
        node_in_dim,
        cfg.pssm_skip_hidden,
        1,
        pssm.gate_fc1,
        pssm.gate_fc2,
        scratch,
    );

    let prior_state = prepare_pssm_prior_state(pssm_prior);
    let inv_20 = 1.0_f32 / 20.0_f32;
    let eps = cfg.pssm_skip_eps;
    let max_scale = cfg.pssm_skip_max_scale;
    for q in 0..seq_len {
        let nf = &scratch.node_in[q * node_in_dim..(q + 1) * node_in_dim];
        if nf[71] <= 0.5_f32 {
            continue;
        }
        let sp = [nf[60] > 0.5_f32, nf[61] > 0.5_f32, nf[62] > 0.5_f32];
        if !(sp[0] || sp[1] || sp[2]) {
            continue;
        }
        let mut ml = [-1.0e9_f32; NUM_PHYLO_SHELLS];
        for sh in 0..NUM_PHYLO_SHELLS {
            if sp[sh] {
                ml[sh] = pssm.shell_logits[sh];
            }
        }
        let max_l = ml[0].max(ml[1]).max(ml[2]);
        let mut ex = [0.0_f32; NUM_PHYLO_SHELLS];
        let mut ex_sum = 0.0_f32;
        for sh in 0..NUM_PHYLO_SHELLS {
            let e = (ml[sh] - max_l).exp();
            ex[sh] = e;
            ex_sum += e;
        }
        let mut w_sh = [0.0_f32; NUM_PHYLO_SHELLS];
        let mut w_sum = 0.0_f32;
        for sh in 0..NUM_PHYLO_SHELLS {
            if sp[sh] {
                let w = ex[sh] / ex_sum;
                w_sh[sh] = w;
                w_sum += w;
            }
        }
        let inv_w = w_sum.max(1.0e-8_f32).recip();
        for w in &mut w_sh {
            *w *= inv_w;
        }

        let mut p_bar = [0.0_f32; NUM_AA_CHANNELS];
        let mut p_sum = 0.0_f32;
        for a in 0..NUM_AA_CHANNELS {
            let v = (w_sh[0] * nf[a] + w_sh[1] * nf[20 + a] + w_sh[2] * nf[40 + a]).max(0.0_f32);
            p_bar[a] = v;
            p_sum += v;
        }
        let mut p_norm = [inv_20; NUM_AA_CHANNELS];
        if p_sum > 1.0e-6_f32 {
            let inv_p = p_sum.recip();
            for a in 0..NUM_AA_CHANNELS {
                p_norm[a] = p_bar[a] * inv_p;
            }
        }
        let p_smooth = match &prior_state {
            PrecomputedPssmPrior::None => p_norm,
            PrecomputedPssmPrior::Blosum { k_pssm, s_mat } => {
                blend_pssm_blosum(&p_norm, *k_pssm, compute_active_tier_neff_col(nf), s_mat)
            }
            PrecomputedPssmPrior::Ctmc(ctmc) => {
                apply_reversible_ctmc_prior(&p_norm, compute_active_tier_neff_col(nf), nf[69], ctmc)
            }
        };

        let mut log_p = [0.0_f32; NUM_AA_CHANNELS];
        let mut log_p_sum = 0.0_f32;
        for a in 0..NUM_AA_CHANNELS {
            let lp = (p_smooth[a] + eps).ln();
            log_p[a] = lp;
            log_p_sum += lp;
        }
        let log_p_mean = log_p_sum * inv_20;

        let g2 = scratch.skip_gate_out[q].clamp(-60.0_f32, 60.0_f32);
        let gate = max_scale * (1.0_f32 / (1.0_f32 + (-g2).exp()));
        let dst = &mut scratch.h_raw_buf[q * NUM_AA_CHANNELS..(q + 1) * NUM_AA_CHANNELS];
        for a in 0..NUM_AA_CHANNELS {
            dst[a] = gate.mul_add(log_p[a] - log_p_mean, dst[a]);
        }
    }
}

/// Adds `EvoTowerV2/V3` signed depth- & `t_jet`-gated clade-jump/depth skip directly into `h_raw`
/// (`[L * 20]`) strictly in `f32`, zeroed on masked/absent columns (`model_v2.py::_compute_clade_skip_logits`).
fn add_evo_clade_skip_in_place(
    seq_len: usize,
    clade: Pvvep02CladeSkipView<'_>,
    cfg: Pvvep02EvoConfig,
    scratch: &mut Pvvep02Scratch,
) {
    let node_in_dim = cfg.node_in_dim;
    eval_evo_skip_gate_mlp(
        seq_len,
        node_in_dim,
        cfg.clade_skip_hidden,
        2,
        clade.gate_fc1,
        clade.gate_fc2,
        scratch,
    );

    let inv_20 = 1.0_f32 / 20.0_f32;
    let max_scale = cfg.clade_skip_max_scale;
    let j_off = PVVEP02_EVO_MSA_SHELL_DIM;
    let d_off = PVVEP02_EVO_MSA_SHELL_DIM + PVVEP02_EVO_CLADE_JUMP_DIM;

    for q in 0..seq_len {
        let nf = &scratch.node_in[q * node_in_dim..(q + 1) * node_in_dim];
        if nf[71] <= 0.5_f32 {
            continue;
        }
        let c_jump = &nf[j_off..j_off + NUM_AA_CHANNELS];
        let c_depth = &nf[d_off..d_off + NUM_AA_CHANNELS];
        let has_jump = c_jump.iter().map(|v| v.abs()).sum::<f32>() > 1.0e-6_f32;
        let has_depth = c_depth.iter().map(|v| v.abs()).sum::<f32>() > 1.0e-6_f32;
        if !(has_jump || has_depth) {
            continue;
        }

        let g_jump = max_scale * scratch.skip_gate_out[q * 2].tanh();
        let g_depth = max_scale * scratch.skip_gate_out[q * 2 + 1].tanh();
        let dst = &mut scratch.h_raw_buf[q * NUM_AA_CHANNELS..(q + 1) * NUM_AA_CHANNELS];
        if has_jump {
            let j_mean = c_jump.iter().sum::<f32>() * inv_20;
            for a in 0..NUM_AA_CHANNELS {
                dst[a] = g_jump.mul_add(c_jump[a] - j_mean, dst[a]);
            }
        }
        if has_depth {
            let d_mean = c_depth.iter().sum::<f32>() * inv_20;
            for a in 0..NUM_AA_CHANNELS {
                dst[a] = g_depth.mul_add(c_depth[a] - d_mean, dst[a]);
            }
        }
    }
}

/// Adds `EvoTowerV3` non-negative bounded depth- & `t_jet`-gated WT-free GEMME (`E_epi + E_ind`)
/// skip directly into `h_raw` (`[L * 20]`) strictly in `f32`, zeroed on masked/absent columns
/// (`model_v2.py::_compute_gemme_skip_logits`).
fn add_evo_gemme_skip_in_place(
    seq_len: usize,
    gemme: Pvvep02GemmeSkipView<'_>,
    cfg: Pvvep02EvoConfig,
    scratch: &mut Pvvep02Scratch,
) {
    let node_in_dim = cfg.node_in_dim;
    if node_in_dim < PVVEP02_EVO_NODE_IN_DIM + 2 * NUM_AA_CHANNELS {
        return;
    }
    eval_evo_skip_gate_mlp(
        seq_len,
        node_in_dim,
        cfg.gemme_skip_hidden,
        2,
        gemme.gate_fc1,
        gemme.gate_fc2,
        scratch,
    );

    let inv_20 = 1.0_f32 / 20.0_f32;
    let max_scale = cfg.gemme_skip_max_scale;
    let epi_off = PVVEP02_EVO_NODE_IN_DIM;
    let ind_off = PVVEP02_EVO_NODE_IN_DIM + NUM_AA_CHANNELS;

    for q in 0..seq_len {
        let nf = &scratch.node_in[q * node_in_dim..(q + 1) * node_in_dim];
        if nf[71] <= 0.5_f32 {
            continue;
        }
        let e_epi = &nf[epi_off..epi_off + NUM_AA_CHANNELS];
        let e_ind = &nf[ind_off..ind_off + NUM_AA_CHANNELS];
        let has_epi = e_epi.iter().map(|v| v.abs()).sum::<f32>() > 1.0e-6_f32;
        let has_ind = e_ind.iter().map(|v| v.abs()).sum::<f32>() > 1.0e-6_f32;
        if !(has_epi || has_ind) {
            continue;
        }

        let g0 = scratch.skip_gate_out[q * 2].clamp(-60.0_f32, 60.0_f32);
        let g1 = scratch.skip_gate_out[q * 2 + 1].clamp(-60.0_f32, 60.0_f32);
        let g_epi = max_scale * (1.0_f32 / (1.0_f32 + (-g0).exp()));
        let g_ind = max_scale * (1.0_f32 / (1.0_f32 + (-g1).exp()));
        let dst = &mut scratch.h_raw_buf[q * NUM_AA_CHANNELS..(q + 1) * NUM_AA_CHANNELS];
        if has_epi {
            let epi_mean = e_epi.iter().sum::<f32>() * inv_20;
            for a in 0..NUM_AA_CHANNELS {
                dst[a] = g_epi.mul_add(e_epi[a] - epi_mean, dst[a]);
            }
        }
        if has_ind {
            let ind_mean = e_ind.iter().sum::<f32>() * inv_20;
            for a in 0..NUM_AA_CHANNELS {
                dst[a] = g_ind.mul_add(e_ind[a] - ind_mean, dst[a]);
            }
        }
    }
}

fn fill_s3d_query_to_partner_knn(
    l_q: usize,
    p_len: usize,
    k_q: usize,
    k_p: usize,
    cutoff_angstrom: f32,
    scratch: &mut Pvvep02Scratch,
) {
    if k_p == 0
        || p_len == 0
        || !scratch.q_cmask.iter().any(|&m| m)
        || !scratch.p_cmask.iter().any(|&m| m)
    {
        return;
    }
    let k_tot = k_q + k_p;
    let cutoff_sq = cutoff_angstrom * cutoff_angstrom;
    for q in 0..l_q {
        if !scratch.q_cmask[q] {
            continue;
        }
        let ca_q = scratch.q_ca[q];
        scratch.partner_heap.clear();
        for p in 0..p_len {
            if !scratch.p_cmask[p] {
                continue;
            }
            let d2 = dist_sq3(ca_q, scratch.p_ca[p]);
            if d2 > cutoff_sq {
                continue;
            }
            #[expect(
                clippy::cast_possible_truncation,
                reason = "p < 256 fits losslessly in u32"
            )]
            let cand = CaKnnCandidate {
                dist_sq: d2,
                idx: p as u32,
            };
            if scratch.partner_heap.len() < k_p {
                scratch.partner_heap.push(cand);
            } else if let Some(mut worst) = scratch.partner_heap.peek_mut()
                && cand < *worst
            {
                *worst = cand;
            }
        }
        scratch.partner_sorted.clear();
        scratch.partner_sorted.extend(scratch.partner_heap.drain());
        scratch.partner_sorted.sort_unstable();
        let row_off = q * k_tot + k_q;
        for (slot, cand) in scratch.partner_sorted.iter().enumerate() {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "l_q + p <= 2304 fits losslessly in u32"
            )]
            {
                scratch.s3d_nbr_idx[row_off + slot] = (l_q as u32) + cand.idx;
            }
            scratch.s3d_edge_mask[row_off + slot] = true;
            scratch.s3d_has_3d_edge[row_off + slot] = true;
            // rev_edge_slot remains -1; same_chain remains false
        }
    }
}

fn collect_s3d_coords_and_torsion_mask(
    input: &PvvepProteinInput<'_>,
    extra: Option<&Pvvep02Struct3dExtra<'_>>,
    cfg: Pvvep02Struct3dConfig,
    scratch: &mut Pvvep02Scratch,
) -> (usize, usize) {
    let l_q = input.seq_len;
    scratch.q_cmask.clear();
    scratch.q_cmask.resize(l_q, false);
    scratch.q_ca.clear();
    scratch.q_ca.resize(l_q, [0.0_f32; 3]);

    if let Some(s3d) = input.struct_3d {
        for i in 0..l_q {
            if !s3d.coord_mask[i] {
                continue;
            }
            let c12 = &s3d.coord_n_ca_c_o[i * 12..(i + 1) * 12];
            if c12.iter().all(|v| v.is_finite()) {
                scratch.q_cmask[i] = true;
                scratch.q_ca[i] = [c12[3], c12[4], c12[5]];
            }
        }
    }

    let partner_opt = if cfg.max_partner_nodes > 0 && cfg.partner_k_neighbors > 0 {
        extra
            .and_then(|e| e.partners)
            .filter(|p| !p.partner_meta_u32.is_empty())
    } else {
        None
    };
    let p_len = partner_opt.map_or(0, |p| p.partner_meta_u32.len().min(cfg.max_partner_nodes));

    scratch.p_cmask.clear();
    scratch.p_cmask.resize(p_len, false);
    scratch.p_ca.clear();
    scratch.p_ca.resize(p_len, [0.0_f32; 3]);
    if let Some(p_in) = partner_opt {
        for p in 0..p_len {
            if p_in.coord_mask_u8[p] == 0 {
                continue;
            }
            let c12 = &p_in.coords_n_ca_c_o_f32[p * 12..(p + 1) * 12];
            if c12.iter().all(|v| v.is_finite()) {
                scratch.p_cmask[p] = true;
                scratch.p_ca[p] = [c12[3], c12[4], c12[5]];
            }
        }
    }

    let total_nodes = l_q + p_len;
    scratch.all_coords.clear();
    scratch.all_coords.resize(total_nodes * 12, 0.0_f32);
    if let Some(s3d) = input.struct_3d {
        for i in 0..l_q {
            if scratch.q_cmask[i] {
                scratch.all_coords[i * 12..(i + 1) * 12]
                    .copy_from_slice(&s3d.coord_n_ca_c_o[i * 12..(i + 1) * 12]);
            }
        }
    }
    if let Some(p_in) = partner_opt {
        for p in 0..p_len {
            if scratch.p_cmask[p] {
                let dst = (l_q + p) * 12;
                scratch.all_coords[dst..dst + 12]
                    .copy_from_slice(&p_in.coords_n_ca_c_o_f32[p * 12..(p + 1) * 12]);
            }
        }
    }

    scratch.all_cmask.clear();
    scratch.all_cmask.extend_from_slice(&scratch.q_cmask);
    scratch.all_cmask.extend_from_slice(&scratch.p_cmask);

    scratch.torsion_pair_contig.clear();
    scratch
        .torsion_pair_contig
        .resize(total_nodes.saturating_sub(1), false);
    if l_q >= 2 {
        for i in 0..(l_q - 1) {
            scratch.torsion_pair_contig[i] = scratch.q_cmask[i] && scratch.q_cmask[i + 1];
        }
    }
    if let Some(p_in) = partner_opt
        && p_len >= 2
    {
        for p in 0..(p_len - 1) {
            let m0 = p_in.partner_meta_u32[p];
            let m1 = p_in.partner_meta_u32[p + 1];
            let same_ch = (m1 & 0xFFFF) == (m0 & 0xFFFF);
            let next_res = (m1 >> 16) == (m0 >> 16).wrapping_add(1);
            scratch.torsion_pair_contig[l_q + p] =
                same_ch && next_res && scratch.p_cmask[p] && scratch.p_cmask[p + 1];
        }
    }
    (p_len, total_nodes)
}

fn write_s3d_base_node_features(
    input: &PvvepProteinInput<'_>,
    extra: Option<&Pvvep02Struct3dExtra<'_>>,
    p_len: usize,
    total_nodes: usize,
    scratch: &mut Pvvep02Scratch,
) -> bool {
    let l_q = input.seq_len;
    scratch.node_in.clear();
    scratch
        .node_in
        .resize(total_nodes * PVVEP02_STRUCT3D_NODE_IN_DIM, 0.0_f32);

    let any_q_3d = scratch.q_cmask.iter().any(|&m| m);
    if any_q_3d && let Some(s3d) = input.struct_3d {
        let mod_idx = s3d.modality.index().min(2);
        let exp_res = if s3d.modality == PvvepStructureModality::Experimental
            && s3d.resolution_hundredths > 0
        {
            (f32::from(s3d.resolution_hundredths) / 400.0_f32).min(1.0_f32)
        } else {
            0.0_f32
        };
        for i in 0..l_q {
            if !scratch.q_cmask[i] {
                continue;
            }
            let row = &mut scratch.node_in
                [i * PVVEP02_STRUCT3D_NODE_IN_DIM..(i + 1) * PVVEP02_STRUCT3D_NODE_IN_DIM];
            let (dssp_code, s3di_code) = if let Some(packed) = s3d.dssp_3di_u8 {
                let (d, s) = unpack_dssp_3di_u8(packed[i]);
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
            row[S3D_OFF_COORD_MASK] = 1.0_f32;
        }
    }

    let denom = (input.orig_len.saturating_sub(1).max(1)) as f32;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "log1p(orig_len)/8 is strictly in [0, 3] and fits in f32"
    )]
    let log_len_feat = ((input.orig_len as f64).ln_1p() / 8.0) as f32;
    for i in 0..l_q {
        let row = &mut scratch.node_in
            [i * PVVEP02_STRUCT3D_NODE_IN_DIM..(i + 1) * PVVEP02_STRUCT3D_NODE_IN_DIM];
        let pos_orig = (input.crop_start + i) as f32;
        let dist_c = denom - pos_orig;
        row[S3D_OFF_POS] = (-pos_orig / 10.0_f32).exp();
        row[S3D_OFF_POS + 1] = (-pos_orig / 40.0_f32).exp();
        row[S3D_OFF_POS + 2] = (-dist_c / 10.0_f32).exp();
        row[S3D_OFF_POS + 3] = (-dist_c / 40.0_f32).exp();
        row[S3D_OFF_POS + 4] = pos_orig / denom;
        row[S3D_OFF_POS + 5] = log_len_feat;
    }

    if any_q_3d && let Some(ex) = extra {
        write_s3d_cofactor_and_closure_features(l_q, ex, scratch);
    }

    for p in 0..p_len {
        if scratch.p_cmask[p] {
            let node = l_q + p;
            let row = &mut scratch.node_in
                [node * PVVEP02_STRUCT3D_NODE_IN_DIM..(node + 1) * PVVEP02_STRUCT3D_NODE_IN_DIM];
            row[S3D_OFF_COORD_MASK] = 1.0_f32;
            row[S3D_OFF_IS_PARTNER] = 1.0_f32;
        }
    }
    any_q_3d
}

fn write_s3d_cofactor_and_closure_features(
    l_q: usize,
    ex: &Pvvep02Struct3dExtra<'_>,
    scratch: &mut Pvvep02Scratch,
) {
    if let (Some(cof_mask), Some(cof_geom)) = (ex.cofactor_class_mask_u16, ex.cofactor_geom_f16) {
        for i in 0..l_q {
            if !scratch.q_cmask[i] {
                continue;
            }
            let bits = cof_mask[i] & CofactorPocketBits::KNOWN_MASK;
            if bits == 0 {
                continue;
            }
            let row = &mut scratch.node_in
                [i * PVVEP02_STRUCT3D_NODE_IN_DIM..(i + 1) * PVVEP02_STRUCT3D_NODE_IN_DIM];
            for bit in 0..S3D_COFACTOR_BITS_DIM {
                if ((bits >> bit) & 1) != 0 {
                    row[S3D_OFF_COFACTOR + bit] = 1.0_f32;
                }
            }
            let g0 = nan_to_num(f16_bits_to_f32(cof_geom[i * 2]), 0.0, 1.0, 0.0).clamp(0.0, 1.0);
            let g1 =
                nan_to_num(f16_bits_to_f32(cof_geom[i * 2 + 1]), 0.0, 1.0, 0.0).clamp(0.0, 1.0);
            row[S3D_OFF_COFACTOR + 10] = g0;
            row[S3D_OFF_COFACTOR + 11] = g1;
        }
    }
    if let (Some(cl_f16), Some(ss_u8)) = (ex.closure_3d_f16, ex.indel_ss_class_u8) {
        for i in 0..l_q {
            if !scratch.q_cmask[i] {
                continue;
            }
            let row = &mut scratch.node_in
                [i * PVVEP02_STRUCT3D_NODE_IN_DIM..(i + 1) * PVVEP02_STRUCT3D_NODE_IN_DIM];
            for c in 0..PVVEP02_NUM_CLOSURE_3D_CHANNELS {
                let raw = nan_to_num(f16_bits_to_f32(cl_f16[i * 5 + c]), 0.0, 1.5, 0.0);
                let hi = if c < 2 { 1.5_f32 } else { 1.0_f32 };
                row[S3D_OFF_CLOSURE_SS + c] = raw.clamp(0.0, hi);
            }
            let ss_raw = ss_u8[i];
            let ss_cls = usize::from((ss_raw & 0x7F).min(PVVEP02_INDEL_SS_CLASS_MAX));
            row[S3D_OFF_CLOSURE_SS + PVVEP02_NUM_CLOSURE_3D_CHANNELS + ss_cls] = 1.0_f32;
            if (ss_raw & PVVEP02_INDEL_SS_CA_BRIDGE_VALID_BIT) != 0 {
                row[S3D_OFF_CLOSURE_SS + PVVEP02_NUM_CLOSURE_3D_CHANNELS + S3D_SS_CLASS_DIM] =
                    1.0_f32;
            }
        }
    }
}

/// Builds `Struct3dTowerV2` 67-dim base node features + seam-free torsions + active `[L_q, active_k]`
/// query/partner graph, returning `(total_nodes, active_k, quarantined_query_graph)`.
///
/// Zero-partner fast path: when `p_len == 0` (`total_nodes == l_q`), `active_k == k_q` (skipping
/// `k_q..k_tot` completely across `edge_proj` and all MPNN layers, bit-identical on monomers/AFDB).
fn prepare_s3d_v2_inputs(
    input: &PvvepProteinInput<'_>,
    extra: Option<&Pvvep02Struct3dExtra<'_>>,
    cfg: Pvvep02Struct3dConfig,
    scratch: &mut Pvvep02Scratch,
) -> (usize, usize, DualGraphTensors) {
    let l_q = input.seq_len;
    let (p_len, total_nodes) = collect_s3d_coords_and_torsion_mask(input, extra, cfg, scratch);
    let any_q_3d = write_s3d_base_node_features(input, extra, p_len, total_nodes, scratch);

    compute_s3d_v2_torsions_and_frames(
        total_nodes,
        &scratch.all_coords,
        &scratch.all_cmask,
        &scratch.torsion_pair_contig,
        &mut scratch.atoms5,
        &mut scratch.frames,
        &mut scratch.node_in,
    );

    let graph_cfg = DualGraphConfig::for_k(cfg.k_neighbors, cfg.num_rbf, cfg.max_rel_pos);
    let ca_opt = if any_q_3d {
        Some(scratch.q_ca.as_slice())
    } else {
        None
    };
    let q_graph = build_dual_graph(
        l_q,
        input.crop_start,
        PvvepModalityRegime::Struct3dOnly,
        ca_opt,
        &scratch.q_cmask,
        None,
        graph_cfg,
    );

    let k_q = cfg.k_neighbors;
    let k_p = cfg.partner_k_neighbors;
    let active_k = if p_len > 0 { k_q + k_p } else { k_q };
    if active_k == k_q {
        scratch.s3d_nbr_idx.clear();
        scratch.s3d_nbr_idx.extend_from_slice(&q_graph.nbr_idx);
        scratch.s3d_edge_mask.clear();
        scratch.s3d_edge_mask.extend_from_slice(&q_graph.edge_mask);
        scratch.s3d_has_3d_edge.clear();
        scratch
            .s3d_has_3d_edge
            .extend_from_slice(&q_graph.has_3d_edge);
        scratch.s3d_rev_edge_slot.clear();
        scratch
            .s3d_rev_edge_slot
            .extend_from_slice(&q_graph.rev_edge_slot);
        scratch.s3d_same_chain.clear();
        scratch.s3d_same_chain.extend_from_slice(&q_graph.edge_mask);
    } else {
        let total_edges = l_q * active_k;
        scratch.s3d_nbr_idx.clear();
        scratch.s3d_nbr_idx.resize(total_edges, 0u32);
        scratch.s3d_edge_mask.clear();
        scratch.s3d_edge_mask.resize(total_edges, false);
        scratch.s3d_has_3d_edge.clear();
        scratch.s3d_has_3d_edge.resize(total_edges, false);
        scratch.s3d_rev_edge_slot.clear();
        scratch.s3d_rev_edge_slot.resize(total_edges, -1i16);
        scratch.s3d_same_chain.clear();
        scratch.s3d_same_chain.resize(total_edges, false);

        for q in 0..l_q {
            let dst_off = q * active_k;
            let src_off = q * k_q;
            scratch.s3d_nbr_idx[dst_off..dst_off + k_q]
                .copy_from_slice(&q_graph.nbr_idx[src_off..src_off + k_q]);
            scratch.s3d_edge_mask[dst_off..dst_off + k_q]
                .copy_from_slice(&q_graph.edge_mask[src_off..src_off + k_q]);
            scratch.s3d_has_3d_edge[dst_off..dst_off + k_q]
                .copy_from_slice(&q_graph.has_3d_edge[src_off..src_off + k_q]);
            scratch.s3d_rev_edge_slot[dst_off..dst_off + k_q]
                .copy_from_slice(&q_graph.rev_edge_slot[src_off..src_off + k_q]);
            scratch.s3d_same_chain[dst_off..dst_off + k_q]
                .copy_from_slice(&q_graph.edge_mask[src_off..src_off + k_q]);
        }

        fill_s3d_query_to_partner_knn(l_q, p_len, k_q, k_p, cfg.partner_cutoff_angstrom, scratch);
    }
    (total_nodes, active_k, q_graph)
}

struct V2TowerOutputBuffers {
    h_i: Vec<[f32; NUM_AA_CHANNELS]>,
    j_ij: Vec<f32>,
    indel_hmm_logits: Vec<[f32; PVVEP02_NUM_INDEL_HMM_CHANNELS]>,
    ins_aa_logits: Vec<[f32; NUM_AA_CHANNELS]>,
}

impl V2TowerOutputBuffers {
    fn new(seq_len: usize, k_q: usize) -> Self {
        Self {
            h_i: vec![[0.0_f32; NUM_AA_CHANNELS]; seq_len],
            j_ij: vec![0.0_f32; seq_len * k_q * 400],
            indel_hmm_logits: vec![[0.0_f32; PVVEP02_NUM_INDEL_HMM_CHANNELS]; seq_len],
            ins_aa_logits: vec![[0.0_f32; NUM_AA_CHANNELS]; seq_len],
        }
    }
}

#[derive(Copy, Clone)]
struct EvoSkipContext<'a> {
    cfg: &'a Pvvep02EvoConfig,
    pssm: Option<&'a Pvvep02PssmSkipView<'a>>,
    pssm_prior: Pvvep02PssmPriorView<'a>,
    clade: Option<&'a Pvvep02CladeSkipView<'a>>,
    gemme: Option<&'a Pvvep02GemmeSkipView<'a>>,
}

#[expect(
    clippy::too_many_arguments,
    reason = "Evaluates shared output LayerNorm + zero-sum h_i + indel_hmm + ins_aa heads for V2 towers"
)]
fn eval_v2_node_output_heads(
    l_q: usize,
    d: usize,
    eps: f32,
    out_node_ln: PvvepLayerNormView<'_>,
    head_h: PvvepLinearView<'_>,
    head_indel_hmm: PvvepLinearView<'_>,
    head_ins_aa: PvvepLinearView<'_>,
    evo_skips: Option<EvoSkipContext<'_>>,
    accumulate_f64: bool,
    scratch: &mut Pvvep02Scratch,
    out: &mut V2TowerOutputBuffers,
) {
    for q in 0..l_q {
        layer_norm_in_place_eps(
            &mut scratch.h[q * d..(q + 1) * d],
            out_node_ln.weight,
            out_node_ln.bias,
            eps,
        );
    }
    scratch.h_raw_buf.resize(l_q * NUM_AA_CHANNELS, 0.0_f32);
    matmul_nt_packed(
        &scratch.h[..l_q * d],
        head_h.as_packed(),
        head_h.bias,
        &mut scratch.h_raw_buf[..l_q * NUM_AA_CHANNELS],
        l_q,
        false,
    );
    if let Some(skips) = evo_skips {
        if skips.cfg.use_pssm_skip
            && let Some(&pssm) = skips.pssm
        {
            add_evo_pssm_skip_in_place(l_q, pssm, skips.pssm_prior, *skips.cfg, scratch);
        }
        if skips.cfg.use_clade_skip
            && let Some(&clade) = skips.clade
        {
            add_evo_clade_skip_in_place(l_q, clade, *skips.cfg, scratch);
        }
        if skips.cfg.use_gemme_wtfree
            && let Some(&gemme) = skips.gemme
        {
            add_evo_gemme_skip_in_place(l_q, gemme, *skips.cfg, scratch);
        }
    }

    let inv_20 = 1.0_f32 / 20.0_f32;
    for (q, dst_row) in out.h_i.iter_mut().enumerate().take(l_q) {
        let src = &scratch.h_raw_buf[q * NUM_AA_CHANNELS..(q + 1) * NUM_AA_CHANNELS];
        let mean: f32 = src.iter().sum::<f32>() * inv_20;
        if accumulate_f64 {
            let acc_off = q * NUM_AA_CHANNELS;
            for a in 0..NUM_AA_CHANNELS {
                scratch.h_acc[acc_off + a] += f64::from(src[a] - mean);
            }
        } else {
            for (dst, &sv) in dst_row.iter_mut().zip(src) {
                *dst = sv - mean;
            }
        }
    }

    scratch
        .indel_hmm_buf
        .resize(l_q * PVVEP02_NUM_INDEL_HMM_CHANNELS, 0.0_f32);
    matmul_nt_packed(
        &scratch.h[..l_q * d],
        head_indel_hmm.as_packed(),
        head_indel_hmm.bias,
        &mut scratch.indel_hmm_buf[..l_q * PVVEP02_NUM_INDEL_HMM_CHANNELS],
        l_q,
        false,
    );
    for (q, dst_row) in out.indel_hmm_logits.iter_mut().enumerate().take(l_q) {
        let base = q * PVVEP02_NUM_INDEL_HMM_CHANNELS;
        let src = &scratch.indel_hmm_buf[base..base + PVVEP02_NUM_INDEL_HMM_CHANNELS];
        if accumulate_f64 {
            for (acc, &sv) in scratch.indel_hmm_acc[base..base + PVVEP02_NUM_INDEL_HMM_CHANNELS]
                .iter_mut()
                .zip(src)
            {
                *acc += f64::from(sv);
            }
        } else {
            dst_row.copy_from_slice(src);
        }
    }

    scratch.ins_aa_buf.resize(l_q * NUM_AA_CHANNELS, 0.0_f32);
    matmul_nt_packed(
        &scratch.h[..l_q * d],
        head_ins_aa.as_packed(),
        head_ins_aa.bias,
        &mut scratch.ins_aa_buf[..l_q * NUM_AA_CHANNELS],
        l_q,
        false,
    );
    for (q, dst_row) in out.ins_aa_logits.iter_mut().enumerate().take(l_q) {
        let base = q * NUM_AA_CHANNELS;
        let src = &scratch.ins_aa_buf[base..base + NUM_AA_CHANNELS];
        if accumulate_f64 {
            for (acc, &sv) in scratch.ins_aa_acc[base..base + NUM_AA_CHANNELS]
                .iter_mut()
                .zip(src)
            {
                *acc += f64::from(sv);
            }
        } else {
            dst_row.copy_from_slice(src);
        }
    }
}

fn embed_s3d_member_nodes_and_edges(
    member: &Pvvep02Struct3dMemberView<'_>,
    cfg: Pvvep02Struct3dConfig,
    l_q: usize,
    total_nodes: usize,
    active_k: usize,
    rbf_inv_sigma: f32,
    scratch: &mut Pvvep02Scratch,
) {
    let d = cfg.hidden_dim;
    let eps = cfg.ln_eps;
    let geom_dim = VEP_NUM_PAIR_ATOMS * cfg.num_rbf + VEP_SE3_EDGE_DIM;
    let tail_dim = cfg.edge_in_dim - geom_dim;

    scratch.h.resize(total_nodes * d, 0.0_f32);
    matmul_nt_packed(
        &scratch.node_in[..total_nodes * PVVEP02_STRUCT3D_NODE_IN_DIM],
        member.node_proj.as_packed(),
        member.node_proj.bias,
        &mut scratch.h[..total_nodes * d],
        total_nodes,
        false,
    );
    for node in 0..total_nodes {
        layer_norm_in_place_eps(
            &mut scratch.h[node * d..(node + 1) * d],
            member.node_ln.weight,
            member.node_ln.bias,
            eps,
        );
    }
    if total_nodes > l_q {
        let p_floats = (total_nodes - l_q) * d;
        scratch.h_partner_tail.resize(p_floats, 0.0_f32);
        scratch.h_partner_tail[..p_floats].copy_from_slice(&scratch.h[l_q * d..total_nodes * d]);
    }

    scratch.e.resize(l_q * active_k * d, 0.0_f32);
    let mut q0 = 0usize;
    while q0 < l_q {
        let q1 = (q0 + EDGE_TILE_RESIDUES).min(l_q);
        let tile_edges = (q1 - q0) * active_k;
        let (has_3d_tile, stride) = compute_s3d_v2_edge_tile(
            q0..q1,
            active_k,
            total_nodes,
            &scratch.s3d_nbr_idx,
            &scratch.s3d_edge_mask,
            &scratch.s3d_has_3d_edge,
            &scratch.s3d_rev_edge_slot,
            &scratch.s3d_same_chain,
            &scratch.atoms5,
            &scratch.frames,
            cfg.num_rbf,
            cfg.max_rel_pos,
            &scratch.rbf_neg_mu_inv_sigma,
            rbf_inv_sigma,
            &mut scratch.edge_tile,
        );
        let packed_w = if has_3d_tile {
            member.edge_proj.as_packed()
        } else {
            member.edge_proj.as_packed_col_block(geom_dim, tail_dim)
        };
        let e_dst = &mut scratch.e[q0 * active_k * d..q1 * active_k * d];
        matmul_nt_packed(
            &scratch.edge_tile[..tile_edges * stride],
            packed_w,
            member.edge_proj.bias,
            e_dst,
            tile_edges,
            false,
        );
        for local_e in 0..tile_edges {
            let global_e = q0 * active_k + local_e;
            let row = &mut e_dst[local_e * d..(local_e + 1) * d];
            if scratch.s3d_edge_mask[global_e] {
                layer_norm_in_place_eps(row, member.edge_ln.weight, member.edge_ln.bias, eps);
            } else {
                row.fill(0.0_f32);
            }
        }
        q0 = q1;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Single-member Struct3dTowerV2 forward updating direct f32 outputs or f64 ensemble accumulators"
)]
fn forward_single_s3d_member(
    member: &Pvvep02Struct3dMemberView<'_>,
    cfg: Pvvep02Struct3dConfig,
    l_q: usize,
    total_nodes: usize,
    active_k: usize,
    rbf_inv_sigma: f32,
    accumulate_f64: bool,
    scratch: &mut Pvvep02Scratch,
    out: &mut V2TowerOutputBuffers,
) {
    let k_q = cfg.k_neighbors;
    let dims = MpnnLayerDims {
        hidden_dim: cfg.hidden_dim,
        msg_dim: cfg.msg_dim,
        ffn_dim: cfg.ffn_dim,
        j_head_hidden: cfg.j_head_hidden,
        global_ctx_bottleneck: cfg.global_ctx_bottleneck,
        ln_eps: cfg.ln_eps,
    };

    embed_s3d_member_nodes_and_edges(
        member,
        cfg,
        l_q,
        total_nodes,
        active_k,
        rbf_inv_sigma,
        scratch,
    );

    let nbr_idx = core::mem::take(&mut scratch.s3d_nbr_idx);
    let edge_mask = core::mem::take(&mut scratch.s3d_edge_mask);
    let num_layers = member.layers.len();
    for (layer_idx, layer) in member.layers.iter().enumerate() {
        if layer_idx + 1 < num_layers {
            run_v2_mpnn_layer(
                layer,
                dims,
                l_q,
                total_nodes,
                active_k,
                &nbr_idx,
                &edge_mask,
                scratch,
            );
        } else {
            run_v2_mpnn_node_message(
                layer,
                dims,
                l_q,
                total_nodes,
                active_k,
                &nbr_idx,
                &edge_mask,
                scratch,
            );
            run_v2_mpnn_global_ctx_and_ffn(layer, dims, l_q, l_q, scratch);
            run_v2_mpnn_edge_update_recip_only(layer, dims, l_q, active_k, scratch);
        }
    }
    scratch.s3d_nbr_idx = nbr_idx;
    scratch.s3d_edge_mask = edge_mask;

    eval_v2_node_output_heads(
        l_q,
        cfg.hidden_dim,
        cfg.ln_eps,
        member.out_node_ln,
        member.head_h,
        member.head_indel_hmm,
        member.head_ins_aa,
        None,
        accumulate_f64,
        scratch,
        out,
    );
    eval_v2_reciprocal_j_head(
        member.out_edge_ln,
        member.head_j1,
        member.head_j2,
        dims,
        active_k,
        k_q,
        None,
        accumulate_f64,
        scratch,
        &mut out.j_ij,
    );
}

fn finalize_v2_tower_ensemble(
    seq_len: usize,
    k_q: usize,
    num_members: usize,
    q_graph: DualGraphTensors,
    scratch: &mut Pvvep02Scratch,
    mut out: V2TowerOutputBuffers,
) -> Pvvep02TowerOutput {
    if num_members > 1 {
        let inv_m = 1.0_f64 / (num_members as f64);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "Averaged finite Potts & HMM parameters cast intentionally from f64 to f32"
        )]
        {
            for q in 0..seq_len {
                for a in 0..NUM_AA_CHANNELS {
                    out.h_i[q][a] = (scratch.h_acc[q * NUM_AA_CHANNELS + a] * inv_m) as f32;
                    out.ins_aa_logits[q][a] =
                        (scratch.ins_aa_acc[q * NUM_AA_CHANNELS + a] * inv_m) as f32;
                }
                for c in 0..PVVEP02_NUM_INDEL_HMM_CHANNELS {
                    out.indel_hmm_logits[q][c] = (scratch.indel_hmm_acc
                        [q * PVVEP02_NUM_INDEL_HMM_CHANNELS + c]
                        * inv_m) as f32;
                }
            }
            for (dst, &acc) in out.j_ij.iter_mut().zip(&scratch.j_acc) {
                *dst = (acc * inv_m) as f32;
            }
        }
    }
    scratch.release_oversized(seq_len);
    Pvvep02TowerOutput {
        seq_len,
        k_neighbors: k_q,
        h_i: out.h_i,
        j_ij: out.j_ij,
        indel_hmm_logits: out.indel_hmm_logits,
        ins_aa_logits: out.ins_aa_logits,
        graph: q_graph,
    }
}

/// Runs deterministic `PVVEP02` `Struct3dTowerV2` multi-member inference (zero MSA contact,
/// dual-mask static partner-chain message passing, seam-free partner torsions, `PV3DCOF2` pocket
/// conditioning, `closure_3d`/SS features, and quarantined query-only Potts outputs).
pub fn run_pvvep02_struct3d_forward(
    weights: &Pvvep02WeightsView<'_>,
    input: &PvvepProteinInput<'_>,
    extra: Option<&Pvvep02Struct3dExtra<'_>>,
    scratch: &mut Pvvep02Scratch,
) -> Result<Pvvep02TowerOutput, PvvepError> {
    let Some(cfg) = weights.config().struct3d else {
        return Err(PvvepError::TowerNotPresent("Struct3dTowerV2"));
    };
    validate_s3d_inputs(input, extra)?;
    let l_q = input.seq_len;
    let k_q = cfg.k_neighbors;
    let (total_nodes, active_k, q_graph) = prepare_s3d_v2_inputs(input, extra, cfg, scratch);
    run_s3d_members_over_prepared(
        weights,
        cfg,
        l_q,
        total_nodes,
        k_q,
        active_k,
        q_graph,
        scratch,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "Validates precomputed Struct3dTowerV2 tensor shapes before direct forward pass"
)]
fn validate_precomputed_s3d_shapes(
    query_len: usize,
    total_nodes: usize,
    k_tot: usize,
    base_node_feat: &[f32],
    coord_n_ca_c_o: &[f32],
    coord_mask: &[bool],
    torsion_pair_contig: &[bool],
    nbr_idx: &[u32],
    edge_mask: &[bool],
    has_3d_edge: &[bool],
    rev_edge_slot: &[i16],
    same_chain: &[bool],
) -> Result<(), PvvepError> {
    if query_len == 0 {
        return Err(PvvepError::EmptySequence);
    }
    if query_len > MAX_VEP_SEQ_LEN {
        return Err(PvvepError::SequenceTooLong {
            len: query_len,
            max: MAX_VEP_SEQ_LEN,
        });
    }
    if total_nodes < query_len {
        return Err(PvvepError::InvalidDimensions("total_nodes < query_len"));
    }
    check_slice_len(
        "base_node_feat",
        base_node_feat.len(),
        total_nodes * PVVEP02_STRUCT3D_BASE_NODE_DIM,
    )?;
    check_slice_len("coord_n_ca_c_o", coord_n_ca_c_o.len(), total_nodes * 12)?;
    check_slice_len("coord_mask", coord_mask.len(), total_nodes)?;
    check_slice_len(
        "torsion_pair_contig",
        torsion_pair_contig.len(),
        total_nodes.saturating_sub(1),
    )?;
    let exp_edges = query_len * k_tot;
    check_slice_len("nbr_idx", nbr_idx.len(), exp_edges)?;
    check_slice_len("edge_mask", edge_mask.len(), exp_edges)?;
    check_slice_len("has_3d_edge", has_3d_edge.len(), exp_edges)?;
    check_slice_len("rev_edge_slot", rev_edge_slot.len(), exp_edges)?;
    check_slice_len("same_chain", same_chain.len(), exp_edges)?;
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "Packs precomputed Struct3d graph into scratch with monomer active_k=k_q fast path"
)]
fn pack_precomputed_s3d_graph_into_scratch(
    query_len: usize,
    total_nodes: usize,
    k_q: usize,
    k_tot: usize,
    nbr_idx: &[u32],
    edge_mask: &[bool],
    has_3d_edge: &[bool],
    rev_edge_slot: &[i16],
    same_chain: &[bool],
    scratch: &mut Pvvep02Scratch,
) -> (usize, DualGraphTensors) {
    let has_partner_edges = total_nodes > query_len
        || (k_tot > k_q
            && (0..query_len).any(|q| {
                edge_mask[q * k_tot + k_q..q * k_tot + k_tot]
                    .iter()
                    .any(|&m| m)
            }));
    let active_k = if has_partner_edges { k_tot } else { k_q };
    scratch.s3d_nbr_idx.clear();
    scratch.s3d_edge_mask.clear();
    scratch.s3d_has_3d_edge.clear();
    scratch.s3d_rev_edge_slot.clear();
    scratch.s3d_same_chain.clear();
    if active_k == k_tot {
        scratch.s3d_nbr_idx.extend_from_slice(nbr_idx);
        scratch.s3d_edge_mask.extend_from_slice(edge_mask);
        scratch.s3d_has_3d_edge.extend_from_slice(has_3d_edge);
        scratch.s3d_rev_edge_slot.extend_from_slice(rev_edge_slot);
        scratch.s3d_same_chain.extend_from_slice(same_chain);
    } else {
        for q in 0..query_len {
            let row_off = q * k_tot;
            scratch
                .s3d_nbr_idx
                .extend_from_slice(&nbr_idx[row_off..row_off + k_q]);
            scratch
                .s3d_edge_mask
                .extend_from_slice(&edge_mask[row_off..row_off + k_q]);
            scratch
                .s3d_has_3d_edge
                .extend_from_slice(&has_3d_edge[row_off..row_off + k_q]);
            scratch
                .s3d_rev_edge_slot
                .extend_from_slice(&rev_edge_slot[row_off..row_off + k_q]);
            scratch
                .s3d_same_chain
                .extend_from_slice(&same_chain[row_off..row_off + k_q]);
        }
    }

    let mut q_nbr = vec![0u32; query_len * k_q];
    let mut q_mask = vec![false; query_len * k_q];
    let mut q_h3d = vec![false; query_len * k_q];
    let mut q_rev = vec![-1i16; query_len * k_q];
    let q_apc = vec![0.0_f32; query_len * k_q];
    for q in 0..query_len {
        for s in 0..k_q {
            let e_tot = q * k_tot + s;
            let e_q = q * k_q + s;
            let n_val = nbr_idx[e_tot] as usize;
            if edge_mask[e_tot] && same_chain[e_tot] && n_val < query_len {
                q_nbr[e_q] = nbr_idx[e_tot];
                q_mask[e_q] = true;
                q_h3d[e_q] = has_3d_edge[e_tot];
                let r = rev_edge_slot[e_tot];
                if r >= 0 && usize::try_from(r).is_ok_and(|ru| ru < k_q) {
                    q_rev[e_q] = r;
                }
            }
        }
    }
    let q_graph = DualGraphTensors {
        seq_len: query_len,
        k_neighbors: k_q,
        nbr_idx: q_nbr,
        edge_mask: q_mask,
        has_3d_edge: q_h3d,
        rev_edge_slot: q_rev,
        apc_mi_val: q_apc,
    };
    (active_k, q_graph)
}

/// Direct tensor-level `Struct3dTowerV2` forward pass from precomputed `base_node_feat [N * 67]`,
/// coordinates, seam-free `torsion_pair_contig`, and `[L_q * K_tot]` graph tensors (for exact
/// golden `PyTorch` parity verification).
#[expect(
    clippy::too_many_arguments,
    reason = "Direct tensor-level entry point for exact PVVEP02 Struct3dTowerV2 golden parity verification"
)]
pub fn run_pvvep02_struct3d_from_precomputed(
    weights: &Pvvep02WeightsView<'_>,
    query_len: usize,
    total_nodes: usize,
    base_node_feat: &[f32],
    coord_n_ca_c_o: &[f32],
    coord_mask: &[bool],
    torsion_pair_contig: &[bool],
    nbr_idx: &[u32],
    edge_mask: &[bool],
    has_3d_edge: &[bool],
    rev_edge_slot: &[i16],
    same_chain: &[bool],
    scratch: &mut Pvvep02Scratch,
) -> Result<Pvvep02TowerOutput, PvvepError> {
    let Some(cfg) = weights.config().struct3d else {
        return Err(PvvepError::TowerNotPresent("Struct3dTowerV2"));
    };
    let k_q = cfg.k_neighbors;
    let k_tot = cfg.total_k_neighbors();
    validate_precomputed_s3d_shapes(
        query_len,
        total_nodes,
        k_tot,
        base_node_feat,
        coord_n_ca_c_o,
        coord_mask,
        torsion_pair_contig,
        nbr_idx,
        edge_mask,
        has_3d_edge,
        rev_edge_slot,
        same_chain,
    )?;

    scratch.node_in.clear();
    scratch
        .node_in
        .resize(total_nodes * PVVEP02_STRUCT3D_NODE_IN_DIM, 0.0_f32);
    for n in 0..total_nodes {
        let src = &base_node_feat
            [n * PVVEP02_STRUCT3D_BASE_NODE_DIM..(n + 1) * PVVEP02_STRUCT3D_BASE_NODE_DIM];
        let dst = &mut scratch.node_in[n * PVVEP02_STRUCT3D_NODE_IN_DIM
            ..n * PVVEP02_STRUCT3D_NODE_IN_DIM + PVVEP02_STRUCT3D_BASE_NODE_DIM];
        dst.copy_from_slice(src);
    }
    compute_s3d_v2_torsions_and_frames(
        total_nodes,
        coord_n_ca_c_o,
        coord_mask,
        torsion_pair_contig,
        &mut scratch.atoms5,
        &mut scratch.frames,
        &mut scratch.node_in,
    );

    let (active_k, q_graph) = pack_precomputed_s3d_graph_into_scratch(
        query_len,
        total_nodes,
        k_q,
        k_tot,
        nbr_idx,
        edge_mask,
        has_3d_edge,
        rev_edge_slot,
        same_chain,
        scratch,
    );

    run_s3d_members_over_prepared(
        weights,
        cfg,
        query_len,
        total_nodes,
        k_q,
        active_k,
        q_graph,
        scratch,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "Orchestrates prepared Struct3dTowerV2 ensemble inference"
)]
fn run_s3d_members_over_prepared(
    weights: &Pvvep02WeightsView<'_>,
    cfg: Pvvep02Struct3dConfig,
    l_q: usize,
    total_nodes: usize,
    k_q: usize,
    active_k: usize,
    q_graph: DualGraphTensors,
    scratch: &mut Pvvep02Scratch,
) -> Result<Pvvep02TowerOutput, PvvepError> {
    let rbf_inv_sigma = prepare_rbf_grid_v2(
        cfg.num_rbf,
        cfg.rbf_d_min,
        cfg.rbf_d_max,
        &mut scratch.rbf_neg_mu_inv_sigma,
    );
    collect_canonical_reciprocal_pairs(&q_graph, &mut scratch.recip_pairs);

    let num_members = cfg.num_members;
    let accumulate_f64 = num_members > 1;
    let mut out = V2TowerOutputBuffers::new(l_q, k_q);

    if accumulate_f64 {
        scratch.h_acc.clear();
        scratch.h_acc.resize(l_q * NUM_AA_CHANNELS, 0.0_f64);
        scratch.j_acc.clear();
        scratch.j_acc.resize(l_q * k_q * 400, 0.0_f64);
        scratch.indel_hmm_acc.clear();
        scratch
            .indel_hmm_acc
            .resize(l_q * PVVEP02_NUM_INDEL_HMM_CHANNELS, 0.0_f64);
        scratch.ins_aa_acc.clear();
        scratch.ins_aa_acc.resize(l_q * NUM_AA_CHANNELS, 0.0_f64);
    }

    for m_idx in 0..num_members {
        let Some(member) = weights.struct3d_member(m_idx) else {
            return Err(PvvepError::InvalidDimensions("missing s3d member view"));
        };
        forward_single_s3d_member(
            member,
            cfg,
            l_q,
            total_nodes,
            active_k,
            rbf_inv_sigma,
            accumulate_f64,
            scratch,
            &mut out,
        );
    }

    Ok(finalize_v2_tower_ensemble(
        l_q,
        k_q,
        num_members,
        q_graph,
        scratch,
        out,
    ))
}

#[inline]
fn write_evo_clade_and_gemme_row(
    row: &mut [f32],
    i: usize,
    inv_255: f32,
    use_gemme_wtfree: bool,
    ce: &Pvvep02EvoCladeExtra<'_>,
) {
    if let Some(jump) = ce.evo_clade_jump_u8 {
        let src = &jump[i * NUM_AA_CHANNELS..(i + 1) * NUM_AA_CHANNELS];
        for a in 0..NUM_AA_CHANNELS {
            row[PVVEP02_EVO_MSA_SHELL_DIM + a] = f32::from(src[a]) * inv_255;
        }
    }
    if let Some(depth) = ce.evo_clade_depth_u8 {
        let src = &depth[i * NUM_AA_CHANNELS..(i + 1) * NUM_AA_CHANNELS];
        let off = PVVEP02_EVO_MSA_SHELL_DIM + PVVEP02_EVO_CLADE_JUMP_DIM;
        for a in 0..NUM_AA_CHANNELS {
            row[off + a] = f32::from(src[a]) * inv_255;
        }
    }
    if use_gemme_wtfree && row.len() >= PVVEP02_EVO_NODE_IN_DIM + 2 * NUM_AA_CHANNELS {
        for (src_opt, off) in [
            (ce.gemme_epi_wtfree_f16, PVVEP02_EVO_NODE_IN_DIM),
            (
                ce.gemme_ind_wtfree_f16,
                PVVEP02_EVO_NODE_IN_DIM + NUM_AA_CHANNELS,
            ),
        ] {
            if let Some(src_all) = src_opt {
                let src = &src_all[i * NUM_AA_CHANNELS..(i + 1) * NUM_AA_CHANNELS];
                for a in 0..NUM_AA_CHANNELS {
                    let raw = f16_bits_to_f32(src[a]);
                    row[off + a] = if raw.is_finite() {
                        raw.clamp(-PVVEP02_EVO_GEMME_CLAMP_ABS, PVVEP02_EVO_GEMME_CLAMP_ABS)
                    } else {
                        0.0_f32
                    };
                }
            }
        }
    }
}

fn write_evo_v2_node_features(
    input: &PvvepProteinInput<'_>,
    clade_extra: Option<&Pvvep02EvoCladeExtra<'_>>,
    cfg: Pvvep02EvoConfig,
    scratch: &mut Pvvep02Scratch,
) {
    let l = input.seq_len;
    let node_in_dim = cfg.node_in_dim;
    scratch.node_in.clear();
    scratch.node_in.resize(l * node_in_dim, 0.0_f32);

    if let Some(ref msa) = input.phylo_msa {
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
            let row = &mut scratch.node_in[i * node_in_dim..(i + 1) * node_in_dim];
            row[72] = 1.0_f32;
            if !msa.has_msa_col[i] {
                continue;
            }
            for sh in 0..NUM_PHYLO_SHELLS {
                if let Some(prof) = msa.shell_profiles_u8[sh] {
                    let src = &prof[i * NUM_AA_CHANNELS..(i + 1) * NUM_AA_CHANNELS];
                    let dst_off = sh * NUM_AA_CHANNELS;
                    let mut sum_u32 = 0u32;
                    for a in 0..NUM_AA_CHANNELS {
                        let b = src[a];
                        sum_u32 += u32::from(b);
                        row[dst_off + a] = f32::from(b) * inv_255;
                    }
                    if sum_u32 > 0 {
                        row[60 + sh] = 1.0_f32;
                    }
                }
                row[63 + sh] = shell_log_scaled[sh];
            }
            row[66] = tier_log1p_scaled;
            if let Some(sc) = msa.tier_scalars {
                let s_base = i * NUM_TIER_SCALAR_CHANNELS;
                for c in 0..NUM_TIER_SCALAR_CHANNELS {
                    row[67 + c] = nan_to_num(sc[s_base + c], 0.0, 5.0, 0.0).clamp(-5.0, 5.0);
                }
            }
            row[71] = 1.0_f32;
            if let Some(ce) = clade_extra {
                write_evo_clade_and_gemme_row(row, i, inv_255, cfg.use_gemme_wtfree, ce);
            }
        }
    }

    let denom = (input.orig_len.saturating_sub(1).max(1)) as f32;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "log1p(orig_len)/8 is strictly in [0, 3] and fits in f32"
    )]
    let log_len_feat = ((input.orig_len as f64).ln_1p() / 8.0) as f32;
    for i in 0..l {
        let row = &mut scratch.node_in[i * node_in_dim..(i + 1) * node_in_dim];
        let pos_orig = (input.crop_start + i) as f32;
        let dist_c = denom - pos_orig;
        row[PVVEP02_EVO_MSA_ALL_DIM] = (-pos_orig / 10.0_f32).exp();
        row[PVVEP02_EVO_MSA_ALL_DIM + 1] = (-pos_orig / 40.0_f32).exp();
        row[PVVEP02_EVO_MSA_ALL_DIM + 2] = (-dist_c / 10.0_f32).exp();
        row[PVVEP02_EVO_MSA_ALL_DIM + 3] = (-dist_c / 40.0_f32).exp();
        row[PVVEP02_EVO_MSA_ALL_DIM + 4] = pos_orig / denom;
        row[PVVEP02_EVO_MSA_ALL_DIM + 5] = log_len_feat;
    }
}

/// Builds `EvoTowerV2/V3` 119- or 159-dim node features (zero 3D inputs!) and pure evolutionary `G_evo_msa`.
fn prepare_evo_v2_inputs(
    input: &PvvepProteinInput<'_>,
    clade_extra: Option<&Pvvep02EvoCladeExtra<'_>>,
    cfg: Pvvep02EvoConfig,
    scratch: &mut Pvvep02Scratch,
) -> DualGraphTensors {
    write_evo_v2_node_features(input, clade_extra, cfg, scratch);

    let l = input.seq_len;
    let graph_cfg = DualGraphConfig::for_k(cfg.k_neighbors, VEP_DEFAULT_NUM_RBF, cfg.max_rel_pos);
    scratch.q_cmask.clear();
    scratch.q_cmask.resize(l, false);
    let apc_opt = input.phylo_msa.and_then(|m| m.apc_mi);
    let graph = build_dual_graph(
        l,
        input.crop_start,
        PvvepModalityRegime::MsaOnly,
        None,
        &scratch.q_cmask,
        apc_opt,
        graph_cfg,
    );

    let local_radius = (graph_cfg.msa_local_k / 2).max(1);
    let k = graph.k_neighbors;
    scratch.evo_is_local_seq.clear();
    scratch.evo_is_local_seq.resize(l * k, false);
    for i in 0..l {
        for s in 0..k {
            let e = i * k + s;
            if graph.edge_mask[e] && (graph.nbr_idx[e] as usize).abs_diff(i) <= local_radius {
                scratch.evo_is_local_seq[e] = true;
            }
        }
    }

    graph
}

fn embed_evo_member_nodes_and_edges(
    member: &Pvvep02EvoMemberView<'_>,
    cfg: Pvvep02EvoConfig,
    graph: &DualGraphTensors,
    scratch: &mut Pvvep02Scratch,
) {
    let l = graph.seq_len;
    let k = graph.k_neighbors;
    let d = cfg.hidden_dim;
    let eps = cfg.ln_eps;

    scratch.h.resize(l * d, 0.0_f32);
    matmul_nt_packed(
        &scratch.node_in[..l * cfg.node_in_dim],
        member.node_proj.as_packed(),
        member.node_proj.bias,
        &mut scratch.h[..l * d],
        l,
        false,
    );
    for q in 0..l {
        layer_norm_in_place_eps(
            &mut scratch.h[q * d..(q + 1) * d],
            member.node_ln.weight,
            member.node_ln.bias,
            eps,
        );
    }

    scratch.e.resize(l * k * d, 0.0_f32);
    let mut q0 = 0usize;
    while q0 < l {
        let q1 = (q0 + EDGE_TILE_RESIDUES).min(l);
        let tile_edges = (q1 - q0) * k;
        let stride = compute_evo_v2_edge_tile(
            q0..q1,
            graph,
            &scratch.evo_is_local_seq,
            cfg.max_rel_pos,
            &mut scratch.edge_tile,
        );
        let e_dst = &mut scratch.e[q0 * k * d..q1 * k * d];
        matmul_nt_packed(
            &scratch.edge_tile[..tile_edges * stride],
            member.edge_proj.as_packed(),
            member.edge_proj.bias,
            e_dst,
            tile_edges,
            false,
        );
        for local_e in 0..tile_edges {
            let global_e = q0 * k + local_e;
            let row = &mut e_dst[local_e * d..(local_e + 1) * d];
            if graph.edge_mask[global_e] {
                layer_norm_in_place_eps(row, member.edge_ln.weight, member.edge_ln.bias, eps);
            } else {
                row.fill(0.0_f32);
            }
        }
        q0 = q1;
    }
}

fn eval_evo_coupling_head(
    member: &Pvvep02EvoMemberView<'_>,
    dims: MpnnLayerDims,
    k: usize,
    j_scale: Option<f32>,
    accumulate_f64: bool,
    scratch: &mut Pvvep02Scratch,
    j_out_f32: &mut [f32],
) {
    match member.coupling_head {
        Pvvep02CouplingHeadView::Dense { head_j2 } => {
            eval_v2_reciprocal_j_head(
                member.out_edge_ln,
                member.head_j1,
                head_j2,
                dims,
                k,
                k,
                j_scale,
                accumulate_f64,
                scratch,
                j_out_f32,
            );
        }
        Pvvep02CouplingHeadView::LowRankBilinear {
            rank,
            u_dc,
            head_c_sym,
            head_c_anti,
        } => {
            eval_v2_reciprocal_j_head_low_rank(
                member.out_edge_ln,
                member.head_j1,
                rank,
                u_dc,
                head_c_sym,
                head_c_anti,
                dims,
                k,
                k,
                j_scale,
                accumulate_f64,
                scratch,
                j_out_f32,
            );
        }
    }
}

fn forward_single_evo_member(
    member: &Pvvep02EvoMemberView<'_>,
    cfg: Pvvep02EvoConfig,
    graph: &DualGraphTensors,
    accumulate_f64: bool,
    scratch: &mut Pvvep02Scratch,
    out: &mut V2TowerOutputBuffers,
) {
    let l = graph.seq_len;
    let k = graph.k_neighbors;
    let d = cfg.hidden_dim;
    let eps = cfg.ln_eps;
    let dims = MpnnLayerDims {
        hidden_dim: cfg.hidden_dim,
        msg_dim: cfg.msg_dim,
        ffn_dim: cfg.ffn_dim,
        j_head_hidden: cfg.j_head_hidden,
        global_ctx_bottleneck: cfg.global_ctx_bottleneck,
        ln_eps: cfg.ln_eps,
    };

    embed_evo_member_nodes_and_edges(member, cfg, graph, scratch);

    let j_scale: Option<f32> = cfg.js_shrink_k.map(|k_j| {
        let neff_prot = compute_active_tier_neff_prot(l, cfg.node_in_dim, &scratch.node_in);
        if neff_prot <= 0.0_f32 {
            0.0_f32
        } else {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "James-Stein shrinkage factor s_j in (0, 1] intentionally stored in f32"
            )]
            {
                (f64::from(neff_prot) / (f64::from(neff_prot) + f64::from(k_j))) as f32
            }
        }
    });

    let num_layers = member.layers.len();
    for (layer_idx, layer) in member.layers.iter().enumerate() {
        if layer_idx + 1 < num_layers {
            run_v2_mpnn_layer(
                layer,
                dims,
                l,
                l,
                k,
                &graph.nbr_idx,
                &graph.edge_mask,
                scratch,
            );
        } else {
            run_v2_mpnn_node_message(
                layer,
                dims,
                l,
                l,
                k,
                &graph.nbr_idx,
                &graph.edge_mask,
                scratch,
            );
            run_v2_mpnn_global_ctx_and_ffn(layer, dims, l, l, scratch);
            if !j_scale.is_some_and(|s| s == 0.0_f32) {
                run_v2_mpnn_edge_update_recip_only(layer, dims, l, k, scratch);
            }
        }
    }

    eval_v2_node_output_heads(
        l,
        d,
        eps,
        member.out_node_ln,
        member.head_h,
        member.head_indel_hmm,
        member.head_ins_aa,
        Some(EvoSkipContext {
            cfg: &cfg,
            pssm: member.pssm_skip.as_ref(),
            pssm_prior: member.pssm_prior,
            clade: member.clade_skip.as_ref(),
            gemme: member.gemme_skip.as_ref(),
        }),
        accumulate_f64,
        scratch,
        out,
    );
    eval_evo_coupling_head(
        member,
        dims,
        k,
        j_scale,
        accumulate_f64,
        scratch,
        &mut out.j_ij,
    );
}

/// Runs deterministic `PVVEP02` `EvoTowerV2` multi-member inference (zero 3D contact, 119-dim
/// MSA/clade node features, lightweight 69-dim `G_evo_msa` edges, optional PSSM & Clade skips).
pub fn run_pvvep02_evo_forward(
    weights: &Pvvep02WeightsView<'_>,
    input: &PvvepProteinInput<'_>,
    clade_extra: Option<&Pvvep02EvoCladeExtra<'_>>,
    scratch: &mut Pvvep02Scratch,
) -> Result<Pvvep02TowerOutput, PvvepError> {
    let Some(cfg) = weights.config().evo else {
        return Err(PvvepError::TowerNotPresent("EvoTowerV2"));
    };
    validate_evo_inputs(input, clade_extra)?;
    let graph = prepare_evo_v2_inputs(input, clade_extra, cfg, scratch);
    run_evo_members_over_prepared(weights, cfg, graph, scratch)
}

/// Direct tensor-level `EvoTowerV2` forward pass from precomputed `node_feat [L * 119]`,
/// `graph`, and `is_local_seq [L * K]` (for exact golden `PyTorch` parity verification).
pub fn run_pvvep02_evo_from_precomputed(
    weights: &Pvvep02WeightsView<'_>,
    seq_len: usize,
    node_feat: &[f32],
    graph: DualGraphTensors,
    is_local_seq: &[bool],
    scratch: &mut Pvvep02Scratch,
) -> Result<Pvvep02TowerOutput, PvvepError> {
    let Some(cfg) = weights.config().evo else {
        return Err(PvvepError::TowerNotPresent("EvoTowerV2"));
    };
    if seq_len == 0 {
        return Err(PvvepError::EmptySequence);
    }
    if seq_len > MAX_VEP_SEQ_LEN {
        return Err(PvvepError::SequenceTooLong {
            len: seq_len,
            max: MAX_VEP_SEQ_LEN,
        });
    }
    check_slice_len("node_feat", node_feat.len(), seq_len * cfg.node_in_dim)?;
    if graph.seq_len != seq_len || graph.k_neighbors != cfg.k_neighbors {
        return Err(PvvepError::InvalidDimensions(
            "evo graph shape does not match model config",
        ));
    }
    check_slice_len(
        "is_local_seq",
        is_local_seq.len(),
        seq_len * cfg.k_neighbors,
    )?;

    scratch.node_in.clear();
    scratch.node_in.extend_from_slice(node_feat);
    scratch.evo_is_local_seq.clear();
    scratch.evo_is_local_seq.extend_from_slice(is_local_seq);
    run_evo_members_over_prepared(weights, cfg, graph, scratch)
}

fn run_evo_members_over_prepared(
    weights: &Pvvep02WeightsView<'_>,
    cfg: Pvvep02EvoConfig,
    graph: DualGraphTensors,
    scratch: &mut Pvvep02Scratch,
) -> Result<Pvvep02TowerOutput, PvvepError> {
    let l = graph.seq_len;
    let k = graph.k_neighbors;
    collect_canonical_reciprocal_pairs(&graph, &mut scratch.recip_pairs);

    let num_members = cfg.num_members;
    let accumulate_f64 = num_members > 1;
    let mut out = V2TowerOutputBuffers::new(l, k);

    if accumulate_f64 {
        scratch.h_acc.clear();
        scratch.h_acc.resize(l * NUM_AA_CHANNELS, 0.0_f64);
        scratch.j_acc.clear();
        scratch.j_acc.resize(l * k * 400, 0.0_f64);
        scratch.indel_hmm_acc.clear();
        scratch
            .indel_hmm_acc
            .resize(l * PVVEP02_NUM_INDEL_HMM_CHANNELS, 0.0_f64);
        scratch.ins_aa_acc.clear();
        scratch.ins_aa_acc.resize(l * NUM_AA_CHANNELS, 0.0_f64);
    }

    for m_idx in 0..num_members {
        let Some(member) = weights.evo_member(m_idx) else {
            return Err(PvvepError::InvalidDimensions("missing evo member view"));
        };
        forward_single_evo_member(member, cfg, &graph, accumulate_f64, scratch, &mut out);
    }

    Ok(finalize_v2_tower_ensemble(
        l,
        k,
        num_members,
        graph,
        scratch,
        out,
    ))
}

// ---------------------------------------------------------------------------
// Per-Tower WT-Free RMS Scale, Late Fusion, Multi-Mutant & Affine Durbin Indel Scorer
// ---------------------------------------------------------------------------

/// Computes exact per-site Potts conditional logits `h_i + sum_j J_ij[:, wt_j]` using contiguous
/// `J_ji[wt_j, :]` SIMD slice reads (exploiting exact `J_ij[a, wt_j] == J_ji[wt_j, a]` transpose
/// symmetry over reciprocal edges and strict zero couplings on non-reciprocal edges).
#[inline]
fn compute_tower_site_cond_logits(
    tower: &Pvvep02TowerOutput,
    wt_aa_u8: &[u8],
    i: usize,
) -> [f32; NUM_AA_CHANNELS] {
    let k = tower.k_neighbors;
    let mut cond = tower.h_i[i];
    let row_e = i * k;
    for s in 0..k {
        let g_e = row_e + s;
        if !tower.graph.edge_mask[g_e] {
            continue;
        }
        let rev = tower.graph.rev_edge_slot[g_e];
        if rev < 0 {
            continue;
        }
        let j = tower.graph.nbr_idx[g_e] as usize;
        let wt_j = wt_aa_u8.get(j).copied().unwrap_or(20);
        if usize::from(wt_j) >= NUM_AA_CHANNELS {
            continue;
        }
        let wj = usize::from(wt_j);
        #[expect(clippy::cast_sign_loss, reason = "rev >= 0 checked immediately above")]
        let rev_e = j * k + (rev as usize);
        let row_start = rev_e * 400 + wj * NUM_AA_CHANNELS;
        if let Some(j_row) = tower.j_ij.get(row_start..row_start + NUM_AA_CHANNELS) {
            for (dst, &jv) in cond.iter_mut().zip(j_row) {
                *dst += jv;
            }
        }
    }
    cond
}

/// Computes exact per-protein WT-free centered conditional-logit RMS scale matching
/// `model_v2.py::compute_tower_rms_scale` and `export_pvvep.py::numpy_tower_rms_scale`:
///
/// - When `site_weights` is `None` (`Global` and `PerResidueConvex`, 100% bit-identical to `v2.0`):
///   `sigma = max(sqrt(mean_{i, a}((z[i, a] - mean_a(z[i, a]))^2) + rms_eps), rms_min_scale)`.
/// - When `site_weights` is `Some(sw)` (`C3dGatedAdditive`) and `sum_i max(sw[i], 0) > 0`:
///   `sigma = max(sqrt((sum_i w_i * mean_a(z_c[i, a]^2)) / sum_i w_i + rms_eps), rms_min_scale)`
///   (falling back to uniform if `sum_w <= 0`).
#[must_use]
pub fn compute_pvvep02_tower_rms_scale(
    tower: &Pvvep02TowerOutput,
    wt_aa_u8: &[u8],
    rms_eps: f32,
    rms_min_scale: f32,
    site_weights: Option<&[f32]>,
) -> f32 {
    let l = tower.seq_len;
    if l == 0 {
        return rms_min_scale;
    }
    let inv_20 = 1.0_f32 / 20.0_f32;
    let mut u_sq_total = 0.0_f64;
    let mut w_sq_total = 0.0_f64;
    let mut w_sum = 0.0_f64;
    for i in 0..l {
        let cond = compute_tower_site_cond_logits(tower, wt_aa_u8, i);
        let mean_a = cond.iter().sum::<f32>() * inv_20;
        let mut site_sq = 0.0_f64;
        for &v in &cond {
            let d = f64::from(v - mean_a);
            site_sq += d * d;
        }
        let site_mean_sq = site_sq * (1.0_f64 / 20.0_f64);
        u_sq_total += site_mean_sq;
        if let Some(sw) = site_weights {
            let raw_w = sw.get(i).copied().unwrap_or(0.0_f32);
            let w = if raw_w.is_finite() {
                raw_w.max(0.0_f32)
            } else {
                0.0_f32
            };
            let wf = f64::from(w);
            w_sum += wf;
            w_sq_total += site_mean_sq * wf;
        }
    }
    let mean_sq = if site_weights.is_some() && w_sum > 0.0_f64 {
        w_sq_total / w_sum
    } else {
        u_sq_total / (l as f64)
    };
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Positive finite RMS scale intentionally returned in f32 matching model_v2.py"
    )]
    let sigma = (mean_sq + f64::from(rms_eps)).sqrt() as f32;
    sigma.max(rms_min_scale)
}

/// Computes exact per-protein WT-free centered RMS scale over an `[L, 20]` score matrix using the
/// same site-weighting, `rms_eps`, and `rms_min_scale` contract as [`compute_pvvep02_tower_rms_scale`].
#[must_use]
pub fn compute_pvvep02_matrix_rms_scale(
    mat: &[[f32; NUM_AA_CHANNELS]],
    rms_eps: f32,
    rms_min_scale: f32,
    site_weights: Option<&[f32]>,
) -> f32 {
    let l = mat.len();
    if l == 0 {
        return rms_min_scale;
    }
    let inv_20 = 1.0_f32 / 20.0_f32;
    let mut u_sq_total = 0.0_f64;
    let mut w_sq_total = 0.0_f64;
    let mut w_sum = 0.0_f64;
    for (i, row) in mat.iter().enumerate() {
        let mean_a = row.iter().sum::<f32>() * inv_20;
        let mut site_sq = 0.0_f64;
        for &v in row {
            let d = f64::from(v - mean_a);
            site_sq += d * d;
        }
        let site_mean_sq = site_sq * (1.0_f64 / 20.0_f64);
        u_sq_total += site_mean_sq;
        if let Some(sw) = site_weights {
            let raw_w = sw.get(i).copied().unwrap_or(0.0_f32);
            let w = if raw_w.is_finite() {
                raw_w.max(0.0_f32)
            } else {
                0.0_f32
            };
            let wf = f64::from(w);
            w_sum += wf;
            w_sq_total += site_mean_sq * wf;
        }
    }
    let mean_sq = if site_weights.is_some() && w_sum > 0.0_f64 {
        w_sq_total / w_sum
    } else {
        u_sq_total / (l as f64)
    };
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Positive finite RMS scale intentionally returned in f32 matching export_pvvep.py"
    )]
    let sigma = (mean_sq + f64::from(rms_eps)).sqrt() as f32;
    sigma.max(rms_min_scale)
}

fn build_pvvep02_gemme_blend(
    evo: &Pvvep02TowerOutput,
    sigma_evo: f32,
    wt_aa_u8: &[u8],
    prod_gemme_delta_e: &[f32],
    evo_site_weights: Option<&[f32]>,
    fusion_cfg: Pvvep02FusionConfig,
) -> Option<Pvvep02GemmeBlend> {
    let alpha = fusion_cfg.fusion_gemme_alpha;
    let seq_len = evo.seq_len;
    if !alpha.is_finite()
        || alpha <= 0.0_f32
        || alpha > 1.0_f32
        || seq_len == 0
        || prod_gemme_delta_e.len() != seq_len * NUM_AA_CHANNELS
    {
        return None;
    }

    let mut g_clean = vec![[0.0_f32; NUM_AA_CHANNELS]; seq_len];
    let mut has_nonzero = false;
    for (i, g_row) in g_clean.iter_mut().enumerate().take(seq_len) {
        let wt_i = wt_aa_u8.get(i).copied().unwrap_or(20);
        if usize::from(wt_i) >= NUM_AA_CHANNELS {
            continue;
        }
        let base = i * NUM_AA_CHANNELS;
        for (a, dst) in g_row.iter_mut().enumerate().take(NUM_AA_CHANNELS) {
            if a == usize::from(wt_i) {
                continue;
            }
            let v = prod_gemme_delta_e[base + a];
            if v.is_finite() && v != 0.0_f32 {
                *dst = v;
                has_nonzero = true;
            }
        }
    }
    if !has_nonzero {
        return None;
    }

    let sigma_gemme = compute_pvvep02_matrix_rms_scale(
        &g_clean,
        fusion_cfg.rms_eps,
        fusion_cfg.rms_min_scale,
        evo_site_weights,
    );
    let de_evo = score_pvvep02_tower_single_delta_e(evo, wt_aa_u8);
    let inv_sigma_evo = sigma_evo.max(fusion_cfg.rms_min_scale).recip();
    let inv_sigma_gemme = sigma_gemme.max(fusion_cfg.rms_min_scale).recip();
    let one_minus_alpha = 1.0_f32 - alpha;

    let mut de_evo_blend = vec![[0.0_f32; NUM_AA_CHANNELS]; seq_len];
    for i in 0..seq_len {
        let wt_i = wt_aa_u8.get(i).copied().unwrap_or(20);
        if usize::from(wt_i) >= NUM_AA_CHANNELS {
            continue;
        }
        for a in 0..NUM_AA_CHANNELS {
            if a == usize::from(wt_i) {
                continue;
            }
            de_evo_blend[i][a] = one_minus_alpha * (de_evo[i][a] * inv_sigma_evo)
                + alpha * (g_clean[i][a] * inv_sigma_gemme);
        }
    }

    let sigma_evo_eff = compute_pvvep02_matrix_rms_scale(
        &de_evo_blend,
        fusion_cfg.rms_eps,
        fusion_cfg.rms_min_scale,
        evo_site_weights,
    );
    Some(Pvvep02GemmeBlend {
        alpha,
        sigma_gemme,
        sigma_evo_eff,
        de_evo_blend,
    })
}

/// Parameter-free depth gate `g_p = neff / (neff + k)` with exact `g(0) == 0.0`,
/// matching `model_v2.py::compute_v2_neff_gate`.
#[inline]
#[must_use]
pub fn compute_v2_neff_gate(n_eff_full: f32, has_msa: bool, neff_ramp_k: f32) -> f32 {
    if !has_msa || !n_eff_full.is_finite() || n_eff_full <= 0.0_f32 {
        return 0.0_f32;
    }
    let neff = f64::from(n_eff_full);
    let k = f64::from(neff_ramp_k);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "neff / (neff + k) is strictly in (0, 1] and fits losslessly in f32"
    )]
    {
        (neff / (neff + k)) as f32
    }
}

/// Computes exact zero-parameter per-residue convex weights `(alpha_3d [L], beta_evo [L])`
/// matching `model_v2.py::compute_v2_per_residue_fusion_weights` bit-for-bit.
///
/// - `c_3d[i] = 0.0` when `!coord_mask[i]` (or `coord_mask` is `None`), `clip(pLDDT[i]/100, 0, 1)`
///   for `AlphaFold`, and `1.0` for `Experimental` (never reading B-factors).
/// - `g_evo[i] = neff_i / (neff_i + neff_ramp_k)` where `neff_i = n_eff_full * (1 - gap_frac[i])`.
/// - Exact orphan fallback `(1.0, 0.0)` when `!has_msa`, `n_eff_full <= 0`, or `fusion_weight <= 0`.
/// - Exact missing-3D fallback `(0.0, 1.0)` when `coord_mask[i] == false` and `g_evo[i] > 0`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches model_v2.py::compute_v2_per_residue_fusion_weights signature directly"
)]
#[must_use]
pub fn compute_v2_per_residue_fusion_weights(
    seq_len: usize,
    coord_mask: Option<&[bool]>,
    plddt: Option<&[f32]>,
    modality: PvvepStructureModality,
    gap_frac: Option<&[f32]>,
    n_eff_full: f32,
    has_msa: bool,
    fusion_weight: f32,
    neff_ramp_k: f32,
) -> (Vec<f32>, Vec<f32>) {
    if !has_msa
        || !n_eff_full.is_finite()
        || n_eff_full <= 0.0_f32
        || !fusion_weight.is_finite()
        || fusion_weight <= 0.0_f32
    {
        return (vec![1.0_f32; seq_len], vec![0.0_f32; seq_len]);
    }

    let mut alpha_3d = Vec::with_capacity(seq_len);
    let mut beta_evo = Vec::with_capacity(seq_len);
    let w = f64::from(fusion_weight);
    let k = f64::from(neff_ramp_k);
    let neff_full = f64::from(n_eff_full);

    for i in 0..seq_len {
        let cm = coord_mask.and_then(|m| m.get(i).copied()).unwrap_or(false);
        let c_3d = if !cm {
            0.0_f64
        } else if modality == PvvepStructureModality::AlphaFold
            && let Some(p_slice) = plddt
            && let Some(&raw_p) = p_slice.get(i)
        {
            f64::from((nan_to_num(raw_p, 0.0, 100.0, 0.0) / 100.0_f32).clamp(0.0, 1.0))
        } else {
            1.0_f64
        };

        let gf = gap_frac
            .and_then(|g| g.get(i).copied())
            .map_or(0.0_f64, |raw_g| {
                f64::from(nan_to_num(raw_g, 1.0, 1.0, 0.0).clamp(0.0, 1.0))
            });
        let neff_i = neff_full * (1.0_f64 - gf);
        let w_evo = w * (neff_i / (neff_i + k));
        let denom = c_3d + w_evo;
        if denom > 0.0_f64 {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "Convex weights in [0, 1] intentionally stored in f32 matching model_v2.py"
            )]
            {
                alpha_3d.push((c_3d / denom) as f32);
                beta_evo.push((w_evo / denom) as f32);
            }
        } else {
            alpha_3d.push(1.0_f32);
            beta_evo.push(0.0_f32);
        }
    }

    (alpha_3d, beta_evo)
}

/// Computes `PM-08` protein-normalized `c_3d`-gated additive weights `(alpha_3d [L], beta_evo [L])`
/// matching `model_v2.py::compute_v2_c3d_gated_additive_fusion_weights` bit-for-bit (`INV-V21-FUSION-UNIFORMITY`).
///
/// - `c_3d[i] = 0.0` when `!coord_mask[i]`, `clip(pLDDT[i]/100, 0, 1)` for `AlphaFold`, `1.0` for `Experimental`.
/// - Exact orphan fallback `(1.0, 0.0)` when `!has_msa`, `n_eff_full <= 0`, non-finite, or `fusion_weight <= 0`.
/// - `denom = 1.0 + w * g_p`, `alpha_3d[i] = c_3d[i] / denom`, `beta_evo[i] = (w * g_p) / denom`
///   (strictly uniform across every residue in the protein and bounded `alpha_3d[i] + beta_evo[i] <= 1.0`).
#[expect(
    clippy::too_many_arguments,
    reason = "Matches model_v2.py::compute_v2_c3d_gated_additive_fusion_weights signature directly"
)]
#[must_use]
pub fn compute_v2_c3d_gated_additive_fusion_weights(
    seq_len: usize,
    coord_mask: Option<&[bool]>,
    plddt: Option<&[f32]>,
    modality: PvvepStructureModality,
    n_eff_full: f32,
    has_msa: bool,
    fusion_weight: f32,
    neff_ramp_k: f32,
) -> (Vec<f32>, Vec<f32>) {
    let g_p = compute_v2_neff_gate(n_eff_full, has_msa, neff_ramp_k);
    if g_p == 0.0_f32 || !fusion_weight.is_finite() || fusion_weight <= 0.0_f32 {
        return (vec![1.0_f32; seq_len], vec![0.0_f32; seq_len]);
    }
    let w_eff = f64::from(fusion_weight) * f64::from(g_p);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "denom = 1 + w*g_p and beta_evo in (0, 1) intentionally stored in f32 matching model_v2.py"
    )]
    let denom = (1.0_f64 + w_eff) as f32;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "beta_evo = w_eff / denom in (0, 1) intentionally stored in f32 matching model_v2.py"
    )]
    let beta_val = (w_eff / f64::from(denom)) as f32;

    let mut alpha_3d = Vec::with_capacity(seq_len);
    for i in 0..seq_len {
        let cm = coord_mask.and_then(|m| m.get(i).copied()).unwrap_or(false);
        let c_3d = if !cm {
            0.0_f32
        } else if modality == PvvepStructureModality::AlphaFold
            && let Some(p_slice) = plddt
            && let Some(&raw_p) = p_slice.get(i)
        {
            (nan_to_num(raw_p, 0.0, 100.0, 0.0) / 100.0_f32).clamp(0.0, 1.0)
        } else {
            1.0_f32
        };
        alpha_3d.push(c_3d / denom);
    }
    (alpha_3d, vec![beta_val; seq_len])
}

/// Computes strictly WT-free per-residue 3-shell conservation
/// `shell_cons[i] = clamp(1.0 - H(p_bar_i) / ln(20), 0.0, 1.0)` matching
/// `model_v2.py::compute_shell_conservation_from_sample_numpy` (`INV-V30-CONS-LIVE-PARITY`).
///
/// Weights the 3 shells by `expm1(clamp(shell_log1p_neff[sh], 0.0, 12.0)) * shell_present`,
/// falling back to equal weights over present shells when `sum(w_sh) <= 1e-6`, and emitting
/// `0.0` whenever `!has_msa_col[i]` or all 3 shell profiles are empty (`sum(p_bar_i) <= 1e-6`).
#[must_use]
pub fn compute_v2_shell_conservation(
    seq_len: usize,
    msa: Option<&PvvepPhyloMsaInput<'_>>,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; seq_len];
    let Some(msa) = msa else {
        return out;
    };
    if seq_len == 0 {
        return out;
    }

    let sh_neff_w: [f32; NUM_PHYLO_SHELLS] = core::array::from_fn(|sh| {
        let raw_log = nan_to_num(msa.shell_log1p_neff[sh], 0.0, 12.0, 0.0).clamp(0.0_f32, 12.0_f32);
        raw_log.exp_m1()
    });
    let inv_255 = 1.0_f32 / 255.0_f32;
    let inv_ln20 = (NUM_AA_CHANNELS as f32).ln().recip();

    for (i, dst) in out.iter_mut().enumerate().take(seq_len) {
        if !msa.has_msa_col.get(i).copied().unwrap_or(false) {
            continue;
        }
        let mut sh_pres = [false; NUM_PHYLO_SHELLS];
        let mut w_sh = [0.0_f32; NUM_PHYLO_SHELLS];
        let mut w_sum = 0.0_f32;
        let mut pres_cnt = 0u32;
        for sh in 0..NUM_PHYLO_SHELLS {
            if let Some(prof) = msa.shell_profiles_u8[sh]
                && let Some(slice) = prof.get(i * NUM_AA_CHANNELS..(i + 1) * NUM_AA_CHANNELS)
                && slice.iter().map(|&b| u32::from(b)).sum::<u32>() > 0
            {
                sh_pres[sh] = true;
                w_sh[sh] = sh_neff_w[sh];
                w_sum += sh_neff_w[sh];
                pres_cnt += 1;
            }
        }
        if pres_cnt == 0 {
            continue;
        }
        let eff_w: [f32; NUM_PHYLO_SHELLS] = if w_sum > 1.0e-6_f32 {
            let inv_w = w_sum.recip();
            core::array::from_fn(|sh| {
                if sh_pres[sh] {
                    w_sh[sh] * inv_w
                } else {
                    0.0_f32
                }
            })
        } else {
            let inv_cnt = (pres_cnt as f32).recip();
            core::array::from_fn(|sh| if sh_pres[sh] { inv_cnt } else { 0.0_f32 })
        };

        let mut p_bar = [0.0_f32; NUM_AA_CHANNELS];
        let mut p_sum = 0.0_f32;
        for a in 0..NUM_AA_CHANNELS {
            let mut val = 0.0_f32;
            for sh in 0..NUM_PHYLO_SHELLS {
                if sh_pres[sh]
                    && let Some(prof) = msa.shell_profiles_u8[sh]
                {
                    let b = prof[i * NUM_AA_CHANNELS + a];
                    val = eff_w[sh].mul_add(f32::from(b) * inv_255, val);
                }
            }
            let clamped = val.max(0.0_f32);
            p_bar[a] = clamped;
            p_sum += clamped;
        }
        if p_sum <= 1.0e-6_f32 {
            continue;
        }
        let inv_p = p_sum.recip();
        let mut ent = 0.0_f32;
        for &pb in &p_bar {
            let pn = pb * inv_p;
            if pn > 0.0_f32 {
                ent -= pn * pn.max(1.0e-30_f32).ln();
            }
        }
        *dst = (1.0_f32 - ent * inv_ln20).clamp(0.0_f32, 1.0_f32);
    }
    out
}

/// Computes `v3.0` conservation-gated additive fusion weights `(alpha_3d [L], beta_evo [L])`
/// matching `model_v2.py::compute_v2_c3d_gated_additive_cons_fusion_weights` (`fusion_mode = 3`).
///
/// - `alpha_3d[i] = c_3d[i] / (1 + w * g_p)`
/// - `beta_evo[i] = ((w * g_p) / (1 + w * g_p)) * ((1 - cons_lambda) + cons_lambda * shell_cons[i])`
/// - Reduces bit-identically to [`compute_v2_c3d_gated_additive_fusion_weights`] when
///   `fusion_cons_lambda == 0.0` or on orphan proteins (`!has_msa`, `n_eff_full <= 0`, `w <= 0`).
#[expect(
    clippy::too_many_arguments,
    reason = "Matches model_v2.py::compute_v2_c3d_gated_additive_cons_fusion_weights signature directly"
)]
#[must_use]
pub fn compute_v2_c3d_gated_additive_cons_fusion_weights(
    seq_len: usize,
    coord_mask: Option<&[bool]>,
    plddt: Option<&[f32]>,
    modality: PvvepStructureModality,
    shell_cons: Option<&[f32]>,
    n_eff_full: f32,
    has_msa: bool,
    fusion_weight: f32,
    neff_ramp_k: f32,
    fusion_cons_lambda: f32,
) -> (Vec<f32>, Vec<f32>) {
    let (alpha_3d, mut beta_evo) = compute_v2_c3d_gated_additive_fusion_weights(
        seq_len,
        coord_mask,
        plddt,
        modality,
        n_eff_full,
        has_msa,
        fusion_weight,
        neff_ramp_k,
    );
    let lam = if fusion_cons_lambda.is_finite() {
        fusion_cons_lambda.clamp(0.0_f32, 1.0_f32)
    } else {
        0.0_f32
    };
    if lam == 0.0_f32 {
        return (alpha_3d, beta_evo);
    }
    let one_minus_lam = 1.0_f32 - lam;
    for (i, b_slot) in beta_evo.iter_mut().enumerate().take(seq_len) {
        if *b_slot == 0.0_f32 {
            continue;
        }
        let cons = shell_cons
            .and_then(|s| s.get(i).copied())
            .map_or(0.0_f32, |raw| {
                nan_to_num(raw, 0.0, 1.0, 0.0).clamp(0.0_f32, 1.0_f32)
            });
        *b_slot *= lam.mul_add(cons, one_minus_lam);
    }
    (alpha_3d, beta_evo)
}

fn extract_clean_s3d_cmask(seq_len: usize, input: &PvvepProteinInput<'_>) -> Option<Vec<bool>> {
    input.struct_3d.map(|s3d| {
        let mut cm = vec![false; seq_len];
        for (i, slot) in cm.iter_mut().enumerate() {
            if s3d.coord_mask.get(i).copied().unwrap_or(false)
                && s3d.coord_n_ca_c_o.len() >= (i + 1) * 12
            {
                *slot = s3d.coord_n_ca_c_o[i * 12..(i + 1) * 12]
                    .iter()
                    .all(|v| v.is_finite());
            }
        }
        cm
    })
}

fn compute_s3d_c3d_site_weights(seq_len: usize, input: &PvvepProteinInput<'_>) -> Vec<f32> {
    let Some(s3d) = input.struct_3d else {
        return vec![0.0_f32; seq_len];
    };
    let clean_cm = extract_clean_s3d_cmask(seq_len, input).unwrap_or_default();
    let mut c_3d = Vec::with_capacity(seq_len);
    for (i, &cm) in clean_cm.iter().enumerate().take(seq_len) {
        let w = if !cm {
            0.0_f32
        } else if s3d.modality == PvvepStructureModality::AlphaFold
            && let Some(p_slice) = s3d.plddt
            && let Some(&raw_p) = p_slice.get(i)
        {
            (nan_to_num(raw_p, 0.0, 100.0, 0.0) / 100.0_f32).clamp(0.0, 1.0)
        } else {
            1.0_f32
        };
        c_3d.push(w);
    }
    c_3d
}

fn compute_dual_tower_fusion_weights(
    seq_len: usize,
    input: &PvvepProteinInput<'_>,
    fusion_cfg: Pvvep02FusionConfig,
) -> (Vec<f32>, Vec<f32>) {
    let (has_msa, n_eff_full) = input
        .phylo_msa
        .map_or((false, 0.0_f32), |m| (true, m.tier_neff));
    let g_p = compute_v2_neff_gate(n_eff_full, has_msa, fusion_cfg.neff_ramp_k);
    if g_p == 0.0_f32 {
        return (vec![1.0_f32; seq_len], vec![0.0_f32; seq_len]);
    }
    if fusion_cfg.fusion_mode == Pvvep02FusionMode::Global {
        return (
            vec![1.0_f32; seq_len],
            vec![fusion_cfg.fusion_weight * g_p; seq_len],
        );
    }

    let clean_cmask = extract_clean_s3d_cmask(seq_len, input);
    let modality = input
        .struct_3d
        .map_or(PvvepStructureModality::None, |s| s.modality);
    let plddt = input.struct_3d.and_then(|s| s.plddt);

    if fusion_cfg.fusion_mode == Pvvep02FusionMode::C3dGatedAdditive {
        return compute_v2_c3d_gated_additive_fusion_weights(
            seq_len,
            clean_cmask.as_deref(),
            plddt,
            modality,
            n_eff_full,
            has_msa,
            fusion_cfg.fusion_weight,
            fusion_cfg.neff_ramp_k,
        );
    }
    if fusion_cfg.fusion_mode == Pvvep02FusionMode::C3dGatedAdditiveCons {
        let shell_cons = compute_v2_shell_conservation(seq_len, input.phylo_msa.as_ref());
        return compute_v2_c3d_gated_additive_cons_fusion_weights(
            seq_len,
            clean_cmask.as_deref(),
            plddt,
            modality,
            Some(&shell_cons),
            n_eff_full,
            has_msa,
            fusion_cfg.fusion_weight,
            fusion_cfg.neff_ramp_k,
            fusion_cfg.fusion_cons_lambda,
        );
    }

    let gap_vec: Option<Vec<f32>> = input.phylo_msa.map(|m| {
        (0..seq_len)
            .map(|i| {
                if !m.has_msa_col.get(i).copied().unwrap_or(false) {
                    1.0_f32
                } else if let Some(sc) = m.tier_scalars {
                    sc.get(i * NUM_TIER_SCALAR_CHANNELS + 2)
                        .copied()
                        .unwrap_or(0.0_f32)
                } else {
                    0.0_f32
                }
            })
            .collect()
    });
    compute_v2_per_residue_fusion_weights(
        seq_len,
        clean_cmask.as_deref(),
        plddt,
        modality,
        gap_vec.as_deref(),
        n_eff_full,
        has_msa,
        fusion_cfg.fusion_weight,
        fusion_cfg.neff_ramp_k,
    )
}

/// Fuses optional `Struct3dTowerV2` and `EvoTowerV2/V3` outputs with exact WT-free centered
/// conditional-logit RMS scaling, late fusion, and optional `v3.1` Prod Rust GEMME hybrid blending.
pub fn fuse_pvvep02_towers_with_gemme(
    struct3d: Option<Pvvep02TowerOutput>,
    evo: Option<Pvvep02TowerOutput>,
    wt_aa_u8: &[u8],
    input: &PvvepProteinInput<'_>,
    fusion_cfg: Pvvep02FusionConfig,
    prod_gemme_delta_e: Option<&[f32]>,
) -> Result<Pvvep02FusedOutput, PvvepError> {
    let seq_len = match (&struct3d, &evo) {
        (Some(s), Some(e)) => {
            if s.seq_len != e.seq_len {
                return Err(PvvepError::InvalidDimensions(
                    "struct3d and evo tower seq_len mismatch",
                ));
            }
            s.seq_len
        }
        (Some(s), None) => s.seq_len,
        (None, Some(e)) => e.seq_len,
        (None, None) => {
            return Err(PvvepError::TowerNotPresent(
                "at least one of Struct3dTowerV2 or EvoTowerV2",
            ));
        }
    };

    let use_conf_rms = matches!(
        fusion_cfg.fusion_mode,
        Pvvep02FusionMode::C3dGatedAdditive | Pvvep02FusionMode::C3dGatedAdditiveCons
    );
    let s3d_site_weights =
        (use_conf_rms && struct3d.is_some()).then(|| compute_s3d_c3d_site_weights(seq_len, input));
    let evo_site_weights = (use_conf_rms && evo.is_some()).then(|| {
        input.phylo_msa.map_or_else(
            || vec![0.0_f32; seq_len],
            |m| {
                (0..seq_len)
                    .map(|i| {
                        if m.has_msa_col.get(i).copied().unwrap_or(false) {
                            1.0_f32
                        } else {
                            0.0_f32
                        }
                    })
                    .collect()
            },
        )
    });

    let sigma_3d = struct3d.as_ref().map(|s| {
        compute_pvvep02_tower_rms_scale(
            s,
            wt_aa_u8,
            fusion_cfg.rms_eps,
            fusion_cfg.rms_min_scale,
            s3d_site_weights.as_deref(),
        )
    });
    let sigma_evo = evo.as_ref().map(|e| {
        compute_pvvep02_tower_rms_scale(
            e,
            wt_aa_u8,
            fusion_cfg.rms_eps,
            fusion_cfg.rms_min_scale,
            evo_site_weights.as_deref(),
        )
    });
    let gemme_blend = match (&evo, sigma_evo, prod_gemme_delta_e) {
        (Some(e), Some(sig_e), Some(g)) if fusion_cfg.fusion_gemme_alpha > 0.0_f32 => {
            build_pvvep02_gemme_blend(
                e,
                sig_e,
                wt_aa_u8,
                g,
                evo_site_weights.as_deref(),
                fusion_cfg,
            )
        }
        _ => None,
    };

    let (alpha_3d, beta_evo) = match (&struct3d, &evo) {
        (Some(_), None) => (vec![1.0_f32; seq_len], vec![0.0_f32; seq_len]),
        (None, Some(_)) => (vec![0.0_f32; seq_len], vec![1.0_f32; seq_len]),
        (Some(_), Some(_)) => compute_dual_tower_fusion_weights(seq_len, input, fusion_cfg),
        (None, None) => unreachable!(),
    };

    Ok(Pvvep02FusedOutput {
        seq_len,
        fusion_mode: fusion_cfg.fusion_mode,
        rms_min_scale: fusion_cfg.rms_min_scale,
        struct3d,
        evo,
        sigma_3d,
        sigma_evo,
        alpha_3d,
        beta_evo,
        gemme_blend,
    })
}

/// Fuses optional `Struct3dTowerV2` and `EvoTowerV2` outputs with exact WT-free centered
/// conditional-logit RMS scaling and `per_residue_convex`, `c3d_gated_additive`, or `global` late fusion.
pub fn fuse_pvvep02_towers(
    struct3d: Option<Pvvep02TowerOutput>,
    evo: Option<Pvvep02TowerOutput>,
    wt_aa_u8: &[u8],
    input: &PvvepProteinInput<'_>,
    fusion_cfg: Pvvep02FusionConfig,
) -> Result<Pvvep02FusedOutput, PvvepError> {
    fuse_pvvep02_towers_with_gemme(struct3d, evo, wt_aa_u8, input, fusion_cfg, None)
}

/// High-level one-call `PVVEP02` independent dual-tower inference & late fusion.
///
/// Automatically respects `input.regime_override`, skips `EvoTowerV2` on orphan proteins when
/// `Struct3dTowerV2` is available, and skips `Struct3dTowerV2` when 3D structure is absent.
pub fn infer_pvvep02(
    weights: &Pvvep02WeightsView<'_>,
    input: &PvvepProteinInput<'_>,
    s3d_extra: Option<&Pvvep02Struct3dExtra<'_>>,
    evo_extra: Option<&Pvvep02EvoCladeExtra<'_>>,
    wt_aa_u8: &[u8],
    scratch: &mut Pvvep02Scratch,
) -> Result<Pvvep02FusedOutput, PvvepError> {
    let cfg = weights.config();
    let has_3d_input = input
        .struct_3d
        .is_some_and(|s| s.coord_mask.iter().any(|&m| m));
    let has_msa_input = input
        .phylo_msa
        .is_some_and(|m| m.tier_neff.is_finite() && m.tier_neff > 0.0_f32);

    let (want_3d, want_evo) = match input.regime_override {
        Some(PvvepModalityRegime::Struct3dOnly) => (cfg.has_struct3d(), false),
        Some(PvvepModalityRegime::MsaOnly) => (false, cfg.has_evo()),
        Some(PvvepModalityRegime::Dual3dMsa) => (cfg.has_struct3d(), cfg.has_evo()),
        None => {
            let run_3d = cfg.has_struct3d() && (has_3d_input || !cfg.has_evo());
            let run_evo = cfg.has_evo() && (has_msa_input || !run_3d);
            (run_3d, run_evo)
        }
    };

    let s3d_out = if want_3d {
        Some(run_pvvep02_struct3d_forward(
            weights, input, s3d_extra, scratch,
        )?)
    } else {
        None
    };
    let evo_out = if want_evo {
        Some(run_pvvep02_evo_forward(weights, input, evo_extra, scratch)?)
    } else {
        None
    };

    fuse_pvvep02_towers_with_gemme(
        s3d_out,
        evo_out,
        wt_aa_u8,
        input,
        cfg.fusion,
        evo_extra.and_then(|e| e.prod_gemme_delta_e),
    )
}

/// Exact $O(L \cdot K)$ single-tower single-mutant Potts `ΔE[i, a] = z[i, a] - z[i, wt_i]`.
#[must_use]
pub fn score_pvvep02_tower_single_delta_e(
    tower: &Pvvep02TowerOutput,
    wt_aa_u8: &[u8],
) -> Vec<[f32; NUM_AA_CHANNELS]> {
    let l = tower.seq_len;
    let mut delta_e = vec![[0.0_f32; NUM_AA_CHANNELS]; l];
    for (i, de_row) in delta_e.iter_mut().enumerate().take(l) {
        let wt_i = wt_aa_u8.get(i).copied().unwrap_or(20);
        if usize::from(wt_i) >= NUM_AA_CHANNELS {
            continue;
        }
        let cond = compute_tower_site_cond_logits(tower, wt_aa_u8, i);
        let wt_val = cond[usize::from(wt_i)];
        for a in 0..NUM_AA_CHANNELS {
            de_row[a] = cond[a] - wt_val;
        }
    }
    delta_e
}

/// Exact fused single-mutant score matrix `[L, 20]` matching `model_v2.py::score_independent_v2_late_fusion`
/// bit-for-bit across `PerResidueConvex`, `Global`, orphan 3D-only, and MSA-only regimes.
#[must_use]
pub fn score_pvvep02_single_mutant(
    fused: &Pvvep02FusedOutput,
    wt_aa_u8: &[u8],
) -> Vec<[f32; NUM_AA_CHANNELS]> {
    let l = fused.seq_len;
    let mut out = vec![[0.0_f32; NUM_AA_CHANNELS]; l];

    if let (Some(s3d), Some(sig)) = (&fused.struct3d, fused.sigma_3d) {
        let inv_s = sig.max(fused.rms_min_scale).recip();
        let de = score_pvvep02_tower_single_delta_e(s3d, wt_aa_u8);
        for i in 0..l {
            let a_w = fused.alpha_3d[i];
            if a_w == 0.0_f32 {
                continue;
            }
            for a in 0..NUM_AA_CHANNELS {
                out[i][a] = (a_w * (de[i][a] * inv_s)).mul_add(1.0_f32, out[i][a]);
            }
        }
    }

    if let Some(blend) = &fused.gemme_blend {
        let inv_s = blend.sigma_evo_eff.max(fused.rms_min_scale).recip();
        for i in 0..l {
            let b_w = fused.beta_evo[i];
            if b_w == 0.0_f32 {
                continue;
            }
            for a in 0..NUM_AA_CHANNELS {
                out[i][a] = b_w.mul_add(blend.de_evo_blend[i][a] * inv_s, out[i][a]);
            }
        }
    } else if let (Some(evo), Some(sig)) = (&fused.evo, fused.sigma_evo) {
        let inv_s = sig.max(fused.rms_min_scale).recip();
        let de = score_pvvep02_tower_single_delta_e(evo, wt_aa_u8);
        for i in 0..l {
            let b_w = fused.beta_evo[i];
            if b_w == 0.0_f32 {
                continue;
            }
            for a in 0..NUM_AA_CHANNELS {
                out[i][a] = b_w.mul_add(de[i][a] * inv_s, out[i][a]);
            }
        }
    }

    out
}

fn tower_multi_mutant_epistasis_f64(
    tower: &Pvvep02TowerOutput,
    sigma: f32,
    rms_min_scale: f32,
    site_weights: &[f32],
    wt_aa_u8: &[u8],
    dedup: &[(usize, u8)],
) -> f64 {
    let k = tower.k_neighbors;
    let inv_sigma = 1.0_f64 / f64::from(sigma.max(rms_min_scale));
    let mut epistasis = 0.0_f64;

    for &(pos_i, m_i_u8) in dedup {
        let w_i_u8 = wt_aa_u8.get(pos_i).copied().unwrap_or(20);
        if usize::from(w_i_u8) >= NUM_AA_CHANNELS {
            continue;
        }
        let w_i = usize::from(w_i_u8);
        let m_i = usize::from(m_i_u8);
        let alpha_i = f64::from(site_weights[pos_i]);
        let row_e = pos_i * k;
        for s in 0..k {
            if !tower.graph.edge_mask[row_e + s] {
                continue;
            }
            let pos_j = tower.graph.nbr_idx[row_e + s] as usize;
            let Some(&(_, m_j_u8)) = dedup.iter().find(|&&(p, _)| p == pos_j) else {
                continue;
            };
            let w_j_u8 = wt_aa_u8.get(pos_j).copied().unwrap_or(20);
            if usize::from(w_j_u8) >= NUM_AA_CHANNELS {
                continue;
            }
            let w_j = usize::from(w_j_u8);
            let m_j = usize::from(m_j_u8);
            let w_ij = f64::midpoint(alpha_i, f64::from(site_weights[pos_j]));
            if w_ij == 0.0_f64 {
                continue;
            }
            let j_base = (row_e + s) * 400;
            let d_ep = f64::from(tower.j_ij[j_base + m_i * 20 + m_j])
                - f64::from(tower.j_ij[j_base + m_i * 20 + w_j])
                - f64::from(tower.j_ij[j_base + w_i * 20 + m_j])
                + f64::from(tower.j_ij[j_base + w_i * 20 + w_j]);
            epistasis += w_ij * (d_ep * inv_sigma);
        }
    }
    0.5_f64 * epistasis
}

/// Exact fused multi-mutant Potts scorer for arbitrary `D1, D2, D3, D4, D5+` edits.
///
/// Uses per-site `(alpha_3d[i], beta_evo[i])` on single-site deltas and exact symmetric midpoint
/// `0.5 * (w[i] + w[j])` on pairwise `ΔΔJ` epistatic couplings (reducing identically to exact
/// single-mutant for `m = 1`, exact `(1, 0)` for orphan 3D-only, and exact `(0, 1)` for MSA-only).
#[must_use]
pub fn score_pvvep02_multi_mutant(
    fused: &Pvvep02FusedOutput,
    wt_aa_u8: &[u8],
    single_delta_e: &[[f32; NUM_AA_CHANNELS]],
    mutations: &[(usize, u8)],
) -> f64 {
    if mutations.is_empty() {
        return 0.0;
    }
    let mut dedup: Vec<(usize, u8)> = Vec::with_capacity(mutations.len());
    for &(pos, aa) in mutations {
        if pos >= fused.seq_len || usize::from(aa) >= NUM_AA_CHANNELS {
            continue;
        }
        if let Some(existing) = dedup.iter_mut().find(|(p, _)| *p == pos) {
            existing.1 = aa;
        } else {
            dedup.push((pos, aa));
        }
    }
    if dedup.is_empty() {
        return 0.0;
    }

    let mut total = 0.0_f64;
    for &(pos, aa) in &dedup {
        total += f64::from(single_delta_e[pos][usize::from(aa)]);
    }
    if dedup.len() == 1 {
        return total;
    }

    if let (Some(s3d), Some(sig)) = (&fused.struct3d, fused.sigma_3d) {
        total += tower_multi_mutant_epistasis_f64(
            s3d,
            sig,
            fused.rms_min_scale,
            &fused.alpha_3d,
            wt_aa_u8,
            &dedup,
        );
    }
    if let (Some(evo), Some(sig)) = (&fused.evo, fused.sigma_evo) {
        let epi = tower_multi_mutant_epistasis_f64(
            evo,
            sig,
            fused.rms_min_scale,
            &fused.beta_evo,
            wt_aa_u8,
            &dedup,
        );
        if let Some(blend) = &fused.gemme_blend {
            let scale = (1.0_f64 - f64::from(blend.alpha))
                / f64::from(blend.sigma_evo_eff.max(fused.rms_min_scale));
            total += scale * epi;
        } else {
            total += epi;
        }
    }
    total
}

#[inline]
fn tower_wt_site_energy_f64(tower: &Pvvep02TowerOutput, wt_aa_u8: &[u8], i: usize) -> f64 {
    if i >= tower.seq_len {
        return 0.0;
    }
    let wt_i = wt_aa_u8.get(i).copied().unwrap_or(20);
    if usize::from(wt_i) >= NUM_AA_CHANNELS {
        return 0.0;
    }
    let wi = usize::from(wt_i);
    let mut e = f64::from(tower.h_i[i][wi]);
    let k = tower.k_neighbors;
    let row_e = i * k;
    for s in 0..k {
        if !tower.graph.edge_mask[row_e + s] {
            continue;
        }
        let j = tower.graph.nbr_idx[row_e + s] as usize;
        let wt_j = wt_aa_u8.get(j).copied().unwrap_or(20);
        if usize::from(wt_j) >= NUM_AA_CHANNELS {
            continue;
        }
        e += f64::from(tower.j_ij[(row_e + s) * 400 + wi * 20 + usize::from(wt_j)]);
    }
    e
}

#[inline]
fn log_softmax_20_f64(logits: &[f32; NUM_AA_CHANNELS]) -> [f64; NUM_AA_CHANNELS] {
    let mut max_v = f64::NEG_INFINITY;
    for &x in logits {
        let xf = f64::from(x);
        if xf > max_v {
            max_v = xf;
        }
    }
    if !max_v.is_finite() {
        return [-(NUM_AA_CHANNELS as f64).ln(); NUM_AA_CHANNELS];
    }
    let mut sum_exp = 0.0_f64;
    for &x in logits {
        sum_exp += (f64::from(x) - max_v).exp();
    }
    let lse = max_v + sum_exp.ln();
    let mut out = [0.0_f64; NUM_AA_CHANNELS];
    for a in 0..NUM_AA_CHANNELS {
        out[a] = f64::from(logits[a]) - lse;
    }
    out
}

fn score_tower_deletion_span_f64(
    tower: &Pvvep02TowerOutput,
    sigma: f32,
    rms_min_scale: f32,
    site_weights: &[f32],
    wt_aa_u8: &[u8],
    del_s: usize,
    del_e: usize,
) -> f64 {
    let k = tower.k_neighbors;
    let inv_sigma = 1.0_f64 / f64::from(sigma.max(rms_min_scale));
    let mut del_hmm_ll = 0.0_f64;
    let mut potts_e_sum = 0.0_f64;
    let mut internal_j_sum = 0.0_f64;

    for i in del_s..del_e {
        let w_i = f64::from(site_weights[i]);
        if w_i == 0.0_f64 {
            // Still check internal edges if partner weight > 0
        } else {
            // Affine Durbin Profile-HMM: M->D (ch 0) at del_s, D->D (ch 1) at del_s+1..del_e
            let hmm_logit = if i == del_s {
                f64::from(tower.indel_hmm_logits[i][0])
            } else {
                f64::from(tower.indel_hmm_logits[i][1])
            };
            del_hmm_ll += w_i * log_sigmoid_f64(hmm_logit);
        }

        let wt_i = wt_aa_u8.get(i).copied().unwrap_or(20);
        if usize::from(wt_i) >= NUM_AA_CHANNELS {
            continue;
        }
        let wi = usize::from(wt_i);
        potts_e_sum += w_i * f64::from(tower.h_i[i][wi]);
        let row_e = i * k;
        for s in 0..k {
            if !tower.graph.edge_mask[row_e + s] {
                continue;
            }
            let j = tower.graph.nbr_idx[row_e + s] as usize;
            let wt_j = wt_aa_u8.get(j).copied().unwrap_or(20);
            if usize::from(wt_j) >= NUM_AA_CHANNELS {
                continue;
            }
            let j_val = f64::from(tower.j_ij[(row_e + s) * 400 + wi * 20 + usize::from(wt_j)]);
            if j >= del_s && j < del_e {
                let w_ij = f64::midpoint(w_i, f64::from(site_weights[j]));
                potts_e_sum += w_ij * j_val;
                internal_j_sum += w_ij * j_val;
            } else {
                potts_e_sum += w_i * j_val;
            }
        }
    }

    del_hmm_ll - (potts_e_sum - 0.5_f64 * internal_j_sum) * inv_sigma
}

fn score_tower_insertion_span_f64(
    tower: &Pvvep02TowerOutput,
    sigma: f32,
    rms_min_scale: f32,
    site_weights: &[f32],
    wt_aa_u8: &[u8],
    prefix: usize,
    ins_ascii: &[u8],
) -> f64 {
    let l = tower.seq_len;
    let ins_len = ins_ascii.len();
    if l == 0 || ins_len == 0 {
        return 0.0;
    }
    let left = prefix.saturating_sub(1).min(l - 1);
    let right = prefix.min(l - 1);
    let w_junc = f64::midpoint(
        f64::from(site_weights[left]),
        f64::from(site_weights[right]),
    );
    if w_junc == 0.0_f64 {
        return 0.0;
    }

    // Affine Durbin Profile-HMM insertion transitions: M->I (ch 2), (m-1) * I->I (ch 3), I->M (-ch 3)
    let logit_mi = f64::from(tower.indel_hmm_logits[left][2]);
    let logit_ii = f64::from(tower.indel_hmm_logits[left][3]);
    let trans_ll = log_sigmoid_f64(logit_mi)
        + ((ins_len - 1) as f64) * log_sigmoid_f64(logit_ii)
        + log_sigmoid_f64(-logit_ii);

    // 20-AA sequence-specific insertion emission log-likelihood
    let log_probs = log_softmax_20_f64(&tower.ins_aa_logits[left]);
    let uniform_lp = -(NUM_AA_CHANNELS as f64).ln();
    let mut emit_ll = 0.0_f64;
    for &ch in ins_ascii {
        let lp = crate::types::Residue::from_ascii(ch.to_ascii_uppercase())
            .map(|r| usize::from(r.as_u8()))
            .filter(|&a| a < NUM_AA_CHANNELS)
            .map_or(uniform_lp, |a| log_probs[a]);
        emit_ll += lp;
    }

    // RMS-normalized junction Potts energy
    let inv_sigma = 1.0_f64 / f64::from(sigma.max(rms_min_scale));
    let e_left = tower_wt_site_energy_f64(tower, wt_aa_u8, left);
    let e_right = if right == left {
        e_left
    } else {
        tower_wt_site_energy_f64(tower, wt_aa_u8, right)
    };
    let e_junc_norm = f64::midpoint(e_left, e_right) * inv_sigma;

    w_junc * (trans_ll + emit_ll - e_junc_norm)
}

/// Native `PVVEP02` affine Durbin Profile-HMM + 20-AA insertion + RMS-normalized Potts deletion
/// indel scorer fused across active towers via per-residue `(alpha_3d, beta_evo)` (higher = fitter).
///
/// - Exact WT identity (`del_len == 0 && ins_len == 0`) -> `0.0`.
/// - Equal-length edit (`del_len == ins_len > 0`) -> exact [`score_pvvep02_multi_mutant`].
/// - Pure deletion `D = [del_s..del_e)` -> affine `M->D` open + `D->D` extensions minus
///   RMS-normalized zero-sum-gauge Potts deletion energy, site-weighted across towers.
/// - Pure insertion of `m >= 1` residues at `prefix` -> affine `M->I` open + `(m-1)*(I->I)` extend
///   and `I->M` close plus `sum log_softmax(ins_aa_logits[left])[aa]` minus RMS-normalized junction
///   Potts energy, junction-weighted across towers.
/// - Unequal-length delins -> sum of both terms cleanly.
#[must_use]
pub fn score_pvvep02_indel_edit(
    fused: &Pvvep02FusedOutput,
    wt_aa_u8: &[u8],
    single_delta_e: &[[f32; NUM_AA_CHANNELS]],
    wt_ascii: &[u8],
    mut_ascii: &[u8],
) -> f64 {
    let l = fused.seq_len;
    if l == 0 || wt_ascii.len() != l {
        return 0.0;
    }
    let min_len = wt_ascii.len().min(mut_ascii.len());
    let mut prefix = 0usize;
    while prefix < min_len && wt_ascii[prefix].eq_ignore_ascii_case(&mut_ascii[prefix]) {
        prefix += 1;
    }
    let rem_w = wt_ascii.len() - prefix;
    let rem_m = mut_ascii.len() - prefix;
    let max_suffix = rem_w.min(rem_m);
    let mut suffix = 0usize;
    while suffix < max_suffix
        && wt_ascii[wt_ascii.len() - 1 - suffix]
            .eq_ignore_ascii_case(&mut_ascii[mut_ascii.len() - 1 - suffix])
    {
        suffix += 1;
    }

    let del_start = prefix;
    let del_end = wt_ascii.len().saturating_sub(suffix).max(del_start);
    let del_len = del_end - del_start;
    let ins_end = mut_ascii.len().saturating_sub(suffix).max(prefix);
    let ins_len = ins_end - prefix;

    if del_len == 0 && ins_len == 0 {
        return 0.0;
    }
    if del_len == ins_len {
        let mut muts: Vec<(usize, u8)> = Vec::with_capacity(del_len);
        for offset in 0..del_len {
            let pos = del_start + offset;
            if let Some(res) =
                crate::types::Residue::from_ascii(mut_ascii[prefix + offset].to_ascii_uppercase())
            {
                let aa = res.as_u8();
                if usize::from(aa) < NUM_AA_CHANNELS && wt_aa_u8[pos] != aa {
                    muts.push((pos, aa));
                }
            }
        }
        return score_pvvep02_multi_mutant(fused, wt_aa_u8, single_delta_e, &muts);
    }

    let mut score = 0.0_f64;
    if del_len > 0 {
        let del_s = del_start.min(l);
        let del_e = del_end.min(l);
        if let (Some(s3d), Some(sig)) = (&fused.struct3d, fused.sigma_3d) {
            score += score_tower_deletion_span_f64(
                s3d,
                sig,
                fused.rms_min_scale,
                &fused.alpha_3d,
                wt_aa_u8,
                del_s,
                del_e,
            );
        }
        if let (Some(evo), Some(sig)) = (&fused.evo, fused.sigma_evo) {
            score += score_tower_deletion_span_f64(
                evo,
                sig,
                fused.rms_min_scale,
                &fused.beta_evo,
                wt_aa_u8,
                del_s,
                del_e,
            );
        }
    }
    if ins_len > 0 {
        let ins_slice = &mut_ascii[prefix..ins_end];
        if let (Some(s3d), Some(sig)) = (&fused.struct3d, fused.sigma_3d) {
            score += score_tower_insertion_span_f64(
                s3d,
                sig,
                fused.rms_min_scale,
                &fused.alpha_3d,
                wt_aa_u8,
                prefix,
                ins_slice,
            );
        }
        if let (Some(evo), Some(sig)) = (&fused.evo, fused.sigma_evo) {
            score += score_tower_insertion_span_f64(
                evo,
                sig,
                fused.rms_min_scale,
                &fused.beta_evo,
                wt_aa_u8,
                prefix,
                ins_slice,
            );
        }
    }
    score
}
