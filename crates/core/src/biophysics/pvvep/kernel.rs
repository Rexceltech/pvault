//! L2-Tiled Pure-Safe-Rust BLIS AVX2 `PVVEP01` Forward Engine, Reciprocal-Pair Tiled Potts
//! Symmetrization, Multi-Member Averaging, and Exact $O(L \cdot K)$ Variant Scorers
//! (`pvault_core::biophysics::pvvep::kernel`, `INV-VEP-RUST-GAUGE-1`, `INV-VEP-RUST-INDEL-1`).

use super::features::{
    DualGraphConfig, DualGraphTensors, build_base_node_features_into, build_dual_graph,
    compute_backbone_torsions_and_frames, compute_edge_feature_tile,
};
use super::format::{PvvepConfig, PvvepLayerView, PvvepMemberView, PvvepWeightsView};
use super::types::{
    MAX_VEP_SEQ_LEN, NUM_AA_CHANNELS, NUM_TIER_SCALAR_CHANNELS, PvvepError, PvvepModalityRegime,
    PvvepProteinInput, VEP_NODE_IN_DIM, VEP_NUM_PAIR_ATOMS, VEP_SE3_EDGE_DIM,
};
use crate::simd::blis_gemm::{
    GemmEpilogue, GemmOutputMode, gelu_exact, gelu_in_place, layer_norm_in_place_eps,
    layer_norm_into_eps, matmul_nt_packed_fused, sigmoid_f32,
};

/// L2-cache-resident residue tile width for edge projections and MPNN layer updates
/// (`8 * 32 = 256` edges -> active GEMM tiles `<= 500 KiB << 1 MiB` L2).
pub(super) const EDGE_TILE_RESIDUES: usize = 8;

/// Reciprocal undirected edge pair batch width for `head_j1` / `head_j2` (`64` pairs = `128` rows;
/// `128 * 400 * 4 B = 204.8 KiB` `j_raw_batch`, completely eliminating `[L, K, 400]` materialization).
pub(super) const RECIP_PAIR_BATCH: usize = 64;

/// Sequence length threshold above which [`PvvepScratch::release_oversized`] shrinks large
/// thread-local working slabs to cap steady-state multi-thread Rayon RSS.
pub(super) const OVERSIZED_SCRATCH_SEQ_LEN: usize = 512;

/// Complete single-protein `PVVEP01` Potts & native indel parameters (`f32`).
#[derive(Clone, Debug)]
pub struct PvvepPottsOutput {
    pub seq_len: usize,
    pub k_neighbors: usize,
    pub regime: PvvepModalityRegime,
    /// Zero-sum site fields `[L, 20]`.
    pub h_i: Vec<[f32; NUM_AA_CHANNELS]>,
    /// Exact reciprocal-symmetric double-centered zero-sum couplings flattened `[L * K * 400]`.
    /// Entry `(i, s, a, b)` lives at `((i * k_neighbors + s) * 20 + a) * 20 + b`.
    pub j_ij: Vec<f32>,
    /// Native indel tolerance logits `[L, 2]` = `[del_logit, ins_logit]` (higher = more tolerant).
    pub indel_logits: Vec<[f32; 2]>,
    /// Underlying dual-graph neighbor topology used to index `j_ij`.
    pub graph: DualGraphTensors,
}

/// Reusable flat 1D scratch workspace eliminating per-layer jagged allocations and steady-state
/// heap churn across repeated `PVVEP01` inferences.
#[derive(Clone, Debug, Default)]
pub struct PvvepScratch {
    clean_coord_mask: Vec<bool>,
    ca_coords: Vec<[f32; 3]>,
    atoms5: Vec<[[f32; 3]; 5]>,
    frames: Vec<[[f32; 3]; 3]>,
    node_in: Vec<f32>,
    rbf_neg_mu_inv_sigma: Vec<f32>,
    edge_tile: Vec<f32>,
    h: Vec<f32>,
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
    h_raw_buf: Vec<f32>,
    indel_raw_buf: Vec<f32>,
    recip_pairs: Vec<(u32, u16, u32, u16)>,
    j_e_batch: Vec<f32>,
    j_mid_batch: Vec<f32>,
    j_raw_batch: Vec<f32>,
    /// Allocated strictly when `num_members > 1` for exact `f64` `MEAN_POTTS_PARAMETERS`.
    h_acc: Vec<f64>,
    j_acc: Vec<f64>,
    indel_acc: Vec<f64>,
}

impl PvvepScratch {
    /// Creates an empty reusable scratch workspace.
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
        self.indel_acc = Vec::new();
        self.ffn_hidden = Vec::new();
        self.recip_pairs = Vec::new();
        self.node_in = Vec::new();
    }
}

/// Resolves the availability-clamped active [`PvvepModalityRegime`] for `input`.
#[inline]
#[must_use]
pub fn resolve_pvvep_regime(
    has_3d_avail: bool,
    has_msa_avail: bool,
    regime_override: Option<PvvepModalityRegime>,
) -> PvvepModalityRegime {
    if let Some(r) = regime_override {
        return r;
    }
    match (has_3d_avail, has_msa_avail) {
        (true, true) => PvvepModalityRegime::Dual3dMsa,
        (true, false) => PvvepModalityRegime::Struct3dOnly,
        (false, true | false) => PvvepModalityRegime::MsaOnly,
    }
}

fn validate_protein_input(input: &PvvepProteinInput<'_>) -> Result<(), PvvepError> {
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
    if let Some(s3d) = input.struct_3d {
        if s3d.coord_n_ca_c_o.len() != l * 12 {
            return Err(PvvepError::FeatureShapeMismatch {
                field: "struct_3d.coord_n_ca_c_o",
                actual: s3d.coord_n_ca_c_o.len(),
                expected: l * 12,
            });
        }
        if s3d.coord_mask.len() != l {
            return Err(PvvepError::FeatureShapeMismatch {
                field: "struct_3d.coord_mask",
                actual: s3d.coord_mask.len(),
                expected: l,
            });
        }
        if let Some(d) = s3d.dssp_3di_u8
            && d.len() != l
        {
            return Err(PvvepError::FeatureShapeMismatch {
                field: "struct_3d.dssp_3di_u8",
                actual: d.len(),
                expected: l,
            });
        }
        if let Some(hse) = s3d.hse_up_down
            && hse.len() != l * 2
        {
            return Err(PvvepError::FeatureShapeMismatch {
                field: "struct_3d.hse_up_down",
                actual: hse.len(),
                expected: l * 2,
            });
        }
        if let Some(plddt) = s3d.plddt
            && plddt.len() != l
        {
            return Err(PvvepError::FeatureShapeMismatch {
                field: "struct_3d.plddt",
                actual: plddt.len(),
                expected: l,
            });
        }
    }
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
    Ok(())
}

#[inline]
pub(super) fn add_row_in_place_8(dst: &mut [f32], src: &[f32]) {
    let (dc, dr) = dst.as_chunks_mut::<8>();
    let (sc, sr) = src.as_chunks::<8>();
    let n8 = dc.len().min(sc.len());
    for (dv, sv) in dc[..n8].iter_mut().zip(&sc[..n8]) {
        for i in 0..8 {
            dv[i] += sv[i];
        }
    }
    for (dv, &sv) in dr.iter_mut().zip(sr) {
        *dv += sv;
    }
}

#[inline]
pub(super) fn add_two_rows_and_gelu_in_place_8(dst: &mut [f32], a: &[f32], b: &[f32]) {
    let n = dst.len().min(a.len()).min(b.len());
    let (dc, dr) = dst[..n].as_chunks_mut::<8>();
    let (ac, ar) = a[..n].as_chunks::<8>();
    let (bc, br) = b[..n].as_chunks::<8>();
    for ((dv, av), bv) in dc.iter_mut().zip(ac).zip(bc) {
        for i in 0..8 {
            dv[i] = gelu_exact(dv[i] + (av[i] + bv[i]));
        }
    }
    for ((dv, &av), &bv) in dr.iter_mut().zip(ar).zip(br) {
        *dv = gelu_exact(*dv + (av + bv));
    }
}

#[inline]
pub(super) fn fma_gate_val_accum_8(dst: &mut [f32], gate: &[f32], val: &[f32]) {
    let (dc, dr) = dst.as_chunks_mut::<8>();
    let (gc, gr) = gate.as_chunks::<8>();
    let (vc, vr) = val.as_chunks::<8>();
    let n8 = dc.len().min(gc.len()).min(vc.len());
    for ((dv, gv), vv) in dc[..n8].iter_mut().zip(&gc[..n8]).zip(&vc[..n8]) {
        for i in 0..8 {
            dv[i] = gv[i].mul_add(vv[i], dv[i]);
        }
    }
    for ((dv, &gv), &vv) in dr.iter_mut().zip(gr).zip(vr) {
        *dv = gv.mul_add(vv, *dv);
    }
}

fn prepare_rbf_grid(cfg: PvvepConfig, dst: &mut Vec<f32>) -> f32 {
    dst.clear();
    let num_rbf = cfg.num_rbf;
    let span = cfg.rbf_d_max - cfg.rbf_d_min;
    let denom = (num_rbf - 1) as f32;
    let inv_sigma = (num_rbf as f32) / span;
    for m in 0..num_rbf {
        let mu = cfg.rbf_d_min + (m as f32) * (span / denom);
        dst.push(-mu * inv_sigma);
    }
    inv_sigma
}

fn run_mpnn_node_message_tile(
    q0: usize,
    q1: usize,
    layer: &PvvepLayerView<'_>,
    cfg: PvvepConfig,
    graph: &DualGraphTensors,
    scratch: &mut PvvepScratch,
) {
    let k = graph.k_neighbors;
    let d = cfg.hidden_dim;
    let m = cfg.msg_dim;
    let tile_edges = (q1 - q0) * k;
    let e_src = &scratch.e[q0 * k * d..q1 * k * d];
    let e_n_buf = &mut scratch.e_n_tile[..tile_edges * d];
    for local_e in 0..tile_edges {
        layer_norm_into_eps(
            &e_src[local_e * d..(local_e + 1) * d],
            &mut e_n_buf[local_e * d..(local_e + 1) * d],
            layer.norm_edge.weight,
            layer.norm_edge.bias,
            cfg.ln_eps,
        );
    }

    let m_buf = &mut scratch.m_tile[..tile_edges * m];
    matmul_nt_packed_fused(
        e_n_buf,
        layer.w1_edge.as_packed(),
        None,
        m_buf,
        tile_edges,
        GemmOutputMode::Overwrite,
        GemmEpilogue::None,
    );
    for q in q0..q1 {
        let ms = &scratch.m_self[q * m..(q + 1) * m];
        for s in 0..k {
            let global_e = q * k + s;
            let local_e = (q - q0) * k + s;
            let safe_j = if graph.edge_mask[global_e] {
                graph.nbr_idx[global_e] as usize
            } else {
                0
            };
            let mn = &scratch.m_nbr[safe_j * m..(safe_j + 1) * m];
            add_two_rows_and_gelu_in_place_8(&mut m_buf[local_e * m..(local_e + 1) * m], ms, mn);
        }
    }

    let mid_buf = &mut scratch.m_mid_tile[..tile_edges * m];
    matmul_nt_packed_fused(
        m_buf,
        layer.w2.as_packed(),
        layer.w2.bias,
        mid_buf,
        tile_edges,
        GemmOutputMode::Overwrite,
        GemmEpilogue::GeluExact,
    );

    let val_buf = &mut scratch.m_val_tile[..tile_edges * d];
    let gate_buf = &mut scratch.m_gate_tile[..tile_edges * d];
    matmul_nt_packed_fused(
        mid_buf,
        layer.w3.as_packed(),
        layer.w3.bias,
        val_buf,
        tile_edges,
        GemmOutputMode::Overwrite,
        GemmEpilogue::None,
    );
    matmul_nt_packed_fused(
        mid_buf,
        layer.w_gate.as_packed(),
        layer.w_gate.bias,
        gate_buf,
        tile_edges,
        GemmOutputMode::Overwrite,
        GemmEpilogue::Sigmoid,
    );

    for q in q0..q1 {
        let dh_q = &mut scratch.dh[..d];
        dh_q.fill(0.0_f32);
        let mut deg = 0u32;
        for s in 0..k {
            let global_e = q * k + s;
            if !graph.edge_mask[global_e] {
                continue;
            }
            deg += 1;
            let local_e = (q - q0) * k + s;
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

fn run_mpnn_node_message(
    layer: &PvvepLayerView<'_>,
    cfg: PvvepConfig,
    graph: &DualGraphTensors,
    scratch: &mut PvvepScratch,
) {
    let l = graph.seq_len;
    let k = graph.k_neighbors;
    let d = cfg.hidden_dim;
    let m = cfg.msg_dim;

    scratch.h_n.resize(l * d, 0.0_f32);
    for q in 0..l {
        layer_norm_into_eps(
            &scratch.h[q * d..(q + 1) * d],
            &mut scratch.h_n[q * d..(q + 1) * d],
            layer.norm_node.weight,
            layer.norm_node.bias,
            cfg.ln_eps,
        );
    }

    scratch.m_self.resize(l * m, 0.0_f32);
    scratch.m_nbr.resize(l * m, 0.0_f32);
    matmul_nt_packed_fused(
        &scratch.h_n[..l * d],
        layer.w1_self.as_packed(),
        layer.w1_self.bias,
        &mut scratch.m_self[..l * m],
        l,
        GemmOutputMode::Overwrite,
        GemmEpilogue::None,
    );
    matmul_nt_packed_fused(
        &scratch.h_n[..l * d],
        layer.w1_nbr.as_packed(),
        None,
        &mut scratch.m_nbr[..l * m],
        l,
        GemmOutputMode::Overwrite,
        GemmEpilogue::None,
    );

    let max_tile_edges = EDGE_TILE_RESIDUES.min(l) * k;
    scratch.e_n_tile.resize(max_tile_edges * d, 0.0_f32);
    scratch.m_tile.resize(max_tile_edges * m, 0.0_f32);
    scratch.m_mid_tile.resize(max_tile_edges * m, 0.0_f32);
    scratch.m_val_tile.resize(max_tile_edges * d, 0.0_f32);
    scratch.m_gate_tile.resize(max_tile_edges * d, 0.0_f32);
    scratch.dh.resize(d, 0.0_f32);

    let mut q0 = 0usize;
    while q0 < l {
        let q1 = (q0 + EDGE_TILE_RESIDUES).min(l);
        run_mpnn_node_message_tile(q0, q1, layer, cfg, graph, scratch);
        q0 = q1;
    }
}

fn run_mpnn_global_ctx_and_ffn(
    layer: &PvvepLayerView<'_>,
    cfg: PvvepConfig,
    l: usize,
    scratch: &mut PvvepScratch,
) {
    let d = cfg.hidden_dim;
    let ffn = cfg.ffn_dim;
    let gb = cfg.global_ctx_bottleneck;
    let eps = cfg.ln_eps;

    scratch.ctx_buf.resize(d * 2, 0.0_f32);
    {
        let (mean_s, max_s) = scratch.ctx_buf[..d * 2].split_at_mut(d);
        mean_s.fill(0.0_f32);
        max_s.copy_from_slice(&scratch.h[..d]);
        for q in 0..l {
            let h_q = &scratch.h[q * d..(q + 1) * d];
            for c in 0..d {
                mean_s[c] += h_q[c];
                if h_q[c] > max_s[c] {
                    max_s[c] = h_q[c];
                }
            }
        }
        let inv_l = (l as f32).recip();
        for v in mean_s.iter_mut() {
            *v *= inv_l;
        }
    }
    scratch.gc1_buf.resize(gb, 0.0_f32);
    scratch.gc2_buf.resize(d * 2, 0.0_f32);
    matmul_nt_packed_fused(
        &scratch.ctx_buf[..d * 2],
        layer.global_ctx_fc1.as_packed(),
        layer.global_ctx_fc1.bias,
        &mut scratch.gc1_buf[..gb],
        1,
        GemmOutputMode::Overwrite,
        GemmEpilogue::None,
    );
    layer_norm_in_place_eps(
        &mut scratch.gc1_buf[..gb],
        layer.global_ctx_ln.weight,
        layer.global_ctx_ln.bias,
        eps,
    );
    gelu_in_place(&mut scratch.gc1_buf[..gb]);
    matmul_nt_packed_fused(
        &scratch.gc1_buf[..gb],
        layer.global_ctx_fc2.as_packed(),
        layer.global_ctx_fc2.bias,
        &mut scratch.gc2_buf[..d * 2],
        1,
        GemmOutputMode::Overwrite,
        GemmEpilogue::None,
    );
    for v in scratch.gc2_buf.iter_mut().take(d) {
        *v = 2.0_f32 * sigmoid_f32(*v);
    }
    let (gamma_s, beta_s) = scratch.gc2_buf[..d * 2].split_at(d);
    for q in 0..l {
        let h_q = &mut scratch.h[q * d..(q + 1) * d];
        for c in 0..d {
            h_q[c] = h_q[c].mul_add(gamma_s[c], beta_s[c]);
        }
    }

    scratch.h_n.resize(l * d, 0.0_f32);
    for q in 0..l {
        layer_norm_into_eps(
            &scratch.h[q * d..(q + 1) * d],
            &mut scratch.h_n[q * d..(q + 1) * d],
            layer.norm_ffn.weight,
            layer.norm_ffn.bias,
            eps,
        );
    }
    scratch.ffn_hidden.resize(l * ffn, 0.0_f32);
    matmul_nt_packed_fused(
        &scratch.h_n[..l * d],
        layer.ffn1.as_packed(),
        layer.ffn1.bias,
        &mut scratch.ffn_hidden[..l * ffn],
        l,
        GemmOutputMode::Overwrite,
        GemmEpilogue::GeluExact,
    );
    matmul_nt_packed_fused(
        &scratch.ffn_hidden[..l * ffn],
        layer.ffn2.as_packed(),
        layer.ffn2.bias,
        &mut scratch.h[..l * d],
        l,
        GemmOutputMode::AccumulateWithBias,
        GemmEpilogue::None,
    );
}

fn run_mpnn_edge_update(
    layer: &PvvepLayerView<'_>,
    cfg: PvvepConfig,
    graph: &DualGraphTensors,
    scratch: &mut PvvepScratch,
) {
    let l = graph.seq_len;
    let k = graph.k_neighbors;
    let d = cfg.hidden_dim;
    let m = cfg.msg_dim;
    let eps = cfg.ln_eps;

    scratch.h_n.resize(l * d, 0.0_f32);
    for q in 0..l {
        layer_norm_into_eps(
            &scratch.h[q * d..(q + 1) * d],
            &mut scratch.h_n[q * d..(q + 1) * d],
            layer.norm_edge_node.weight,
            layer.norm_edge_node.bias,
            eps,
        );
    }
    matmul_nt_packed_fused(
        &scratch.h_n[..l * d],
        layer.e1_self.as_packed(),
        layer.e1_self.bias,
        &mut scratch.m_self[..l * m],
        l,
        GemmOutputMode::Overwrite,
        GemmEpilogue::None,
    );
    matmul_nt_packed_fused(
        &scratch.h_n[..l * d],
        layer.e1_nbr.as_packed(),
        None,
        &mut scratch.m_nbr[..l * m],
        l,
        GemmOutputMode::Overwrite,
        GemmEpilogue::None,
    );

    let mut q0 = 0usize;
    while q0 < l {
        let q1 = (q0 + EDGE_TILE_RESIDUES).min(l);
        let tile_edges = (q1 - q0) * k;
        let e_src = &scratch.e[q0 * k * d..q1 * k * d];
        let e_n_buf = &mut scratch.e_n_tile[..tile_edges * d];
        for local_e in 0..tile_edges {
            layer_norm_into_eps(
                &e_src[local_e * d..(local_e + 1) * d],
                &mut e_n_buf[local_e * d..(local_e + 1) * d],
                layer.norm_edge.weight,
                layer.norm_edge.bias,
                eps,
            );
        }

        let m_buf = &mut scratch.m_tile[..tile_edges * m];
        matmul_nt_packed_fused(
            e_n_buf,
            layer.e1_edge.as_packed(),
            None,
            m_buf,
            tile_edges,
            GemmOutputMode::Overwrite,
            GemmEpilogue::None,
        );
        for q in q0..q1 {
            let es = &scratch.m_self[q * m..(q + 1) * m];
            for s in 0..k {
                let global_e = q * k + s;
                let local_e = (q - q0) * k + s;
                let safe_j = if graph.edge_mask[global_e] {
                    graph.nbr_idx[global_e] as usize
                } else {
                    0
                };
                let en = &scratch.m_nbr[safe_j * m..(safe_j + 1) * m];
                add_two_rows_and_gelu_in_place_8(
                    &mut m_buf[local_e * m..(local_e + 1) * m],
                    es,
                    en,
                );
            }
        }

        let e_tile = &mut scratch.e[q0 * k * d..q1 * k * d];
        matmul_nt_packed_fused(
            m_buf,
            layer.e2.as_packed(),
            layer.e2.bias,
            e_tile,
            tile_edges,
            GemmOutputMode::AccumulateWithBias,
            GemmEpilogue::None,
        );

        for local_e in 0..tile_edges {
            let global_e = q0 * k + local_e;
            if !graph.edge_mask[global_e] {
                e_tile[local_e * d..(local_e + 1) * d].fill(0.0_f32);
            }
        }
        q0 = q1;
    }
}

fn run_mpnn_layer(
    layer: &PvvepLayerView<'_>,
    cfg: PvvepConfig,
    graph: &DualGraphTensors,
    scratch: &mut PvvepScratch,
) {
    run_mpnn_node_message(layer, cfg, graph, scratch);
    run_mpnn_global_ctx_and_ffn(layer, cfg, graph.seq_len, scratch);
    run_mpnn_edge_update(layer, cfg, graph, scratch);
}

/// Symmetrizes `0.5 * (A + B^T)` and double-centers both 20-AA axes in-place into `sym` (`[20][20]`).
#[inline]
pub(super) fn symmetrize_and_double_center_20x20(
    a_raw: &[f32],
    b_raw: &[f32],
    sym: &mut [[f32; 20]; 20],
) {
    let inv_20 = 1.0_f32 / 20.0_f32;
    let mut col_sum = [0.0_f32; 20];
    for a in 0..20 {
        let mut row_sum = 0.0_f32;
        for b in 0..20 {
            let v = f32::midpoint(a_raw[a * 20 + b], b_raw[b * 20 + a]);
            sym[a][b] = v;
            row_sum += v;
        }
        let r_mean = row_sum * inv_20;
        for b in 0..20 {
            let v = sym[a][b] - r_mean;
            sym[a][b] = v;
            col_sum[b] += v;
        }
    }
    for b in 0..20 {
        let c_mean = col_sum[b] * inv_20;
        for row in sym.iter_mut() {
            row[b] -= c_mean;
        }
    }
}

fn eval_member_reciprocal_j_head(
    member: &PvvepMemberView<'_>,
    cfg: PvvepConfig,
    k: usize,
    accumulate_f64: bool,
    scratch: &mut PvvepScratch,
    j_out_f32: &mut [f32],
) {
    let n_pairs = scratch.recip_pairs.len();
    if n_pairs == 0 {
        return;
    }
    let d = cfg.hidden_dim;
    let jh = cfg.j_head_hidden;
    let eps = cfg.ln_eps;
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
            let e_fwd = (i_u32 as usize) * k + usize::from(s_u16);
            let e_rev = (j_u32 as usize) * k + usize::from(t_u16);

            let dst_fwd = &mut scratch.j_e_batch[(2 * idx) * d..(2 * idx + 1) * d];
            layer_norm_into_eps(
                &scratch.e[e_fwd * d..(e_fwd + 1) * d],
                dst_fwd,
                member.out_edge_ln.weight,
                member.out_edge_ln.bias,
                eps,
            );

            let dst_rev = &mut scratch.j_e_batch[(2 * idx + 1) * d..(2 * idx + 2) * d];
            layer_norm_into_eps(
                &scratch.e[e_rev * d..(e_rev + 1) * d],
                dst_rev,
                member.out_edge_ln.weight,
                member.out_edge_ln.bias,
                eps,
            );
        }

        matmul_nt_packed_fused(
            &scratch.j_e_batch[..rows * d],
            member.head_j1.as_packed(),
            member.head_j1.bias,
            &mut scratch.j_mid_batch[..rows * jh],
            rows,
            GemmOutputMode::Overwrite,
            GemmEpilogue::GeluExact,
        );
        matmul_nt_packed_fused(
            &scratch.j_mid_batch[..rows * jh],
            member.head_j2.as_packed(),
            member.head_j2.bias,
            &mut scratch.j_raw_batch[..rows * 400],
            rows,
            GemmOutputMode::Overwrite,
            GemmEpilogue::None,
        );

        for idx in 0..bp {
            let (i_u32, s_u16, j_u32, t_u16) = scratch.recip_pairs[p0 + idx];
            let a_raw = &scratch.j_raw_batch[(2 * idx) * 400..(2 * idx + 1) * 400];
            let b_raw = &scratch.j_raw_batch[(2 * idx + 1) * 400..(2 * idx + 2) * 400];
            symmetrize_and_double_center_20x20(a_raw, b_raw, &mut sym);

            let off_fwd = ((i_u32 as usize) * k + usize::from(s_u16)) * 400;
            let off_rev = ((j_u32 as usize) * k + usize::from(t_u16)) * 400;
            if accumulate_f64 {
                for a in 0..20 {
                    for b in 0..20 {
                        let v = f64::from(sym[a][b]);
                        scratch.j_acc[off_fwd + a * 20 + b] += v;
                        scratch.j_acc[off_rev + b * 20 + a] += v;
                    }
                }
            } else {
                for a in 0..20 {
                    for b in 0..20 {
                        let v = sym[a][b];
                        j_out_f32[off_fwd + a * 20 + b] = v;
                        j_out_f32[off_rev + b * 20 + a] = v;
                    }
                }
            }
        }
        p0 = p1;
    }
}

fn embed_member_nodes_and_edges(
    member: &PvvepMemberView<'_>,
    cfg: PvvepConfig,
    regime: PvvepModalityRegime,
    graph: &DualGraphTensors,
    rbf_inv_sigma: f32,
    scratch: &mut PvvepScratch,
) {
    let l = graph.seq_len;
    let k = graph.k_neighbors;
    let d = cfg.hidden_dim;
    let eps = cfg.ln_eps;
    let geom_dim = VEP_NUM_PAIR_ATOMS * cfg.num_rbf + VEP_SE3_EDGE_DIM;
    let tail_dim = cfg.edge_in_dim - geom_dim;

    scratch.h.resize(l * d, 0.0_f32);
    matmul_nt_packed_fused(
        &scratch.node_in[..l * VEP_NODE_IN_DIM],
        member.node_proj.as_packed(),
        member.node_proj.bias,
        &mut scratch.h[..l * d],
        l,
        GemmOutputMode::Overwrite,
        GemmEpilogue::None,
    );
    let reg_emb = &member.modality_emb[regime.index() * d..(regime.index() + 1) * d];
    for q in 0..l {
        let row = &mut scratch.h[q * d..(q + 1) * d];
        add_row_in_place_8(row, reg_emb);
        layer_norm_in_place_eps(row, member.node_ln.weight, member.node_ln.bias, eps);
    }

    scratch.e.resize(l * k * d, 0.0_f32);
    let mut q0 = 0usize;
    while q0 < l {
        let q1 = (q0 + EDGE_TILE_RESIDUES).min(l);
        let tile_edges = (q1 - q0) * k;
        let (has_3d_tile, stride) = compute_edge_feature_tile(
            q0..q1,
            graph,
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
        let e_dst = &mut scratch.e[q0 * k * d..q1 * k * d];
        matmul_nt_packed_fused(
            &scratch.edge_tile[..tile_edges * stride],
            packed_w,
            member.edge_proj.bias,
            e_dst,
            tile_edges,
            GemmOutputMode::Overwrite,
            GemmEpilogue::None,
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

#[expect(
    clippy::too_many_arguments,
    reason = "Internal single-member forward pass updating either direct f32 outputs or f64 multi-member accumulators"
)]
fn forward_single_member(
    member: &PvvepMemberView<'_>,
    cfg: PvvepConfig,
    regime: PvvepModalityRegime,
    graph: &DualGraphTensors,
    rbf_inv_sigma: f32,
    accumulate_f64: bool,
    scratch: &mut PvvepScratch,
    h_out_f32: &mut [[f32; NUM_AA_CHANNELS]],
    j_out_f32: &mut [f32],
    indel_out_f32: &mut [[f32; 2]],
) {
    let l = graph.seq_len;
    let d = cfg.hidden_dim;
    let eps = cfg.ln_eps;

    embed_member_nodes_and_edges(member, cfg, regime, graph, rbf_inv_sigma, scratch);

    for layer in &member.layers {
        run_mpnn_layer(layer, cfg, graph, scratch);
    }

    // 4. Output node LayerNorm + zero-sum h_i + indel_logits
    for q in 0..l {
        layer_norm_in_place_eps(
            &mut scratch.h[q * d..(q + 1) * d],
            member.out_node_ln.weight,
            member.out_node_ln.bias,
            eps,
        );
    }
    scratch.h_raw_buf.resize(l * NUM_AA_CHANNELS, 0.0_f32);
    matmul_nt_packed_fused(
        &scratch.h[..l * d],
        member.head_h.as_packed(),
        member.head_h.bias,
        &mut scratch.h_raw_buf[..l * NUM_AA_CHANNELS],
        l,
        GemmOutputMode::Overwrite,
        GemmEpilogue::None,
    );
    let inv_20 = 1.0_f32 / 20.0_f32;
    for q in 0..l {
        let src = &scratch.h_raw_buf[q * NUM_AA_CHANNELS..(q + 1) * NUM_AA_CHANNELS];
        let mean: f32 = src.iter().sum::<f32>() * inv_20;
        if accumulate_f64 {
            let acc_off = q * NUM_AA_CHANNELS;
            for a in 0..NUM_AA_CHANNELS {
                scratch.h_acc[acc_off + a] += f64::from(src[a] - mean);
            }
        } else {
            for a in 0..NUM_AA_CHANNELS {
                h_out_f32[q][a] = src[a] - mean;
            }
        }
    }

    scratch.indel_raw_buf.resize(l * 2, 0.0_f32);
    matmul_nt_packed_fused(
        &scratch.h[..l * d],
        member.head_indel.as_packed(),
        member.head_indel.bias,
        &mut scratch.indel_raw_buf[..l * 2],
        l,
        GemmOutputMode::Overwrite,
        GemmEpilogue::None,
    );
    for q in 0..l {
        let d0 = scratch.indel_raw_buf[q * 2];
        let d1 = scratch.indel_raw_buf[q * 2 + 1];
        if accumulate_f64 {
            scratch.indel_acc[q * 2] += f64::from(d0);
            scratch.indel_acc[q * 2 + 1] += f64::from(d1);
        } else {
            indel_out_f32[q] = [d0, d1];
        }
    }

    eval_member_reciprocal_j_head(
        member,
        cfg,
        graph.k_neighbors,
        accumulate_f64,
        scratch,
        j_out_f32,
    );
}

pub(super) fn collect_canonical_reciprocal_pairs(
    graph: &DualGraphTensors,
    out: &mut Vec<(u32, u16, u32, u16)>,
) {
    out.clear();
    let l = graph.seq_len;
    let k = graph.k_neighbors;
    for i in 0..l {
        for s in 0..k {
            let global_e = i * k + s;
            if !graph.edge_mask[global_e] {
                continue;
            }
            let rev = graph.rev_edge_slot[global_e];
            if rev < 0 {
                continue;
            }
            let j = graph.nbr_idx[global_e] as usize;
            if i < j {
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "i, j < 2048 fit in u32; s, rev >= 0 and < 128 fit in u16"
                )]
                out.push((i as u32, s as u16, j as u32, rev as u16));
            }
        }
    }
}

/// Runs deterministic 1-pass `PVVEP01` multi-member inference from precomputed `base_node_feat`,
/// coordinates, and dual-graph tensors (useful for golden parity tests and shared core dispatch).
#[expect(
    clippy::too_many_arguments,
    reason = "Direct tensor-level entry point for exact Parity Gate 1 verification"
)]
pub fn infer_pvvep_from_precomputed_graph(
    weights: &PvvepWeightsView<'_>,
    seq_len: usize,
    regime: PvvepModalityRegime,
    base_node_feat: &[f32],
    coord_n_ca_c_o: Option<&[f32]>,
    clean_coord_mask: &[bool],
    graph: DualGraphTensors,
    scratch: &mut PvvepScratch,
) -> Result<PvvepPottsOutput, PvvepError> {
    if seq_len == 0 {
        return Err(PvvepError::EmptySequence);
    }
    if seq_len > MAX_VEP_SEQ_LEN {
        return Err(PvvepError::SequenceTooLong {
            len: seq_len,
            max: MAX_VEP_SEQ_LEN,
        });
    }
    let cfg = weights.config();
    if base_node_feat.len() != seq_len * super::types::VEP_BASE_NODE_DIM {
        return Err(PvvepError::FeatureShapeMismatch {
            field: "base_node_feat",
            actual: base_node_feat.len(),
            expected: seq_len * super::types::VEP_BASE_NODE_DIM,
        });
    }
    if graph.seq_len != seq_len || graph.k_neighbors != cfg.k_neighbors {
        return Err(PvvepError::InvalidDimensions(
            "dual graph shape does not match model config",
        ));
    }

    scratch.node_in.clear();
    scratch.node_in.resize(seq_len * VEP_NODE_IN_DIM, 0.0_f32);
    for q in 0..seq_len {
        let src = &base_node_feat
            [q * super::types::VEP_BASE_NODE_DIM..(q + 1) * super::types::VEP_BASE_NODE_DIM];
        let dst = &mut scratch.node_in[q * VEP_NODE_IN_DIM..q * VEP_NODE_IN_DIM + src.len()];
        dst.copy_from_slice(src);
    }
    compute_backbone_torsions_and_frames(
        seq_len,
        coord_n_ca_c_o,
        clean_coord_mask,
        &mut scratch.atoms5,
        &mut scratch.frames,
        &mut scratch.node_in,
    );

    run_members_over_prepared_inputs(weights, seq_len, regime, graph, scratch)
}

fn run_members_over_prepared_inputs(
    weights: &PvvepWeightsView<'_>,
    seq_len: usize,
    regime: PvvepModalityRegime,
    graph: DualGraphTensors,
    scratch: &mut PvvepScratch,
) -> Result<PvvepPottsOutput, PvvepError> {
    let cfg = weights.config();
    let k_nbr = cfg.k_neighbors;
    let num_members = weights.num_members();
    let rbf_inv_sigma = prepare_rbf_grid(cfg, &mut scratch.rbf_neg_mu_inv_sigma);
    collect_canonical_reciprocal_pairs(&graph, &mut scratch.recip_pairs);

    let mut h_i = vec![[0.0_f32; NUM_AA_CHANNELS]; seq_len];
    let mut j_ij = vec![0.0_f32; seq_len * k_nbr * 400];
    let mut indel_logits = vec![[0.0_f32; 2]; seq_len];

    let accumulate_f64 = num_members > 1;
    if accumulate_f64 {
        scratch.h_acc.clear();
        scratch.h_acc.resize(seq_len * NUM_AA_CHANNELS, 0.0_f64);
        scratch.j_acc.clear();
        scratch.j_acc.resize(seq_len * k_nbr * 400, 0.0_f64);
        scratch.indel_acc.clear();
        scratch.indel_acc.resize(seq_len * 2, 0.0_f64);
    }

    for m_idx in 0..num_members {
        let Some(member) = weights.member(m_idx) else {
            return Err(PvvepError::InvalidDimensions("missing member view"));
        };
        forward_single_member(
            member,
            cfg,
            regime,
            &graph,
            rbf_inv_sigma,
            accumulate_f64,
            scratch,
            &mut h_i,
            &mut j_ij,
            &mut indel_logits,
        );
    }

    if accumulate_f64 {
        let inv_m = 1.0_f64 / (num_members as f64);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "Averaged finite Potts parameters cast intentionally from f64 to f32 matching numpy_infer_pvvep"
        )]
        {
            for q in 0..seq_len {
                for a in 0..NUM_AA_CHANNELS {
                    h_i[q][a] = (scratch.h_acc[q * NUM_AA_CHANNELS + a] * inv_m) as f32;
                }
                indel_logits[q][0] = (scratch.indel_acc[q * 2] * inv_m) as f32;
                indel_logits[q][1] = (scratch.indel_acc[q * 2 + 1] * inv_m) as f32;
            }
            for (dst, &acc) in j_ij.iter_mut().zip(&scratch.j_acc) {
                *dst = (acc * inv_m) as f32;
            }
        }
    }

    scratch.release_oversized(seq_len);

    Ok(PvvepPottsOutput {
        seq_len,
        k_neighbors: k_nbr,
        regime,
        h_i,
        j_ij,
        indel_logits,
        graph,
    })
}

/// Runs deterministic single-protein 1-pass `PVVEP01` inference (`1 <= seq_len <= 2048`),
/// returning zero-sum `h_i`, reciprocal-symmetric `J_ij`, and native `indel_logits`.
pub fn infer_pvvep(
    weights: &PvvepWeightsView<'_>,
    input: &PvvepProteinInput<'_>,
    scratch: &mut PvvepScratch,
) -> Result<PvvepPottsOutput, PvvepError> {
    validate_protein_input(input)?;
    let l = input.seq_len;
    let cfg = weights.config();

    let has_3d_avail = input
        .struct_3d
        .is_some_and(|s| s.coord_mask.iter().any(|&m| m));
    let has_msa_avail = input.phylo_msa.is_some();
    let regime = resolve_pvvep_regime(has_3d_avail, has_msa_avail, input.regime_override);
    let use_3d = has_3d_avail && regime.uses_3d();

    // Sanitize coordinate mask against any non-finite input coordinates.
    scratch.clean_coord_mask.clear();
    scratch.clean_coord_mask.resize(l, false);
    scratch.ca_coords.clear();
    if use_3d && let Some(s3d) = input.struct_3d {
        scratch.ca_coords.resize(l, [0.0_f32; 3]);
        for i in 0..l {
            if !s3d.coord_mask[i] {
                continue;
            }
            let c12 = &s3d.coord_n_ca_c_o[i * 12..(i + 1) * 12];
            if c12.iter().all(|v| v.is_finite()) {
                scratch.clean_coord_mask[i] = true;
                scratch.ca_coords[i] = [c12[3], c12[4], c12[5]];
            }
        }
    }

    build_base_node_features_into(
        input,
        regime,
        &scratch.clean_coord_mask,
        &mut scratch.node_in,
    )?;
    let coord_opt = if use_3d {
        input.struct_3d.map(|s| s.coord_n_ca_c_o)
    } else {
        None
    };
    compute_backbone_torsions_and_frames(
        l,
        coord_opt,
        &scratch.clean_coord_mask,
        &mut scratch.atoms5,
        &mut scratch.frames,
        &mut scratch.node_in,
    );

    let graph_cfg = DualGraphConfig::for_k(cfg.k_neighbors, cfg.num_rbf, cfg.max_rel_pos);
    let ca_opt = if use_3d {
        Some(scratch.ca_coords.as_slice())
    } else {
        None
    };
    let apc_opt = if regime.uses_msa() {
        input.phylo_msa.and_then(|m| m.apc_mi)
    } else {
        None
    };
    let graph = build_dual_graph(
        l,
        input.crop_start,
        regime,
        ca_opt,
        &scratch.clean_coord_mask,
        apc_opt,
        graph_cfg,
    );

    run_members_over_prepared_inputs(weights, l, regime, graph, scratch)
}

/// Exact $O(L \cdot K)$ single-mutant Potts $\Delta E[i, a] = \ell(a \mid x_{\text{wt}}) - \ell(x_{\text{wt}}[i] \mid x_{\text{wt}})$
/// matching `export_pvvep.py::numpy_single_mutant_delta_e` bit-for-bit.
#[must_use]
pub fn score_single_mutant_delta_e(
    output: &PvvepPottsOutput,
    wt_aa_u8: &[u8],
) -> Vec<[f32; NUM_AA_CHANNELS]> {
    let l = output.seq_len;
    let k = output.k_neighbors;
    let mut delta_e = vec![[0.0_f32; NUM_AA_CHANNELS]; l];

    for i in 0..l {
        let wt_i = wt_aa_u8.get(i).copied().unwrap_or(20);
        if usize::from(wt_i) >= NUM_AA_CHANNELS {
            continue;
        }
        let mut cond = output.h_i[i];
        let row_e = i * k;
        for s in 0..k {
            if !output.graph.edge_mask[row_e + s] {
                continue;
            }
            let j = output.graph.nbr_idx[row_e + s] as usize;
            let wt_j = wt_aa_u8.get(j).copied().unwrap_or(20);
            if usize::from(wt_j) >= NUM_AA_CHANNELS {
                continue;
            }
            let wj = usize::from(wt_j);
            let j_base = (row_e + s) * 400;
            for (a, dst) in cond.iter_mut().enumerate() {
                *dst += output.j_ij[j_base + a * 20 + wj];
            }
        }
        let wt_val = cond[usize::from(wt_i)];
        for a in 0..NUM_AA_CHANNELS {
            delta_e[i][a] = cond[a] - wt_val;
        }
    }
    delta_e
}

/// Exact analytic multi-mutant Potts $\Delta E$ handling arbitrary `D1, D2, D3, D4, D5+`
/// mutations with exact reciprocal-edge epistatic pair corrections, matching
/// `export_pvvep.py::numpy_multi_mutant_delta_e`.
#[must_use]
pub fn score_multi_mutant_delta_e(
    output: &PvvepPottsOutput,
    wt_aa_u8: &[u8],
    single_delta_e: &[[f32; NUM_AA_CHANNELS]],
    mutations: &[(usize, u8)],
) -> f64 {
    if mutations.is_empty() {
        return 0.0;
    }
    // Deduplicate mutations by position (last-write-wins matching Python dict comprehension).
    let mut dedup: Vec<(usize, u8)> = Vec::with_capacity(mutations.len());
    for &(pos, aa) in mutations {
        if pos >= output.seq_len || usize::from(aa) >= NUM_AA_CHANNELS {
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

    let k = output.k_neighbors;
    let mut epistasis = 0.0_f64;
    for &(pos_i, m_i_u8) in &dedup {
        let w_i_u8 = wt_aa_u8.get(pos_i).copied().unwrap_or(20);
        if usize::from(w_i_u8) >= NUM_AA_CHANNELS {
            continue;
        }
        let w_i = usize::from(w_i_u8);
        let m_i = usize::from(m_i_u8);
        let row_e = pos_i * k;
        for s in 0..k {
            if !output.graph.edge_mask[row_e + s] {
                continue;
            }
            let pos_j = output.graph.nbr_idx[row_e + s] as usize;
            let Some(&(_, m_j_u8)) = dedup.iter().find(|&&(p, _)| p == pos_j) else {
                continue;
            };
            let w_j_u8 = wt_aa_u8.get(pos_j).copied().unwrap_or(20);
            if usize::from(w_j_u8) >= NUM_AA_CHANNELS {
                continue;
            }
            let w_j = usize::from(w_j_u8);
            let m_j = usize::from(m_j_u8);
            let j_base = (row_e + s) * 400;
            let d_ep = output.j_ij[j_base + m_i * 20 + m_j]
                - output.j_ij[j_base + m_i * 20 + w_j]
                - output.j_ij[j_base + w_i * 20 + m_j]
                + output.j_ij[j_base + w_i * 20 + w_j];
            epistasis += f64::from(d_ep);
        }
    }
    total + 0.5_f64 * epistasis
}

/// Overflow-free exact $\log \sigma(x) = -(\max(-x, 0) + \ln(1 + e^{-|x|}))$ in `f64`.
#[inline]
#[must_use]
pub fn log_sigmoid_f64(x: f64) -> f64 {
    if !x.is_finite() {
        return if x.is_sign_positive() { 0.0 } else { -60.0 };
    }
    let neg_x = -x;
    -(neg_x.max(0.0) + (-x.abs()).exp().ln_1p())
}

/// Computes the exact wild-type Potts site energy
/// `E_site(i) = h_i(wt_i) + sum_{j in N(i)} J_ij(wt_i, wt_j)` in `f64`.
/// Non-canonical wild-type bytes (`wt_aa_u8[i] >= 20`) and non-canonical neighbors
/// (`wt_aa_u8[j] >= 20`) contribute `0.0`.
#[inline]
fn wt_site_energy_f64(output: &PvvepPottsOutput, wt_aa_u8: &[u8], i: usize) -> f64 {
    if i >= output.seq_len {
        return 0.0;
    }
    let wt_i = wt_aa_u8.get(i).copied().unwrap_or(20);
    if usize::from(wt_i) >= NUM_AA_CHANNELS {
        return 0.0;
    }
    let wi = usize::from(wt_i);
    let mut e = f64::from(output.h_i[i][wi]);
    let k = output.k_neighbors;
    let row_e = i * k;
    for s in 0..k {
        if !output.graph.edge_mask[row_e + s] {
            continue;
        }
        let j = output.graph.nbr_idx[row_e + s] as usize;
        let wt_j = wt_aa_u8.get(j).copied().unwrap_or(20);
        if usize::from(wt_j) >= NUM_AA_CHANNELS {
            continue;
        }
        e += f64::from(output.j_ij[(row_e + s) * 400 + wi * 20 + usize::from(wt_j)]);
    }
    e
}

/// Native `PVVEP01` exact zero-sum-gauge 21-state Potts Hamiltonian indel scorer
/// (`INV-V12-RUST-POTTS-INDEL-1`, higher = fitter / more benign).
///
/// Runs in $O(\text{span\_len} \cdot k)$ time with zero heap allocation on deletion/insertion
/// paths and `f64` accumulation:
/// - Exact WT identity (`del_len == 0 && ins_len == 0`) -> `0.0`.
/// - Equal-length edit (`del_len == ins_len > 0`) -> exact analytic Potts `score_multi_mutant_delta_e`.
/// - Pure deletion `D = [del_start..del_end)` ->
///   `sum_{i in D} log_sigmoid(del_logit[i]) - (sum_{i in D} E_site(i) - 0.5 * sum_{i in D} sum_{j in N(i) & j in D} J_ij(wt_i, wt_j))`.
/// - Pure insertion of length `m >= 1` at `prefix` ->
///   `(log_sigmoid(ins_logit[left]) - E_junc) * (1 + 0.5 * (m - 1))`
///   where `left = prefix.saturating_sub(1).min(L - 1)`, `right = prefix.min(L - 1)`, and
///   `E_junc = 0.5 * (E_site(left) + E_site(right))`.
/// - Unequal-length delins -> sum of both terms cleanly.
#[must_use]
pub fn score_indel_edit(
    output: &PvvepPottsOutput,
    wt_aa_u8: &[u8],
    single_delta_e: &[[f32; NUM_AA_CHANNELS]],
    wt_ascii: &[u8],
    mut_ascii: &[u8],
) -> f64 {
    let l = output.seq_len;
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
        return score_multi_mutant_delta_e(output, wt_aa_u8, single_delta_e, &muts);
    }

    let mut score = 0.0_f64;
    if del_len > 0 {
        let del_s = del_start.min(l);
        let del_e = del_end.min(l);
        let k = output.k_neighbors;
        let mut del_ll = 0.0_f64;
        let mut site_e_sum = 0.0_f64;
        let mut internal_j_sum = 0.0_f64;
        for i in del_s..del_e {
            del_ll += log_sigmoid_f64(f64::from(output.indel_logits[i][0]));
            let wt_i = wt_aa_u8.get(i).copied().unwrap_or(20);
            if usize::from(wt_i) >= NUM_AA_CHANNELS {
                continue;
            }
            let wi = usize::from(wt_i);
            site_e_sum += f64::from(output.h_i[i][wi]);
            let row_e = i * k;
            for s in 0..k {
                if !output.graph.edge_mask[row_e + s] {
                    continue;
                }
                let j = output.graph.nbr_idx[row_e + s] as usize;
                let wt_j = wt_aa_u8.get(j).copied().unwrap_or(20);
                if usize::from(wt_j) >= NUM_AA_CHANNELS {
                    continue;
                }
                let j_val = f64::from(output.j_ij[(row_e + s) * 400 + wi * 20 + usize::from(wt_j)]);
                site_e_sum += j_val;
                if j >= del_s && j < del_e {
                    internal_j_sum += j_val;
                }
            }
        }
        score += del_ll - (site_e_sum - 0.5_f64 * internal_j_sum);
    }
    if ins_len > 0 {
        let left = prefix.saturating_sub(1).min(l - 1);
        let right = prefix.min(l - 1);
        let e_left = wt_site_energy_f64(output, wt_aa_u8, left);
        let e_right = if right == left {
            e_left
        } else {
            wt_site_energy_f64(output, wt_aa_u8, right)
        };
        let e_junc = f64::midpoint(e_left, e_right);
        let open_ll = log_sigmoid_f64(f64::from(output.indel_logits[left][1]));
        let mult = 1.0_f64 + 0.5_f64 * ((ins_len - 1) as f64);
        score += (open_ll - e_junc) * mult;
    }
    score
}
