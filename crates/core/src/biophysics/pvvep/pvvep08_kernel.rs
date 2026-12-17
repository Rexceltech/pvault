//! Pure-Safe-Rust `PVVEP08` (`v8.0`) Dual-Tower Forward Engine:
//! `Struct3dTowerV4` (Decoupled WT-Free Uniform Virtual-$C_\beta$ MJ Table 3 + DSSP/Gly Skips) and
//! `EvoTowerV6` (`4L d=160`, `238D` with pure-`LW-I-7` `#34` at `[209..229)`, 3-channel
//! `boltz_gate_fc2` `[b4, b16, #34]`, native optional `hopfield_rank == 0`, & optional
//! Hardcoded BLOSUM62 PCA-4 `U^T J U` `91D` Edge Summary)
//! (`pvault_core::biophysics::pvvep::pvvep08_kernel`, `INV-V80-S3D-WTFREE-PHYS-SKIP-3`,
//! `INV-V80-EVOV6-CLEAN-218D-PCA4-4`).

use super::features::{DualGraphTensors, dist_sq3, nan_to_num};
use super::format_v2::Pvvep07Struct3dConfig;
use super::kernel::collect_canonical_reciprocal_pairs;
use super::kernel_v2::{
    EVO_V8_OFF_GAUSS_DCA_SUMMARY, EVO_V8_OFF_POS, EvoMemberHeadCtx, IndelHeadViews, MpnnGraphSlice,
    MpnnLayerDims, Pvvep07Scratch, Pvvep07TowerOutput, TowerOutputBuffers,
    add_evo_v4_gauss_dca_skip, build_evo_v4_graph, build_evo_v4_skip_gate_inputs,
    compute_v4_active_tier_neff_prot, embed_evo_v4_member_nodes_and_edges,
    embed_s3d_member_nodes_and_edges, eval_evo_v4_hopfield_head, eval_evo_v4_low_rank_j_head,
    eval_evo_v4_site_fields_and_skips, eval_indel_heads, eval_s3d_dense_reciprocal_j_head,
    eval_s3d_site_fields, finalize_tower_ensemble, populate_evo_v5_gauss_dca_edge_stats_and_pairs,
    prepare_rbf_grid, prepare_s3d_inputs, reset_ensemble_accumulators, run_mpnn_layers,
    validate_evo_v4_inputs, validate_s3d_inputs, write_evo_v4_msa_site_row,
};
use super::pvvep08_format::{Pvvep08EvoConfig, Pvvep08WeightsView};
use super::pvvep08_fusion::{Pvvep08FusedOutput, fuse_pvvep08_towers};
use super::struct_physics::{
    HELIX_BASIS_KCAL, MJ_1BODY_R_MINUS_MU, MJ_2BODY_J_DC, POS_PHI_GLY_BASIS_KCAL,
    S3D_V4_SIN_15_DEG, SHEET_BASIS_KCAL,
};
use super::types::{
    NUM_AA_CHANNELS, NUM_PHYLO_SHELLS_V4, PVVEP07_EVO_GAUSS_DCA_EDGE_STATS_DIM,
    PVVEP07_STRUCT3D_BASE_NODE_DIM, PVVEP07_STRUCT3D_NODE_IN_DIM, PVVEP08_EVO_BLOSUM_PCA4_EDGE_DIM,
    PVVEP08_EVO_NODE_IN_DIM, Pvvep07ProteinInput, Pvvep08Struct3dPhysSkipWeights, PvvepError,
    PvvepModalityRegime,
};
use crate::epistasis::MIN_POTTS_EFFECTIVE_NEFF;

/// Squared virtual-$C_\beta$ distance cutoff (`8.0 Å * 8.0 Å = 64.0 Å^2`) for `Struct3dTowerV4` MJ contacts.
const S3D_V4_MJ_CB_CUTOFF_SQ_A2: f32 = 64.0_f32;
/// `EVO_V4_OFF_HAS_MSA_PROT` offset (`[116]`, identical in `238D` and `218D`).
const EVO_V8_OFF_HAS_MSA_PROT: usize = 116;

/// Precomputed strictly WT-free mutual `<= 8 Å` virtual-$C_\beta$ contact graph over query residues.
struct S3dV4MjContactGraph {
    deg_8a: Vec<u16>,
    /// Canonical unordered mutual pairs `(u < v, k_fwd, v, k_rev)` satisfying `A_ij == A_ji == 1`.
    mutual_pairs: Vec<(usize, usize, usize, usize)>,
}

fn build_s3d_v4_mj_contact_graph(
    l_q: usize,
    q_graph: &DualGraphTensors,
    q_cmask: &[bool],
    atoms5: &[[[f32; 3]; 5]],
) -> S3dV4MjContactGraph {
    let k_q = q_graph.k_neighbors;
    let mut deg_8a = vec![0u16; l_q];
    let mut mutual_pairs = Vec::new();
    for i in 0..l_q {
        if !q_cmask.get(i).copied().unwrap_or(false) {
            continue;
        }
        let cb_i = atoms5[i][4];
        if !cb_i.iter().all(|v| v.is_finite()) {
            continue;
        }
        let row_e = i * k_q;
        for s in 0..k_q {
            let e_fwd = row_e + s;
            if !q_graph.edge_mask[e_fwd] || !q_graph.has_3d_edge[e_fwd] {
                continue;
            }
            let rev = q_graph.rev_edge_slot[e_fwd];
            if rev < 0 {
                continue;
            }
            let j = q_graph.nbr_idx[e_fwd] as usize;
            if j <= i || j >= l_q || j.abs_diff(i) < 2 {
                continue;
            }
            if !q_cmask.get(j).copied().unwrap_or(false) {
                continue;
            }
            #[expect(clippy::cast_sign_loss, reason = "rev >= 0 checked immediately above")]
            let t = rev as usize;
            if t >= k_q {
                continue;
            }
            let e_rev = j * k_q + t;
            if !q_graph.edge_mask[e_rev] || !q_graph.has_3d_edge[e_rev] {
                continue;
            }
            let cb_j = atoms5[j][4];
            if !cb_j.iter().all(|v| v.is_finite()) {
                continue;
            }
            if dist_sq3(cb_i, cb_j) <= S3D_V4_MJ_CB_CUTOFF_SQ_A2 {
                deg_8a[i] = deg_8a[i].saturating_add(1);
                deg_8a[j] = deg_8a[j].saturating_add(1);
                mutual_pairs.push((i, s, j, t));
            }
        }
    }
    S3dV4MjContactGraph {
        deg_8a,
        mutual_pairs,
    }
}

/// Applies strictly WT-free decoupled 1-body (`h_i`) and 2-body (`J_ij`) MJ Table 3 + DSSP/Gly skips
/// for one `Struct3dTowerV4` member (`INV-V80-S3D-WTFREE-PHYS-SKIP-3`).
fn add_s3d_v4_phys_skips_for_member(
    l_q: usize,
    k_q: usize,
    phys: Pvvep08Struct3dPhysSkipWeights,
    mj_graph: &S3dV4MjContactGraph,
    accumulate_f64: bool,
    scratch: &mut Pvvep07Scratch,
    out: &mut TowerOutputBuffers,
) {
    // 1-body skips into h_i (already strictly zero-sum; zero skip on head_ins_aa!)
    for i in 0..l_q {
        if !scratch.q_cmask.get(i).copied().unwrap_or(false) {
            continue;
        }
        let row = &scratch.node_in
            [i * PVVEP07_STRUCT3D_NODE_IN_DIM..(i + 1) * PVVEP07_STRUCT3D_NODE_IN_DIM];
        let is_helix = row[1] > 0.5_f32;
        let is_sheet = row[2] > 0.5_f32;
        let sin_phi = row[PVVEP07_STRUCT3D_BASE_NODE_DIM];
        let valid_phi = row[PVVEP07_STRUCT3D_BASE_NODE_DIM + 6];
        let is_pos_phi = valid_phi > 0.5_f32 && sin_phi > S3D_V4_SIN_15_DEG;
        let deg_f = f32::from(mj_graph.deg_8a[i]);
        let mj_scale = phys.lambda_mj_h * deg_f;
        let h_scale = if is_helix { phys.lambda_helix } else { 0.0_f32 };
        let s_scale = if is_sheet { phys.lambda_sheet } else { 0.0_f32 };
        let g_scale = if is_pos_phi {
            phys.lambda_pos_phi
        } else {
            0.0_f32
        };
        if mj_scale == 0.0_f32 && h_scale == 0.0_f32 && s_scale == 0.0_f32 && g_scale == 0.0_f32 {
            continue;
        }
        if accumulate_f64 {
            let acc_off = i * NUM_AA_CHANNELS;
            for a in 0..NUM_AA_CHANNELS {
                let delta = mj_scale * MJ_1BODY_R_MINUS_MU[a]
                    + h_scale * HELIX_BASIS_KCAL[a]
                    + s_scale * SHEET_BASIS_KCAL[a]
                    + g_scale * POS_PHI_GLY_BASIS_KCAL[a];
                scratch.h_acc[acc_off + a] += f64::from(delta);
            }
        } else {
            let dst = &mut out.h_i[i];
            for a in 0..NUM_AA_CHANNELS {
                let delta = mj_scale * MJ_1BODY_R_MINUS_MU[a]
                    + h_scale * HELIX_BASIS_KCAL[a]
                    + s_scale * SHEET_BASIS_KCAL[a]
                    + g_scale * POS_PHI_GLY_BASIS_KCAL[a];
                dst[a] += delta;
            }
        }
    }

    // 2-body double-centered symmetric MJ skips into J_ij on mutual <= 8 Å pairs
    let lam_j = phys.lambda_mj_j;
    if lam_j == 0.0_f32 || mj_graph.mutual_pairs.is_empty() {
        return;
    }
    for &(u, k_fwd, v, k_rev) in &mj_graph.mutual_pairs {
        let off_fwd = (u * k_q + k_fwd) * 400;
        let off_rev = (v * k_q + k_rev) * 400;
        if accumulate_f64 {
            for a in 0..NUM_AA_CHANNELS {
                for b in 0..NUM_AA_CHANNELS {
                    let add = f64::from(lam_j * MJ_2BODY_J_DC[a][b]);
                    scratch.j_acc[off_fwd + a * NUM_AA_CHANNELS + b] += add;
                    scratch.j_acc[off_rev + b * NUM_AA_CHANNELS + a] += add;
                }
            }
        } else {
            for a in 0..NUM_AA_CHANNELS {
                for b in 0..NUM_AA_CHANNELS {
                    let add = lam_j * MJ_2BODY_J_DC[a][b];
                    out.j_ij[off_fwd + a * NUM_AA_CHANNELS + b] += add;
                    out.j_ij[off_rev + b * NUM_AA_CHANNELS + a] += add;
                }
            }
        }
    }
}

fn run_s3d_v4_members_over_prepared(
    weights: &Pvvep08WeightsView<'_>,
    cfg: Pvvep07Struct3dConfig,
    l_q: usize,
    total_nodes: usize,
    active_k: usize,
    q_graph: DualGraphTensors,
    scratch: &mut Pvvep07Scratch,
) -> Result<Pvvep07TowerOutput, PvvepError> {
    let k_q = cfg.k_neighbors;
    let rbf_inv_sigma = prepare_rbf_grid(
        cfg.num_rbf,
        cfg.rbf_d_min,
        cfg.rbf_d_max,
        &mut scratch.rbf_neg_mu_inv_sigma,
    );
    collect_canonical_reciprocal_pairs(&q_graph, &mut scratch.recip_pairs);
    let mj_graph = build_s3d_v4_mj_contact_graph(l_q, &q_graph, &scratch.q_cmask, &scratch.atoms5);

    let num_members = cfg.num_members;
    let accumulate_f64 = num_members > 1;
    let mut out = TowerOutputBuffers::new(l_q, k_q, 0);
    if accumulate_f64 {
        reset_ensemble_accumulators(l_q, k_q, scratch);
    }

    let dims = MpnnLayerDims {
        hidden_dim: cfg.hidden_dim,
        msg_dim: cfg.msg_dim,
        ffn_dim: cfg.ffn_dim,
        j_head_hidden: cfg.j_head_hidden,
        global_ctx_bottleneck: cfg.global_ctx_bottleneck,
        ln_eps: cfg.ln_eps,
    };

    for m_idx in 0..num_members {
        let Some(member) = weights.struct3d_member(m_idx) else {
            return Err(PvvepError::InvalidDimensions("missing s3d v4 member view"));
        };
        embed_s3d_member_nodes_and_edges(
            &member.core,
            cfg,
            l_q,
            total_nodes,
            active_k,
            rbf_inv_sigma,
            scratch,
        );

        let nbr_idx = core::mem::take(&mut scratch.s3d_nbr_idx);
        let edge_mask = core::mem::take(&mut scratch.s3d_edge_mask);
        let g_slice = MpnnGraphSlice {
            l_q,
            n_tot: total_nodes,
            k_tot: active_k,
            nbr_idx: &nbr_idx,
            edge_mask: &edge_mask,
        };
        run_mpnn_layers(&member.core.layers, dims, g_slice, false, scratch);
        scratch.s3d_nbr_idx = nbr_idx;
        scratch.s3d_edge_mask = edge_mask;

        eval_s3d_site_fields(
            &member.core,
            cfg,
            l_q,
            accumulate_f64,
            scratch,
            &mut out.h_i,
        );
        eval_indel_heads(
            l_q,
            cfg.hidden_dim,
            IndelHeadViews {
                head_indel_hmm: member.core.head_indel_hmm,
                head_ins_aa: member.core.head_ins_aa,
                s3d_hb_weights: Some(member.core.indel_hb_weights),
            },
            accumulate_f64,
            scratch,
            &mut out,
        );
        eval_s3d_dense_reciprocal_j_head(
            &member.core,
            dims,
            active_k,
            k_q,
            accumulate_f64,
            scratch,
            &mut out.j_ij,
        );
        add_s3d_v4_phys_skips_for_member(
            l_q,
            k_q,
            member.phys_skip_weights,
            &mj_graph,
            accumulate_f64,
            scratch,
            &mut out,
        );
    }

    Ok(finalize_tower_ensemble(
        l_q,
        k_q,
        num_members,
        q_graph,
        scratch,
        out,
    ))
}

/// Runs deterministic `PVVEP08` `Struct3dTowerV4` multi-member inference with strictly WT-free
/// decoupled MJ Table 3 + DSSP/Gly skips (`INV-V80-S3D-WTFREE-PHYS-SKIP-3`).
pub fn run_pvvep08_struct3d_forward(
    weights: &Pvvep08WeightsView<'_>,
    input: &Pvvep07ProteinInput<'_>,
    scratch: &mut Pvvep07Scratch,
) -> Result<Pvvep07TowerOutput, PvvepError> {
    let Some(cfg) = weights.config().struct3d else {
        return Err(PvvepError::TowerNotPresent("Struct3dTowerV4"));
    };
    validate_s3d_inputs(input)?;
    let (total_nodes, active_k, q_graph) = prepare_s3d_inputs(input, cfg, scratch);
    run_s3d_v4_members_over_prepared(
        weights,
        cfg,
        input.seq_len,
        total_nodes,
        active_k,
        q_graph,
        scratch,
    )
}

fn prepare_evo_v6_inputs(
    input: &Pvvep07ProteinInput<'_>,
    cfg: Pvvep08EvoConfig,
    scratch: &mut Pvvep07Scratch,
) -> DualGraphTensors {
    let l = input.seq_len;
    let k = cfg.k_neighbors;
    scratch.node_in.clear();
    scratch.node_in.resize(l * PVVEP08_EVO_NODE_IN_DIM, 0.0_f32);
    scratch.evo_gdca_pairs.clear();
    scratch.evo_gauss_dca_edge_stats.clear();
    scratch
        .evo_gauss_dca_edge_stats
        .resize(l * k * PVVEP07_EVO_GAUSS_DCA_EDGE_STATS_DIM, 0.0_f32);
    scratch.evo_blosum_pca4_edge.clear();
    if cfg.use_blosum_pca4_edge {
        scratch
            .evo_blosum_pca4_edge
            .resize(l * k * PVVEP08_EVO_BLOSUM_PCA4_EDGE_DIM, 0.0_f32);
    }

    let (apc_csr, gdca_csr, gdca_active) = if let Some(ref msa) = input.evo_msa {
        let neff_clean = nan_to_num(msa.tier_neff, 0.0, 1.0e4, 0.0).max(0.0);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "log1p(neff)/6 clamped to [0, 2] fits cleanly in f32"
        )]
        let tier_log1p_scaled = (f64::from(neff_clean).ln_1p() / 6.0).min(2.0) as f32;
        let shell_log_scaled: [f32; NUM_PHYLO_SHELLS_V4] = core::array::from_fn(|sh| {
            let v = nan_to_num(msa.shell_log1p_neff[sh], 0.0, 12.0, 0.0).max(0.0);
            (v / 6.0_f32).min(2.0_f32)
        });
        for i in 0..l {
            let row = &mut scratch.node_in
                [i * PVVEP08_EVO_NODE_IN_DIM..(i + 1) * PVVEP08_EVO_NODE_IN_DIM];
            row[EVO_V8_OFF_HAS_MSA_PROT] = 1.0_f32;
            if !msa.has_msa_col[i] {
                continue;
            }
            // PVVEP08 EvoTowerV6 is strictly WT-free (boltz_wt_gamma0 == 0.0, pure LW-I-7 #34 at [209..229))
            write_evo_v4_msa_site_row(
                row,
                i,
                msa,
                &shell_log_scaled,
                tier_log1p_scaled,
                20,
                0.0_f32,
            );
        }
        let active =
            msa.has_gauss_dca && neff_clean >= MIN_POTTS_EFFECTIVE_NEFF && msa.gauss_dca.is_some();
        (msa.apc_mi, msa.gauss_dca, active)
    } else {
        (None, None, false)
    };

    let (graph, gdca_summary) = build_evo_v4_graph(
        l,
        input.crop_start,
        k,
        apc_csr,
        gdca_csr,
        gdca_active,
        scratch,
    );

    if let Some(ref msa) = input.evo_msa {
        for (i, summary) in gdca_summary.iter().enumerate().take(l) {
            if !msa.has_msa_col[i] {
                continue;
            }
            let row = &mut scratch.node_in
                [i * PVVEP08_EVO_NODE_IN_DIM..(i + 1) * PVVEP08_EVO_NODE_IN_DIM];
            row[EVO_V8_OFF_GAUSS_DCA_SUMMARY..EVO_V8_OFF_GAUSS_DCA_SUMMARY + 3]
                .copy_from_slice(summary);
        }
        if gdca_active {
            populate_evo_v5_gauss_dca_edge_stats_and_pairs(
                input,
                msa,
                k,
                &graph,
                cfg.gauss_dca_skip.is_some(),
                cfg.use_blosum_pca4_edge,
                scratch,
            );
        }
    }

    // [232..238) 6 positional channels
    let denom = (input.orig_len.saturating_sub(1).max(1)) as f32;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "log1p(orig_len)/8 is strictly in [0, 3] and fits in f32"
    )]
    let log_len_feat = ((input.orig_len as f64).ln_1p() / 8.0) as f32;
    for i in 0..l {
        let row =
            &mut scratch.node_in[i * PVVEP08_EVO_NODE_IN_DIM..(i + 1) * PVVEP08_EVO_NODE_IN_DIM];
        let pos_orig = (input.crop_start + i) as f32;
        let dist_c = denom - pos_orig;
        row[EVO_V8_OFF_POS] = (-pos_orig / 10.0_f32).exp();
        row[EVO_V8_OFF_POS + 1] = (-pos_orig / 40.0_f32).exp();
        row[EVO_V8_OFF_POS + 2] = (-dist_c / 10.0_f32).exp();
        row[EVO_V8_OFF_POS + 3] = (-dist_c / 40.0_f32).exp();
        row[EVO_V8_OFF_POS + 4] = pos_orig / denom;
        row[EVO_V8_OFF_POS + 5] = log_len_feat;
    }
    graph
}

fn run_evo_v6_members_over_prepared(
    weights: &Pvvep08WeightsView<'_>,
    cfg: Pvvep08EvoConfig,
    graph: DualGraphTensors,
    scratch: &mut Pvvep07Scratch,
) -> Result<Pvvep07TowerOutput, PvvepError> {
    let core_cfg = cfg.as_core();
    let l = graph.seq_len;
    let k = graph.k_neighbors;
    let d = cfg.hidden_dim;
    collect_canonical_reciprocal_pairs(&graph, &mut scratch.recip_pairs);
    build_evo_v4_skip_gate_inputs(l, cfg.node_in_dim, scratch);

    let neff_prot = compute_v4_active_tier_neff_prot(l, cfg.node_in_dim, &scratch.node_in);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "James-Stein shrinkage factor s_j in [0, 1] intentionally stored in f32"
    )]
    let s_j: f32 = if neff_prot <= 0.0_f32 {
        0.0_f32
    } else {
        (f64::from(neff_prot) / (f64::from(neff_prot) + f64::from(cfg.js_shrink_k))) as f32
    };

    let num_members = cfg.num_members;
    let accumulate_f64 = num_members > 1;
    let total_hop_rank = cfg
        .hopfield_rank
        .map_or(0, |r| num_members * usize::from(r.get()));
    let mut out = TowerOutputBuffers::new(l, k, total_hop_rank);
    if accumulate_f64 {
        reset_ensemble_accumulators(l, k, scratch);
    }

    let dims = MpnnLayerDims {
        hidden_dim: cfg.hidden_dim,
        msg_dim: cfg.msg_dim,
        ffn_dim: cfg.ffn_dim,
        j_head_hidden: cfg.j_head_hidden,
        global_ctx_bottleneck: cfg.global_ctx_bottleneck,
        ln_eps: cfg.ln_eps,
    };
    let g_slice = MpnnGraphSlice {
        l_q: l,
        n_tot: l,
        k_tot: k,
        nbr_idx: &graph.nbr_idx,
        edge_mask: &graph.edge_mask,
    };

    for m_idx in 0..num_members {
        let Some(member) = weights.evo_member(m_idx) else {
            return Err(PvvepError::InvalidDimensions("missing evo v6 member view"));
        };
        let core_ref = member.as_core_ref();
        let head_ctx = EvoMemberHeadCtx {
            m_idx,
            num_members,
            seq_len: l,
            k,
            s_j,
            accumulate_f64,
        };
        embed_evo_v4_member_nodes_and_edges(
            &core_ref,
            core_cfg,
            cfg.use_blosum_pca4_edge,
            &graph,
            scratch,
        );
        run_mpnn_layers(&member.layers, dims, g_slice, s_j == 0.0_f32, scratch);
        eval_evo_v4_site_fields_and_skips(
            &core_ref,
            core_cfg,
            l,
            accumulate_f64,
            scratch,
            &mut out.h_i,
        );
        eval_evo_v4_low_rank_j_head(&core_ref, dims, head_ctx, scratch, &mut out.j_ij);
        add_evo_v4_gauss_dca_skip(&core_ref, core_cfg, head_ctx, scratch, &mut out.j_ij);
        if let (Some(hop_head), Some(hop_out)) = (member.hopfield_head, out.hopfield.as_mut()) {
            eval_evo_v4_hopfield_head(hop_head, d, head_ctx, scratch, hop_out);
        }
        eval_indel_heads(
            l,
            d,
            IndelHeadViews {
                head_indel_hmm: member.head_indel_hmm,
                head_ins_aa: member.head_ins_aa,
                s3d_hb_weights: None,
            },
            accumulate_f64,
            scratch,
            &mut out,
        );
    }

    Ok(finalize_tower_ensemble(
        l,
        k,
        num_members,
        graph,
        scratch,
        out,
    ))
}

/// Runs deterministic `PVVEP08` `EvoTowerV6` multi-member inference (`238D` node with pure-`LW-I-7`
/// `#34` at `[209..229)`, 3-channel `boltz_gate_fc2`, native `hopfield_rank == 0`, optional
/// hardcoded BLOSUM62 PCA-4 `91D` edge summary).
pub fn run_pvvep08_evo_forward(
    weights: &Pvvep08WeightsView<'_>,
    input: &Pvvep07ProteinInput<'_>,
    scratch: &mut Pvvep07Scratch,
) -> Result<Pvvep07TowerOutput, PvvepError> {
    let Some(cfg) = weights.config().evo else {
        return Err(PvvepError::TowerNotPresent("EvoTowerV6"));
    };
    validate_evo_v4_inputs(input)?;
    let graph = prepare_evo_v6_inputs(input, cfg, scratch);
    run_evo_v6_members_over_prepared(weights, cfg, graph, scratch)
}

/// High-level one-call `PVVEP08` dual-tower inference & 2-pass 0-parameter analytical Convex `LoP` fusion.
pub fn infer_pvvep08(
    weights: &Pvvep08WeightsView<'_>,
    input: &Pvvep07ProteinInput<'_>,
    wt_aa_u8: &[u8],
    scratch: &mut Pvvep07Scratch,
) -> Result<Pvvep08FusedOutput, PvvepError> {
    let cfg = weights.config();
    let has_3d_input = input
        .struct_3d
        .is_some_and(|s| s.coord_mask.iter().any(|&m| m));
    let has_msa_input = input
        .evo_msa
        .is_some_and(|m| m.tier_neff.is_finite() && m.tier_neff > 0.0_f32);

    let (want_3d, want_evo) = match input.regime_override {
        Some(PvvepModalityRegime::Struct3dOnly) => (cfg.has_struct3d(), false),
        Some(PvvepModalityRegime::MsaOnly) => (false, cfg.has_evo()),
        Some(PvvepModalityRegime::Dual3dMsa) => (cfg.has_struct3d(), cfg.has_evo()),
        None => (
            cfg.has_struct3d() && has_3d_input,
            cfg.has_evo() && has_msa_input,
        ),
    };
    if !want_3d && !want_evo {
        return Err(PvvepError::TowerNotPresent(
            "no active PVVEP08 tower available for requested regime/inputs",
        ));
    }

    let s3d_out = if want_3d {
        Some(run_pvvep08_struct3d_forward(weights, input, scratch)?)
    } else {
        None
    };
    let evo_out = if want_evo {
        Some(run_pvvep08_evo_forward(weights, input, scratch)?)
    } else {
        None
    };

    fuse_pvvep08_towers(s3d_out, evo_out, wt_aa_u8, input, cfg.fusion)
}
