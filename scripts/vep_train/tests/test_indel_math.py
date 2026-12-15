"""Unit & invariant tests for `indel_math.py` 3-way simplex SSOT and `RM-184` 3D H-bond indel head."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from vep_train.indel_math import (
    compute_indel_hmm_simplex_loss_torch,
    compute_unified_mdi_1site_indel_loss_torch,
    indel_transition_simplex_numpy,
    indel_transition_simplex_torch,
    project_m_simplex_targets_torch,
    score_tower_deletion_span_unified_mdi_numpy,
    score_tower_insertion_span_unified_mdi_numpy,
    score_unified_mdi_deletion_torch,
    score_unified_mdi_insertion_torch,
)
from vep_train.model_v2 import Struct3dTowerV3, Struct3dTowerV3Config


def test_simplex_conservation_and_no_positive_insertion_reward() -> None:
    cases = [
        [0.0, 0.0, 0.0, 0.0],
        [-2.5, 0.8, -3.1, -0.4],
        # Legacy PVVEP06 counterexample where `log(p_MI) - log(1 - p_MD)` turned positive
        [1.4, 0.2, -0.8, -1.2],
        [25.0, -30.0, -25.0, 30.0],
        [-50.0, 50.0, 50.0, -50.0],
        [float("nan"), float("inf"), float("-inf"), float("nan")],
        [-0.01, -0.5, -0.02, -0.5],
    ]
    t_raw = torch.tensor(cases, dtype=torch.float64)
    sx_t = indel_transition_simplex_torch(t_raw)
    for idx, raw in enumerate(cases):
        lmm, lmd, lmi, ldd, ldm, lii, lim = indel_transition_simplex_numpy(raw)
        assert abs(math.exp(lmm) + math.exp(lmd) + math.exp(lmi) - 1.0) < 1e-14
        assert abs(math.exp(ldd) + math.exp(ldm) - 1.0) < 1e-14
        assert abs(math.exp(lii) + math.exp(lim) - 1.0) < 1e-14
        assert abs(lmm - float(sx_t["log_p_mm"][idx].item())) < 1e-14
        assert abs(lmd - float(sx_t["log_p_md"][idx].item())) < 1e-14
        assert abs(lmi - float(sx_t["log_p_mi"][idx].item())) < 1e-14
        assert abs(ldd - float(sx_t["log_p_dd"][idx].item())) < 1e-14
        assert abs(ldm - float(sx_t["log_p_dm"][idx].item())) < 1e-14
        assert abs(lii - float(sx_t["log_p_ii"][idx].item())) < 1e-14
        assert abs(lim - float(sx_t["log_p_im"][idx].item())) < 1e-14
        if lmi < lmm:
            for ins_len in range(1, 6):
                trans_lo = (lmi - lmm) + (ins_len - 1) * lii + lim
                assert trans_lo < 0.0, f"Positive insertion reward {trans_lo} for {raw}"


def test_project_m_simplex_targets_preserves_valid_and_rescales_overflow() -> None:
    p_md = torch.tensor([0.10, 0.70, 0.90], dtype=torch.float32)
    p_mi = torch.tensor([0.20, 0.60, 0.30], dtype=torch.float32)
    q_mm, q_md, q_mi = project_m_simplex_targets_torch(p_md, p_mi, mm_floor=1e-3, open_floor=1e-3)
    assert torch.allclose(q_mm + q_md + q_mi, torch.ones_like(q_mm), atol=1e-6)
    assert bool((q_mm >= 1e-3 - 1e-7).all())
    # Site 0 is untouched
    assert abs(float(q_md[0]) - 0.10) < 1e-6
    assert abs(float(q_mi[0]) - 0.20) < 1e-6
    assert abs(float(q_mm[0]) - 0.70) < 1e-6
    # Site 1 preserves ratio 7:6 while hitting q_mm == 1e-3
    assert abs(float(q_md[1] / q_mi[1]) - (0.70 / 0.60)) < 1e-5
    assert abs(float(q_mm[1]) - 1e-3) < 1e-6


def test_simplex_hmm_loss_full_and_partial_marginal_validity() -> None:
    # 3 sites: [0] both md&mi valid, [1] only md valid (C-term), [2] only mi valid (N-term)
    logits = torch.zeros((1, 3, 4), dtype=torch.float32, requires_grad=True)
    raw = torch.tensor(
        [[[0.2, 0.5, 0.1, 0.4], [0.3, 0.0, 0.0, 0.0], [0.0, 0.0, 0.25, 0.0]]],
        dtype=torch.float32,
    )
    valid = torch.tensor([[15, 1, 4]], dtype=torch.long)
    base_ok = torch.ones((1, 3), dtype=torch.bool)

    mean_loss, loss_sum, cnt = compute_indel_hmm_simplex_loss_torch(
        indel_hmm_logits=logits,
        indel_hmm_raw=raw,
        indel_hmm_valid=valid,
        indel_base_ok=base_ok,
    )
    # 3 M-state sites + 1 dd + 1 ii = 5 valid terms
    assert abs(float(cnt.item()) - 5.0) < 1e-6
    assert torch.isfinite(mean_loss) and float(mean_loss.item()) > 0.0
    mean_loss.backward()
    assert logits.grad is not None and bool(torch.all(torch.isfinite(logits.grad)))

    # Verify exact stationary minimum at the true logits for site 0:
    # p_mm=0.7, p_md=0.2, p_mi=0.1 -> z_md=log(2/7), z_mi=log(1/7), z_dd=logit(0.5)=0, z_ii=logit(0.4)
    opt_logits = torch.tensor(
        [[[math.log(0.2 / 0.7), 0.0, math.log(0.1 / 0.7), math.log(0.4 / 0.6)]]],
        dtype=torch.float32,
        requires_grad=True,
    )
    opt_loss, _, _ = compute_indel_hmm_simplex_loss_torch(
        indel_hmm_logits=opt_logits,
        indel_hmm_raw=raw[:, :1, :],
        indel_hmm_valid=torch.tensor([[15]], dtype=torch.long),
        indel_base_ok=torch.ones((1, 1), dtype=torch.bool),
    )
    opt_loss.backward()
    assert opt_logits.grad is not None
    assert float(opt_logits.grad.abs().max().item()) < 1e-6


def test_unified_mdi_1site_loss_observability_masks_and_zero_c_junc() -> None:
    # Site 0: bit_md=1, bit_mi=0 -> MUST be excluded from del_mask (prevents q_MM bias!)
    # Site 1: bit_md=1, bit_mi=1, bit_ii=1, deep_v=False, wt_aa=20 (gap) -> MUST be included in ins_mask!
    logits = torch.tensor(
        [[[-1.5, 0.0, -2.0, -0.5], [-1.2, 0.1, -1.8, -0.3]]],
        dtype=torch.float32,
        requires_grad=True,
    )
    wt_cond = torch.randn((1, 2, 20), dtype=torch.float32)
    wt_aa = torch.tensor([[3, 20]], dtype=torch.long)
    hmm_raw = torch.tensor(
        [[[0.15, 0.4, 0.0, 0.3], [0.10, 0.4, 0.08, 0.25]]],
        dtype=torch.float32,
    )
    hmm_valid = torch.tensor([[1, 13]], dtype=torch.long)  # site0: bit_md only; site1: md+mi+ii
    deep_aa = torch.full((1, 2, 20), 1.0 / 20.0, dtype=torch.float32)
    base_ok = torch.ones((1, 2), dtype=torch.bool)
    deep_v = torch.tensor([[True, False]], dtype=torch.bool)

    loss, _dsum, dcnt, _isum, icnt = compute_unified_mdi_1site_indel_loss_torch(
        indel_hmm_logits=logits,
        wt_cond=wt_cond,
        wt_aa=wt_aa,
        indel_hmm_raw=hmm_raw,
        indel_hmm_valid=hmm_valid,
        deep_aa_raw=deep_aa,
        indel_base_ok=base_ok,
        deep_v=deep_v,
    )
    assert float(dcnt.item()) == 0.0, "bit_md & ~bit_mi site must be excluded from del_mask"
    assert float(icnt.item()) == 1.0, "ins_mask must not require deep_v or wt_valid when - c_junc is dropped"
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None and float(logits.grad[0, 0].abs().sum().item()) == 0.0


def test_torch_numpy_unified_mdi_span_parity_and_unit_scaling() -> None:
    rng = np.random.default_rng(707)
    seq_len, k = 16, 4
    cond = rng.normal(0.0, 1.5, size=(seq_len, 20)).astype(np.float32)
    j_ij = rng.normal(0.0, 0.3, size=(seq_len, k, 20, 20)).astype(np.float32)
    nbr_idx = np.clip(np.arange(seq_len)[:, None] + np.array([[-2, -1, 1, 2]]), 0, seq_len - 1).astype(np.int64)
    edge_mask = np.ones((seq_len, k), dtype=np.bool_)
    hmm = rng.normal(-1.0, 1.0, size=(seq_len, 4)).astype(np.float32)
    ins_aa_logits = rng.normal(0.0, 1.0, size=(seq_len, 20)).astype(np.float32)
    wt_aa = rng.integers(0, 20, size=(seq_len,), dtype=np.int64)
    sw = rng.uniform(0.2, 1.0, size=(seq_len,)).astype(np.float64)
    hop_w = rng.normal(0.0, 0.2, size=(seq_len, 20, 4)).astype(np.float32)
    hop_g = np.array([0.2, 0.3, 0.1, 0.4], dtype=np.float32)

    sigma = 2.75
    del_np = score_tower_deletion_span_unified_mdi_numpy(
        cond, j_ij, nbr_idx, edge_mask, hmm, sw, wt_aa, sigma, 4, 8,
        hopfield_w=hop_w, hopfield_gamma_eff=hop_g,
    )
    del_pt = float(
        score_unified_mdi_deletion_torch(
            torch.from_numpy(cond),
            torch.from_numpy(j_ij),
            torch.from_numpy(nbr_idx),
            torch.from_numpy(edge_mask),
            torch.from_numpy(hmm),
            torch.from_numpy(wt_aa),
            sigma,
            4,
            8,
            site_weights=torch.from_numpy(sw),
            hopfield_w=torch.from_numpy(hop_w),
            hopfield_gamma_eff=torch.from_numpy(hop_g),
        ).item()
    )
    assert abs(del_np - del_pt) < 1e-12

    ins_seq = np.array([0, 7, 14], dtype=np.int64)
    ins_np = score_tower_insertion_span_unified_mdi_numpy(hmm, ins_aa_logits, sw, sigma, 6, ins_seq)
    ins_pt = float(
        score_unified_mdi_insertion_torch(
            torch.from_numpy(hmm),
            torch.from_numpy(ins_aa_logits),
            sigma,
            6,
            ins_seq,
            site_weights=torch.from_numpy(sw),
        ).item()
    )
    assert abs(ins_np - ins_pt) < 1e-12

    # Uniform 1/sigma scaling: doubling sigma halves both deletion & insertion scores identically
    del_2x = score_tower_deletion_span_unified_mdi_numpy(
        cond, j_ij, nbr_idx, edge_mask, hmm, sw, wt_aa, sigma * 2.0, 4, 8,
        hopfield_w=hop_w, hopfield_gamma_eff=hop_g,
    )
    ins_2x = score_tower_insertion_span_unified_mdi_numpy(hmm, ins_aa_logits, sw, sigma * 2.0, 6, ins_seq)
    assert abs(del_np - 2.0 * del_2x) < 1e-12
    assert abs(ins_np - 2.0 * ins_2x) < 1e-12


def test_rm184_struct3d_v3_hbond_residual_monotonicity_and_grad() -> None:
    torch.manual_seed(42)
    cfg = Struct3dTowerV3Config(
        hidden_dim=16,
        msg_dim=32,
        ffn_dim=64,
        j_head_hidden=32,
        global_ctx_bottleneck=16,
        num_layers=1,
        k_neighbors=8,
        partner_k_neighbors=0,
        dropout=0.0,
    )
    model = Struct3dTowerV3(cfg).eval()
    assert model.indel_hb_weight_raw is not None
    w_init = F.softplus(model.indel_hb_weight_raw).detach()
    assert torch.allclose(w_init, torch.full((2,), 0.5), atol=1e-5)

    l_q = 12
    base_node = torch.zeros((1, l_q, 71), dtype=torch.float32)
    base_node[:, :, 34] = 1.0  # coord_mask
    # Site 2: buried H-bonded helix interior (cv=0.8, hb_don=0.6, hb_acc=0.4 -> hb_cv=0.4)
    base_node[0, 2, 55] = 0.8
    base_node[0, 2, 56] = 0.6
    base_node[0, 2, 57] = 0.4
    # Site 3: loop (cv=0.8, hb_don=0.0, hb_acc=0.0 -> hb_cv=0.0)
    base_node[0, 3, 55] = 0.8
    # Site 4: exposed (cv=0.0, hb_don=0.5, hb_acc=0.5 -> hb_cv=0.0)
    base_node[0, 4, 56] = 0.5
    base_node[0, 4, 57] = 0.5

    coords = torch.randn((1, l_q, 4, 3), dtype=torch.float32)
    nbr_idx = torch.arange(l_q).unsqueeze(1).repeat(1, 8).unsqueeze(0)
    for i in range(l_q):
        for s in range(8):
            nbr_idx[0, i, s] = (i + s + 1) % l_q
    batch = {
        "base_node_feat": base_node,
        "coord_n_ca_c_o": coords,
        "coord_mask": torch.ones((1, l_q), dtype=torch.bool),
        "torsion_pair_contig": torch.ones((1, l_q - 1), dtype=torch.bool),
        "query_mask": torch.ones((1, l_q), dtype=torch.bool),
        "partner_mask": torch.zeros((1, l_q), dtype=torch.bool),
        "query_lengths": torch.tensor([l_q], dtype=torch.long),
        "nbr_idx": nbr_idx,
        "edge_mask": torch.ones((1, l_q, 8), dtype=torch.bool),
        "has_3d_edge": torch.ones((1, l_q, 8), dtype=torch.bool),
        "rev_edge_slot": torch.full((1, l_q, 8), -1, dtype=torch.long),
        "same_chain": torch.ones((1, l_q, 8), dtype=torch.bool),
    }

    with torch.no_grad():
        model.indel_hb_weight_raw.fill_(-50.0)  # softplus ~= 0
        out0 = model(batch, return_aux=False).indel_hmm_logits.clone()
        model.indel_hb_weight_raw.copy_(torch.tensor([math.log(math.expm1(1.5)), math.log(math.expm1(2.25))]))
    out1 = model(batch, return_aux=False).indel_hmm_logits

    hb_cv_2 = 0.5 * (0.6 + 0.4) * 0.8
    assert abs(float((out0[0, 2, 0] - out1[0, 2, 0]).item()) - 1.5 * hb_cv_2) < 1e-5
    assert abs(float((out0[0, 2, 2] - out1[0, 2, 2]).item()) - 2.25 * hb_cv_2) < 1e-5
    assert float((out0[0, 2, 1] - out1[0, 2, 1]).abs().item()) == 0.0
    assert float((out0[0, 2, 3] - out1[0, 2, 3]).abs().item()) == 0.0
    # Loop (site 3) & exposed (site 4): exact zero shift
    assert torch.equal(out0[0, 3], out1[0, 3])
    assert torch.equal(out0[0, 4], out1[0, 4])

    # Gradient flows cleanly to indel_hb_weight_raw
    out1.sum().backward()
    assert model.indel_hb_weight_raw.grad is not None
    assert bool(torch.all(torch.isfinite(model.indel_hb_weight_raw.grad)))
    assert float(model.indel_hb_weight_raw.grad.abs().sum().item()) > 0.0


def test_wave25_bounded_ins_emit_homogeneous_nats_and_beta1_scale_invariance() -> None:
    from vep_train.indel_math import (
        fused_sigma_cal_ref_nats_numpy,
        score_fused_indel_edit_unified_mdi_numpy,
        score_tower_insertion_span_unified_mdi_nats_numpy,
    )

    seq_len, k = 20, 4
    rng = np.random.default_rng(2505)
    wt = rng.integers(0, 20, size=(seq_len,), dtype=np.int64)
    wt[8:12] = 0  # degenerate homopolymer repeat `AAAA`

    # 1. Fix #1: Sharp constrained ins_aa_logits [0, -10, ..., -10] bounded strictly <= ln(20).
    hmm_zero = np.zeros((seq_len, 4), dtype=np.float32)
    sharp_ins = np.full((seq_len, 20), -10.0, dtype=np.float32)
    sharp_ins[:, 0] = 0.0
    sw_ones = np.ones(seq_len, dtype=np.float64)
    lmm, _md, lmi, _dd, _dm, _ii, lim = indel_transition_simplex_numpy([0.0, 0.0, 0.0, 0.0])
    trans_1 = (lmi - lmm) + lim
    got_sharp = score_tower_insertion_span_unified_mdi_nats_numpy(
        hmm_zero, sharp_ins, sw_ones, 10, np.array([0], dtype=np.int64)
    )
    emit_sharp = got_sharp - trans_1
    ln20 = math.log(20.0)
    assert emit_sharp <= ln20 + 1e-12 and emit_sharp > ln20 - 1e-3

    # 2. Fix #2 + Fix #3: Mismatched sigma_3d/T_3d != sigma_evo/T_evo + beta=1.0 nat^-1 scale invariance.
    nbr_idx = np.clip(np.arange(seq_len)[:, None] + np.array([[-2, -1, 1, 2]]), 0, seq_len - 1).astype(np.int64)
    edge_mask = np.ones((seq_len, k), dtype=np.bool_)
    t3d = {
        "h_i": rng.normal(0.0, 1.0, size=(seq_len, 20)).astype(np.float32),
        "cond_logits": rng.normal(0.0, 1.5, size=(seq_len, 20)).astype(np.float32),
        "j_ij": rng.normal(0.0, 0.2, size=(seq_len, k, 20, 20)).astype(np.float32),
        "nbr_idx": nbr_idx,
        "edge_mask": edge_mask,
        "indel_hmm_logits": rng.normal(-1.0, 0.8, size=(seq_len, 4)).astype(np.float32),
        "ins_aa_logits": rng.normal(0.0, 1.0, size=(seq_len, 20)).astype(np.float32),
    }
    tevo = {
        "h_i": rng.normal(0.0, 1.0, size=(seq_len, 20)).astype(np.float32),
        "cond_logits": rng.normal(0.0, 1.5, size=(seq_len, 20)).astype(np.float32),
        "j_ij": rng.normal(0.0, 0.2, size=(seq_len, k, 20, 20)).astype(np.float32),
        "nbr_idx": nbr_idx,
        "edge_mask": edge_mask,
        "indel_hmm_logits": rng.normal(-1.0, 0.8, size=(seq_len, 4)).astype(np.float32),
        "ins_aa_logits": rng.normal(0.0, 1.0, size=(seq_len, 20)).astype(np.float32),
    }
    alpha_3d = np.full(seq_len, 0.45, dtype=np.float32)
    beta_evo = np.full(seq_len, 0.55, dtype=np.float32)
    fused_base = {
        "fused_single_de": np.zeros((seq_len, 20), dtype=np.float32),
        "alpha_3d": alpha_3d,
        "beta_evo": beta_evo,
        "sigma_3d": 4.0,
        "sigma_evo": 0.6,
        "s3d_potts_temp": 1.3,
        "evo_potts_temp": 2.25,
    }
    fused_pert = dict(fused_base)
    fused_pert["fused_single_de"] = np.full((seq_len, 20), 9.5, dtype=np.float32)
    s_clean = score_fused_indel_edit_unified_mdi_numpy(
        wt_aa=wt, del_start=5, del_end=6, ins_aa=np.zeros(0, dtype=np.int64),
        fused=fused_base, s3d_out=t3d, evo_out=tevo, indel_reg_beta=0.5, indel_reg_half_win=2,
    )
    s_pert = score_fused_indel_edit_unified_mdi_numpy(
        wt_aa=wt, del_start=5, del_end=6, ins_aa=np.zeros(0, dtype=np.int64),
        fused=fused_pert, s3d_out=t3d, evo_out=tevo, indel_reg_beta=0.5, indel_reg_half_win=2,
    )
    assert abs(s_clean - s_pert) < 1e-12

    # Scaling sigma_3d and sigma_evo by 3.0x + changing legacy header beta preserves physical free energy!
    fused_3x = dict(fused_base)
    fused_3x["sigma_3d"] = 12.0
    fused_3x["sigma_evo"] = 1.8
    s_3x = score_fused_indel_edit_unified_mdi_numpy(
        wt_aa=wt, del_start=5, del_end=6, ins_aa=np.zeros(0, dtype=np.int64),
        fused=fused_3x, s3d_out=t3d, evo_out=tevo, indel_reg_beta=3.5, indel_reg_half_win=2,
    )
    sig1 = fused_sigma_cal_ref_nats_numpy(fused_base)
    sig3 = fused_sigma_cal_ref_nats_numpy(fused_3x)
    assert abs(sig3 - 3.0 * sig1) < 1e-12
    assert abs(s_clean * sig1 - s_3x * sig3) < 1e-12


def test_wave26_durbin_forward_log_sum_exp_invariants_and_torch_parity() -> None:
    from vep_train.indel_math import (
        durbin_forward_log_sum_exp_numpy,
        fused_sigma_cal_ref_nats_numpy,
        score_fused_indel_edit_unified_mdi_numpy,
        score_indel_edit_unified_mdi_numpy,
    )
    from vep_train.model_v2 import score_unified_mdi_edit_span

    # 0. Edge cases matching Rust `RegisterShiftWindow::marginalize_f64`.
    assert durbin_forward_log_sum_exp_numpy([]) == 0.0
    assert durbin_forward_log_sum_exp_numpy([-7.125]) == -7.125
    assert math.isnan(durbin_forward_log_sum_exp_numpy([-2.0, float("nan"), -3.0]))
    assert durbin_forward_log_sum_exp_numpy([float("-inf"), float("-inf")]) == float("-inf")
    assert durbin_forward_log_sum_exp_numpy([-5.0, float("inf"), -1.0]) == float("inf")
    assert math.isnan(durbin_forward_log_sum_exp_numpy([float("inf"), float("nan")]))

    # Distinct 40-aa non-repeat sequence: adjacent shifts incur >= 25 nats substitution cost.
    seq_len, k = 40, 2
    wt = np.arange(seq_len, dtype=np.int64) % 20
    nbr_idx = np.zeros((seq_len, k), dtype=np.int64)
    edge_mask = np.zeros((seq_len, k), dtype=np.bool_)
    j_ij = np.zeros((seq_len, k, 20, 20), dtype=np.float32)
    hmm = np.tile(np.array([-2.0, -0.5, -2.5, -0.8], dtype=np.float32), (seq_len, 1))
    ins_l = np.zeros((seq_len, 20), dtype=np.float32)

    def _make_tower(seq: np.ndarray) -> dict[str, np.ndarray]:
        h = np.full((seq_len, 20), -25.0, dtype=np.float32)
        h[np.arange(seq_len), seq] = 0.0
        return {
            "h_i": h,
            "cond_logits": h.copy(),
            "j_ij": j_ij,
            "nbr_idx": nbr_idx,
            "edge_mask": edge_mask,
            "indel_hmm_logits": hmm,
            "ins_aa_logits": ins_l,
        }

    t3d = _make_tower(wt)
    fused_base = {
        "fused_single_de": np.zeros((seq_len, 20), dtype=np.float32),
        "alpha_3d": np.ones(seq_len, dtype=np.float32),
        "beta_evo": np.zeros(seq_len, dtype=np.float32),
        "sigma_3d": 1.0,
        "sigma_evo": None,
        "s3d_potts_temp": 1.0,
        "evo_potts_temp": 1.0,
    }

    # 1. Search-radius invariance across half_window = 0, 3, 16 (NumPy & PyTorch parity).
    del_scores = [
        score_fused_indel_edit_unified_mdi_numpy(
            wt_aa=wt, del_start=20, del_end=21, ins_aa=np.zeros(0, dtype=np.int64),
            fused=fused_base, s3d_out=t3d, evo_out=None, indel_reg_half_win=hw,
        )
        for hw in (0, 3, 16)
    ]
    assert abs(del_scores[0] - del_scores[1]) < 1e-6
    assert abs(del_scores[0] - del_scores[2]) < 1e-6

    ins_arr = np.array([19], dtype=np.int64)
    ins_scores = [
        score_fused_indel_edit_unified_mdi_numpy(
            wt_aa=wt, del_start=10, del_end=10, ins_aa=ins_arr,
            fused=fused_base, s3d_out=t3d, evo_out=None, indel_reg_half_win=hw,
        )
        for hw in (0, 3, 16)
    ]
    assert abs(ins_scores[0] - ins_scores[1]) < 1e-6
    assert abs(ins_scores[0] - ins_scores[2]) < 1e-6

    # Verify PyTorch `score_unified_mdi_edit_span` matches NumPy identically at hw=0, 3, 16!
    for hw in (0, 3, 16):
        pt_del = float(
            score_unified_mdi_edit_span(
                wt_aa=torch.from_numpy(wt),
                del_start=20,
                del_end=21,
                ins_aa=np.zeros(0, dtype=np.int64),
                h_i=torch.from_numpy(t3d["h_i"]),
                j_ij=torch.from_numpy(j_ij),
                nbr_idx=torch.from_numpy(nbr_idx),
                edge_mask=torch.from_numpy(edge_mask),
                indel_hmm_logits=torch.from_numpy(hmm),
                ins_aa_logits=torch.from_numpy(ins_l),
                sigma=1.0,
                indel_reg_half_win=hw,
            ).item()
        )
        assert abs(pt_del - del_scores[0]) < 1e-6

    # 2. N/C-terminal boundary continuity (interior K=7 vs N-term K=4 -> zero ln(7/4) cliff).
    del_nterm_k4 = score_fused_indel_edit_unified_mdi_numpy(
        wt_aa=wt, del_start=0, del_end=1, ins_aa=np.zeros(0, dtype=np.int64),
        fused=fused_base, s3d_out=t3d, evo_out=None, indel_reg_half_win=3,
    )
    assert abs(del_scores[1] - del_nterm_k4) < 1e-6

    # 3. Exact combinatorial repeat multiplicity E_0 + ln(4) & 30-aa truncation deeply negative.
    rep_wt = wt.copy()
    rep_wt[16:20] = 1
    rep_wt[15] = 0
    rep_wt[20] = 2
    t3d_rep = _make_tower(rep_wt)
    e0_rep = score_fused_indel_edit_unified_mdi_numpy(
        wt_aa=rep_wt, del_start=16, del_end=17, ins_aa=np.zeros(0, dtype=np.int64),
        fused=fused_base, s3d_out=t3d_rep, evo_out=None, indel_reg_half_win=0,
    )
    lse_rep = score_fused_indel_edit_unified_mdi_numpy(
        wt_aa=rep_wt, del_start=16, del_end=17, ins_aa=np.zeros(0, dtype=np.int64),
        fused=fused_base, s3d_out=t3d_rep, evo_out=None, indel_reg_half_win=3,
    )
    assert abs(lse_rep - (e0_rep + math.log(4.0))) < 1e-6
    trunc30 = score_fused_indel_edit_unified_mdi_numpy(
        wt_aa=rep_wt, del_start=5, del_end=35, ins_aa=np.zeros(0, dtype=np.int64),
        fused=fused_base, s3d_out=t3d_rep, evo_out=None, indel_reg_half_win=3,
    )
    assert trunc30 < -50.0

    # 4. Cross-gene scale neutrality: score_z * sigma_cal_ref_eff == E_0 independent of sigma.
    e0_nonrep = del_scores[0]
    for sig in (0.5, 1.0, 3.5, 8.0):
        f_s = dict(fused_base)
        f_s["sigma_3d"] = sig
        z = score_fused_indel_edit_unified_mdi_numpy(
            wt_aa=wt, del_start=20, del_end=21, ins_aa=np.zeros(0, dtype=np.int64),
            fused=f_s, s3d_out=t3d, evo_out=None, indel_reg_half_win=3,
        )
        assert abs(z * fused_sigma_cal_ref_nats_numpy(f_s) - e0_nonrep) < 1e-6

    # 5. Exact 0.0000 equal-length substitution invariance across half_window.
    eq_ins = np.array([(int(wt[10]) + 3) % 20, (int(wt[11]) + 5) % 20], dtype=np.int64)
    s_eq_0 = score_indel_edit_unified_mdi_numpy(
        wt_aa=wt, del_start=10, del_end=12, ins_aa=eq_ins,
        h_i=t3d["h_i"], j_ij=j_ij, nbr_idx=nbr_idx, edge_mask=edge_mask,
        indel_hmm_logits=hmm, ins_aa_logits=ins_l, sigma=1.0, indel_reg_half_win=0,
    )
    s_eq_16 = score_indel_edit_unified_mdi_numpy(
        wt_aa=wt, del_start=10, del_end=12, ins_aa=eq_ins,
        h_i=t3d["h_i"], j_ij=j_ij, nbr_idx=nbr_idx, edge_mask=edge_mask,
        indel_hmm_logits=hmm, ins_aa_logits=ins_l, sigma=1.0, indel_reg_half_win=16,
    )
    assert s_eq_0 == s_eq_16

    # 6. Zero-evidence span abstains cleanly (`0.0`, zero phantom `+ln(K)` bonus).
    zero_sw = np.zeros(seq_len, dtype=np.float32)
    z_del_1t = score_indel_edit_unified_mdi_numpy(
        wt_aa=wt, del_start=10, del_end=12, ins_aa=np.zeros(0, dtype=np.int64),
        h_i=t3d["h_i"], j_ij=j_ij, nbr_idx=nbr_idx, edge_mask=edge_mask,
        indel_hmm_logits=hmm, ins_aa_logits=ins_l, sigma=1.0,
        site_weights=zero_sw, indel_reg_half_win=3,
    )
    z_ins_1t = score_indel_edit_unified_mdi_numpy(
        wt_aa=wt, del_start=10, del_end=10, ins_aa=ins_arr,
        h_i=t3d["h_i"], j_ij=j_ij, nbr_idx=nbr_idx, edge_mask=edge_mask,
        indel_hmm_logits=hmm, ins_aa_logits=ins_l, sigma=1.0,
        site_weights=zero_sw, indel_reg_half_win=3,
    )
    f_zero = dict(fused_base)
    f_zero["alpha_3d"] = zero_sw
    z_del_fused = score_fused_indel_edit_unified_mdi_numpy(
        wt_aa=wt, del_start=10, del_end=12, ins_aa=np.zeros(0, dtype=np.int64),
        fused=f_zero, s3d_out=t3d, evo_out=None, indel_reg_half_win=3,
    )
    z_ins_fused = score_fused_indel_edit_unified_mdi_numpy(
        wt_aa=wt, del_start=10, del_end=10, ins_aa=ins_arr,
        fused=f_zero, s3d_out=t3d, evo_out=None, indel_reg_half_win=3,
    )
    assert z_del_1t == 0.0 and z_ins_1t == 0.0 and z_del_fused == 0.0 and z_ins_fused == 0.0

    # 7. Partial-coverage domain boundary (half-modeled IDR `[0..20) = 0.0`, folded `[20..48) = 1.0`):
    #    unmodeled edits adjacent to folded domain abstain at exact `0.0`, and modeled boundary edits
    #    exclude unmodeled shifts across NumPy (single + fused) and PyTorch.
    wt_pc = wt.copy()
    wt_pc[17] = wt_pc[20]
    wt_pc[18] = wt_pc[20]
    t3d_pc = _make_tower(wt_pc)
    sw_pc = np.ones(seq_len, dtype=np.float32)
    sw_pc[:20] = 0.0
    f_pc = dict(fused_base)
    f_pc["alpha_3d"] = sw_pc
    for hw in (0, 3, 16):
        for ds, de in ((17, 18), (18, 19)):
            s1 = score_indel_edit_unified_mdi_numpy(
                wt_aa=wt_pc, del_start=ds, del_end=de, ins_aa=np.zeros(0, dtype=np.int64),
                h_i=t3d_pc["h_i"], j_ij=j_ij, nbr_idx=nbr_idx, edge_mask=edge_mask,
                indel_hmm_logits=hmm, ins_aa_logits=ins_l, sigma=1.0,
                site_weights=sw_pc, indel_reg_half_win=hw,
            )
            sf = score_fused_indel_edit_unified_mdi_numpy(
                wt_aa=wt_pc, del_start=ds, del_end=de, ins_aa=np.zeros(0, dtype=np.int64),
                fused=f_pc, s3d_out=t3d_pc, evo_out=None, indel_reg_half_win=hw,
            )
            sp = float(
                score_unified_mdi_edit_span(
                    wt_aa=torch.from_numpy(wt_pc), del_start=ds, del_end=de,
                    ins_aa=np.zeros(0, dtype=np.int64), h_i=torch.from_numpy(t3d_pc["h_i"]),
                    j_ij=torch.from_numpy(j_ij), nbr_idx=torch.from_numpy(nbr_idx),
                    edge_mask=torch.from_numpy(edge_mask), indel_hmm_logits=torch.from_numpy(hmm),
                    ins_aa_logits=torch.from_numpy(ins_l), sigma=1.0,
                    site_weights=torch.from_numpy(sw_pc), indel_reg_half_win=hw,
                ).item()
            )
            assert s1 == 0.0 and sf == 0.0 and sp == 0.0
        for pos in (18, 19):
            s1 = score_indel_edit_unified_mdi_numpy(
                wt_aa=wt_pc, del_start=pos, del_end=pos, ins_aa=ins_arr,
                h_i=t3d_pc["h_i"], j_ij=j_ij, nbr_idx=nbr_idx, edge_mask=edge_mask,
                indel_hmm_logits=hmm, ins_aa_logits=ins_l, sigma=1.0,
                site_weights=sw_pc, indel_reg_half_win=hw,
            )
            sf = score_fused_indel_edit_unified_mdi_numpy(
                wt_aa=wt_pc, del_start=pos, del_end=pos, ins_aa=ins_arr,
                fused=f_pc, s3d_out=t3d_pc, evo_out=None, indel_reg_half_win=hw,
            )
            sp = float(
                score_unified_mdi_edit_span(
                    wt_aa=torch.from_numpy(wt_pc), del_start=pos, del_end=pos,
                    ins_aa=ins_arr, h_i=torch.from_numpy(t3d_pc["h_i"]),
                    j_ij=torch.from_numpy(j_ij), nbr_idx=torch.from_numpy(nbr_idx),
                    edge_mask=torch.from_numpy(edge_mask), indel_hmm_logits=torch.from_numpy(hmm),
                    ins_aa_logits=torch.from_numpy(ins_l), sigma=1.0,
                    site_weights=torch.from_numpy(sw_pc), indel_reg_half_win=hw,
                ).item()
            )
            assert s1 == 0.0 and sf == 0.0 and sp == 0.0
        edge_del_1 = score_indel_edit_unified_mdi_numpy(
            wt_aa=wt_pc, del_start=20, del_end=21, ins_aa=np.zeros(0, dtype=np.int64),
            h_i=t3d_pc["h_i"], j_ij=j_ij, nbr_idx=nbr_idx, edge_mask=edge_mask,
            indel_hmm_logits=hmm, ins_aa_logits=ins_l, sigma=1.0,
            site_weights=sw_pc, indel_reg_half_win=hw,
        )
        edge_del_f = score_fused_indel_edit_unified_mdi_numpy(
            wt_aa=wt_pc, del_start=20, del_end=21, ins_aa=np.zeros(0, dtype=np.int64),
            fused=f_pc, s3d_out=t3d_pc, evo_out=None, indel_reg_half_win=hw,
        )
        edge_del_p = float(
            score_unified_mdi_edit_span(
                wt_aa=torch.from_numpy(wt_pc), del_start=20, del_end=21,
                ins_aa=np.zeros(0, dtype=np.int64), h_i=torch.from_numpy(t3d_pc["h_i"]),
                j_ij=torch.from_numpy(j_ij), nbr_idx=torch.from_numpy(nbr_idx),
                edge_mask=torch.from_numpy(edge_mask), indel_hmm_logits=torch.from_numpy(hmm),
                ins_aa_logits=torch.from_numpy(ins_l), sigma=1.0,
                site_weights=torch.from_numpy(sw_pc), indel_reg_half_win=hw,
            ).item()
        )
        assert edge_del_1 < -10.0 and abs(edge_del_1 - edge_del_f) < 1e-6 and abs(edge_del_1 - edge_del_p) < 1e-6
        edge_ins_f = score_fused_indel_edit_unified_mdi_numpy(
            wt_aa=wt_pc, del_start=20, del_end=20, ins_aa=ins_arr,
            fused=f_pc, s3d_out=t3d_pc, evo_out=None, indel_reg_half_win=hw,
        )
        edge_ins_p = float(
            score_unified_mdi_edit_span(
                wt_aa=torch.from_numpy(wt_pc), del_start=20, del_end=20,
                ins_aa=ins_arr, h_i=torch.from_numpy(t3d_pc["h_i"]),
                j_ij=torch.from_numpy(j_ij), nbr_idx=torch.from_numpy(nbr_idx),
                edge_mask=torch.from_numpy(edge_mask), indel_hmm_logits=torch.from_numpy(hmm),
                ins_aa_logits=torch.from_numpy(ins_l), sigma=1.0,
                site_weights=torch.from_numpy(sw_pc), indel_reg_half_win=hw,
            ).item()
        )
        assert edge_ins_f < -1.0 and abs(edge_ins_f - edge_ins_p) < 1e-6


def test_wave27_near_terminal_insertion_no_abstention_leak() -> None:
    from vep_train.indel_math import (
        score_fused_indel_edit_unified_mdi_numpy,
        score_indel_edit_unified_mdi_numpy,
    )
    from vep_train.model_v2 import score_unified_mdi_edit_span

    # Terminal repeat `M A A A K ... K` (M=10, A=0, K=8)
    wt = np.array([10, 0, 0, 0, 8, 1, 2, 3, 4, 5, 6, 7, 9, 11, 12, 13, 14, 15, 16, 17, 8], dtype=np.int64)
    seq_len, k = len(wt), 2
    h = np.full((seq_len, 20), -18.0, dtype=np.float32)
    h[np.arange(seq_len), wt] = 0.0
    j_ij = np.zeros((seq_len, k, 20, 20), dtype=np.float32)
    nbr_idx = np.zeros((seq_len, k), dtype=np.int64)
    edge_mask = np.zeros((seq_len, k), dtype=np.bool_)
    hmm = np.tile(np.array([-5.0, -1.5, -6.0, -1.2], dtype=np.float32), (seq_len, 1))
    ins_l = np.zeros((seq_len, 20), dtype=np.float32)
    t3d = {
        "h_i": h,
        "cond_logits": h.copy(),
        "j_ij": j_ij,
        "nbr_idx": nbr_idx,
        "edge_mask": edge_mask,
        "indel_hmm_logits": hmm,
        "ins_aa_logits": ins_l,
    }
    fused = {
        "fused_single_de": np.zeros((seq_len, 20), dtype=np.float32),
        "alpha_3d": np.ones(seq_len, dtype=np.float32),
        "beta_evo": np.zeros(seq_len, dtype=np.float32),
        "sigma_3d": 1.0,
        "sigma_evo": None,
        "s3d_potts_temp": 1.0,
        "evo_potts_temp": 1.0,
    }

    for hw in (1, 3, 16):
        # 1. Modeled terminal repeats extrude cleanly via semi-global N/C overhang (`p=0`/`p=L`)
        for pos, aa_ins in ((1, np.array([10], dtype=np.int64)), (seq_len - 1, np.array([8], dtype=np.int64))):
            s1 = score_indel_edit_unified_mdi_numpy(
                wt_aa=wt, del_start=pos, del_end=pos, ins_aa=aa_ins,
                h_i=h, j_ij=j_ij, nbr_idx=nbr_idx, edge_mask=edge_mask,
                indel_hmm_logits=hmm, ins_aa_logits=ins_l, sigma=1.0, indel_reg_half_win=hw,
            )
            sf = score_fused_indel_edit_unified_mdi_numpy(
                wt_aa=wt, del_start=pos, del_end=pos, ins_aa=aa_ins,
                fused=fused, s3d_out=t3d, evo_out=None, indel_reg_half_win=hw,
            )
            sp = float(
                score_unified_mdi_edit_span(
                    wt_aa=torch.from_numpy(wt), del_start=pos, del_end=pos, ins_aa=aa_ins,
                    h_i=torch.from_numpy(h), j_ij=torch.from_numpy(j_ij),
                    nbr_idx=torch.from_numpy(nbr_idx), edge_mask=torch.from_numpy(edge_mask),
                    indel_hmm_logits=torch.from_numpy(hmm), ins_aa_logits=torch.from_numpy(ins_l),
                    sigma=1.0, indel_reg_half_win=hw,
                ).item()
            )
            assert abs(s1) < 0.05 and abs(s1 - sf) < 1e-12 and abs(s1 - sp) < 1e-10
        # 2. Conserved non-repeat near-terminal insertion remains strongly penalized
        nonrep_ins = np.array([18], dtype=np.int64)
        s_nr = score_fused_indel_edit_unified_mdi_numpy(
            wt_aa=wt, del_start=1, del_end=1, ins_aa=nonrep_ins,
            fused=fused, s3d_out=t3d, evo_out=None, indel_reg_half_win=hw,
        )
        assert s_nr < -4.0
        # 3. Pure terminal insertions directly at 0 and L still abstain cleanly at 0.0
        for pos, aa_ins in ((0, np.array([10], dtype=np.int64)), (seq_len, np.array([8], dtype=np.int64))):
            assert score_fused_indel_edit_unified_mdi_numpy(
                wt_aa=wt, del_start=pos, del_end=pos, ins_aa=aa_ins,
                fused=fused, s3d_out=t3d, evo_out=None, indel_reg_half_win=hw,
            ) == 0.0
    # 4. Unmodeled N-terminal IDR guard: modeled insertion at ds0=2 cannot escape to unmodeled p=0
    sw_partial = np.ones(seq_len, dtype=np.float32)
    sw_partial[:2] = 0.0
    fused_partial = dict(fused, alpha_3d=sw_partial)
    s_esc = score_fused_indel_edit_unified_mdi_numpy(
        wt_aa=wt, del_start=2, del_end=2, ins_aa=np.array([0], dtype=np.int64),
        fused=fused_partial, s3d_out=t3d, evo_out=None, indel_reg_half_win=3,
    )
    assert s_esc < -2.0


def test_wave27_unified_delins_local_distant_and_boundary_parity() -> None:
    from vep_train.indel_math import (
        score_fused_indel_edit_unified_mdi_numpy,
        score_indel_edit_unified_mdi_numpy,
    )
    from vep_train.model_v2 import score_unified_mdi_edit_span

    seq_len, k = 260, 2
    wt = np.arange(seq_len, dtype=np.int64) % 20
    h = np.full((seq_len, 20), -20.0, dtype=np.float32)
    h[np.arange(seq_len), wt] = 0.0
    j_ij = np.zeros((seq_len, k, 20, 20), dtype=np.float32)
    nbr_idx = np.zeros((seq_len, k), dtype=np.int64)
    edge_mask = np.zeros((seq_len, k), dtype=np.bool_)
    hmm = np.tile(np.array([-4.5, -1.0, -5.0, -1.0], dtype=np.float32), (seq_len, 1))
    ins_l = np.zeros((seq_len, 20), dtype=np.float32)
    t3d = {
        "h_i": h, "cond_logits": h.copy(), "j_ij": j_ij, "nbr_idx": nbr_idx,
        "edge_mask": edge_mask, "indel_hmm_logits": hmm, "ins_aa_logits": ins_l,
    }
    fused = {
        "fused_single_de": np.zeros((seq_len, 20), dtype=np.float32),
        "alpha_3d": np.ones(seq_len, dtype=np.float32),
        "beta_evo": np.zeros(seq_len, dtype=np.float32),
        "sigma_3d": 1.0, "sigma_evo": None, "s3d_potts_temp": 1.0, "evo_potts_temp": 1.0,
    }

    # 1. Distant S65T:del238 (`ds0=64, de0=238, ins_len=173, net_del=1`) -> NumPy == PyTorch == del238 + S65T
    alt_64 = (int(wt[64]) + 5) % 20
    ins_s65t_del238 = np.concatenate([np.array([alt_64], dtype=np.int64), wt[65:237]], axis=0)
    got_np = score_fused_indel_edit_unified_mdi_numpy(
        wt_aa=wt, del_start=64, del_end=238, ins_aa=ins_s65t_del238,
        fused=fused, s3d_out=t3d, evo_out=None, indel_reg_half_win=3,
    )
    got_pt = float(
        score_unified_mdi_edit_span(
            wt_aa=torch.from_numpy(wt), del_start=64, del_end=238, ins_aa=ins_s65t_del238,
            h_i=torch.from_numpy(h), j_ij=torch.from_numpy(j_ij),
            nbr_idx=torch.from_numpy(nbr_idx), edge_mask=torch.from_numpy(edge_mask),
            indel_hmm_logits=torch.from_numpy(hmm), ins_aa_logits=torch.from_numpy(ins_l),
            sigma=1.0, indel_reg_half_win=3,
        ).item()
    )
    del238 = score_fused_indel_edit_unified_mdi_numpy(
        wt_aa=wt, del_start=237, del_end=238, ins_aa=np.zeros(0, dtype=np.int64),
        fused=fused, s3d_out=t3d, evo_out=None, indel_reg_half_win=3,
    )
    sub65 = float(h[64, alt_64] - h[64, wt[64]])
    assert abs(got_np - (del238 + sub65)) < 1e-6 and abs(got_np - got_pt) < 1e-10

    # 2. Partial-coverage folded S65T + unmodeled IDR del238 (`F=[0..225), U=[225..260), R=16`)
    #    and local S45T:del58 (`F=[0..50), U=[50..260), R=3`) never pull IDR gap into folded core.
    sw_dist = np.ones(seq_len, dtype=np.float32)
    sw_dist[225:] = 0.0
    f_dist = dict(fused)
    f_dist["alpha_3d"] = sw_dist
    got_pc_dist_np = score_fused_indel_edit_unified_mdi_numpy(
        wt_aa=wt, del_start=64, del_end=238, ins_aa=ins_s65t_del238,
        fused=f_dist, s3d_out=t3d, evo_out=None, indel_reg_half_win=16,
    )
    got_pc_dist_pt = float(
        score_unified_mdi_edit_span(
            wt_aa=torch.from_numpy(wt), del_start=64, del_end=238, ins_aa=ins_s65t_del238,
            h_i=torch.from_numpy(h), j_ij=torch.from_numpy(j_ij),
            nbr_idx=torch.from_numpy(nbr_idx), edge_mask=torch.from_numpy(edge_mask),
            indel_hmm_logits=torch.from_numpy(hmm), ins_aa_logits=torch.from_numpy(ins_l),
            sigma=1.0, site_weights=torch.from_numpy(sw_dist), indel_reg_half_win=16,
        ).item()
    )
    assert abs(got_pc_dist_np - sub65) < 1e-10 and abs(got_pc_dist_np - got_pc_dist_pt) < 1e-10

    sw_loc = np.ones(seq_len, dtype=np.float32)
    sw_loc[50:] = 0.0
    alt_45 = (int(wt[45]) + 3) % 20
    ins_s45t_del58 = np.concatenate([np.array([alt_45], dtype=np.int64), wt[46:58]], axis=0)
    sub45 = float(h[45, alt_45] - h[45, wt[45]])
    got_pc_loc = score_indel_edit_unified_mdi_numpy(
        wt_aa=wt, del_start=45, del_end=59, ins_aa=ins_s45t_del58,
        h_i=h, j_ij=j_ij, nbr_idx=nbr_idx, edge_mask=edge_mask,
        indel_hmm_logits=hmm, ins_aa_logits=ins_l, sigma=1.0,
        site_weights=sw_loc, indel_reg_half_win=3,
    )
    assert abs(got_pc_loc - sub45) < 1e-10


def test_wave27_exact_potts_j_and_hopfield_brute_force_hamiltonian_oracle() -> None:
    from vep_train.indel_math import (
        _numpy_tower_cond_and_single_de,
        durbin_forward_log_sum_exp_numpy,
        fused_sigma_cal_ref_nats_numpy,
        score_fused_indel_edit_unified_mdi_numpy,
        score_indel_edit_unified_mdi_numpy,
    )
    from vep_train.model_v2 import score_unified_mdi_edit_span

    seq_len, k, rank = 16, 4, 4
    rng = np.random.default_rng(2727)
    wt = np.array([(i * 3 + 1) % 20 for i in range(seq_len)], dtype=np.int64)
    offsets = [-2, -1, 1, 2]
    nbr_idx = np.zeros((seq_len, k), dtype=np.int64)
    edge_mask = np.zeros((seq_len, k), dtype=np.bool_)
    rev_slot = np.full((seq_len, k), -1, dtype=np.int64)
    for i in range(seq_len):
        for s, off in enumerate(offsets):
            j = i + off
            if 0 <= j < seq_len:
                nbr_idx[i, s] = j
                edge_mask[i, s] = True
                rev_slot[i, s] = { -2: 3, -1: 2, 1: 1, 2: 0 }[off]

    def _make_dyadic_tower(with_hop: bool) -> dict[str, Any]:
        h_i = np.zeros((seq_len, 20), dtype=np.float32)
        h_i[:, :19] = rng.integers(-8, 9, size=(seq_len, 19)).astype(np.float32) * np.float32(0.125)
        h_i[:, 19] = -h_i[:, :19].sum(axis=1)
        j_ij = np.zeros((seq_len, k, 20, 20), dtype=np.float32)
        for i in range(seq_len):
            for s in range(k):
                if not edge_mask[i, s]:
                    continue
                j = int(nbr_idx[i, s])
                if j <= i:
                    continue
                mat = np.zeros((20, 20), dtype=np.float32)
                mat[:19, :19] = rng.integers(-4, 5, size=(19, 19)).astype(np.float32) * np.float32(0.0625)
                mat[:19, 19] = -mat[:19, :19].sum(axis=1)
                mat[19, :] = -mat[:19, :].sum(axis=0)
                j_ij[i, s] = mat
                j_ij[j, int(rev_slot[i, s])] = mat.T
        hop_w = None
        hop_g = None
        if with_hop:
            hop_w = np.zeros((seq_len, 20, rank), dtype=np.float32)
            hop_w[:, :19, :] = rng.integers(-4, 5, size=(seq_len, 19, rank)).astype(np.float32) * np.float32(0.0625)
            hop_w[:, 19, :] = -hop_w[:, :19, :].sum(axis=1)
            hop_g = np.array([0.25, 0.5, 0.125, 0.375], dtype=np.float32)
        cond, _ = _numpy_tower_cond_and_single_de(
            h_i, j_ij, nbr_idx, edge_mask, wt, hopfield_w=hop_w, hopfield_gamma_eff=hop_g,
        )
        return {
            "h_i": h_i,
            "cond_logits": cond,
            "j_ij": j_ij,
            "nbr_idx": nbr_idx,
            "edge_mask": edge_mask,
            "indel_hmm_logits": np.tile(np.array([-1.8, -0.5, -2.1, -0.7], dtype=np.float32), (seq_len, 1)),
            "ins_aa_logits": np.zeros((seq_len, 20), dtype=np.float32),
            "hopfield_w": hop_w,
            "hopfield_gamma_eff": hop_g,
        }

    t3d = _make_dyadic_tower(with_hop=False)
    tevo = _make_dyadic_tower(with_hop=True)
    t3, te = 1.314, 2.255
    w3, we = 0.45, 0.55
    alpha_3d = np.full(seq_len, w3, dtype=np.float32)
    beta_evo = np.full(seq_len, we, dtype=np.float32)
    fused = {
        "fused_single_de": np.zeros((seq_len, 20), dtype=np.float32),
        "alpha_3d": alpha_3d,
        "beta_evo": beta_evo,
        "sigma_3d": 1.75,
        "sigma_evo": 2.40,
        "s3d_potts_temp": t3,
        "evo_potts_temp": te,
    }
    sig = fused_sigma_cal_ref_nats_numpy(fused)

    def _brute_tower_e(tower: dict[str, Any], temp: float, w_c: float, seq: np.ndarray, alive: list[bool]) -> float:
        e = 0.0
        for i in range(seq_len):
            if not alive[i]:
                continue
            ai = int(seq[i])
            e += w_c * float(tower["h_i"][i, ai])
            for s in range(k):
                if not edge_mask[i, s]:
                    continue
                j = int(nbr_idx[i, s])
                if j > i and alive[j]:
                    e += w_c * float(tower["j_ij"][i, s, ai, int(seq[j])])
        if tower["hopfield_w"] is not None:
            w64 = tower["hopfield_w"].astype(np.float64)
            g64 = tower["hopfield_gamma_eff"].astype(np.float64)
            for i in range(seq_len):
                if not alive[i]:
                    continue
                for j in range(i + 1, seq_len):
                    if alive[j]:
                        e += w_c * float(np.sum(g64 * w64[i, int(seq[i])] * w64[j, int(seq[j])]))
        return e / temp

    def _brute_del_hmm(tower: dict[str, Any], w_c: float, ds: int, de: int) -> float:
        if ds >= de:
            return 0.0
        tot = 0.0
        for i in range(ds, de):
            lmm, lmd, _mi, ldd, _dm, _ii, _im = indel_transition_simplex_numpy(tower["indel_hmm_logits"][i])
            tot += w_c * ((lmd - lmm) if i == ds else (ldd - lmm))
        if de < seq_len:
            lmm, _md, _mi, _dd, ldm, _ii, _im = indel_transition_simplex_numpy(tower["indel_hmm_logits"][de])
            tot += w_c * (ldm - lmm)
        return tot

    all_alive = [True] * seq_len
    e_wt = _brute_tower_e(t3d, t3, float(np.float32(w3)), wt, all_alive) + _brute_tower_e(
        tevo, te, float(np.float32(we)), wt, all_alive
    )

    def _brute_del_and_subs(ds: int, de: int, subs: list[tuple[int, int]]) -> float:
        seq = wt.copy()
        alive = [True] * seq_len
        for idx in range(ds, de):
            alive[idx] = False
        for p, a in subs:
            seq[p] = a
        e_mut = _brute_tower_e(t3d, t3, float(np.float32(w3)), seq, alive) + _brute_tower_e(
            tevo, te, float(np.float32(we)), seq, alive
        )
        hmm_d = _brute_del_hmm(t3d, float(np.float32(w3)), ds, de) + _brute_del_hmm(
            tevo, float(np.float32(we)), ds, de
        )
        return hmm_d + (e_mut - e_wt)

    # (a)+(b) Pure deletion with |delta| = 1, 2, 3 shifts matches exact O(L^2) brute-force LSE to < 1e-10
    ds0, de0 = 6, 8
    for hw in (1, 2, 3):
        got_nats = (
            score_fused_indel_edit_unified_mdi_numpy(
                wt_aa=wt, del_start=ds0, del_end=de0, ins_aa=np.zeros(0, dtype=np.int64),
                fused=fused, s3d_out=t3d, evo_out=tevo, indel_reg_half_win=hw,
            )
            * sig
        )
        cands = []
        for delta in range(-hw, hw + 1):
            subs = []
            if delta > 0:
                subs = [(ds0 + t, int(wt[de0 + t])) for t in range(delta)]
            elif delta < 0:
                k_sh = -delta
                subs = [(de0 - k_sh + t, int(wt[ds0 - k_sh + t])) for t in range(k_sh)]
            cands.append(_brute_del_and_subs(ds0 + delta, de0 + delta, subs))
        assert abs(got_nats - durbin_forward_log_sum_exp_numpy(cands)) < 1e-10

    # (c) Coupled sub@5 + del@7 (`del=3, ins=2`) matches brute-force < 1e-10 AND single-tower NumPy == PyTorch < 1e-10!
    alt_5 = (int(wt[5]) + 6) % 20
    ins_coupled = np.array([alt_5, int(wt[6])], dtype=np.int64)
    got_coupled_nats = (
        score_fused_indel_edit_unified_mdi_numpy(
            wt_aa=wt, del_start=5, del_end=8, ins_aa=ins_coupled,
            fused=fused, s3d_out=t3d, evo_out=tevo, indel_reg_half_win=0,
        )
        * sig
    )
    assert abs(got_coupled_nats - _brute_del_and_subs(7, 8, [(5, alt_5)])) < 1e-10

    # Single-tower Evo (with Hopfield + J_ij) NumPy vs PyTorch parity across hw=0 and hw=3
    for ds_c, de_c, ins_c in (
        (6, 8, np.zeros(0, dtype=np.int64)),
        (6, 6, np.array([2, 11], dtype=np.int64)),
        (5, 8, ins_coupled),
        (6, 7, np.array([(int(wt[6]) + 2) % 20, (int(wt[6]) + 7) % 20], dtype=np.int64)),
    ):
        for hw in (0, 3):
            v_np = score_indel_edit_unified_mdi_numpy(
                wt_aa=wt, del_start=ds_c, del_end=de_c, ins_aa=ins_c,
                h_i=tevo["h_i"], j_ij=tevo["j_ij"], nbr_idx=nbr_idx, edge_mask=edge_mask,
                indel_hmm_logits=tevo["indel_hmm_logits"], ins_aa_logits=tevo["ins_aa_logits"],
                sigma=2.40, site_weights=beta_evo, hopfield_w=tevo["hopfield_w"],
                hopfield_gamma_eff=tevo["hopfield_gamma_eff"], potts_temp=te, indel_reg_half_win=hw,
            )
            v_pt = float(
                score_unified_mdi_edit_span(
                    wt_aa=torch.from_numpy(wt), del_start=ds_c, del_end=de_c, ins_aa=ins_c,
                    h_i=torch.from_numpy(tevo["h_i"]), j_ij=torch.from_numpy(tevo["j_ij"]),
                    nbr_idx=torch.from_numpy(nbr_idx), edge_mask=torch.from_numpy(edge_mask),
                    indel_hmm_logits=torch.from_numpy(tevo["indel_hmm_logits"]),
                    ins_aa_logits=torch.from_numpy(tevo["ins_aa_logits"]),
                    sigma=2.40, site_weights=torch.from_numpy(beta_evo),
                    hopfield_w=torch.from_numpy(tevo["hopfield_w"]),
                    hopfield_gamma_eff=torch.from_numpy(tevo["hopfield_gamma_eff"]),
                    potts_temp=te, indel_reg_half_win=hw,
                ).item()
            )
            assert abs(v_np - v_pt) < 1e-10, f"NumPy vs PyTorch mismatch ({ds_c},{de_c},{ins_c},hw={hw}): {v_np} vs {v_pt}"
