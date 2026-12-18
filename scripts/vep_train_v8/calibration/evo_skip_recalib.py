# SPDX-License-Identifier: AGPL-3.0-or-later
"""Strictly unsupervised WT-conditioned Hop-OFF basis extraction, self-check & CLI for `EvoTowerV6`."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray

from ..constants import (
    EVO_V6_MODEL_ARCH,
    EVO_V8_OFF_BOLTZ_B4,
    EVO_V8_OFF_BOLTZ_B16,
    EVO_V8_OFF_CLADE_DEPTH,
    EVO_V8_OFF_CLADE_JUMP,
    EVO_V8_OFF_DH,
    EVO_V8_OFF_E_IND,
    EVO_V8_OFF_GAUSS_DCA_SUMMARY,
    EVO_V8_OFF_HAS_MSA_COL,
    EVO_V8_OFF_JSD,
    EVO_V8_OFF_SCALARS,
    EVO_V8_OFF_SHELL_NEFF,
    EVO_V8_OFF_SHELL_PRES,
    EVO_V8_OFF_TIER_NEFF,
    NUM_AA_CHANNELS,
    NUM_PHYLO_SHELLS_V4,
    AuxPresenceFlags,
    MsaDepthTier,
)
from ..data.batching import collate_evo_v6_padded
from ..data.evo_features import EvoV6SampleRecord, build_evo_v6_sample_numpy
from ..data.fold_override import load_fold_override
from ..data.shards import PvvshdCorpus, verify_gemme_ind_pure_lw7
from ..data.struct3d_features import DEFAULT_MODALITY_DROPOUT
from ..models.evo import EvoTowerV6, EvoV6Config
from ..models.evo_skips import (
    apply_sym_expm_gamma4_matvec,
    build_ctmc_pi_and_m,
    compute_active_tier_neff_padded,
    compute_yang_gamma4_rates_lut,
)
from ..training.losses import padded_lowrank_and_gdca_cond_logits
from ..training.optim import atomic_write_bytes
from .evo_skip_fold import (
    EVO_RECALIB_SCHEMA_VERSION,
    SITE_SKIP_NAMES,
    SKIP_IS_TANH,
    ExtractedEvoRecalibBases,
    RecalibParamMode,
    SkipGateParamMode,
    apply_evo_recalib_to_state_dict_and_cfg,
    compute_baseline_frozen_ref,
    sigmoid_f64,
    solve_single_gate_family,
)
from .option_a_bins import (
    DEFAULT_STRATIFIED_SEED,
    collect_stratified_val_indices,
    load_option_a_cell_weights,
    option_a_cell_index,
)
from .solver import _load_tower_from_checkpoint


def _site_skip_bases_and_logits(
    model: EvoTowerV6, nf32: torch.Tensor, rm: torch.Tensor, neff_col: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    has_col = nf32[..., EVO_V8_OFF_HAS_MSA_COL] > 0.5
    sh_pres = nf32[..., EVO_V8_OFF_SHELL_PRES : EVO_V8_OFF_SHELL_PRES + NUM_PHYLO_SHELLS_V4] > 0.5
    pair_pres = (sh_pres[..., :-1] & sh_pres[..., 1:]).to(torch.float32)
    pair_cnt = pair_pres.sum(dim=-1, keepdim=True).clamp_min(1.0)
    mean_jsd = (nf32[..., EVO_V8_OFF_JSD : EVO_V8_OFF_JSD + 4] * pair_pres).sum(dim=-1, keepdim=True) / pair_cnt
    mean_dh = (nf32[..., EVO_V8_OFF_DH : EVO_V8_OFF_DH + 4] * pair_pres).sum(dim=-1, keepdim=True) / pair_cnt
    gate_in = torch.cat((
        nf32[..., EVO_V8_OFF_SHELL_NEFF : EVO_V8_OFF_SHELL_NEFF + NUM_PHYLO_SHELLS_V4],
        nf32[..., EVO_V8_OFF_TIER_NEFF : EVO_V8_OFF_TIER_NEFF + 1],
        nf32[..., EVO_V8_OFF_SCALARS : EVO_V8_OFF_SCALARS + 1],
        nf32[..., EVO_V8_OFF_SCALARS + 2 : EVO_V8_OFF_SCALARS + 3],
        mean_jsd, mean_dh,
    ), dim=-1)

    lead = nf32.shape[:-1]
    shells_sq = nf32[..., : NUM_PHYLO_SHELLS_V4 * NUM_AA_CHANNELS].reshape(*lead, NUM_PHYLO_SHELLS_V4, NUM_AA_CHANNELS)
    shells = (shells_sq * shells_sq).clamp_min(0.0)
    sh_logits = model.pssm_shell_logits.to(torch.float32).view(*([1] * len(lead)), NUM_PHYLO_SHELLS_V4)
    masked_l = torch.where(sh_pres, sh_logits.expand(*lead, NUM_PHYLO_SHELLS_V4), torch.full((*lead, NUM_PHYLO_SHELLS_V4), -1.0e9, device=nf32.device))
    w_sh = F.softmax(masked_l, dim=-1) * sh_pres.to(torch.float32)
    w_sh = w_sh / w_sh.sum(dim=-1, keepdim=True).clamp_min(1.0e-8)
    p_bar = (shells * w_sh.unsqueeze(-1)).sum(dim=-2).clamp_min(0.0)
    p_sum = p_bar.sum(dim=-1, keepdim=True)
    p_norm = torch.where(p_sum > 1.0e-6, p_bar / p_sum.clamp_min(1.0e-6), torch.full_like(p_bar, 1.0 / float(NUM_AA_CHANNELS)))

    gap_f = nf32[..., EVO_V8_OFF_SCALARS + 2].clamp(0.0, 1.0)
    tau = model.ctmc_tau.to(torch.float32)
    t_i = (float(model.cfg.ctmc_k) / (neff_col.to(torch.float32) * (1.0 - gap_f) + float(model.cfg.ctmc_k))) * F.softplus(tau[0] + tau[1] * mean_jsd.squeeze(-1) + tau[2] * mean_dh.squeeze(-1))
    rates = compute_yang_gamma4_rates_lut(F.softplus(model.ctmc_alpha_raw.to(torch.float32)) + 0.1, model._yang_gamma4_lut)
    pi, m_mat = build_ctmc_pi_and_m(model.ctmc_pi_logits, model.ctmc_s_raw_sym, model._ctmc_offdiag_idx, model._ctmc_offdiag_mask)
    y_flat = apply_sym_expm_gamma4_matvec((p_norm * torch.rsqrt(pi)).reshape(-1, NUM_AA_CHANNELS), m_mat, t_i.reshape(-1), rates)
    p_smooth = (y_flat.reshape(*lead, NUM_AA_CHANNELS) * torch.sqrt(pi)).clamp_min(0.0)
    log_p = torch.log(p_smooth + float(model.cfg.pssm_skip_eps))

    def _cm(raw: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return (raw - raw.mean(dim=-1, keepdim=True)) * mask.unsqueeze(-1).to(torch.float32)

    c_j = nf32[..., EVO_V8_OFF_CLADE_JUMP : EVO_V8_OFF_CLADE_JUMP + 20]
    c_d = nf32[..., EVO_V8_OFF_CLADE_DEPTH : EVO_V8_OFF_CLADE_DEPTH + 20]
    b4 = nf32[..., EVO_V8_OFF_BOLTZ_B4 : EVO_V8_OFF_BOLTZ_B4 + 20]
    b16 = nf32[..., EVO_V8_OFF_BOLTZ_B16 : EVO_V8_OFF_BOLTZ_B16 + 20]
    e34 = nf32[..., EVO_V8_OFF_E_IND : EVO_V8_OFF_E_IND + 20]
    u_skips = torch.stack((
        _cm(log_p, rm & has_col & sh_pres.any(dim=-1)),
        _cm(c_j, rm & has_col & (c_j.abs().sum(dim=-1) > 1.0e-6)),
        _cm(c_d, rm & has_col & (c_d.abs().sum(dim=-1) > 1.0e-6)),
        _cm(b4, rm & has_col & (b4.abs().sum(dim=-1) > 1.0e-6)),
        _cm(b16, rm & has_col & (b16.abs().sum(dim=-1) > 1.0e-6)),
        _cm(e34, rm & has_col & (e34.abs().sum(dim=-1) > 1.0e-6)),
    ), dim=-2)
    z_orig = torch.cat((
        model.pssm_gate_fc2(F.gelu(model.pssm_gate_fc1(gate_in))),
        model.clade_gate_fc2(F.gelu(model.clade_gate_fc1(gate_in))),
        model.boltz_gate_fc2(F.gelu(model.boltz_gate_fc1(gate_in))),
    ), dim=-1)
    return u_skips, z_orig, gate_in


@torch.no_grad()
def extract_evo_wtcond_hopoff_bases(
    *,
    model: EvoTowerV6,
    device: torch.device,
    shards_dir: Path,
    fold_override_path: Path,
    val_fold: int = 1,
    max_val_samples: int | None = 3000,
    seed: int = DEFAULT_STRATIFIED_SEED,
    max_tokens: int = 16_384,
    max_batch_size: int = 32,
    homolog_k_sub: int = 8,
    gemme_ind_sidecar_dir: Path | None = None,
) -> ExtractedEvoRecalibBases:
    """Single forward pass extracting WT-conditioned Hop-OFF sufficient-statistic bases."""
    fo = load_fold_override(fold_override_path, expected_num_folds=None)
    cell_weights, _ = load_option_a_cell_weights(fold_override_path)
    val_indices, ht_scales, samp_diag = collect_stratified_val_indices(
        shards_dir, fo, val_fold, max_val_samples,
        required_aux_flag=int(AuxPresenceFlags.HAS_MSA), require_homologs=True, seed=seed,
    )
    eff_w = cell_weights * ht_scales
    model.eval()

    chunks_h: list[NDArray[np.float32]] = []
    chunks_jn: list[NDArray[np.float32]] = []
    chunks_jg_l: list[NDArray[np.float32]] = []
    chunks_jg_u: list[NDArray[np.float32]] = []
    chunks_u: list[NDArray[np.float32]] = []
    chunks_z: list[NDArray[np.float32]] = []
    chunks_q: list[NDArray[np.float32]] = []
    chunks_wi: list[NDArray[np.float64]] = []
    chunks_wu: list[NDArray[np.float64]] = []
    verify_samples: list[EvoV6SampleRecord] = []
    n_prot = n_hom_sites = 0

    with PvvshdCorpus(shards_dir, gemme_ind_sidecar_dir=gemme_ind_sidecar_dir) as corpus:
        verify_gemme_ind_pure_lw7(corpus)
        offsets: list[int] = []
        acc = 0
        for sh in corpus.shards:
            offsets.append(acc)
            acc += len(sh)
        b_smps: list[EvoV6SampleRecord] = []
        b_wi: list[float] = []
        cur_max = 0

        def _flush() -> None:
            nonlocal n_prot, n_hom_sites
            if not b_smps:
                return
            if not verify_samples:
                verify_samples.extend(b_smps[: min(4, len(b_smps))])
            e_dev: dict[str, Any] = {
                k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                for k, v in collate_evo_v6_padded(b_smps).items()
            }
            out = model(e_dev, materialize_dense_j=False)
            assert out.h_gnn is not None and out.j_u_dc is not None and out.j_c_p is not None
            nf32 = e_dev["node_feat"].to(torch.float32)
            rm = e_dev["res_mask"].to(torch.bool)
            neff_col, neff_prot = compute_active_tier_neff_padded(nf32, rm)
            u_sk, z_or, _ = _site_skip_bases_and_logits(model, nf32, rm, neff_col)

            wt_aa = e_dev["aa_u8"].long()
            wt_s1, wt_v1 = wt_aa.unsqueeze(1), ((wt_aa < NUM_AA_CHANNELS) & rm).unsqueeze(1)
            zero_h = torch.zeros_like(out.h_gnn)
            c_jn = padded_lowrank_and_gdca_cond_logits(
                zero_h, out.j_u_dc.float(), out.j_c_p.float(),
                e_dev["pair_b"], e_dev["pair_u"], e_dev["pair_v"], e_dev["pair_mask"], wt_s1, wt_v1,
            )[:, 0]
            if model.cfg.use_gauss_dca_skip and out.gdca_pair_scale_eff is not None and e_dev["gdca_u"].numel() > 0:
                zero_c = torch.zeros_like(out.j_c_p.float())
                c_jg_l = padded_lowrank_and_gdca_cond_logits(
                    zero_h, out.j_u_dc.float(), zero_c,
                    e_dev["pair_b"], e_dev["pair_u"], e_dev["pair_v"], e_dev["pair_mask"], wt_s1, wt_v1,
                    gdca_b=e_dev["gdca_b"], gdca_u=e_dev["gdca_u"], gdca_v=e_dev["gdca_v"],
                    gdca_j=e_dev["gdca_j"], gdca_pair_scale_eff=out.gdca_pair_scale_eff.float(),
                )[:, 0]
                act_g = (rm & (nf32[..., EVO_V8_OFF_HAS_MSA_COL] > 0.5) & (nf32[..., EVO_V8_OFF_GAUSS_DCA_SUMMARY] > 0.5)).to(torch.float32).reshape(-1)
                s_j_b = neff_prot / (neff_prot + float(model.cfg.js_shrink_k))
                sc_u = 0.5 * (act_g.index_select(0, e_dev["gdca_u"].long()) + act_g.index_select(0, e_dev["gdca_v"].long())) * s_j_b.index_select(0, e_dev["gdca_b"].long())
                c_jg_u = padded_lowrank_and_gdca_cond_logits(
                    zero_h, out.j_u_dc.float(), zero_c,
                    e_dev["pair_b"], e_dev["pair_u"], e_dev["pair_v"], e_dev["pair_mask"], wt_s1, wt_v1,
                    gdca_b=e_dev["gdca_b"], gdca_u=e_dev["gdca_u"], gdca_v=e_dev["gdca_v"],
                    gdca_j=e_dev["gdca_j"], gdca_pair_scale_eff=sc_u,
                )[:, 0]
            else:
                c_jg_l = c_jg_u = torch.zeros_like(zero_h)

            h_np = out.h_gnn.float().cpu().numpy()
            jn_np, jgl_np, jgu_np = c_jn.cpu().numpy(), c_jg_l.cpu().numpy(), c_jg_u.cpu().numpy()
            u_np, z_np = u_sk.cpu().numpy(), z_or.cpu().numpy()

            for b_i, smp in enumerate(b_smps):
                lq, wip = int(smp.seq_len), b_wi[b_i]
                h_vb = np.asarray(smp.homolog_valid, dtype=np.bool_)
                h_ab = np.asarray(smp.homolog_aa_u8[:, :lq], dtype=np.int64)
                slots = [
                    (hk, (h_ab[hk] >= 0) & (h_ab[hk] < NUM_AA_CHANNELS))
                    for hk in range(min(homolog_k_sub, len(h_vb)))
                    if bool(h_vb[hk]) and bool(np.any((h_ab[hk] >= 0) & (h_ab[hk] < NUM_AA_CHANNELS)))
                ]
                if not slots:
                    continue
                inv_kp = 1.0 / float(len(slots))
                counts = np.zeros((lq, NUM_AA_CHANNELS), dtype=np.float32)
                for hk, mk in slots:
                    pos = np.nonzero(mk)[0]
                    np.add.at(counts, (pos, h_ab[hk][pos]), 1.0)
                row_sum = counts.sum(axis=-1)
                valid_pos = row_sum > 0.0
                if not bool(np.any(valid_pos)):
                    continue
                n_prot += 1
                n_hom_sites += int(row_sum.sum())
                cnt_v = row_sum[valid_pos].astype(np.float64)
                chunks_h.append(h_np[b_i, :lq][valid_pos])
                chunks_jn.append(jn_np[b_i, :lq][valid_pos])
                chunks_jg_l.append(jgl_np[b_i, :lq][valid_pos])
                chunks_jg_u.append(jgu_np[b_i, :lq][valid_pos])
                chunks_u.append(u_np[b_i, :lq][valid_pos])
                chunks_z.append(z_np[b_i, :lq][valid_pos])
                chunks_q.append(counts[valid_pos] / row_sum[valid_pos, None])
                chunks_wi.append(cnt_v * (wip * inv_kp))
                chunks_wu.append(cnt_v * inv_kp)
            b_smps.clear()
            b_wi.clear()

        val_indices_sorted = sorted(
            val_indices,
            key=lambda sr: (int(corpus.shards[sr[0]].records[sr[1]]["seq_len"]), sr[0], sr[1]),
        )
        for s_i, r_i in val_indices_sorted:
            view = corpus[offsets[s_i] + r_i]
            neff = float(view.record["n_eff_tier_f16"][int(MsaDepthTier.FULL)])
            ci = int(option_a_cell_index(int(view.record["stratum"]), neff, int(view.record["seq_len"])))
            smp = build_evo_v6_sample_numpy(
                view, is_training=False, k_neighbors=model.cfg.k_neighbors, dropout_cfg=DEFAULT_MODALITY_DROPOUT,
                use_gauss_dca_skip=model.cfg.use_gauss_dca_skip, use_blosum_pca4_edge=model.cfg.use_blosum_pca4_edge,
                homolog_k_sub=homolog_k_sub,
            )
            eff_l = int(smp.seq_len)
            if b_smps and (len(b_smps) >= max_batch_size or (len(b_smps) + 1) * max(cur_max, eff_l) > max_tokens):
                _flush()
                cur_max = 0
            b_smps.append(smp)
            b_wi.append(float(eff_w[ci]))
            cur_max = max(cur_max, eff_l)
        _flush()

    if not chunks_h:
        raise RuntimeError(f"Zero valid WT-conditioned Evo recalibration sites in val_fold={val_fold}")
    skip_max = (
        float(model.cfg.pssm_skip_max_scale), float(model.cfg.clade_skip_max_scale),
        float(model.cfg.clade_skip_max_scale), float(model.cfg.boltz_skip_max_scale),
        float(model.cfg.boltz_skip_max_scale), float(model.cfg.boltz_skip_max_scale),
    )
    h_cat = np.concatenate(chunks_h, axis=0)
    return ExtractedEvoRecalibBases(
        h_gnn=h_cat, c_j_nn=np.concatenate(chunks_jn, axis=0),
        c_j_gdca_learned=np.concatenate(chunks_jg_l, axis=0), c_j_gdca_ungated=np.concatenate(chunks_jg_u, axis=0),
        u_skips=np.concatenate(chunks_u, axis=0), z_orig=np.concatenate(chunks_z, axis=0),
        q_targets=np.concatenate(chunks_q, axis=0), w_imp=np.concatenate(chunks_wi, axis=0),
        w_unw=np.concatenate(chunks_wu, axis=0), skip_max_scales=skip_max,
        gdca_max_scale=float(model.cfg.gauss_dca_skip_max_scale), use_gauss_dca_skip=bool(model.cfg.use_gauss_dca_skip),
        num_proteins=n_prot, num_positions=int(h_cat.shape[0]), num_homolog_sites=n_hom_sites,
        sampling_diagnostics=samp_diag, verify_samples=verify_samples,
    )


@torch.no_grad()
def _verify_folded_pytorch_parity(
    base_model: EvoTowerV6, recalib: dict[str, Any], samples: list[EvoV6SampleRecord], device: torch.device
) -> float:
    raw_sd = {k: v.detach().to(dtype=torch.float32, device="cpu").numpy() for k, v in base_model.state_dict().items()}
    folded_sd, folded_cfg, t_star = apply_evo_recalib_to_state_dict_and_cfg(raw_sd, base_model.cfg.to_dict(), recalib, drop_hopfield=True)
    f_model = EvoTowerV6(EvoV6Config.from_dict(folded_cfg)).to(device).eval()
    f_model.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in folded_sd.items()}, strict=True)

    eb: dict[str, Any] = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in collate_evo_v6_padded(samples).items()}
    o_base, o_fold = base_model(eb, materialize_dense_j=False), f_model(eb, materialize_dense_j=False)
    assert o_base.h_gnn is not None and o_base.j_u_dc is not None and o_base.j_c_p is not None
    assert o_fold.j_u_dc is not None and o_fold.j_c_p is not None

    rm, wt_aa = eb["res_mask"].to(torch.bool), eb["aa_u8"].long()
    wt_s1, wt_v1 = wt_aa.unsqueeze(1), ((wt_aa < NUM_AA_CHANNELS) & rm).unsqueeze(1)
    c_fold = padded_lowrank_and_gdca_cond_logits(
        o_fold.h_i.float(), o_fold.j_u_dc.float(), o_fold.j_c_p.float(),
        eb["pair_b"], eb["pair_u"], eb["pair_v"], eb["pair_mask"], wt_s1, wt_v1,
        gdca_b=eb["gdca_b"], gdca_u=eb["gdca_u"], gdca_v=eb["gdca_v"], gdca_j=eb["gdca_j"],
        gdca_pair_scale_eff=o_fold.gdca_pair_scale_eff,
    )[:, 0].cpu().numpy() / t_star

    nf32 = eb["node_feat"].to(torch.float32)
    neff_col, neff_prot = compute_active_tier_neff_padded(nf32, rm)
    u_sk, z_or, _ = _site_skip_bases_and_logits(base_model, nf32, rm, neff_col)
    sol = recalib["selected_solution"]
    pm, gm = RecalibParamMode(sol["param_mode"]), SkipGateParamMode(sol["gate_mode"])
    b_h, r_jn = float(sol["b_h"]), (float(sol["r_j_nn"]) if pm is RecalibParamMode.TWO_TEMP_SKIPS else 1.0)
    zero_h = torch.zeros_like(o_base.h_gnn)
    c_jn = padded_lowrank_and_gdca_cond_logits(
        zero_h, o_base.j_u_dc.float(), o_base.j_c_p.float(),
        eb["pair_b"], eb["pair_u"], eb["pair_v"], eb["pair_mask"], wt_s1, wt_v1,
    )[:, 0].cpu().numpy()
    if base_model.cfg.use_gauss_dca_skip and o_base.gdca_pair_scale_eff is not None and eb["gdca_u"].numel() > 0:
        zero_c = torch.zeros_like(o_base.j_c_p.float())
        if pm is RecalibParamMode.TWO_TEMP_SKIPS and gm is SkipGateParamMode.CONSTANT:
            act_g = (rm & (nf32[..., EVO_V8_OFF_HAS_MSA_COL] > 0.5) & (nf32[..., EVO_V8_OFF_GAUSS_DCA_SUMMARY] > 0.5)).to(torch.float32).reshape(-1)
            s_j_b = neff_prot / (neff_prot + float(base_model.cfg.js_shrink_k))
            sc_use = 0.5 * (act_g.index_select(0, eb["gdca_u"].long()) + act_g.index_select(0, eb["gdca_v"].long())) * s_j_b.index_select(0, eb["gdca_b"].long())
            g_mult = float(sol["gdca_effective_scale"])
        else:
            sc_use = o_base.gdca_pair_scale_eff.float()
            g_mult = float(sol["gdca_effective_scale"]) if pm is RecalibParamMode.TWO_TEMP_SKIPS else 1.0
        c_jg = padded_lowrank_and_gdca_cond_logits(
            zero_h, o_base.j_u_dc.float(), zero_c, eb["pair_b"], eb["pair_u"], eb["pair_v"], eb["pair_mask"],
            wt_s1, wt_v1, gdca_b=eb["gdca_b"], gdca_u=eb["gdca_u"], gdca_v=eb["gdca_v"],
            gdca_j=eb["gdca_j"], gdca_pair_scale_eff=sc_use,
        )[:, 0].cpu().numpy() * g_mult
    else:
        c_jg = np.zeros_like(c_jn)

    pred = o_base.h_gnn.float().cpu().numpy() + r_jn * c_jn + c_jg
    u_np, z_np = u_sk.cpu().numpy(), z_or.cpu().numpy()
    skip_max = (
        float(base_model.cfg.pssm_skip_max_scale), float(base_model.cfg.clade_skip_max_scale),
        float(base_model.cfg.clade_skip_max_scale), float(base_model.cfg.boltz_skip_max_scale),
        float(base_model.cfg.boltz_skip_max_scale), float(base_model.cfg.boltz_skip_max_scale),
    )
    sp = sol["site_skip_params"]
    for k, name in enumerate(SITE_SKIP_NAMES):
        mk, pv = skip_max[k], float(sp[name])
        if gm is SkipGateParamMode.CONSTANT:
            gk = mk * (math.tanh(pv) if SKIP_IS_TANH[k] else float(sigmoid_f64(pv)))
            pred = pred + gk * u_np[:, :, k, :]
        else:
            zk = z_np[:, :, k].astype(np.float64) + pv
            gk_a = mk * (np.tanh(zk) if SKIP_IS_TANH[k] else sigmoid_f64(zk))
            pred = pred + gk_a[:, :, None] * u_np[:, :, k, :]
    pred = pred * b_h
    mask_np = rm.cpu().numpy()
    max_diff = float(np.max(np.abs(pred[mask_np] - c_fold[mask_np])))
    if max_diff > 1.0e-4:
        raise AssertionError(f"Folded EvoTowerV6 parity failed: max |Δz| = {max_diff:.3e} > 1e-4")
    return max_diff


def _solve_from_bases(
    *, model: EvoTowerV6, meta: dict[str, Any], bases: ExtractedEvoRecalibBases, param_mode: RecalibParamMode,
    device: torch.device, cp: Path, fo_p: Path, val_fold: int, t0: float, baseline_ref: dict[str, float],
) -> dict[str, Any]:
    sol_const = solve_single_gate_family(bases, param_mode, SkipGateParamMode.CONSTANT)
    sol_bias = solve_single_gate_family(bases, param_mode, SkipGateParamMode.BIAS_SHIFTED)
    selected = sol_const if sol_const["weighted_nll"] < sol_bias["weighted_nll"] else sol_bias
    receipt: dict[str, Any] = {
        "schema_version": EVO_RECALIB_SCHEMA_VERSION, "checkpoint_path": str(cp),
        "weights_source": meta["weights_source"], "epoch": meta["epoch"], "fold_override_path": str(fo_p),
        "val_fold": int(val_fold), "drop_hopfield": True, "use_gauss_dca_skip": bases.use_gauss_dca_skip,
        "param_mode": param_mode.value, "num_proteins": bases.num_proteins, "num_positions": bases.num_positions,
        "num_homolog_sites": bases.num_homolog_sites, "baseline_frozen_gates": baseline_ref,
        "candidates": {"constant": sol_const, "bias_shifted": sol_bias},
        "selected_gate_mode": selected["gate_mode"], "selected_solution": selected,
        "sampling_diagnostics": bases.sampling_diagnostics,
    }
    receipt["folded_pytorch_max_abs_logit_diff"] = _verify_folded_pytorch_parity(model, receipt, bases.verify_samples, device)
    receipt["elapsed_secs"] = round(time.perf_counter() - t0, 3)
    return receipt


def solve_evo_skip_recalib(
    *,
    checkpoint_path: str | Path, shards_dir: str | Path, fold_override_path: str | Path,
    param_mode: RecalibParamMode, val_fold: int = 1, max_val_samples: int | None = 3000,
    seed: int = DEFAULT_STRATIFIED_SEED, use_raw_weights: bool = False, device_str: str = "auto",
    max_tokens: int = 16_384, max_batch_size: int = 32, homolog_k_sub: int = 8,
    gemme_ind_sidecar_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Solves strictly unsupervised WT-conditioned Hop-OFF skip-gate & temperature recalibration."""
    t0 = time.perf_counter()
    cp, sd_p, fo_p = Path(checkpoint_path), Path(shards_dir), Path(fold_override_path)
    sidecar_p = Path(gemme_ind_sidecar_dir) if gemme_ind_sidecar_dir is not None else None
    device = torch.device("cuda" if (device_str == "auto" and torch.cuda.is_available()) else ("cpu" if device_str == "auto" else device_str))
    model, arch, meta = _load_tower_from_checkpoint(cp, use_raw_weights=use_raw_weights, device=device)
    if arch != EVO_V6_MODEL_ARCH or not isinstance(model, EvoTowerV6):
        raise ValueError(f"Evo skip recalibration requires EvoTowerV6 checkpoint, got {arch!r}")
    bases = extract_evo_wtcond_hopoff_bases(
        model=model, device=device, shards_dir=sd_p, fold_override_path=fo_p, val_fold=val_fold,
        max_val_samples=max_val_samples, seed=seed, max_tokens=max_tokens, max_batch_size=max_batch_size,
        homolog_k_sub=homolog_k_sub, gemme_ind_sidecar_dir=sidecar_p,
    )
    return _solve_from_bases(
        model=model, meta=meta, bases=bases, param_mode=param_mode, device=device,
        cp=cp, fo_p=fo_p, val_fold=val_fold, t0=t0, baseline_ref=compute_baseline_frozen_ref(bases),
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Strictly unsupervised WT-conditioned Hop-OFF EvoTowerV6 skip-gate recalibration")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--shards-dir", required=True)
    ap.add_argument("--gemme-ind-sidecar-dir", default=None)
    ap.add_argument("--fold-override", required=True)
    ap.add_argument("--param-mode", required=True, choices=("one_temp_skips", "two_temp_skips", "both"))
    ap.add_argument("--val-fold", type=int, default=1)
    ap.add_argument("--max-val-samples", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=DEFAULT_STRATIFIED_SEED)
    ap.add_argument("--use-raw-weights", action="store_true")
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--max-tokens", type=int, default=16_384)
    ap.add_argument("--max-batch-size", type=int, default=32)
    ap.add_argument("--homolog-k-sub", type=int, default=8)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-json-2t", default=None)
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    cp, sd_p, fo_p = Path(args.checkpoint), Path(args.shards_dir), Path(args.fold_override)
    sidecar_p = Path(args.gemme_ind_sidecar_dir) if args.gemme_ind_sidecar_dir is not None else None
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    model, arch, meta = _load_tower_from_checkpoint(cp, use_raw_weights=bool(args.use_raw_weights), device=device)
    if arch != EVO_V6_MODEL_ARCH or not isinstance(model, EvoTowerV6):
        raise ValueError(f"Evo skip recalibration requires EvoTowerV6 checkpoint, got {arch!r}")
    bases = extract_evo_wtcond_hopoff_bases(
        model=model, device=device, shards_dir=sd_p, fold_override_path=fo_p, val_fold=int(args.val_fold),
        max_val_samples=args.max_val_samples, seed=int(args.seed), max_tokens=int(args.max_tokens),
        max_batch_size=int(args.max_batch_size), homolog_k_sub=int(args.homolog_k_sub), gemme_ind_sidecar_dir=sidecar_p,
    )
    base_ref = compute_baseline_frozen_ref(bases)
    if args.param_mode == "both":
        if not args.out_json_2t:
            raise ValueError("--param-mode both requires --out-json-2t")
        jobs = [(RecalibParamMode.ONE_TEMP_SKIPS, Path(args.out_json)), (RecalibParamMode.TWO_TEMP_SKIPS, Path(args.out_json_2t))]
    else:
        jobs = [(RecalibParamMode(args.param_mode), Path(args.out_json))]
    for pm, out_p in jobs:
        rec = _solve_from_bases(
            model=model, meta=meta, bases=bases, param_mode=pm, device=device,
            cp=cp, fo_p=fo_p, val_fold=int(args.val_fold), t0=t0, baseline_ref=base_ref,
        )
        out_p.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(out_p, (json.dumps(rec, indent=2) + "\n").encode("utf-8"))
        summary = {k: v for k, v in rec.items() if k != "sampling_diagnostics"}
        summary["stratum_counts"] = rec["sampling_diagnostics"]["stratum_counts"]
        summary["populated_cells_selected"] = rec["sampling_diagnostics"]["populated_cells_selected"]
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
