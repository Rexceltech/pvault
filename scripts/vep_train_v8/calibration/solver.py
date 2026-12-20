# SPDX-License-Identifier: AGPL-3.0-or-later
"""Option-A 48-cell importance-weighted unsupervised Potts `T*` + convex 3-term `t_hmm_diagnostic` driver."""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import torch
from numpy.typing import NDArray

from ..constants import (
    EVO_V6_MODEL_ARCH,
    NUM_AA_CHANNELS,
    STRUCT3D_V4_MODEL_ARCH,
    AuxPresenceFlags,
    CalibCondContext,
    CalibTargetMode,
    MsaDepthTier,
)
from ..data.batching import collate_evo_v6_padded, collate_struct3d_batch
from ..data.evo_features import build_evo_v6_sample_for_cfg
from ..data.fold_override import FoldOverrideMap, load_fold_override
from ..data.shards import PvvshdCorpus, verify_gemme_ind_pure_lw7
from ..data.struct3d_features import DEFAULT_MODALITY_DROPOUT, build_struct3d_v4_sample_numpy
from ..models.evo import EvoTowerV6, EvoV6Config
from ..models.layers import potts_conditional_logits_multi
from ..models.struct3d import Struct3dTowerV4, Struct3dV4Config, quarantine_struct3d_query_edges
from ..training.losses import padded_lowrank_and_gdca_cond_logits
from ..training.optim import clean_state_dict
from .option_a_bins import (
    DEFAULT_ECE_BINS,
    DEFAULT_MAX_TEMP,
    DEFAULT_MIN_TEMP,
    OPTION_A_NUM_CELLS,
    HmmGridStream,
    PottsGridStream,
    collect_stratified_val_indices,
    ece_accum_np,
    finalize_ece,
    hmm_convex_nll_grad_hess_np,
    load_option_a_cell_weights,
    make_beta_grid,
    option_a_cell_index,
    option_a_cell_labels,
    potts_nll_grad_hess_dual_weights_np,
    solve_beta_from_grid_hermite,
    solve_convex_beta_newton,
)

CALIB_SCHEMA_VERSION: Final[str] = "PVVEP08_TEMP_CALIB_V1"
MAX_AUTO_IN_RAM_SITES: Final[int] = 60_000_000
_MIN_AUTO_IN_RAM_SITES: Final[int] = 500_000
_BYTES_PER_CALIB_SITE_BUDGET: Final[int] = 256


def auto_in_ram_max_sites(
    *,
    cap: int = MAX_AUTO_IN_RAM_SITES,
    floor: int = _MIN_AUTO_IN_RAM_SITES,
    meminfo_path: Path = Path("/proc/meminfo"),
) -> int:
    """Auto-sizes 1-pass exact-Newton RAM site budget from `/proc/meminfo` `MemAvailable`."""
    try:
        for line in meminfo_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                kb = int(line.split()[1])
                budget_bytes = int(kb * 1024 * 0.40)
                est = budget_bytes // _BYTES_PER_CALIB_SITE_BUDGET
                return max(int(floor), min(int(cap), int(est)))
    except (OSError, ValueError, IndexError):
        pass
    return int(floor)


DEFAULT_IN_RAM_MAX_SITES: Final[int] = auto_in_ram_max_sites()


@dataclass(frozen=True, slots=True)
class _BatchSlice:
    potts: tuple[NDArray[np.float32], NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]] | None
    sec_cond: tuple[NDArray[np.float32], NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]] | None
    wt: tuple[NDArray[np.float32], NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]] | None
    hmm: tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.int64], NDArray[np.float64]] | None
    n_used: int
    n_skipped: int
    cell_counts: NDArray[np.int64]
    cell_mass: NDArray[np.float64]


def _load_tower_from_checkpoint(cp: Path, *, use_raw_weights: bool, device: torch.device) -> tuple[Struct3dTowerV4 | EvoTowerV6, str, dict[str, Any]]:
    ckpt: dict[str, Any] = torch.load(cp, map_location="cpu", weights_only=False)
    arch, cfg_d = str(ckpt.get("model_arch", "")), dict(ckpt.get("model_config") or {})
    if arch == STRUCT3D_V4_MODEL_ARCH:
        model: Struct3dTowerV4 | EvoTowerV6 = Struct3dTowerV4(Struct3dV4Config(**{k: v for k, v in cfg_d.items() if k in Struct3dV4Config.__dataclass_fields__}))
    elif arch == EVO_V6_MODEL_ARCH:
        model = EvoTowerV6(EvoV6Config(**{k: v for k, v in cfg_d.items() if k in EvoV6Config.__dataclass_fields__}))
    else:
        raise ValueError(f"Unsupported PVVEP08 calibration model_arch={arch!r} in {cp}")
    use_ema = (not use_raw_weights) and isinstance(ckpt.get("ema_state_dict"), dict)
    model.load_state_dict(clean_state_dict(ckpt["ema_state_dict"] if use_ema else ckpt["model_state_dict"]), strict=True)
    return model.to(device).eval(), arch, {"weights_source": "ema" if use_ema else "raw", "epoch": ckpt.get("epoch")}


def _collect_val_indices(shards_dir: Path, fo: FoldOverrideMap, val_fold: int, max_val: int | None) -> list[tuple[int, int]]:
    return collect_stratified_val_indices(shards_dir, fo, val_fold, max_val)[0]


def _solve_potts_diag(
    stream: PottsGridStream,
    ram_chunks: list[tuple[NDArray[np.float32], NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]],
    beta_grid: NDArray[np.float64], num_sites: int, *, in_ram: bool, extra: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    if stream.w_mass <= 0.0:
        return None
    bw_i = solve_beta_from_grid_hermite(beta_grid, stream.w_g, stream.w_h)[0]
    bu_i = solve_beta_from_grid_hermite(beta_grid, stream.u_g, stream.u_h)[0]
    if in_ram and ram_chunks:
        al = np.concatenate([c[0] for c in ram_chunks])
        ay = np.concatenate([c[1] for c in ram_chunks])
        awi = np.concatenate([c[2] for c in ram_chunks])
        awu = np.concatenate([c[3] for c in ram_chunks])
        bw, _, _ = solve_convex_beta_newton(lambda b: (lambda r: (r[0] / stream.w_mass, r[1] / stream.w_mass, r[2] / stream.w_mass))(potts_nll_grad_hess_dual_weights_np(al, ay, awi, awu, b)), init_beta=bw_i)
        bu, _, _ = solve_convex_beta_newton(lambda b: (lambda r: (r[3] / stream.u_mass, r[4] / stream.u_mass, r[5] / stream.u_mass))(potts_nll_grad_hess_dual_weights_np(al, ay, awi, awu, b)), init_beta=bu_i)
        mode = "in_ram_exact_newton"
    else:
        bw, bu, mode = bw_i, bu_i, "streaming_o1_pass1_hermite"
    return {**(extra or {}), "solver_mode": mode, "num_sites": num_sites, "weighted_t_star": float(1.0 / bw), "unweighted_t_star": float(1.0 / bu)}


def _append_homolog_slices(
    b_i: int, lq: int, ci: int, wip: float, smp: Any, cond_hom: list[NDArray[np.float32] | None] | None,
    cond_wt: NDArray[np.float32] | None, k_hm: int, use_wt_ctx: bool,
    pl: list[NDArray[np.float32]], py: list[NDArray[np.int64]], pwi: list[NDArray[np.float64]], pwu: list[NDArray[np.float64]],
    cc: NDArray[np.int64] | None, cm: NDArray[np.float64] | None,
) -> tuple[int, int]:
    h_vb, h_ab = np.asarray(smp.homolog_valid, dtype=np.bool_), np.asarray(smp.homolog_aa_u8[:, :lq], dtype=np.int64)
    if (use_wt_ctx and cond_wt is None) or ((not use_wt_ctx) and cond_hom is None):
        return (0, 1)
    slots = [
        (hk, (h_ab[hk] >= 0) & (h_ab[hk] < NUM_AA_CHANNELS))
        for hk in range(min(k_hm, len(h_vb)))
        if bool(h_vb[hk]) and (use_wt_ctx or (cond_hom is not None and cond_hom[hk] is not None))
        and np.any((h_ab[hk] >= 0) & (h_ab[hk] < NUM_AA_CHANNELS))
    ]
    if not slots:
        return (0, 1)
    inv_kp = 1.0 / float(len(slots))
    for hk, mk in slots:
        arr_k = cond_wt if use_wt_ctx else (cond_hom[hk] if cond_hom is not None else None)
        assert arr_k is not None
        ch = arr_k[b_i, :lq][mk].astype(np.float32, copy=False)
        pl.append(ch)
        py.append(h_ab[hk][mk])
        pwi.append(np.full(ch.shape[0], wip * inv_kp))
        pwu.append(np.full(ch.shape[0], inv_kp))
    if cc is not None and cm is not None:
        cc[ci] += 1
        cm[ci] += wip
    return (1, 0)


@torch.no_grad()
def _iter_calibrated_batches(
    *, model: Struct3dTowerV4 | EvoTowerV6, arch: str, device: torch.device, shards_dir: Path,
    val_indices: list[tuple[int, int]], cell_weights: NDArray[np.float64], target_mode: CalibTargetMode,
    cond_context: CalibCondContext, drop_hopfield: bool, amp_enabled: bool, max_tokens: int, max_batch_size: int,
    homolog_k_sub: int, compute_wt_diag: bool, compute_sec_diag: bool, gemme_ind_sidecar_dir: Path | None,
) -> Iterator[_BatchSlice]:
    is_s3d = arch == STRUCT3D_V4_MODEL_ARCH
    want_wt_cond = (target_mode is CalibTargetMode.WT) or (cond_context is CalibCondContext.WT) or compute_sec_diag or compute_wt_diag
    want_hom_cond = (target_mode is CalibTargetMode.HOMOLOG) and ((cond_context is CalibCondContext.HOMOLOG) or compute_sec_diag)
    model.eval()
    with PvvshdCorpus(shards_dir, gemme_ind_sidecar_dir=gemme_ind_sidecar_dir) as corpus:
        offsets: list[int] = []
        acc_off = 0
        for sh in corpus.shards:
            offsets.append(acc_off)
            acc_off += len(sh)
        b_smps: list[Any] = []
        b_cells: list[int] = []
        b_wi: list[float] = []
        skipped_acc, cur_max_tok = 0, 0

        def _flush() -> _BatchSlice:
            nonlocal skipped_acc
            cc, cm = np.zeros((OPTION_A_NUM_CELLS,), dtype=np.int64), np.zeros((OPTION_A_NUM_CELLS,), dtype=np.float64)
            n_used, n_skip, skipped_acc = 0, skipped_acc, 0
            if not b_smps:
                return _BatchSlice(None, None, None, None, 0, n_skip, cc, cm)
            pl: list[NDArray[np.float32]] = []
            py: list[NDArray[np.int64]] = []
            pwi: list[NDArray[np.float64]] = []
            pwu: list[NDArray[np.float64]] = []
            sl_l: list[NDArray[np.float32]] = []
            sy_l: list[NDArray[np.int64]] = []
            swi_l: list[NDArray[np.float64]] = []
            swu_l: list[NDArray[np.float64]] = []
            wl: list[NDArray[np.float32]] = []
            wy: list[NDArray[np.int64]] = []
            wwi: list[NDArray[np.float64]] = []
            wwu: list[NDArray[np.float64]] = []
            hl: list[NDArray[np.float32]] = []
            hq: list[NDArray[np.float32]] = []
            hv_l: list[NDArray[np.int64]] = []
            hwi: list[NDArray[np.float64]] = []

            if is_s3d:
                assert isinstance(model, Struct3dTowerV4)
                b_dev: dict[str, Any] = {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in collate_struct3d_batch(b_smps).items()}
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                    out = model(b_dev)
                assert out.j_ij is not None
                nbr_q, em_q, _ = quarantine_struct3d_query_edges(b_dev["nbr_idx"], b_dev["edge_mask"], b_dev["rev_edge_slot"], b_dev["same_chain"], b_dev["query_lengths"], int(out.j_ij.shape[2]))
                l_q, h_f, j_f, hmm_np = int(nbr_q.shape[1]), out.h_i.float(), out.j_ij.float(), out.indel_hmm_logits.float().cpu().numpy()
                cond_wt = potts_conditional_logits_multi(h_f, j_f, nbr_q, em_q, b_dev["aa_u8"][:, :l_q].long().unsqueeze(1))[:, 0].cpu().numpy() if want_wt_cond else None
                hom_aa, hom_vp = b_dev["homolog_aa_u8"][:, :, :l_q].long(), b_dev["homolog_valid"].bool()
                k_hm = int(hom_aa.shape[1])
                cond_hom: list[NDArray[np.float32] | None] | None = (
                    [potts_conditional_logits_multi(h_f, j_f, nbr_q, em_q, hom_aa[:, hk : hk + 1, :])[:, 0].cpu().numpy() if bool(hom_vp[:, hk].any().item()) else None for hk in range(k_hm)]
                    if want_hom_cond
                    else None
                )
            else:
                assert isinstance(model, EvoTowerV6)
                e_dev: dict[str, Any] = {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in collate_evo_v6_padded(b_smps).items()}
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                    out = model(e_dev, materialize_dense_j=False)
                assert out.j_u_dc is not None and out.j_c_p is not None
                h_f, u_f, c_f, hmm_np = out.h_i.float(), out.j_u_dc.float(), out.j_c_p.float(), out.indel_hmm_logits.float().cpu().numpy()
                hop_w, hop_g = (None, None) if drop_hopfield else (out.hopfield_w, out.hopfield_gamma_eff)
                wt_aa_e = e_dev["aa_u8"].long()
                cond_wt = (
                    padded_lowrank_and_gdca_cond_logits(
                        h_f, u_f, c_f, e_dev["pair_b"], e_dev["pair_u"], e_dev["pair_v"], e_dev["pair_mask"],
                        wt_aa_e.unsqueeze(1), ((wt_aa_e < NUM_AA_CHANNELS) & e_dev["res_mask"].bool()).unsqueeze(1),
                        gdca_b=e_dev["gdca_b"], gdca_u=e_dev["gdca_u"], gdca_v=e_dev["gdca_v"], gdca_j=e_dev["gdca_j"],
                        gdca_pair_scale_eff=out.gdca_pair_scale_eff, hopfield_w=hop_w, hopfield_gamma_eff=hop_g,
                    )[:, 0].cpu().numpy()
                    if want_wt_cond
                    else None
                )
                hom_aa, hom_vp = e_dev["homolog_aa_u8"].long(), e_dev["homolog_valid"].bool()
                k_hm = int(hom_aa.shape[1])
                cond_hom = (
                    [
                        padded_lowrank_and_gdca_cond_logits(
                            h_f, u_f, c_f, e_dev["pair_b"], e_dev["pair_u"], e_dev["pair_v"], e_dev["pair_mask"],
                            hom_aa[:, hk : hk + 1, :], ((hom_aa[:, hk, :] < NUM_AA_CHANNELS) & e_dev["res_mask"].bool() & hom_vp[:, hk : hk + 1]).unsqueeze(1),
                            gdca_b=e_dev["gdca_b"], gdca_u=e_dev["gdca_u"], gdca_v=e_dev["gdca_v"], gdca_j=e_dev["gdca_j"],
                            gdca_pair_scale_eff=out.gdca_pair_scale_eff, hopfield_w=hop_w, hopfield_gamma_eff=hop_g,
                        )[:, 0].cpu().numpy()
                        if bool(hom_vp[:, hk].any().item()) else None
                        for hk in range(k_hm)
                    ]
                    if want_hom_cond
                    else None
                )

            primary_wt_ctx = cond_context is CalibCondContext.WT
            for b_i, smp in enumerate(b_smps):
                lq, ci, wip = (int(smp.query_len) if is_s3d else int(smp.seq_len)), b_cells[b_i], b_wi[b_i]
                if cond_wt is not None and (target_mode is CalibTargetMode.WT or compute_wt_diag):
                    wt_seq = np.asarray(smp.aa_u8[:lq], dtype=np.int64)
                    wt_ok = (wt_seq >= 0) & (wt_seq < NUM_AA_CHANNELS)
                    if np.any(wt_ok):
                        cw, yw = cond_wt[b_i, :lq][wt_ok].astype(np.float32, copy=False), wt_seq[wt_ok]
                        nw = int(cw.shape[0])
                        dst = (pl, py, pwi, pwu) if target_mode is CalibTargetMode.WT else (wl, wy, wwi, wwu)
                        dst[0].append(cw)
                        dst[1].append(yw)
                        dst[2].append(np.full(nw, wip))
                        dst[3].append(np.ones(nw))
                        if target_mode is CalibTargetMode.WT:
                            n_used += 1
                            cc[ci] += 1
                            cm[ci] += wip
                if target_mode is CalibTargetMode.HOMOLOG:
                    du, ds = _append_homolog_slices(b_i, lq, ci, wip, smp, cond_hom, cond_wt, k_hm, primary_wt_ctx, pl, py, pwi, pwu, cc, cm)
                    n_used += du
                    n_skip += ds
                    if compute_sec_diag:
                        _append_homolog_slices(b_i, lq, ci, wip, smp, cond_hom, cond_wt, k_hm, not primary_wt_ctx, sl_l, sy_l, swi_l, swu_l, None, None)
                hv_arr = np.asarray(smp.indel_hmm_valid[:lq], dtype=np.int64)
                if np.any(hv_arr != 0):
                    hl.append(hmm_np[b_i, :lq].astype(np.float32, copy=False))
                    hq.append(np.asarray(smp.indel_hmm_trans[:lq], dtype=np.float32))
                    hv_l.append(hv_arr)
                    hwi.append(np.full(lq, wip))
            b_smps.clear()
            b_cells.clear()
            b_wi.clear()
            return _BatchSlice(
                (np.concatenate(pl), np.concatenate(py), np.concatenate(pwi), np.concatenate(pwu)) if pl else None,
                (np.concatenate(sl_l), np.concatenate(sy_l), np.concatenate(swi_l), np.concatenate(swu_l)) if sl_l else None,
                (np.concatenate(wl), np.concatenate(wy), np.concatenate(wwi), np.concatenate(wwu)) if wl else None,
                (np.concatenate(hl), np.concatenate(hq), np.concatenate(hv_l), np.concatenate(hwi)) if hl else None,
                n_used, n_skip, cc, cm,
            )

        for s_i, r_i in val_indices:
            view = corpus[offsets[s_i] + r_i]
            flags = int(view.record["aux_flags"])
            if (is_s3d and (flags & int(AuxPresenceFlags.HAS_3D_COORDS)) == 0) or ((not is_s3d) and (flags & int(AuxPresenceFlags.HAS_MSA)) == 0):
                skipped_acc += 1
                continue
            neff = float(view.record["n_eff_tier_f16"][int(MsaDepthTier.FULL)])
            cell_i = int(option_a_cell_index(int(view.record["stratum"]), neff, int(view.record["seq_len"])))
            if is_s3d:
                assert isinstance(model, Struct3dTowerV4)
                smp: Any = build_struct3d_v4_sample_numpy(view, is_training=False, k_neighbors=model.cfg.k_neighbors, partner_k_neighbors=model.cfg.partner_k_neighbors, max_partner_nodes=model.cfg.max_partner_nodes, dropout_cfg=DEFAULT_MODALITY_DROPOUT, partner_dropout_prob=0.0, pocket_dropout_prob=0.0)
                eff_l = int(smp.query_len) + int(smp.partner_len)
            else:
                assert isinstance(model, EvoTowerV6)
                smp = build_evo_v6_sample_for_cfg(view, model.cfg, is_training=False, dropout_cfg=DEFAULT_MODALITY_DROPOUT, homolog_k_sub=homolog_k_sub)
                eff_l = int(smp.seq_len)
            if b_smps and (len(b_smps) >= max_batch_size or (len(b_smps) + 1) * max(cur_max_tok, eff_l) > max_tokens):
                yield _flush()
                cur_max_tok = 0
            b_smps.append(smp)
            b_cells.append(cell_i)
            b_wi.append(float(cell_weights[cell_i]))
            cur_max_tok = max(cur_max_tok, eff_l)
        if b_smps or skipped_acc > 0:
            yield _flush()


def calibrate_pvvep08_temperature(
    *, checkpoint_path: str | Path, shards_dir: str | Path, fold_override_path: str | Path, val_fold: int = 1,
    target_mode: CalibTargetMode = CalibTargetMode.HOMOLOG, cond_context: CalibCondContext = CalibCondContext.WT,
    drop_hopfield: bool = False, use_raw_weights: bool = False, device_str: str = "auto", amp_mode: str = "bf16",
    max_val_samples: int | None = None, max_tokens: int = 16_384, max_batch_size: int = 32, homolog_k_sub: int = 8,
    in_ram_max_sites: int | None = None, gemme_ind_sidecar_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Option-A 48-cell importance-weighted unsupervised Potts `T*` & convex `t_hmm_diagnostic` calibration."""
    t0 = time.perf_counter()
    cp, sd_p, fo_p = Path(checkpoint_path), Path(shards_dir), Path(fold_override_path)
    sidecar_p = Path(gemme_ind_sidecar_dir) if gemme_ind_sidecar_dir is not None else None
    eff_in_ram_max = auto_in_ram_max_sites() if in_ram_max_sites is None else max(int(in_ram_max_sites), 1)
    device = torch.device("cuda" if (device_str == "auto" and torch.cuda.is_available()) else ("cpu" if device_str == "auto" else device_str))
    amp_en = (amp_mode == "bf16") and (device.type == "cuda")

    model, arch, meta = _load_tower_from_checkpoint(cp, use_raw_weights=use_raw_weights, device=device)
    if arch == EVO_V6_MODEL_ARCH and target_mode is CalibTargetMode.WT:
        raise ValueError("CalibTargetMode.WT is forbidden on EvoTowerV6 (anti-copy); use target_mode='homolog'")
    if arch == STRUCT3D_V4_MODEL_ARCH and drop_hopfield:
        raise ValueError("--drop-hopfield is only valid for EvoTowerV6")
    if arch == EVO_V6_MODEL_ARCH:
        with PvvshdCorpus(sd_p, gemme_ind_sidecar_dir=sidecar_p) as check_corpus:
            verify_gemme_ind_pure_lw7(check_corpus)

    fo = load_fold_override(fo_p, expected_num_folds=None)
    cell_weights, cell_meta = load_option_a_cell_weights(fo_p)
    req_flag = int(AuxPresenceFlags.HAS_3D_COORDS) if arch == STRUCT3D_V4_MODEL_ARCH else int(AuxPresenceFlags.HAS_MSA)
    val_indices, ht_scales, sampling_diag = collect_stratified_val_indices(
        sd_p,
        fo,
        val_fold,
        max_val_samples,
        required_aux_flag=req_flag,
        require_homologs=(target_mode is CalibTargetMode.HOMOLOG),
    )
    eff_cell_weights = cell_weights * ht_scales

    beta_grid = make_beta_grid()
    potts_stream = PottsGridStream.create(beta_grid)
    sec_stream = PottsGridStream.create(beta_grid)
    wt_stream = PottsGridStream.create(beta_grid)
    hmm_stream = HmmGridStream.create(beta_grid)
    spilled, total_potts_sites, total_sec_sites, total_wt_sites, num_proteins, num_skipped = False, 0, 0, 0, 0, 0
    ram_p: list[tuple[NDArray[np.float32], NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]] = []
    ram_sec: list[tuple[NDArray[np.float32], NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]] = []
    sec_spilled = False
    ram_w: list[tuple[NDArray[np.float32], NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]] = []
    ram_h: list[tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.int64], NDArray[np.float64]]] = []
    cell_counts, cell_mass = np.zeros((OPTION_A_NUM_CELLS,), dtype=np.int64), np.zeros((OPTION_A_NUM_CELLS,), dtype=np.float64)
    iter_kw: dict[str, Any] = dict(
        model=model, arch=arch, device=device, shards_dir=sd_p, val_indices=val_indices, cell_weights=eff_cell_weights,
        target_mode=target_mode, cond_context=cond_context, drop_hopfield=drop_hopfield, amp_enabled=amp_en,
        max_tokens=max_tokens, max_batch_size=max_batch_size, homolog_k_sub=homolog_k_sub,
        gemme_ind_sidecar_dir=sidecar_p,
    )

    for sl in _iter_calibrated_batches(
        **iter_kw,
        compute_wt_diag=(arch == STRUCT3D_V4_MODEL_ARCH and target_mode is CalibTargetMode.HOMOLOG),
        compute_sec_diag=(target_mode is CalibTargetMode.HOMOLOG),
    ):
        num_proteins += sl.n_used
        num_skipped += sl.n_skipped
        cell_counts += sl.cell_counts
        cell_mass += sl.cell_mass
        if sl.potts is not None:
            potts_stream.update(*sl.potts)
            total_potts_sites += int(sl.potts[0].shape[0])
            if not spilled:
                if total_potts_sites <= eff_in_ram_max:
                    ram_p.append(sl.potts)
                else:
                    spilled = True
                    sec_spilled = True
                    ram_p.clear()
                    ram_sec.clear()
                    ram_w.clear()
                    ram_h.clear()
        if sl.sec_cond is not None:
            sec_stream.update(*sl.sec_cond)
            total_sec_sites += int(sl.sec_cond[0].shape[0])
            if not spilled and not sec_spilled:
                if total_potts_sites + total_sec_sites <= eff_in_ram_max:
                    ram_sec.append(sl.sec_cond)
                else:
                    sec_spilled = True
                    ram_sec.clear()
        if sl.wt is not None:
            wt_stream.update(*sl.wt)
            total_wt_sites += int(sl.wt[0].shape[0])
            if not spilled:
                ram_w.append(sl.wt)
        if sl.hmm is not None:
            hmm_stream.update(*sl.hmm)
            if not spilled:
                ram_h.append(sl.hmm)

    if total_potts_sites == 0 or potts_stream.w_mass <= 0.0:
        raise RuntimeError(f"Zero valid Potts calibration sites in val_fold={val_fold}")

    bw_init, _ = solve_beta_from_grid_hermite(beta_grid, potts_stream.w_g, potts_stream.w_h)
    bu_init, _ = solve_beta_from_grid_hermite(beta_grid, potts_stream.u_g, potts_stream.u_h)
    t_hmm_val: float | None = None
    wt_diag_res: dict[str, Any] | None = None
    sec_diag_res: dict[str, Any] | None = None
    w_ece_t = (np.zeros(DEFAULT_ECE_BINS), np.zeros(DEFAULT_ECE_BINS), np.zeros(DEFAULT_ECE_BINS))
    u_ece_t = (np.zeros(DEFAULT_ECE_BINS), np.zeros(DEFAULT_ECE_BINS), np.zeros(DEFAULT_ECE_BINS))

    if not spilled:
        apl = np.concatenate([c[0] for c in ram_p])
        apy = np.concatenate([c[1] for c in ram_p])
        apwi = np.concatenate([c[2] for c in ram_p])
        apwu = np.concatenate([c[3] for c in ram_p])
        wm, um = potts_stream.w_mass, potts_stream.u_mass
        bw, bw_bnd, _ = solve_convex_beta_newton(lambda b: (lambda r: (r[0] / wm, r[1] / wm, r[2] / wm))(potts_nll_grad_hess_dual_weights_np(apl, apy, apwi, apwu, b)), init_beta=bw_init)
        bu, bu_bnd, _ = solve_convex_beta_newton(lambda b: (lambda r: (r[3] / um, r[4] / um, r[5] / um))(potts_nll_grad_hess_dual_weights_np(apl, apy, apwi, apwu, b)), init_beta=bu_init)
        wn_ts = potts_nll_grad_hess_dual_weights_np(apl, apy, apwi, apwu, bw)[0] / wm
        un_ts = potts_nll_grad_hess_dual_weights_np(apl, apy, apwi, apwu, bu)[3] / um
        ece_accum_np(apl, apy, apwi, bw, *w_ece_t)
        ece_accum_np(apl, apy, apwu, bu, *u_ece_t)
        solver_mode = "in_ram_exact_newton"
        if ram_h and hmm_stream.w_mass > 0.0:
            ahl = np.concatenate([c[0] for c in ram_h])
            ahq = np.concatenate([c[1] for c in ram_h])
            ahv = np.concatenate([c[2] for c in ram_h])
            ahwi = np.concatenate([c[3] for c in ram_h])
            bh_i, _ = solve_beta_from_grid_hermite(beta_grid, hmm_stream.g, hmm_stream.h)
            bh, _, _ = solve_convex_beta_newton(lambda b: (lambda r: (r[0] / r[3], r[1] / r[3], r[2] / r[3]))(hmm_convex_nll_grad_hess_np(ahl, ahq, ahv, ahwi, b)), init_beta=bh_i)
            t_hmm_val = float(1.0 / bh)
    else:
        bw, bu, b_lo, b_hi = bw_init, bu_init, 1.0 / DEFAULT_MAX_TEMP, 1.0 / DEFAULT_MIN_TEMP
        for _ in range(2):
            wg = wh = ug = uh = 0.0
            for sl in _iter_calibrated_batches(**iter_kw, compute_wt_diag=False, compute_sec_diag=False):
                if sl.potts is not None:
                    _, g1, h1, _, _, _ = potts_nll_grad_hess_dual_weights_np(*sl.potts, bw)
                    _, _, _, _, g2, h2 = potts_nll_grad_hess_dual_weights_np(*sl.potts, bu)
                    wg, wh, ug, uh = wg + g1, wh + h1, ug + g2, uh + h2
            if wh > 1.0e-15:
                bw = min(max(bw - wg / wh, b_lo), b_hi)
            if uh > 1.0e-15:
                bu = min(max(bu - ug / uh, b_lo), b_hi)
        bw_bnd, bu_bnd = (bw <= b_lo + 1.0e-12 or bw >= b_hi - 1.0e-12), (bu <= b_lo + 1.0e-12 or bu >= b_hi - 1.0e-12)
        wn_s = un_s = 0.0
        for sl in _iter_calibrated_batches(**iter_kw, compute_wt_diag=False, compute_sec_diag=False):
            if sl.potts is not None:
                wn_s += potts_nll_grad_hess_dual_weights_np(*sl.potts, bw)[0]
                un_s += potts_nll_grad_hess_dual_weights_np(*sl.potts, bu)[3]
                ece_accum_np(sl.potts[0], sl.potts[1], sl.potts[2], bw, *w_ece_t)
                ece_accum_np(sl.potts[0], sl.potts[1], sl.potts[3], bu, *u_ece_t)
        wn_ts, un_ts, solver_mode = wn_s / potts_stream.w_mass, un_s / potts_stream.u_mass, "streaming_o1_hermite_newton"
        if hmm_stream.w_mass > 0.0:
            t_hmm_val = float(1.0 / solve_beta_from_grid_hermite(beta_grid, hmm_stream.g, hmm_stream.h)[0])

    wt_diag_res = _solve_potts_diag(wt_stream, ram_w, beta_grid, total_wt_sites, in_ram=(not spilled))
    sec_ctx_name = CalibCondContext.HOMOLOG.value if cond_context is CalibCondContext.WT else CalibCondContext.WT.value
    sec_diag_res = (
        _solve_potts_diag(sec_stream, ram_sec, beta_grid, total_sec_sites, in_ram=(not sec_spilled), extra={"cond_context": sec_ctx_name})
        if target_mode is CalibTargetMode.HOMOLOG
        else None
    )

    hom_cond_t_star = float(sec_diag_res["weighted_t_star"]) if (sec_diag_res is not None and cond_context is CalibCondContext.WT) else None
    wt_cond_t_star = float(sec_diag_res["weighted_t_star"]) if (sec_diag_res is not None and cond_context is CalibCondContext.HOMOLOG) else None

    return {
        "schema_version": CALIB_SCHEMA_VERSION, "model_arch": arch, "checkpoint_path": str(cp),
        "weights_source": meta["weights_source"], "epoch": meta["epoch"], "fold_override_path": str(fo_p),
        "fold_override_sha256": fo.sha256_hex, "val_fold": int(val_fold), "target_mode": target_mode.value,
        "cond_context": cond_context.value, "in_ram_max_sites": eff_in_ram_max,
        "drop_hopfield": bool(drop_hopfield), "num_proteins": num_proteins, "num_skipped_proteins": num_skipped,
        "populated_cells": int(np.sum(cell_counts > 0)), "solver_mode": solver_mode, "num_sites": total_potts_sites,
        "weighted_t_star": float(1.0 / bw), "unweighted_t_star": float(1.0 / bu),
        "hom_cond_t_star": hom_cond_t_star, "wt_cond_t_star": wt_cond_t_star,
        "secondary_cond_diagnostic": sec_diag_res,
        "weighted_at_boundary": bool(bw_bnd), "unweighted_at_boundary": bool(bu_bnd),
        "weighted_nll_t1": float(potts_stream.w_nll_t1 / potts_stream.w_mass), "weighted_nll_tstar": float(wn_ts),
        "unweighted_nll_t1": float(potts_stream.u_nll_t1 / potts_stream.u_mass), "unweighted_nll_tstar": float(un_ts),
        "weighted_ece_t1": finalize_ece(*potts_stream.w_ece), "weighted_ece_tstar": finalize_ece(*w_ece_t),
        "unweighted_ece_t1": finalize_ece(*potts_stream.u_ece), "unweighted_ece_tstar": finalize_ece(*u_ece_t),
        "t_hmm_diagnostic": t_hmm_val, "t_hmm_num_obs": int(hmm_stream.n_obs), "wt_diagnostic": wt_diag_res,
        "sampling_diagnostics": sampling_diag, "elapsed_secs": round(time.perf_counter() - t0, 3),
        "cell_diagnostics": [
            {"cell_index": c, "stratum": option_a_cell_labels(c)[0], "neff_bin": option_a_cell_labels(c)[1],
             "seq_len_bin": option_a_cell_labels(c)[2], "importance_weight": float(cell_weights[c]),
             "ht_scale": float(ht_scales[c]), "effective_cell_weight": float(eff_cell_weights[c]),
             "expected_val_count": int(cell_meta[c].get("val_count", 0)), "calibrated_proteins": int(cell_counts[c]),
             "effective_weight_mass": float(cell_mass[c])}
            for c in range(OPTION_A_NUM_CELLS)
        ],
    }
