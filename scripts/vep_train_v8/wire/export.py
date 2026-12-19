# SPDX-License-Identifier: AGPL-3.0-or-later
"""Atomic `PVVEP08` `.pvvep` binary exporter, PyTorch<->NumPy parity self-check, & CLI."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from ..calibration.evo_skip_fold import SkipRecalibScope, apply_evo_recalib_to_state_dict_and_cfg
from ..calibration.s3d_mj_calib import S3dMjCalibMode, load_and_validate_s3d_calib_json
from ..constants import (
    EVO_V6_MODEL_ARCH,
    NUM_INDEL_HMM_CHANNELS,
    PVVEP08_DEFAULT_BOLTZ_SKIP_HIDDEN,
    PVVEP08_DEFAULT_BOLTZ_SKIP_MAX_SCALE,
    PVVEP08_DEFAULT_CLADE_SKIP_HIDDEN,
    PVVEP08_DEFAULT_CLADE_SKIP_MAX_SCALE,
    PVVEP08_DEFAULT_CTMC_K,
    PVVEP08_DEFAULT_FUSION_INDEL_PHYS3D_ALPHA,
    PVVEP08_DEFAULT_GAUSS_DCA_SKIP_HIDDEN,
    PVVEP08_DEFAULT_GAUSS_DCA_SKIP_MAX_SCALE,
    PVVEP08_DEFAULT_INDEL_REG_HALF_WIN,
    PVVEP08_DEFAULT_JS_SHRINK_K,
    PVVEP08_DEFAULT_LN_EPS,
    PVVEP08_DEFAULT_POTTS_TEMP,
    PVVEP08_DEFAULT_PSSM_SKIP_EPS,
    PVVEP08_DEFAULT_PSSM_SKIP_HIDDEN,
    PVVEP08_DEFAULT_PSSM_SKIP_MAX_SCALE,
    PVVEP08_DEFAULT_RMS_EPS,
    PVVEP08_DEFAULT_RMS_MIN_SCALE,
    PVVEP08_ENSEMBLE_MEAN_POTTS,
    PVVEP08_EVO_NODE_IN_DIM,
    PVVEP08_FLAG_EVO_USE_GAUSS_DCA_SKIP,
    PVVEP08_FLAG_HAS_EVO,
    PVVEP08_FLAG_HAS_STRUCT3D,
    PVVEP08_HEADER_BYTES,
    PVVEP08_MAGIC,
    PVVEP08_MAX_FILE_BYTES,
    PVVEP08_MAX_MEMBERS,
    PVVEP08_MAX_POTTS_TEMP,
    PVVEP08_S3D_PHYS_SKIP_ACTIVE_LEN,
    PVVEP08_S3D_PHYS_SKIP_SLAB_FLOATS,
    PVVEP08_STRUCT3D_NODE_IN_DIM,
    PVVEP08_VERSION,
    PVVEP08_WEIGHT_DTYPE_FP32_BLIS,
    STRUCT3D_V4_MODEL_ARCH,
    FusionMode,
    IndelPhysicsMode,
    compute_evo_v6_edge_in_dim,
    compute_struct3d_edge_in_dim,
    crc32c,
)
from ..data.batching import collate_evo_v6_padded, collate_struct3d_batch
from ..data.evo_features import EvoV6SampleRecord, build_synthetic_evo_v6_sample
from ..data.struct3d_features import Struct3dSampleRecord, build_synthetic_struct3d_v4_sample
from ..models.evo import EvoTowerV6, EvoV6Config
from ..models.struct3d import Struct3dTowerV4, Struct3dV4Config
from .format import MmapPvvep08Model, Pvvep08Header, parse_fusion_mode, parse_indel_phys_mode
from .layout import (
    compute_member_layout,
    pack_member_into_payload,
    prepare_evo_v6_export_state_dict,
    tensor_specs_evo_v6,
    tensor_specs_struct3d_v4,
)
from .numpy_infer import numpy_infer_pvvep08_evo, numpy_infer_pvvep08_struct3d


def _softplus_f32(x: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    x64 = np.asarray(x, dtype=np.float64)
    return np.where(x64 > 20.0, x64, np.log1p(np.exp(x64))).astype(np.float32)


def _inv_softplus_f32(val: float) -> np.float32:
    v = float(val)
    if v <= 0.0:
        return np.float32(-80.0)
    return np.float32(math.log(math.expm1(v)) if v < 20.0 else v)


def load_checkpoint_weights_for_export(
    ckpt_path: str | Path, *, use_raw_weights: bool = False, expected_arch: str | None = None
) -> tuple[dict[str, Any], dict[str, npt.NDArray[np.float32]]]:
    """Loads `(model_cfg, fp32_numpy_state_dict)` using EMA weights unless `use_raw_weights=True`."""
    payload = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    model_cfg: dict[str, Any] = dict(payload["model_config"])
    if expected_arch is not None:
        arch = payload.get("model_arch") or model_cfg.get("model_arch")
        if arch != expected_arch:
            raise ValueError(f"{Path(ckpt_path).name}: model_arch={arch!r} != expected {expected_arch!r}")
    raw_sd = payload["model_state_dict"] if (use_raw_weights or payload.get("ema_state_dict") is None) else payload["ema_state_dict"]
    np_sd: dict[str, npt.NDArray[np.float32]] = {}
    for k, v in raw_sd.items():
        clean_k = str(k).removeprefix("_orig_mod.")
        if clean_k.startswith(("aux_", "head_aux_")) or ".aux_" in clean_k or ".head_aux_" in clean_k:
            continue
        np_sd[clean_k] = v.detach().to(dtype=torch.float32, device="cpu").numpy()
    return model_cfg, np_sd


def _verify_parity(
    *,
    bin_path: Path,
    s3d_ref_cfg: dict[str, Any] | None,
    s3d_raw_sds: list[dict[str, npt.NDArray[np.float32]]],
    evo_ref_cfg: dict[str, Any] | None,
    evo_raw_sds: list[dict[str, npt.NDArray[np.float32]]],
    verify_s3d: list[Struct3dSampleRecord] | None,
    verify_evo: list[EvoV6SampleRecord] | None,
    parity_tol: float,
    drop_hopfield: bool,
) -> dict[str, dict[str, float]]:
    report: dict[str, dict[str, float]] = {}
    with MmapPvvep08Model(bin_path) as mmap_m:
        if s3d_ref_cfg is not None and s3d_raw_sds:
            cfg3 = Struct3dV4Config.from_dict(s3d_ref_cfg)
            samples3 = verify_s3d or [build_synthetic_struct3d_v4_sample(k_neighbors=cfg3.k_neighbors, partner_k_neighbors=cfg3.partner_k_neighbors)]
            models3: list[Struct3dTowerV4] = []
            for sd in s3d_raw_sds:
                m3 = Struct3dTowerV4(cfg3)
                m3.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in sd.items() if k in m3.state_dict()}, strict=True)
                m3.eval()
                models3.append(m3)
            mh = mj = mhmm = mins = 0.0
            for smp in samples3:
                batch = collate_struct3d_batch([smp])
                with torch.no_grad():
                    outs = [m(batch) for m in models3]
                lq = smp.query_len
                h_pt = np.mean([o.h_i[0, :lq].cpu().numpy() for o in outs], axis=0)
                j_pt = np.mean([o.j_ij[0, :lq].cpu().numpy() for o in outs if o.j_ij is not None], axis=0)
                hmm_pt = np.mean([o.indel_hmm_logits[0, :lq].cpu().numpy() for o in outs], axis=0)
                ins_pt = np.mean([o.ins_aa_logits[0, :lq].cpu().numpy() for o in outs], axis=0)
                np_out = numpy_infer_pvvep08_struct3d(
                    mmap_m, base_node_feat=smp.base_node_feat, coord_n_ca_c_o=smp.coord_n_ca_c_o,
                    coord_mask=smp.coord_mask, torsion_pair_contig=smp.torsion_pair_contig, query_len=lq,
                    nbr_idx=smp.nbr_idx, edge_mask=smp.edge_mask, has_3d_edge=smp.has_3d_edge,
                    rev_edge_slot=smp.rev_edge_slot, same_chain=smp.same_chain,
                )
                mh = max(mh, float(np.max(np.abs(h_pt - np_out.h_i))))
                mj = max(mj, float(np.max(np.abs(j_pt - np_out.j_ij))))
                mhmm = max(mhmm, float(np.max(np.abs(hmm_pt - np_out.indel_hmm_logits))))
                mins = max(mins, float(np.max(np.abs(ins_pt - np_out.ins_aa_logits))))
            report["struct3d_v4"] = {"max_abs_h_diff": mh, "max_abs_j_diff": mj, "max_abs_indel_hmm_diff": mhmm, "max_abs_ins_aa_diff": mins}
            if max(mh, mj, mhmm, mins) > parity_tol:
                raise AssertionError(f"PVVEP08 Struct3dTowerV4 parity exceeded {parity_tol}: {report['struct3d_v4']}")

        if evo_ref_cfg is not None and evo_raw_sds:
            cfge = EvoV6Config.from_dict(evo_ref_cfg)
            samplese = verify_evo or [build_synthetic_evo_v6_sample(k_neighbors=cfge.k_neighbors, use_blosum_pca4_edge=cfge.use_blosum_pca4_edge)]
            modelse: list[EvoTowerV6] = []
            for sd in evo_raw_sds:
                me = EvoTowerV6(cfge)
                me.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in sd.items() if k in me.state_dict()}, strict=True)
                me.eval()
                modelse.append(me)
            mh = mj = mhw = mhg = mhmm = mins = 0.0
            for smp_e in samplese:
                ebatch = collate_evo_v6_padded([smp_e])
                with torch.no_grad():
                    outs = [m(ebatch, materialize_dense_j=True) for m in modelse]
                le = smp_e.seq_len
                h_pt = np.mean([o.h_i[0, :le].cpu().numpy() for o in outs], axis=0)
                j_pt = np.mean([o.j_ij[0, :le].cpu().numpy() for o in outs if o.j_ij is not None], axis=0)
                hmm_pt = np.mean([o.indel_hmm_logits[0, :le].cpu().numpy() for o in outs], axis=0)
                ins_pt = np.mean([o.ins_aa_logits[0, :le].cpu().numpy() for o in outs], axis=0)
                np_e = numpy_infer_pvvep08_evo(
                    mmap_m, node_feat=smp_e.node_feat, nbr_idx=smp_e.nbr_idx, edge_mask=smp_e.edge_mask,
                    rev_edge_slot=smp_e.rev_edge_slot, apc_mi_val=smp_e.apc_mi_val, gauss_dca_frob=smp_e.gauss_dca_frob,
                    is_local_seq=smp_e.is_local_seq, gauss_dca_edge_stats=smp_e.gauss_dca_edge_stats,
                    blosum_pca4_edge=smp_e.blosum_pca4_edge, gdca_u=smp_e.gdca_u, gdca_v=smp_e.gdca_v,
                    gdca_k_fwd=smp_e.gdca_k_fwd, gdca_k_rev=smp_e.gdca_k_rev, gdca_j=smp_e.gdca_j,
                )
                if int(cfge.hopfield_rank) > 0:
                    hw_pt = np.concatenate([o.hopfield_w[0, :le].cpu().numpy() for o in outs if o.hopfield_w is not None], axis=-1)
                    assert np_e.hopfield_w is not None and np_e.hopfield_gamma_eff is not None
                    hg_exp = np.zeros_like(np_e.hopfield_gamma_eff) if drop_hopfield else np.concatenate(
                        [o.hopfield_gamma_eff[0].cpu().numpy() / float(len(outs)) for o in outs if o.hopfield_gamma_eff is not None], axis=-1
                    )
                    mhw = max(mhw, float(np.max(np.abs(hw_pt - np_e.hopfield_w))))
                    mhg = max(mhg, float(np.max(np.abs(hg_exp - np_e.hopfield_gamma_eff))))
                else:
                    if np_e.hopfield_w is not None or np_e.hopfield_gamma_eff is not None:
                        raise AssertionError("Expected hopfield_w=None and hopfield_gamma_eff=None when hopfield_rank == 0")
                    if any(o.hopfield_w is not None or o.hopfield_gamma_eff is not None for o in outs):
                        raise AssertionError("Expected PyTorch hopfield outputs None when hopfield_rank == 0")
                mh = max(mh, float(np.max(np.abs(h_pt - np_e.h_i))))
                mj = max(mj, float(np.max(np.abs(j_pt - np_e.j_ij))))
                mhmm = max(mhmm, float(np.max(np.abs(hmm_pt - np_e.indel_hmm_logits))))
                mins = max(mins, float(np.max(np.abs(ins_pt - np_e.ins_aa_logits))))
            report["evo_v6"] = {"max_abs_h_diff": mh, "max_abs_j_diff": mj, "max_abs_hopfield_w_diff": mhw, "max_abs_hopfield_gamma_diff": mhg, "max_abs_indel_hmm_diff": mhmm, "max_abs_ins_aa_diff": mins}
            if max(mh, mj, mhw, mhg, mhmm, mins) > parity_tol:
                raise AssertionError(f"PVVEP08 EvoTowerV6 parity exceeded {parity_tol}: {report['evo_v6']}")
    return report


def export_pvvep08_binary(
    *,
    struct3d_checkpoints: Sequence[str | Path] | None = None,
    evo_checkpoints: Sequence[str | Path] | None = None,
    out_path: str | Path,
    fusion_mode: int | str | FusionMode = FusionMode.EQUAL_CONVEX_LOP,
    indel_phys_mode: int | str | IndelPhysicsMode = IndelPhysicsMode.C1_V721,
    indel_reg_half_win: int = PVVEP08_DEFAULT_INDEL_REG_HALF_WIN,
    rms_eps: float = PVVEP08_DEFAULT_RMS_EPS,
    rms_min_scale: float = PVVEP08_DEFAULT_RMS_MIN_SCALE,
    fusion_indel_phys3d_alpha: float = PVVEP08_DEFAULT_FUSION_INDEL_PHYS3D_ALPHA,
    s3d_potts_temp: float | None = None,
    evo_potts_temp: float | None = None,
    s3d_info_gain_nats: float = 0.0,
    evo_info_gain_nats: float = 0.0,
    evo_recalib_json: str | Path | None = None,
    s3d_calib_json: str | Path | None = None,
    s3d_boltz_mj_prior: float | None = None,
    drop_hopfield: bool = False,
    use_raw_weights: bool = False,
    verify_struct3d_samples: list[Struct3dSampleRecord] | None = None,
    verify_evo_samples: list[EvoV6SampleRecord] | None = None,
    auto_synthetic_verify: bool = True,
    out_meta_json: str | Path | None = None,
    parity_tol: float = 1.0e-3,
    max_file_bytes: int = PVVEP08_MAX_FILE_BYTES,
    model_license: str = "CC-BY-NC-4.0",
) -> dict[str, Any]:
    """Exports 64B-aligned zero-OOF `PVVEP08` `.pvvep` binary with atomic `.tmp`+`fsync`+`os.replace`."""
    s3d_paths = [Path(p) for p in (struct3d_checkpoints or ())]
    evo_paths = [Path(p) for p in (evo_checkpoints or ())]
    if not s3d_paths and not evo_paths:
        raise ValueError("export_pvvep08_binary requires at least one struct3d or evo checkpoint")
    if len(s3d_paths) > PVVEP08_MAX_MEMBERS or len(evo_paths) > PVVEP08_MAX_MEMBERS:
        raise ValueError(f"PVVEP08 supports at most {PVVEP08_MAX_MEMBERS} members per tower")
    evo_recalib: dict[str, Any] | None = None
    if evo_recalib_json is not None:
        if not evo_paths:
            raise ValueError("--evo-recalib-json requires at least one evo checkpoint")
        if evo_potts_temp is not None:
            raise ValueError("Cannot pass both --evo-recalib-json and explicit --evo-potts-temp")
        evo_recalib = json.loads(Path(evo_recalib_json).read_text(encoding="utf-8"))
        eff_evo_temp = float(evo_recalib["selected_solution"]["t_star_evo"])
    else:
        eff_evo_temp = PVVEP08_DEFAULT_POTTS_TEMP if evo_potts_temp is None else float(evo_potts_temp)
    s3d_calib: dict[str, Any] | None = None
    eff_s3d_mj_prior: float | None
    eff_s3d_mj_pre_temp: float | None
    if s3d_calib_json is not None:
        if not s3d_paths or s3d_potts_temp is not None or s3d_boltz_mj_prior is not None:
            raise ValueError("--s3d-calib-json requires struct3d checkpoints and forbids explicit --s3d-potts-temp / --s3d-boltz-mj-prior")
        s3d_calib, eff_s3d_temp, eff_s3d_mj_prior, eff_s3d_mj_pre_temp = load_and_validate_s3d_calib_json(
            s3d_calib_json, checkpoint_paths=s3d_paths, use_raw_weights=bool(use_raw_weights)
        )
    else:
        eff_s3d_temp = PVVEP08_DEFAULT_POTTS_TEMP if s3d_potts_temp is None else float(s3d_potts_temp)
        eff_s3d_mj_prior = None if s3d_boltz_mj_prior is None else float(s3d_boltz_mj_prior)
        eff_s3d_mj_pre_temp = None if eff_s3d_mj_prior is None else (eff_s3d_mj_prior * eff_s3d_temp)
    if not (0.0 < eff_s3d_temp <= PVVEP08_MAX_POTTS_TEMP) or not (0.0 < eff_evo_temp <= PVVEP08_MAX_POTTS_TEMP):
        raise ValueError(f"Invalid Potts temperatures: s3d={eff_s3d_temp}, evo={eff_evo_temp}")
    if eff_s3d_mj_prior is not None:
        if (not math.isfinite(eff_s3d_mj_prior)) or eff_s3d_mj_prior < 0.0:
            raise ValueError(f"s3d_boltz_mj_prior must be finite >= 0.0, got {eff_s3d_mj_prior!r}")
        if not s3d_paths:
            raise ValueError("s3d_boltz_mj_prior requires at least one struct3d checkpoint")

    fmode = parse_fusion_mode(fusion_mode)
    indel_phys_byte, indel_phys_enum = parse_indel_phys_mode(indel_phys_mode)
    flags = 0
    payload = bytearray()

    s3d_ref_cfg: dict[str, Any] | None = None
    s3d_raw_sds: list[dict[str, npt.NDArray[np.float32]]] = []
    s3d_orig_mj_prior: list[dict[str, float]] = []
    s3d_off = s3d_stride = 0
    if s3d_paths:
        flags |= PVVEP08_FLAG_HAS_STRUCT3D
        target_mj_pre_temp = eff_s3d_mj_pre_temp
        for idx, p in enumerate(s3d_paths):
            cfg, sd = load_checkpoint_weights_for_export(p, use_raw_weights=use_raw_weights, expected_arch=STRUCT3D_V4_MODEL_ARCH)
            if s3d_ref_cfg is None:
                s3d_ref_cfg = cfg
            else:
                for k in ("hidden_dim", "msg_dim", "ffn_dim", "j_head_hidden", "global_ctx_bottleneck", "num_layers", "k_neighbors", "partner_k_neighbors", "max_partner_nodes", "num_rbf", "max_rel_pos"):
                    if int(cfg[k]) != int(s3d_ref_cfg[k]):
                        raise ValueError(f"Struct3dV4 member {idx} mismatch on {k}")
            if target_mj_pre_temp is not None:
                if "phys_skip_weight_raw" in sd:
                    raw_arr = np.asarray(sd["phys_skip_weight_raw"], dtype=np.float32).reshape(PVVEP08_S3D_PHYS_SKIP_ACTIVE_LEN).copy()
                    orig_lam = _softplus_f32(raw_arr[:2])
                    s3d_orig_mj_prior.append({"lambda_mj_h": float(orig_lam[0]), "lambda_mj_j": float(orig_lam[1])})
                    raw_arr[:2] = _inv_softplus_f32(target_mj_pre_temp)
                    sd["phys_skip_weight_raw"] = raw_arr
                elif "s3d_phys_skip_weights" in sd:
                    slab_arr = np.asarray(sd["s3d_phys_skip_weights"], dtype=np.float32).reshape(PVVEP08_S3D_PHYS_SKIP_SLAB_FLOATS).copy()
                    s3d_orig_mj_prior.append({"lambda_mj_h": float(slab_arr[0]), "lambda_mj_j": float(slab_arr[1])})
                    slab_arr[:2] = np.float32(target_mj_pre_temp)
                    sd["s3d_phys_skip_weights"] = slab_arr
                else:
                    raise ValueError(f"s3d_v4[{idx}]: missing phys_skip_weight_raw for --s3d-boltz-mj-prior")
            s3d_raw_sds.append(sd)
        assert s3d_ref_cfg is not None
        s3d_edge_in = compute_struct3d_edge_in_dim(int(s3d_ref_cfg["num_rbf"]), int(s3d_ref_cfg["max_rel_pos"]))
        s3d_specs = tensor_specs_struct3d_v4(
            hidden_dim=int(s3d_ref_cfg["hidden_dim"]), msg_dim=int(s3d_ref_cfg["msg_dim"]),
            ffn_dim=int(s3d_ref_cfg["ffn_dim"]), j_head_hidden=int(s3d_ref_cfg["j_head_hidden"]),
            global_ctx_bottleneck=int(s3d_ref_cfg["global_ctx_bottleneck"]),
            num_layers=int(s3d_ref_cfg["num_layers"]), edge_in_dim=s3d_edge_in,
        )
        _, s3d_stride = compute_member_layout(s3d_specs)
        s3d_off = PVVEP08_HEADER_BYTES + len(payload)
        for idx, sd in enumerate(s3d_raw_sds):
            sd_exp = dict(sd)
            if "indel_hb_weight_raw" in sd_exp:
                sd_exp["indel_hb_weights"] = _softplus_f32(np.asarray(sd_exp.pop("indel_hb_weight_raw"), dtype=np.float32).reshape(2))
            elif "indel_hb_weights" in sd_exp:
                sd_exp["indel_hb_weights"] = np.asarray(sd_exp["indel_hb_weights"], dtype=np.float32).reshape(2)
            else:
                raise ValueError(f"s3d_v4[{idx}]: missing indel_hb_weight_raw")
            if "phys_skip_weight_raw" in sd_exp:
                slab16 = np.zeros((PVVEP08_S3D_PHYS_SKIP_SLAB_FLOATS,), dtype=np.float32)
                slab16[:PVVEP08_S3D_PHYS_SKIP_ACTIVE_LEN] = _softplus_f32(np.asarray(sd_exp.pop("phys_skip_weight_raw"), dtype=np.float32).reshape(PVVEP08_S3D_PHYS_SKIP_ACTIVE_LEN))
                sd_exp["s3d_phys_skip_weights"] = slab16
            elif "s3d_phys_skip_weights" in sd_exp:
                slab = np.asarray(sd_exp["s3d_phys_skip_weights"], dtype=np.float32).reshape(PVVEP08_S3D_PHYS_SKIP_SLAB_FLOATS)
                if not bool(np.all(slab[PVVEP08_S3D_PHYS_SKIP_ACTIVE_LEN:] == 0.0)):
                    raise ValueError(f"s3d_v4[{idx}]: non-zero reserved tail in s3d_phys_skip_weights")
                sd_exp["s3d_phys_skip_weights"] = slab
            else:
                raise ValueError(f"s3d_v4[{idx}]: missing phys_skip_weight_raw")
            pack_member_into_payload(payload, sd_exp, s3d_specs, s3d_stride, f"s3d_v4[{idx}]")

    evo_ref_cfg: dict[str, Any] | None = None
    evo_raw_sds: list[dict[str, npt.NDArray[np.float32]]] = []
    evo_off = evo_stride = 0
    use_gdca = use_pca4 = False
    if evo_paths:
        flags |= PVVEP08_FLAG_HAS_EVO
        for idx, p in enumerate(evo_paths):
            cfg, sd = load_checkpoint_weights_for_export(p, use_raw_weights=use_raw_weights, expected_arch=EVO_V6_MODEL_ARCH)
            if evo_recalib is not None:
                sd, cfg, eff_evo_temp = apply_evo_recalib_to_state_dict_and_cfg(
                    sd, cfg, evo_recalib, drop_hopfield=bool(drop_hopfield)
                )
            if evo_ref_cfg is None:
                evo_ref_cfg = cfg
            else:
                for k in ("hidden_dim", "msg_dim", "ffn_dim", "j_head_hidden", "global_ctx_bottleneck", "num_layers", "k_neighbors", "max_rel_pos", "j_low_rank", "hopfield_rank"):
                    if int(cfg[k]) != int(evo_ref_cfg[k]):
                        raise ValueError(f"EvoV6 member {idx} mismatch on {k}")
                for bk in ("use_gauss_dca_skip", "use_blosum_pca4_edge"):
                    if bool(cfg.get(bk, False)) != bool(evo_ref_cfg.get(bk, False)):
                        raise ValueError(f"EvoV6 member {idx} mismatch on {bk}")
            evo_raw_sds.append(sd)
        assert evo_ref_cfg is not None
        use_gdca = bool(evo_ref_cfg.get("use_gauss_dca_skip", False))
        use_pca4 = bool(evo_ref_cfg.get("use_blosum_pca4_edge", False))
        if use_gdca:
            flags |= PVVEP08_FLAG_EVO_USE_GAUSS_DCA_SKIP
        evo_edge_in = compute_evo_v6_edge_in_dim(int(evo_ref_cfg["max_rel_pos"]), use_blosum_pca4=use_pca4)
        evo_specs = tensor_specs_evo_v6(
            hidden_dim=int(evo_ref_cfg["hidden_dim"]), msg_dim=int(evo_ref_cfg["msg_dim"]),
            ffn_dim=int(evo_ref_cfg["ffn_dim"]), j_head_hidden=int(evo_ref_cfg["j_head_hidden"]),
            global_ctx_bottleneck=int(evo_ref_cfg["global_ctx_bottleneck"]), num_layers=int(evo_ref_cfg["num_layers"]),
            edge_in_dim=evo_edge_in, j_low_rank=int(evo_ref_cfg["j_low_rank"]),
            hopfield_rank=int(evo_ref_cfg["hopfield_rank"]),
            pssm_skip_hidden=int(evo_ref_cfg.get("pssm_skip_hidden", PVVEP08_DEFAULT_PSSM_SKIP_HIDDEN)),
            clade_skip_hidden=int(evo_ref_cfg.get("clade_skip_hidden", PVVEP08_DEFAULT_CLADE_SKIP_HIDDEN)),
            boltz_skip_hidden=int(evo_ref_cfg.get("boltz_skip_hidden", PVVEP08_DEFAULT_BOLTZ_SKIP_HIDDEN)),
            use_gauss_dca_skip=use_gdca,
            gauss_dca_skip_hidden=int(evo_ref_cfg.get("gauss_dca_skip_hidden", PVVEP08_DEFAULT_GAUSS_DCA_SKIP_HIDDEN)),
        )
        _, evo_stride = compute_member_layout(evo_specs)
        evo_off = PVVEP08_HEADER_BYTES + len(payload)
        for idx, sd in enumerate(evo_raw_sds):
            pack_member_into_payload(payload, prepare_evo_v6_export_state_dict(sd, use_gauss_dca_skip=use_gdca, drop_hopfield=bool(drop_hopfield)), evo_specs, evo_stride, f"evo_v6[{idx}]")

    payload_bytes = bytes(payload)
    total_size = PVVEP08_HEADER_BYTES + len(payload_bytes)
    if total_size > int(max_file_bytes):
        raise ValueError(f"PVVEP08 size {total_size} exceeds ceiling {max_file_bytes}")
    payload_crc, payload_sha = crc32c(payload_bytes), hashlib.sha256(payload_bytes).digest()

    hdr = Pvvep08Header(
        magic=PVVEP08_MAGIC, version=PVVEP08_VERSION, flags=flags, payload_offset=PVVEP08_HEADER_BYTES,
        payload_bytes=len(payload_bytes), s3d_payload_offset=s3d_off, s3d_member_stride_bytes=s3d_stride,
        evo_payload_offset=evo_off, evo_member_stride_bytes=evo_stride, payload_crc32c=payload_crc,
        header_crc32c=0, payload_sha256=payload_sha, num_members_3d=len(s3d_raw_sds),
        s3d_hidden_dim=int(s3d_ref_cfg["hidden_dim"]) if s3d_ref_cfg else 0,
        s3d_msg_dim=int(s3d_ref_cfg["msg_dim"]) if s3d_ref_cfg else 0,
        s3d_ffn_dim=int(s3d_ref_cfg["ffn_dim"]) if s3d_ref_cfg else 0,
        s3d_j_head_hidden=int(s3d_ref_cfg["j_head_hidden"]) if s3d_ref_cfg else 0,
        s3d_global_ctx_bottleneck=int(s3d_ref_cfg["global_ctx_bottleneck"]) if s3d_ref_cfg else 0,
        s3d_num_layers=int(s3d_ref_cfg["num_layers"]) if s3d_ref_cfg else 0,
        s3d_k_neighbors=int(s3d_ref_cfg["k_neighbors"]) if s3d_ref_cfg else 0,
        s3d_partner_k_neighbors=int(s3d_ref_cfg["partner_k_neighbors"]) if s3d_ref_cfg else 0,
        s3d_max_partner_nodes=int(s3d_ref_cfg["max_partner_nodes"]) if s3d_ref_cfg else 0,
        s3d_num_rbf=int(s3d_ref_cfg["num_rbf"]) if s3d_ref_cfg else 0,
        s3d_max_rel_pos=int(s3d_ref_cfg["max_rel_pos"]) if s3d_ref_cfg else 0,
        s3d_node_in_dim=PVVEP08_STRUCT3D_NODE_IN_DIM if s3d_ref_cfg else 0,
        s3d_edge_in_dim=compute_struct3d_edge_in_dim(int(s3d_ref_cfg["num_rbf"]), int(s3d_ref_cfg["max_rel_pos"])) if s3d_ref_cfg else 0,
        s3d_num_indel_hmm_channels=NUM_INDEL_HMM_CHANNELS if s3d_ref_cfg else 0, s3d_aux_exported=0,
        s3d_rbf_d_min=2.0 if s3d_ref_cfg else 0.0, s3d_rbf_d_max=22.0 if s3d_ref_cfg else 0.0,
        s3d_partner_cutoff_angstrom=float(s3d_ref_cfg.get("partner_cutoff_angstrom", 22.0)) if s3d_ref_cfg else 0.0,
        s3d_ln_eps=float(s3d_ref_cfg.get("ln_eps", PVVEP08_DEFAULT_LN_EPS)) if s3d_ref_cfg else 0.0,
        num_members_evo=len(evo_raw_sds),
        evo_hidden_dim=int(evo_ref_cfg["hidden_dim"]) if evo_ref_cfg else 0,
        evo_msg_dim=int(evo_ref_cfg["msg_dim"]) if evo_ref_cfg else 0,
        evo_ffn_dim=int(evo_ref_cfg["ffn_dim"]) if evo_ref_cfg else 0,
        evo_j_head_hidden=int(evo_ref_cfg["j_head_hidden"]) if evo_ref_cfg else 0,
        evo_global_ctx_bottleneck=int(evo_ref_cfg["global_ctx_bottleneck"]) if evo_ref_cfg else 0,
        evo_num_layers=int(evo_ref_cfg["num_layers"]) if evo_ref_cfg else 0,
        evo_k_neighbors=int(evo_ref_cfg["k_neighbors"]) if evo_ref_cfg else 0,
        evo_node_in_dim=PVVEP08_EVO_NODE_IN_DIM if evo_ref_cfg else 0,
        evo_edge_in_dim=compute_evo_v6_edge_in_dim(int(evo_ref_cfg["max_rel_pos"]), use_blosum_pca4=use_pca4) if evo_ref_cfg else 0,
        evo_max_rel_pos=int(evo_ref_cfg["max_rel_pos"]) if evo_ref_cfg else 0,
        evo_j_low_rank=int(evo_ref_cfg["j_low_rank"]) if evo_ref_cfg else 0,
        evo_hopfield_rank=int(evo_ref_cfg["hopfield_rank"]) if evo_ref_cfg else 0,
        evo_pssm_skip_hidden=int(evo_ref_cfg.get("pssm_skip_hidden", PVVEP08_DEFAULT_PSSM_SKIP_HIDDEN)) if evo_ref_cfg else 0,
        evo_clade_skip_hidden=int(evo_ref_cfg.get("clade_skip_hidden", PVVEP08_DEFAULT_CLADE_SKIP_HIDDEN)) if evo_ref_cfg else 0,
        evo_boltz_skip_hidden=int(evo_ref_cfg.get("boltz_skip_hidden", PVVEP08_DEFAULT_BOLTZ_SKIP_HIDDEN)) if evo_ref_cfg else 0,
        evo_gauss_dca_skip_hidden=int(evo_ref_cfg.get("gauss_dca_skip_hidden", PVVEP08_DEFAULT_GAUSS_DCA_SKIP_HIDDEN)) if (evo_ref_cfg and use_gdca) else 0,
        evo_aux_exported=0,
        evo_ln_eps=float(evo_ref_cfg.get("ln_eps", PVVEP08_DEFAULT_LN_EPS)) if evo_ref_cfg else 0.0,
        evo_pssm_skip_eps=float(evo_ref_cfg.get("pssm_skip_eps", PVVEP08_DEFAULT_PSSM_SKIP_EPS)) if evo_ref_cfg else 0.0,
        evo_pssm_skip_max_scale=float(evo_ref_cfg.get("pssm_skip_max_scale", PVVEP08_DEFAULT_PSSM_SKIP_MAX_SCALE)) if evo_ref_cfg else 0.0,
        evo_clade_skip_max_scale=float(evo_ref_cfg.get("clade_skip_max_scale", PVVEP08_DEFAULT_CLADE_SKIP_MAX_SCALE)) if evo_ref_cfg else 0.0,
        evo_boltz_skip_max_scale=float(evo_ref_cfg.get("boltz_skip_max_scale", PVVEP08_DEFAULT_BOLTZ_SKIP_MAX_SCALE)) if evo_ref_cfg else 0.0,
        evo_gauss_dca_skip_max_scale=float(evo_ref_cfg.get("gauss_dca_skip_max_scale", PVVEP08_DEFAULT_GAUSS_DCA_SKIP_MAX_SCALE)) if (evo_ref_cfg and use_gdca) else 0.0,
        evo_ctmc_k=float(evo_ref_cfg.get("ctmc_k", PVVEP08_DEFAULT_CTMC_K)) if evo_ref_cfg else 0.0,
        evo_js_shrink_k=float(evo_ref_cfg.get("js_shrink_k", PVVEP08_DEFAULT_JS_SHRINK_K)) if evo_ref_cfg else 0.0,
        ensemble_combine_mode=PVVEP08_ENSEMBLE_MEAN_POTTS, weight_dtype=PVVEP08_WEIGHT_DTYPE_FP32_BLIS,
        indel_reg_half_win=int(indel_reg_half_win), fusion_mode=int(fmode),
        evo_use_blosum_pca4_edge=1 if use_pca4 else 0, rms_eps=float(rms_eps), rms_min_scale=float(rms_min_scale),
        fusion_indel_phys3d_alpha=float(fusion_indel_phys3d_alpha),
        s3d_potts_temp=eff_s3d_temp, evo_potts_temp=eff_evo_temp,
        indel_phys_mode=indel_phys_byte,
        s3d_info_gain_nats=float(s3d_info_gain_nats), evo_info_gain_nats=float(evo_info_gain_nats),
    )

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(f".tmp_{out_p.name}.{os.getpid()}")
    try:
        with tmp_p.open("wb") as f:
            f.write(hdr.pack())
            f.write(payload_bytes)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_p, out_p)
    except BaseException:
        tmp_p.unlink(missing_ok=True)
        raise

    parity: dict[str, dict[str, float]] = {}
    if auto_synthetic_verify or verify_struct3d_samples or verify_evo_samples:
        parity = _verify_parity(
            bin_path=out_p, s3d_ref_cfg=s3d_ref_cfg, s3d_raw_sds=s3d_raw_sds,
            evo_ref_cfg=evo_ref_cfg, evo_raw_sds=evo_raw_sds,
            verify_s3d=verify_struct3d_samples, verify_evo=verify_evo_samples,
            parity_tol=parity_tol, drop_hopfield=bool(drop_hopfield),
        )

    meta: dict[str, Any] = {
        "format": "PVVEP08", "version": PVVEP08_VERSION, "out_path": str(out_p),
        "file_bytes": total_size, "file_mib": round(total_size / (1024.0 * 1024.0), 4),
        "payload_sha256": payload_sha.hex(), "payload_crc32c": f"0x{payload_crc:08x}",
        "fusion_mode": fmode.name, "indel_phys_mode": indel_phys_enum.value,
        "fusion_indel_phys3d_alpha": float(fusion_indel_phys3d_alpha),
        "evo_use_blosum_pca4_edge": use_pca4, "evo_drop_hopfield": bool(drop_hopfield),
        "num_members_3d": len(s3d_raw_sds), "num_members_evo": len(evo_raw_sds),
        "s3d_potts_temp": eff_s3d_temp, "evo_potts_temp": eff_evo_temp,
        "s3d_info_gain_nats": float(s3d_info_gain_nats), "evo_info_gain_nats": float(evo_info_gain_nats),
        "evo_recalib": None if evo_recalib is None else {
            "json_path": str(evo_recalib_json), "param_mode": evo_recalib["selected_solution"]["param_mode"],
            "gate_mode": evo_recalib["selected_solution"]["gate_mode"],
            "skip_scope": str(evo_recalib.get("skip_scope", SkipRecalibScope.ALL.value)),
            "t_star_evo": eff_evo_temp, "r_j_nn": evo_recalib["selected_solution"]["r_j_nn"],
            "gdca_effective_scale": evo_recalib["selected_solution"]["gdca_effective_scale"],
        },
        "s3d_calib": None if s3d_calib is None else {
            "json_path": str(s3d_calib_json),
            "calib_mode": str(s3d_calib.get("calib_mode", S3dMjCalibMode.POST_TEMP_FIXED_POINT.value)),
            "t_star_s3d": eff_s3d_temp, "lambda_mj": eff_s3d_mj_prior,
            "effective_pre_temp_lambda_mj": eff_s3d_mj_pre_temp,
            "fixed_point_residual": float(s3d_calib["fixed_point_residual"]),
            "t_hat_post_div": float(s3d_calib["t_hat_post_div"]),
        },
        "s3d_boltz_mj_prior": None if not (eff_s3d_mj_prior is not None and eff_s3d_mj_pre_temp is not None and s3d_raw_sds) else {
            "lambda_mj": eff_s3d_mj_prior, "s3d_potts_temp": eff_s3d_temp,
            "effective_pre_temp_lambda_mj": eff_s3d_mj_pre_temp,
            "original_member_lambda_mj": s3d_orig_mj_prior,
        },
        "parity_tol": float(parity_tol),
        "model_license": model_license, "parity": parity,
    }
    if out_meta_json is not None:
        mp = Path(out_meta_json)
        mp.parent.mkdir(parents=True, exist_ok=True)
        tmp_mp = mp.with_name(f".{mp.name}.tmp.{os.getpid()}")
        try:
            with tmp_mp.open("wb") as f_meta:
                f_meta.write((json.dumps(meta, indent=2) + "\n").encode("utf-8"))
                f_meta.flush()
                os.fsync(f_meta.fileno())
            os.replace(tmp_mp, mp)
        except BaseException:
            tmp_mp.unlink(missing_ok=True)
            raise
    return meta


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export zero-OOF PVVEP08 .pvvep binary (Struct3dTowerV4 + EvoTowerV6).")
    ap.add_argument("--struct3d-checkpoints", nargs="*", default=[])
    ap.add_argument("--evo-checkpoints", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--out-meta-json", default=None)
    ap.add_argument(
        "--fusion-mode",
        default="d3_eq",
        choices=("d3_eq", "d4_div_k1", "v81_fp", "v81-fp", "v82_poe", "v82-poe", "poe_f1", "0", "1", "2", "3"),
    )
    ap.add_argument("--indel-phys-mode", default="c1_v721", choices=("c1_v721", "c2_fix_ins_bbvol_anmclos", "c1", "c2", "0", "1"))
    ap.add_argument("--s3d-info-gain-nats", type=float, default=0.0)
    ap.add_argument("--evo-info-gain-nats", type=float, default=0.0)
    ap.add_argument("--fusion-indel-phys3d-alpha", type=float, default=PVVEP08_DEFAULT_FUSION_INDEL_PHYS3D_ALPHA)
    ap.add_argument("--s3d-potts-temp", type=float, default=None)
    ap.add_argument("--evo-potts-temp", type=float, default=None)
    ap.add_argument("--evo-recalib-json", default=None)
    ap.add_argument("--s3d-calib-json", default=None)
    ap.add_argument("--s3d-boltz-mj-prior", type=float, default=None)
    ap.add_argument("--parity-tol", type=float, default=1.0e-3)
    ap.add_argument("--indel-reg-half-win", type=int, default=PVVEP08_DEFAULT_INDEL_REG_HALF_WIN)
    ap.add_argument("--drop-hopfield", action="store_true")
    ap.add_argument("--use-raw-weights", action="store_true")
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args(argv)
    meta = export_pvvep08_binary(
        struct3d_checkpoints=args.struct3d_checkpoints, evo_checkpoints=args.evo_checkpoints,
        out_path=args.out, fusion_mode=args.fusion_mode, indel_phys_mode=args.indel_phys_mode,
        fusion_indel_phys3d_alpha=args.fusion_indel_phys3d_alpha,
        s3d_potts_temp=args.s3d_potts_temp, evo_potts_temp=args.evo_potts_temp,
        s3d_info_gain_nats=args.s3d_info_gain_nats, evo_info_gain_nats=args.evo_info_gain_nats,
        evo_recalib_json=args.evo_recalib_json, s3d_calib_json=args.s3d_calib_json,
        s3d_boltz_mj_prior=args.s3d_boltz_mj_prior,
        indel_reg_half_win=args.indel_reg_half_win, drop_hopfield=args.drop_hopfield,
        use_raw_weights=args.use_raw_weights, auto_synthetic_verify=not args.no_verify,
        parity_tol=float(args.parity_tol), out_meta_json=args.out_meta_json,
    )
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
