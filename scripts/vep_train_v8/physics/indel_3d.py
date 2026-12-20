# SPDX-License-Identifier: AGPL-3.0-or-later
"""Zero-`torch` pure-3D structural indel geometry track & `C0`/`C1`/`C2-fix-ins-bbvol-anmclos` physics."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from typing import Final, NoReturn

if sys.version_info >= (3, 11):
    from typing import assert_never
else:
    def assert_never(value: NoReturn) -> NoReturn:
        raise AssertionError(f"Unhandled value: {value!r}")

import numpy as np
import numpy.typing as npt

from ..constants import (
    CHARGED_AA_SET,
    GLY_ZAMYATNIN_VOL_A3,
    INV_RT_298K_NATS_PER_KCAL,
    PACE_SCHOLTZ_HELIX_KCAL,
    PRO_AA_IDX,
    ZAMYATNIN_VOL_A3,
    IndelPhysicsMode,
    StructureModality,
)

_LN_2: Final[float] = math.log(2.0)
_MAX_ZAMYATNIN_VOL_A3: Final[float] = 227.8
_TRANS_PEPTIDE_CA_CONTOUR_A: Final[float] = 3.80
_INDEL_3D_CLOSURE_BITS_PER_A: Final[float] = 0.65
_INDEL_3D_SS_DEL_EXTEND_FACTOR: Final[float] = 0.50
_INDEL_3D_SS_INS_EXTEND_FACTOR: Final[float] = 0.35
_INDEL_3D_DEL_CAVITY_BITS: Final[float] = 2.50
_INDEL_3D_INS_STERIC_BITS: Final[float] = 2.20
_INDEL_3D_INS_CHARGE_BURIAL_BITS: Final[float] = 1.40
_INDEL_3D_INS_SHEET_PRO_BITS: Final[float] = 2.20
_INDEL_SS_DEL_BITS: Final[tuple[float, ...]] = (0.0, 0.0, 0.0, -1.20, -2.60, -1.40, -2.90)
_INDEL_SS_INS_BITS: Final[tuple[float, ...]] = (0.0, 0.0, 0.0, -1.10, -2.75, -1.25, -3.00)
_LIT_SS_HBOND_KCAL: Final[tuple[float, ...]] = (0.0, 0.0, 0.0, -1.00, -2.00, -1.00, -2.00)
_LIT_ERIKSSON_CAVITY_KCAL_PER_A3: Final[float] = 0.024
_LIT_BURIED_CHARGE_KCAL: Final[float] = 1.50
_LIT_SHEET_PRO_KCAL: Final[float] = 3.00
_LIT_WLC_MAX_EXCESS_A: Final[float] = 6.0
_C2_ANM_CLOSURE_K_KCAL_PER_A2: Final[float] = 0.25
_ADAPTIVE_PLDDT_MID: Final[float] = 70.0
_ADAPTIVE_PLDDT_TEMP: Final[float] = 10.0
_ADAPTIVE_EXP_MOBILE_CONF: Final[float] = 0.25
_ADAPTIVE_LONG_COIL_MIN: Final[int] = 5
_ADAPTIVE_LONG_COIL_DECAY: Final[float] = 5.0
_ADAPTIVE_HSE_DECAY: Final[float] = 6.0


@dataclass(frozen=True, slots=True)
class Indel3dSiteTrack:
    """Per-residue 3D indel geometry track for pure-3D structural indel physics."""

    ca_xyz: npt.NDArray[np.float64]
    valid_ca: npt.NDArray[np.bool_]
    chain_seg_id: npt.NDArray[np.int32]
    ss_class: npt.NDArray[np.uint8]
    confidence: npt.NDArray[np.float64]
    burial: npt.NDArray[np.float64]


def _af2_plddt_confidence(plddt: float) -> float:
    if (not math.isfinite(plddt)) or plddt <= 0.0:
        return 0.0
    p_u8 = round(max(0.0, min(100.0, plddt)))
    if p_u8 == 0:
        return 0.0
    if p_u8 == 100:
        return 1.0
    s0 = 1.0 / (1.0 + math.exp(_ADAPTIVE_PLDDT_MID / _ADAPTIVE_PLDDT_TEMP))
    s100 = 1.0 / (1.0 + math.exp(-(100.0 - _ADAPTIVE_PLDDT_MID) / _ADAPTIVE_PLDDT_TEMP))
    sp = 1.0 / (1.0 + math.exp(-(float(p_u8) - _ADAPTIVE_PLDDT_MID) / _ADAPTIVE_PLDDT_TEMP))
    return max(0.0, min(1.0, (sp - s0) / (s100 - s0)))


def _exp_long_coil_confidence(run_len: int) -> float:
    if run_len <= _ADAPTIVE_LONG_COIL_MIN:
        return 1.0
    excess = float(run_len - _ADAPTIVE_LONG_COIL_MIN)
    c = _ADAPTIVE_EXP_MOBILE_CONF + (1.0 - _ADAPTIVE_EXP_MOBILE_CONF) * math.exp(-excess / _ADAPTIVE_LONG_COIL_DECAY)
    return max(_ADAPTIVE_EXP_MOBILE_CONF, min(1.0, c))


def compute_nonlocal_ca10_counts_numpy(
    ca_coords: npt.NDArray[np.float64] | npt.NDArray[np.float32],
    coord_mask: npt.NDArray[np.bool_],
) -> npt.NDArray[np.int32]:
    """Counts `|{j : |i - j| >= 6, valid[j], ||Ca[i] - Ca[j]||_2 <= 10.0 A}|`."""
    seq_len = int(coord_mask.shape[0])
    if seq_len == 0:
        return np.zeros((0,), dtype=np.int32)
    ca = np.asarray(ca_coords, dtype=np.float64)
    valid = np.asarray(coord_mask, dtype=np.bool_) & np.all(np.isfinite(ca), axis=-1)
    if not bool(np.any(valid)):
        return np.zeros((seq_len,), dtype=np.int32)
    ca_safe = np.where(valid[:, None], ca, 0.0)
    idx = np.arange(seq_len, dtype=np.int64)
    ca_sq = np.sum(ca_safe * ca_safe, axis=-1)
    d2 = np.maximum(ca_sq[:, None] + ca_sq[None, :] - 2.0 * (ca_safe @ ca_safe.T), 0.0)
    return np.asarray((valid[:, None] & valid[None, :] & (np.abs(idx[:, None] - idx[None, :]) >= 6) & (d2 <= 100.0)).sum(axis=-1), dtype=np.int32)


def compute_afdb_packing_c3d_numpy(
    ca_coords: npt.NDArray[np.float32] | None,
    coord_mask: npt.NDArray[np.bool_],
    *,
    modality: int,
    plddt: npt.NDArray[np.float32] | None = None,
    fusion_afdb_pack_k: float = 0.0,
) -> npt.NDArray[np.float32]:
    """Per-residue physical `c_3d` (`Experimental=1.0`, `AlphaFold=clamp(pLDDT/100)` with optional packing gate)."""
    cm = np.asarray(coord_mask, dtype=np.bool_)
    seq_len = int(cm.shape[0])
    if seq_len == 0:
        return np.zeros((0,), dtype=np.float32)
    ca = np.asarray(ca_coords, dtype=np.float64) if ca_coords is not None else None
    valid = (cm & np.all(np.isfinite(ca), axis=-1)) if ca is not None else cm.copy()
    if int(modality) == int(StructureModality.EXPERIMENTAL):
        return valid.astype(np.float32)
    if int(modality) != int(StructureModality.ALPHAFOLD):
        return np.zeros((seq_len,), dtype=np.float32)
    if plddt is None:
        base_c = valid.astype(np.float64)
    else:
        p = np.asarray(plddt, dtype=np.float64)
        base_c = np.where(valid, np.where(np.isfinite(p), np.clip(p / 100.0, 0.0, 1.0), 0.0), 0.0)
    k_pack = float(fusion_afdb_pack_k)
    if (not math.isfinite(k_pack)) or k_pack <= 0.0 or ca is None:
        return np.where(valid, base_c, 0.0).astype(np.float32)
    n_nl = compute_nonlocal_ca10_counts_numpy(ca, valid).astype(np.float64)
    return np.where(valid, base_c * (n_nl / (n_nl + k_pack)), 0.0).astype(np.float32)


def build_indel_3d_site_track_numpy(
    *,
    coord_n_ca_c_o: npt.NDArray[np.float32],
    coord_mask: npt.NDArray[np.bool_],
    modality: int,
    plddt_raw: npt.NDArray[np.float32] | None,
    dssp_2bit: npt.NDArray[np.uint8],
    hse_up_down_f16: npt.NDArray[np.float16] | None,
    closure_3d_f16: npt.NDArray[np.float16] | None,
    indel_ss_class_u8: npt.NDArray[np.uint8] | None,
) -> Indel3dSiteTrack:
    """Exact per-residue 3D indel geometry track for pure-3D indel physics."""
    seq_len = int(coord_mask.shape[0])
    coords = coord_n_ca_c_o.astype(np.float64)
    cm = np.asarray(coord_mask, dtype=np.bool_)
    ca_xyz = coords[:, 1, :]
    valid_ca = cm & np.all(np.isfinite(ca_xyz), axis=-1)
    valid_bb = cm & np.all(np.isfinite(coords), axis=(1, 2))

    chain_seg_id = np.zeros((seq_len,), dtype=np.int32)
    seg = 0
    for i in range(seq_len):
        if i == 0:
            if not valid_bb[i]:
                seg += 1
        elif (not valid_bb[i]) or (not valid_bb[i - 1]):
            seg += 1
        else:
            d_cn = coords[i, 0] - coords[i - 1, 2]
            if float(d_cn[0] * d_cn[0] + d_cn[1] * d_cn[1] + d_cn[2] * d_cn[2]) > 6.25:
                seg += 1
        chain_seg_id[i] = seg

    ss_class = np.zeros((seq_len,), dtype=np.uint8)
    if indel_ss_class_u8 is not None and len(indel_ss_class_u8) >= seq_len:
        raw_ss = np.asarray(indel_ss_class_u8[:seq_len], dtype=np.uint8) & np.uint8(0x7F)
        ss_class = np.where(valid_ca, np.minimum(raw_ss, np.uint8(6)), np.uint8(0)).astype(np.uint8)

    confidence = np.zeros((seq_len,), dtype=np.float64)
    if modality == int(StructureModality.ALPHAFOLD):
        if plddt_raw is not None:
            for i in range(seq_len):
                if valid_ca[i]:
                    confidence[i] = _af2_plddt_confidence(float(plddt_raw[i]))
        else:
            confidence[valid_ca] = 1.0
    elif modality == int(StructureModality.EXPERIMENTAL):
        d2 = np.asarray(dssp_2bit, dtype=np.uint8)
        coil_run = np.zeros((seq_len,), dtype=np.int32)
        i = 0
        while i < seq_len:
            if valid_ca[i] and d2[i] == 3:
                j = i + 1
                while j < seq_len and valid_ca[j] and d2[j] == 3 and chain_seg_id[j] == chain_seg_id[i]:
                    j += 1
                coil_run[i:j] = j - i
                i = j
            else:
                i += 1
        for i in range(seq_len):
            if valid_ca[i]:
                confidence[i] = _exp_long_coil_confidence(int(coil_run[i]))

    burial = np.zeros((seq_len,), dtype=np.float64)
    if hse_up_down_f16 is not None and len(hse_up_down_f16) >= seq_len:
        hse_norm = np.clip(np.nan_to_num(hse_up_down_f16[:seq_len, 0].astype(np.float64), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
        beta_hse = np.clip(1.0 - np.exp(-np.rint(hse_norm * 32.0) / _ADAPTIVE_HSE_DECAY), 0.0, 1.0)
        if closure_3d_f16 is not None and len(closure_3d_f16) >= seq_len:
            cv12 = np.clip(np.nan_to_num(closure_3d_f16[:seq_len, 2].astype(np.float64), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
            burial = np.where(valid_ca, np.clip(beta_hse * (0.65 + 0.35 * cv12), 0.0, 1.0), 0.0)
        else:
            burial = np.where(valid_ca, beta_hse, 0.0)
    return Indel3dSiteTrack(ca_xyz, valid_ca, chain_seg_id, ss_class, confidence, burial)


def _pure_3d_site_weight(coverage_gate: npt.NDArray[np.float64], pos: int, conf: float) -> float:
    a = float(coverage_gate[pos]) if 0 <= pos < len(coverage_gate) else conf
    return max(0.0, min(1.0, conf)) if (math.isfinite(a) and a > 0.0 and math.isfinite(conf) and conf > 0.0) else 0.0


def score_pure_3d_indel_phys_nats_numpy(
    *,
    wt_aa: npt.NDArray[np.int64],
    del_start: int,
    del_end: int,
    ins_aa: npt.NDArray[np.int64],
    track: Indel3dSiteTrack | None,
    coverage_gate: npt.NDArray[np.float64],
    mode: IndelPhysicsMode,
) -> float:
    """Closed-form pure-3D structural indel physics (`<= 0.0` nats) for `C0`, `C1`, or `C2-fix-ins-bbvol-anmclos`."""
    if mode is IndelPhysicsMode.C0_NONE or track is None:
        return 0.0
    if mode is IndelPhysicsMode.C1_V721:
        is_c2 = False
    elif mode is IndelPhysicsMode.C2_FIX_INS_BBVOL_ANMCLOS:
        is_c2 = True
    else:
        assert_never(mode)

    seq_len, ds, de, ins_len = len(wt_aa), int(del_start), int(del_end), len(ins_aa)
    del_len = de - ds
    if seq_len == 0 or ds < 0 or de > seq_len or ds > de or del_len == ins_len or (del_len == 0 and (ds == 0 or ds == seq_len)):
        return 0.0

    total_nats = 0.0
    if del_len > 0:
        p_ss_sum = p_ss_min = cav_nats = 0.0
        for r in range(ds, de):
            if not track.valid_ca[r]:
                continue
            w = _pure_3d_site_weight(coverage_gate, r, float(track.confidence[r]))
            if w <= 0.0:
                continue
            ss = int(track.ss_class[r])
            p_ss = (w * _LIT_SS_HBOND_KCAL[ss] * INV_RT_298K_NATS_PER_KCAL) if is_c2 else (w * _INDEL_SS_DEL_BITS[ss] * _LN_2)
            p_ss_sum += p_ss
            p_ss_min = min(p_ss_min, p_ss)
            beta, wt_r = float(track.burial[r]), int(wt_aa[r])
            if is_c2:
                vol_ex = max(0.0, float(ZAMYATNIN_VOL_A3[wt_r]) - GLY_ZAMYATNIN_VOL_A3) if 0 <= wt_r < 20 else 50.0
                cav_nats -= w * _LIT_ERIKSSON_CAVITY_KCAL_PER_A3 * INV_RT_298K_NATS_PER_KCAL * (beta * beta) * vol_ex
            else:
                vol_n = float(ZAMYATNIN_VOL_A3[wt_r]) / _MAX_ZAMYATNIN_VOL_A3 if 0 <= wt_r < 20 else 0.60
                cav_nats -= w * _INDEL_3D_DEL_CAVITY_BITS * _LN_2 * (beta * beta) * vol_n
        ss_nats = p_ss_min + _INDEL_3D_SS_DEL_EXTEND_FACTOR * (p_ss_sum - p_ss_min)

        bridge_nats = 0.0
        if ds > 0 and de < seq_len:
            l_i, r_i = ds - 1, de
            if track.valid_ca[l_i] and track.valid_ca[r_i] and int(track.chain_seg_id[l_i]) == int(track.chain_seg_id[r_i]):
                b_conf = min(float(track.confidence[l_i]), float(track.confidence[r_i]))
                w_l, w_r = float(coverage_gate[l_i]), float(coverage_gate[r_i])
                if b_conf > 0.0 and math.isfinite(w_l) and w_l > 0.0 and math.isfinite(w_r) and w_r > 0.0:
                    excess_a = max(0.0, float(np.linalg.norm(track.ca_xyz[l_i] - track.ca_xyz[r_i])) - _TRANS_PEPTIDE_CA_CONTOUR_A)
                    if excess_a > 0.0:
                        if is_c2:
                            dd = min(excess_a, _LIT_WLC_MAX_EXCESS_A)
                            bridge_nats = -b_conf * 0.5 * _C2_ANM_CLOSURE_K_KCAL_PER_A2 * INV_RT_298K_NATS_PER_KCAL * (dd * dd)
                        else:
                            bridge_nats = -b_conf * _INDEL_3D_CLOSURE_BITS_PER_A * excess_a * _LN_2
        total_nats += min(0.0, ss_nats + cav_nats + bridge_nats)

    if ins_len > 0 and ds > 0 and de < seq_len:
        l_r, r_r = ds - 1, de
        if track.valid_ca[l_r] and track.valid_ca[r_r] and int(track.chain_seg_id[l_r]) == int(track.chain_seg_id[r_r]):
            w_junc = min(
                _pure_3d_site_weight(coverage_gate, l_r, float(track.confidence[l_r])),
                _pure_3d_site_weight(coverage_gate, r_r, float(track.confidence[r_r])),
            )
            if w_junc > 0.0:
                ss_l, ss_r = int(track.ss_class[l_r]), int(track.ss_class[r_r])
                ss_nats = (
                    max(_LIT_SS_HBOND_KCAL[ss_l], _LIT_SS_HBOND_KCAL[ss_r]) * INV_RT_298K_NATS_PER_KCAL
                    if is_c2
                    else max(_INDEL_SS_INS_BITS[ss_l], _INDEL_SS_INS_BITS[ss_r]) * (1.0 + _INDEL_3D_SS_INS_EXTEND_FACTOR * float(ins_len - 1)) * _LN_2
                )
                beta_sq = (0.5 * (float(track.burial[l_r]) + float(track.burial[r_r]))) ** 2
                helix_w = 1.0 if (ss_l == 4 and ss_r == 4) else (0.45 if (ss_l in (3, 4) and ss_r in (3, 4)) else 0.0)
                is_sheet_int = (ss_l == 6) and (ss_r == 6)
                chem_nats = 0.0
                for aa_i in ins_aa:
                    a = int(aa_i)
                    if is_c2:
                        vol_full = float(ZAMYATNIN_VOL_A3[a]) if 0 <= a < 20 else 110.0
                        chem_nats -= _LIT_ERIKSSON_CAVITY_KCAL_PER_A3 * INV_RT_298K_NATS_PER_KCAL * beta_sq * vol_full
                        if a in CHARGED_AA_SET:
                            chem_nats -= _LIT_BURIED_CHARGE_KCAL * INV_RT_298K_NATS_PER_KCAL * beta_sq
                        if helix_w > 0.0 and 0 <= a < 20:
                            chem_nats -= INV_RT_298K_NATS_PER_KCAL * helix_w * float(PACE_SCHOLTZ_HELIX_KCAL[a])
                        elif is_sheet_int and a == PRO_AA_IDX:
                            chem_nats -= _LIT_SHEET_PRO_KCAL * INV_RT_298K_NATS_PER_KCAL
                    else:
                        vol_n = float(ZAMYATNIN_VOL_A3[a]) / _MAX_ZAMYATNIN_VOL_A3 if 0 <= a < 20 else 0.60
                        chem_nats -= _INDEL_3D_INS_STERIC_BITS * _LN_2 * beta_sq * vol_n
                        if a in CHARGED_AA_SET:
                            chem_nats -= _INDEL_3D_INS_CHARGE_BURIAL_BITS * _LN_2 * beta_sq
                        if helix_w > 0.0 and 0 <= a < 20:
                            chem_nats -= INV_RT_298K_NATS_PER_KCAL * helix_w * float(PACE_SCHOLTZ_HELIX_KCAL[a])
                        elif is_sheet_int and a == PRO_AA_IDX:
                            chem_nats -= _INDEL_3D_INS_SHEET_PRO_BITS * _LN_2
                total_nats += w_junc * min(0.0, ss_nats + chem_nats)
    return min(0.0, total_nats) if math.isfinite(total_nats) else 0.0
