# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pure-NumPy zero-`torch` `EvoTowerV6` (`238D` node with pure-`LW-I-7` `#34`, `75D`/`91D` edge, Shell-0 dropout) sample builder."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final, Protocol

import numpy as np
import numpy.typing as npt

from ..constants import (
    EVO_V8_MSA_ALL_DIM,
    EVO_V8_NODE_IN_DIM,
    EVO_V8_OFF_BOLTZ_B4,
    EVO_V8_OFF_BOLTZ_B16,
    EVO_V8_OFF_CLADE_DEPTH,
    EVO_V8_OFF_CLADE_JUMP,
    EVO_V8_OFF_DH,
    EVO_V8_OFF_E_IND,
    EVO_V8_OFF_GAUSS_DCA_SUMMARY,
    EVO_V8_OFF_HAS_MSA,
    EVO_V8_OFF_HAS_MSA_COL,
    EVO_V8_OFF_JSD,
    EVO_V8_OFF_POS,
    EVO_V8_OFF_SCALARS,
    EVO_V8_OFF_SHELL_NEFF,
    EVO_V8_OFF_SHELL_PRES,
    EVO_V8_OFF_TIER_NEFF,
    EVO_V8_OFF_TKF91,
    GAUSS_DCA_MIN_NEFF,
    MAX_HOMOLOGS_V4,
    NO_TIER_SLOT,
    NUM_AA_CHANNELS,
    NUM_INDEL_HMM_CHANNELS,
    NUM_PHYLO_SHELLS_V4,
    NUM_TIER_SCALAR_CHANNELS,
    NUM_TKF91_INDEL_CHANNELS,
    PVVEP08_EVO_BLOSUM_PCA4_EDGE_DIM,
    PVVEP08_EVO_DEFAULT_K_NEIGHBORS,
    UNKNOWN_OR_GAP_AA_U8,
    AuxPresenceFlags,
    MsaDepthTier,
    ResidueAuxBits,
    compute_cross_shell_jsd_dh_numpy,
)
from .evo_graph import (
    build_evo_v6_gauss_dca_edge_features_numpy,
    build_evo_v6_graph_numpy,
    compute_blosum62_pca4_bilinear_single_numpy,
    compute_gauss_dca_j_edge_stats_single_numpy,
)
from .gemme34_sidecar import LW7_CLASS_LUT
from .shards import ApcMiCsrView, PvvshdSampleView
from .struct3d_features import DEFAULT_MODALITY_DROPOUT, ModalityDropoutConfig, extract_unsupervised_targets

_BOLTZ_CLAMP_ABS: Final[float] = 20.0
_SHALLOWEST_SHELL_IDX: Final[int] = 0


def _probe_multinomial_2d() -> bool:
    try:
        np.random.default_rng(0).multinomial(2, np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.float64))
        return True
    except Exception:
        return False


_MULTINOMIAL_2D: Final[bool] = _probe_multinomial_2d()


def apply_boltz_wt_gamma0_numpy(
    phi0: npt.NDArray[np.float32],
    wt_aa_u8: npt.NDArray[np.uint8],
    t_jet: npt.NDArray[np.float32],
    *,
    beta: float,
    gamma0: float = 0.0,
) -> npt.NDArray[np.float32]:
    out = np.array(phi0, dtype=np.float32, copy=True)
    g0 = float(gamma0)
    if g0 <= 0.0 or out.shape[0] == 0:
        return out
    log_g0 = math.log(g0)
    t_eff = np.maximum(np.clip(np.nan_to_num(np.asarray(t_jet, dtype=np.float64), nan=0.0), 0.0, 1.0), 1.0 / 33.0)
    scale = float(beta) / t_eff
    wt = np.asarray(wt_aa_u8, dtype=np.int64)
    valid = (wt >= 0) & (wt < NUM_AA_CHANNELS)
    if bool(np.any(valid)):
        idx = np.nonzero(valid)[0]
        w_aa, s_val = wt[idx], scale[idx]
        out[idx, w_aa] = (np.logaddexp(s_val * out[idx, w_aa].astype(np.float64), log_g0) / s_val).astype(np.float32)
    return out


def _select_msa_tier(
    record: np.void, is_training: bool, dropout_cfg: ModalityDropoutConfig, rng: np.random.Generator | None
) -> MsaDepthTier:
    tier_map = record["tier_dedup_map"]
    if (not is_training) or rng is None:
        for t in (MsaDepthTier.FULL, MsaDepthTier.MID, MsaDepthTier.SHALLOW):
            if int(tier_map[int(t)]) != NO_TIER_SLOT:
                return t
        return MsaDepthTier.FULL
    avail = [t for t in (MsaDepthTier.SHALLOW, MsaDepthTier.MID, MsaDepthTier.FULL) if int(tier_map[int(t)]) != NO_TIER_SLOT]
    if not avail:
        return MsaDepthTier.FULL
    weights = np.array([dropout_cfg.tier_probs[int(t)] for t in avail], dtype=np.float64)
    w_sum = float(weights.sum())
    if w_sum <= 0.0:
        return avail[-1]
    weights /= w_sum
    return avail[int(rng.choice(len(avail), p=weights))]


def _sample_msa_col_mask_numpy(
    crop_len: int, mask_prob: float, span_mask_frac: float, rng: np.random.Generator
) -> npt.NDArray[np.bool_]:
    if span_mask_frac <= 0.0:
        return np.asarray(rng.random(crop_len) < mask_prob, dtype=np.bool_)
    p_span, p_iid = mask_prob * span_mask_frac, mask_prob * (1.0 - span_mask_frac)
    masked = np.zeros(crop_len, dtype=np.bool_)
    if crop_len >= 3 and p_span > 0.0:
        target = int(rng.binomial(crop_len, min(p_span, 1.0)))
        if 0 < target < 3:
            if float(rng.random()) < (float(target) / 3.0):
                s = int(rng.integers(0, crop_len - 2))
                masked[s : s + 3] = True
        elif target >= 3:
            max_span = min(9, crop_len)
            for _ in range(max(4, (target // 3) * 4 + 4)):
                if int(masked.sum()) >= target:
                    break
                sl = int(rng.integers(3, max_span + 1))
                st = int(rng.integers(0, crop_len - sl + 1))
                masked[st : st + sl] = True
    if p_iid > 0.0:
        masked |= rng.random(crop_len) < p_iid
    return masked


def _thin_shell_profile_multinomial_numpy(
    prof_f: npt.NDArray[np.float32], active_mask: npt.NDArray[np.bool_], n_draw: int, rng: np.random.Generator
) -> npt.NDArray[np.float32]:
    if n_draw <= 0:
        return prof_f
    row_sums = prof_f.sum(axis=1)
    pop = active_mask & np.isfinite(row_sums) & (row_sums > 0.0)
    if not bool(np.any(pop)):
        return prof_f
    p64 = np.maximum(prof_f[pop].astype(np.float64), 0.0)
    p64 = p64 / np.maximum(p64.sum(axis=1, keepdims=True), 1.0e-12)
    pref = p64[:, :-1].sum(axis=1, keepdims=True)
    if bool(np.any(pref > 1.0)):
        p64[:, :-1] = np.where(pref > 1.0, p64[:, :-1] / (pref + 1.0e-12), p64[:, :-1])
    p64[:, -1] = np.maximum(0.0, 1.0 - p64[:, :-1].sum(axis=1))
    n_i = int(n_draw)
    counts = rng.multinomial(n_i, p64) if _MULTINOMIAL_2D else np.stack([rng.multinomial(n_i, p64[r]) for r in range(p64.shape[0])], axis=0)
    out = prof_f.copy()
    out[pop] = counts.astype(np.float32) / np.float32(n_i)
    return out


@dataclass(frozen=True, slots=True)
class EvoV6SampleRecord:
    """Pure-MSA `PVVSHD04` sample record for `EvoTowerV6` (`238D` node, `75D`/`91D` edge, zero 3D/aux)."""

    accession: str
    stratum: int
    aux_flags: int
    has_msa: bool
    n_eff_full: float
    seq_len: int
    node_feat: npt.NDArray[np.float32]
    nbr_idx: npt.NDArray[np.int32]
    edge_mask: npt.NDArray[np.bool_]
    rev_edge_slot: npt.NDArray[np.int16]
    apc_mi_val: npt.NDArray[np.float32]
    gauss_dca_frob: npt.NDArray[np.float32]
    is_local_seq: npt.NDArray[np.float32]
    gauss_dca_edge_stats: npt.NDArray[np.float32]
    blosum_pca4_edge: npt.NDArray[np.float32] | None
    gdca_u: npt.NDArray[np.int32]
    gdca_v: npt.NDArray[np.int32]
    gdca_k_fwd: npt.NDArray[np.int16]
    gdca_k_rev: npt.NDArray[np.int16]
    gdca_j: npt.NDArray[np.float32]
    aa_u8: npt.NDArray[np.uint8]
    homolog_aa_u8: npt.NDArray[np.uint8]
    homolog_valid: npt.NDArray[np.bool_]
    deep_aa_target: npt.NDArray[np.float32]
    deep_msa_valid: npt.NDArray[np.bool_]
    deep_t_jet: npt.NDArray[np.float32]
    indel_hmm_trans: npt.NDArray[np.float32]
    indel_hmm_valid: npt.NDArray[np.uint8]
    indel_ins_aa_u8: npt.NDArray[np.uint8]
    aux_site_flags: npt.NDArray[np.uint16]
    msa_col_masked: npt.NDArray[np.bool_]
    is_superres_tier: bool
    is_masked_view: bool
    tier_neff_eff: float
    shell_log1p_neff: npt.NDArray[np.float32]


def build_evo_v6_sample_numpy(
    sample: PvvshdSampleView,
    *,
    is_training: bool,
    k_neighbors: int = PVVEP08_EVO_DEFAULT_K_NEIGHBORS,
    use_gauss_dca_skip: bool = False,
    use_blosum_pca4_edge: bool = False,
    dropout_cfg: ModalityDropoutConfig = DEFAULT_MODALITY_DROPOUT,
    rng: np.random.Generator | None = None,
    homolog_k_sub: int = 8,
    decoupled_masking: bool = True,
    masked_view_prob: float = 0.50,
    boltz_wt_gamma0: float = 0.0,
    eval_msa_col_mask_prob: float = 0.0,
    shell0_dropout_prob: float = 0.0,
) -> EvoV6SampleRecord:
    """Zero-`torch` pure-MSA `PVVSHD04` `EvoV6SampleRecord` builder (bit-exact with frozen oracle)."""
    rec = sample.record
    orig_len, aux_flags, stratum = int(rec["seq_len"]), int(rec["aux_flags"]), int(rec["stratum"])
    has_msa = (sample.deep_aa_target_f16 is not None) and ((aux_flags & int(AuxPresenceFlags.HAS_MSA)) != 0)
    n_eff_full = float(np.nan_to_num(np.float32(rec["n_eff_tier_f16"][int(MsaDepthTier.FULL)]), nan=0.0, posinf=1.0e4, neginf=0.0)) if has_msa else 0.0

    if is_training and orig_len > dropout_cfg.max_train_crop_len:
        crop_len = int(dropout_cfg.max_train_crop_len)
        crop_start = int(rng.integers(0, orig_len - crop_len + 1)) if rng is not None else 0
    else:
        crop_len, crop_start = orig_len, 0
    crop_end = crop_start + crop_len
    sl = slice(crop_start, crop_end)

    msa_tier = _select_msa_tier(rec, is_training, dropout_cfg, rng)
    is_superres_tier = bool(msa_tier != MsaDepthTier.FULL)

    if is_training and has_msa:
        if decoupled_masking:
            is_masked_view = bool(rng is not None and float(rng.random()) < float(masked_view_prob))
            msa_col_masked = (
                _sample_msa_col_mask_numpy(crop_len, dropout_cfg.msa_col_mask_prob, dropout_cfg.msa_span_mask_frac, rng)
                if (is_masked_view and rng is not None)
                else np.zeros(crop_len, dtype=np.bool_)
            )
        else:
            is_masked_view = True
            msa_col_masked = (
                _sample_msa_col_mask_numpy(crop_len, dropout_cfg.msa_col_mask_prob, dropout_cfg.msa_span_mask_frac, rng)
                if rng is not None
                else np.zeros(crop_len, dtype=np.bool_)
            )
    elif (not is_training) and has_msa and rng is not None and float(eval_msa_col_mask_prob) > 0.0:
        is_masked_view = True
        msa_col_masked = ((sample.aux_site_flags_u16[sl] & int(ResidueAuxBits.HAS_MSA_COL)) != 0) & (rng.random(crop_len) < float(eval_msa_col_mask_prob))
    else:
        is_masked_view = False
        msa_col_masked = np.zeros(crop_len, dtype=np.bool_)

    nf = np.zeros((crop_len, EVO_V8_NODE_IN_DIM), dtype=np.float32)
    apc_csr: ApcMiCsrView | None = None
    gdca_csr: ApcMiCsrView | None = None
    gdca_active = False
    col_active = np.zeros(crop_len, dtype=np.bool_)
    tier_neff_eff = 0.0
    shell_log1p_eff = np.zeros(NUM_PHYLO_SHELLS_V4, dtype=np.float32)

    if has_msa:
        has_msa_col = (sample.aux_site_flags_u16[sl] & int(ResidueAuxBits.HAS_MSA_COL)) != 0
        col_active = has_msa_col & (~msa_col_masked)
        col_f = col_active.astype(np.float32)
        tier_neff_eff = max(float(np.nan_to_num(np.float32(rec["n_eff_tier_f16"][int(msa_tier)]), nan=0.0, posinf=1.0e4, neginf=0.0)), 0.0)
        sh_raw = sample.shell_log1p_neff_f16_for_tier(msa_tier)
        has_sh_neff = sh_raw is not None
        if sh_raw is not None:
            shell_log1p_eff = np.clip(np.nan_to_num(sh_raw.astype(np.float32), nan=0.0, posinf=12.0, neginf=0.0), 0.0, 12.0)

        drop_shallow = bool(is_training and rng is not None and dropout_cfg.shallow_shell_drop_prob > 0.0 and float(rng.random()) < dropout_cfg.shallow_shell_drop_prob)
        sh0_prof = sample.shell_profile_u8(msa_tier, 0) if sample.num_phylo_shells > 0 else None
        sh0_active = bool(sh0_prof is not None and bool(np.any((sh0_prof[sl].sum(axis=1) > 0) & col_active)))
        has_deeper = bool(has_sh_neff and np.any(shell_log1p_eff[1:] > 0.0))
        shell0_only = bool(
            is_training and (not drop_shallow) and rng is not None and float(shell0_dropout_prob) > 0.0
            and has_deeper and float(shell_log1p_eff[0]) > 0.0 and sh0_active and float(rng.random()) < float(shell0_dropout_prob)
        )
        if shell0_only:
            shell_log1p_eff[1:] = 0.0
            tier_neff_eff = float(math.expm1(max(float(shell_log1p_eff[0]), 0.0)))
            is_superres_tier = True

        thin_draws: list[int] | None = None
        if is_training and (not shell0_only) and rng is not None and has_sh_neff and dropout_cfg.msa_depth_thin_prob > 0.0 and tier_neff_eff > 4.0 and float(rng.random()) < dropout_cfg.msa_depth_thin_prob:
            hi_t = max(min(32.0, tier_neff_eff), 2.0)
            target_neff = float(math.exp(rng.uniform(math.log(2.0), math.log(hi_t))))
            ratio = min(max(target_neff / max(tier_neff_eff, 1.0e-6), 0.0), 1.0)
            tier_neff_eff = target_neff
            thin_draws = []
            for sh in range(NUM_PHYLO_SHELLS_V4):
                n_orig = float(math.expm1(max(float(shell_log1p_eff[sh]), 0.0)))
                n_sub = n_orig * ratio
                n_draw = max(round(n_sub), 1) if (n_orig >= 1.0 and n_sub > 0.0) else 0
                thin_draws.append(n_draw)
                shell_log1p_eff[sh] = math.log1p(float(n_draw)) if n_draw > 0 else 0.0

        shell_probs = np.zeros((crop_len, NUM_PHYLO_SHELLS_V4, NUM_AA_CHANNELS), dtype=np.float32)
        shell_pres = np.zeros((crop_len, NUM_PHYLO_SHELLS_V4), dtype=np.bool_)
        for sh in range(NUM_PHYLO_SHELLS_V4):
            if (drop_shallow and sh == _SHALLOWEST_SHELL_IDX) or (shell0_only and sh > 0) or sh >= sample.num_phylo_shells:
                continue
            sh_p = sample.shell_profile_u8(msa_tier, sh)
            if sh_p is not None:
                prof_f = sh_p[sl].astype(np.float32) * np.float32(1.0 / 255.0)
                sh_has = (sh_p[sl].sum(axis=1) > 0) & col_active
                if thin_draws is not None and rng is not None and thin_draws[sh] > 0:
                    prof_f = _thin_shell_profile_multinomial_numpy(prof_f, sh_has, thin_draws[sh], rng)
                p_cln = np.maximum(prof_f, np.float32(0.0)) * sh_has[:, None].astype(np.float32)
                shell_probs[:, sh, :], shell_pres[:, sh] = p_cln, sh_has
                nf[:, sh * NUM_AA_CHANNELS : (sh + 1) * NUM_AA_CHANNELS] = np.sqrt(p_cln).astype(np.float32)
                nf[:, EVO_V8_OFF_SHELL_PRES + sh] = sh_has.astype(np.float32)
        if has_sh_neff:
            for sh in range(NUM_PHYLO_SHELLS_V4):
                if (drop_shallow and sh == _SHALLOWEST_SHELL_IDX) or (shell0_only and sh > 0):
                    continue
                nf[:, EVO_V8_OFF_SHELL_NEFF + sh] = min(max(float(shell_log1p_eff[sh]), 0.0) / 6.0, 2.0) * col_f
        nf[:, EVO_V8_OFF_TIER_NEFF] = min(math.log1p(max(tier_neff_eff, 0.0)) / 6.0, 2.0) * col_f

        t_jet_loc = np.zeros(crop_len, dtype=np.float32)
        if shell0_only:
            p0 = shell_probs[:, 0, :].astype(np.float64)
            p0_sum = p0.sum(axis=-1, keepdims=True)
            p0_n = np.where(p0_sum > 1.0e-12, p0 / np.maximum(p0_sum, 1.0e-12), 0.0)
            ent0 = -np.sum(np.where(p0_n > 1.0e-12, p0_n * np.log(np.maximum(p0_n, 1.0e-12)), 0.0), axis=-1)
            nf[:, EVO_V8_OFF_SCALARS + 1] = np.clip(ent0 / math.log(float(NUM_AA_CHANNELS)), 0.0, 1.0).astype(np.float32) * shell_pres[:, 0].astype(np.float32)
        else:
            ts = sample.tier_scalars_f16(msa_tier)
            if ts is not None:
                sc_c = np.clip(np.nan_to_num(ts[sl].astype(np.float32), nan=0.0, posinf=5.0, neginf=0.0), -5.0, 5.0) * col_f[:, None]
                nf[:, EVO_V8_OFF_SCALARS : EVO_V8_OFF_SCALARS + NUM_TIER_SCALAR_CHANNELS] = sc_c
                t_jet_loc = np.clip(sc_c[:, 0], 0.0, 1.0)

        nf[:, EVO_V8_OFF_HAS_MSA_COL] = col_f
        nf[:, EVO_V8_OFF_HAS_MSA] = (~msa_col_masked).astype(np.float32)
        jsd_4, dh_4 = compute_cross_shell_jsd_dh_numpy(shell_probs, shell_pres)
        nf[:, EVO_V8_OFF_JSD : EVO_V8_OFF_JSD + 4] = jsd_4 * col_f[:, None]
        nf[:, EVO_V8_OFF_DH : EVO_V8_OFF_DH + 4] = dh_4 * col_f[:, None]

        if not shell0_only:
            tkf = sample.tkf91_indel_f16(msa_tier)
            if tkf is not None and ((aux_flags & int(AuxPresenceFlags.HAS_TKF91_INDEL)) != 0):
                nf[:, EVO_V8_OFF_TKF91 : EVO_V8_OFF_TKF91 + NUM_TKF91_INDEL_CHANNELS] = np.clip(np.nan_to_num(tkf[sl].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0) * col_f[:, None]
            cj, cd = sample.evo_clade_jump_u8(msa_tier), sample.evo_clade_depth_u8(msa_tier)
            if cj is not None:
                nf[:, EVO_V8_OFF_CLADE_JUMP : EVO_V8_OFF_CLADE_JUMP + 20] = cj[sl].astype(np.float32) * np.float32(1.0 / 255.0) * col_f[:, None]
            if cd is not None:
                nf[:, EVO_V8_OFF_CLADE_DEPTH : EVO_V8_OFF_CLADE_DEPTH + 20] = cd[sl].astype(np.float32) * np.float32(1.0 / 255.0) * col_f[:, None]
            aa_sl = sample.aa_u8[sl]
            if (aux_flags & int(AuxPresenceFlags.HAS_BOLTZ_LOO)) != 0:
                for b_raw, off_b, beta in ((sample.boltz_loo_b4_f16(msa_tier), EVO_V8_OFF_BOLTZ_B4, 4.0), (sample.boltz_loo_b16_f16(msa_tier), EVO_V8_OFF_BOLTZ_B16, 16.0)):
                    if b_raw is not None:
                        bf = np.nan_to_num(b_raw[sl].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
                        if (not is_training) and float(boltz_wt_gamma0) > 0.0:
                            bf = apply_boltz_wt_gamma0_numpy(bf, aa_sl, t_jet_loc, beta=beta, gamma0=boltz_wt_gamma0)
                        nf[:, off_b : off_b + 20] = np.clip(bf, -_BOLTZ_CLAMP_ABS, _BOLTZ_CLAMP_ABS) * col_f[:, None]
            if (aux_flags & int(AuxPresenceFlags.HAS_GEMME_WTFREE)) != 0:
                g_ind = sample.gemme_ind_f16(msa_tier)
                if g_ind is not None:
                    gi = np.nan_to_num(g_ind[sl].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
                    nf[:, EVO_V8_OFF_E_IND : EVO_V8_OFF_E_IND + 20] = np.clip(gi, -_BOLTZ_CLAMP_ABS, _BOLTZ_CLAMP_ABS) * col_f[:, None]
            apc_csr, gdca_csr = sample.apc_mi_csr(msa_tier), sample.gauss_dca_csr(msa_tier)
            gdca_active = bool(((aux_flags & int(AuxPresenceFlags.HAS_GAUSS_DCA)) != 0) and (tier_neff_eff >= GAUSS_DCA_MIN_NEFF) and (gdca_csr is not None))

    nbr_idx, edge_mask, rev_slot, apc_val, gdca_frob, is_local, gdca_sum = build_evo_v6_graph_numpy(
        seq_len=crop_len, apc_csr=apc_csr, gdca_csr=gdca_csr, gdca_active=gdca_active, crop_start=crop_start, k_neighbors=k_neighbors, local_k=12,
    )
    if has_msa:
        nf[:, EVO_V8_OFF_GAUSS_DCA_SUMMARY : EVO_V8_OFF_GAUSS_DCA_SUMMARY + 3] = gdca_sum * col_active.astype(np.float32)[:, None]
        if bool(np.any(msa_col_masked)):
            nf[msa_col_masked, :EVO_V8_MSA_ALL_DIM] = 0.0

    pos_orig = np.arange(crop_start, crop_end, dtype=np.float32)
    dist_c = np.float32(max(orig_len - 1, 1)) - pos_orig
    nf[:, EVO_V8_OFF_POS + 0] = np.exp(-pos_orig / np.float32(10.0))
    nf[:, EVO_V8_OFF_POS + 1] = np.exp(-pos_orig / np.float32(40.0))
    nf[:, EVO_V8_OFF_POS + 2] = np.exp(-dist_c / np.float32(10.0))
    nf[:, EVO_V8_OFF_POS + 3] = np.exp(-dist_c / np.float32(40.0))
    nf[:, EVO_V8_OFF_POS + 4] = pos_orig / np.float32(max(orig_len - 1, 1))
    nf[:, EVO_V8_OFF_POS + 5] = np.float32(math.log1p(orig_len) / 8.0)

    edge_stats, pca4_edge, gdca_u, gdca_v, gdca_kf, gdca_kr, gdca_j = build_evo_v6_gauss_dca_edge_features_numpy(
        seq_len=crop_len, nbr_idx=nbr_idx, edge_mask=edge_mask, col_active=col_active,
        gauss_dca_j_pairs=sample.gauss_dca_j_pairs, gdca_active=gdca_active, crop_start=crop_start,
        collect_arm_b_pairs=use_gauss_dca_skip, use_blosum_pca4=use_blosum_pca4_edge,
    )

    tgt = extract_unsupervised_targets(sample, sl, crop_len, aux_flags, max_homologs=1)
    k_sub = max(int(homolog_k_sub), 1)
    hom_aa = np.full((k_sub, crop_len), UNKNOWN_OR_GAP_AA_U8, dtype=np.uint8)
    hom_val = np.zeros((k_sub,), dtype=np.bool_)
    if sample.homolog_aa_u8 is not None and sample.homolog_aa_u8.shape[0] > 0:
        n_avail = min(int(sample.homolog_aa_u8.shape[0]), MAX_HOMOLOGS_V4)
        if is_training and rng is not None and n_avail > k_sub:
            hom_aa[:k_sub] = sample.homolog_aa_u8[rng.choice(n_avail, size=k_sub, replace=False), sl]
            hom_val[:k_sub] = True
        else:
            n_take = min(n_avail, k_sub)
            hom_aa[:n_take] = sample.homolog_aa_u8[:n_take, sl]
            hom_val[:n_take] = True

    return EvoV6SampleRecord(
        sample.accession, stratum, aux_flags, has_msa, n_eff_full, crop_len, nf, nbr_idx, edge_mask, rev_slot,
        apc_val, gdca_frob, is_local, edge_stats, pca4_edge, gdca_u, gdca_v, gdca_kf, gdca_kr, gdca_j,
        tgt.aa_u8, hom_aa, hom_val, tgt.deep_aa_target, tgt.deep_msa_valid, tgt.deep_t_jet,
        tgt.indel_hmm_trans, tgt.indel_hmm_valid, tgt.indel_ins_aa_u8, tgt.aux_site_flags,
        msa_col_masked, is_superres_tier, is_masked_view, tier_neff_eff, shell_log1p_eff,
    )


class EvoV6FeatureConfig(Protocol):
    """Zero-`torch` structural config contract for `EvoTowerV6` feature extraction (`EvoV6Config`)."""

    @property
    def k_neighbors(self) -> int: ...

    @property
    def use_gauss_dca_skip(self) -> bool: ...

    @property
    def use_blosum_pca4_edge(self) -> bool: ...


def build_evo_v6_sample_for_cfg(
    sample: PvvshdSampleView, cfg: EvoV6FeatureConfig, *, is_training: bool,
    dropout_cfg: ModalityDropoutConfig = DEFAULT_MODALITY_DROPOUT, rng: np.random.Generator | None = None,
    homolog_k_sub: int = 8, decoupled_masking: bool = True, masked_view_prob: float = 0.50,
    boltz_wt_gamma0: float = 0.0, eval_msa_col_mask_prob: float = 0.0, shell0_dropout_prob: float = 0.0,
) -> EvoV6SampleRecord:
    """Config-driven `EvoV6SampleRecord` builder propagating `k_neighbors`, `use_gauss_dca_skip`, and `use_blosum_pca4_edge`."""
    return build_evo_v6_sample_numpy(
        sample, is_training=is_training, k_neighbors=int(cfg.k_neighbors),
        use_gauss_dca_skip=bool(cfg.use_gauss_dca_skip), use_blosum_pca4_edge=bool(cfg.use_blosum_pca4_edge),
        dropout_cfg=dropout_cfg, rng=rng, homolog_k_sub=homolog_k_sub, decoupled_masking=decoupled_masking,
        masked_view_prob=masked_view_prob, boltz_wt_gamma0=boltz_wt_gamma0,
        eval_msa_col_mask_prob=eval_msa_col_mask_prob, shell0_dropout_prob=shell0_dropout_prob,
    )


def build_synthetic_evo_v6_sample(
    *, k_neighbors: int = PVVEP08_EVO_DEFAULT_K_NEIGHBORS, use_blosum_pca4_edge: bool = False, seed: int = 2028
) -> EvoV6SampleRecord:
    """Deterministic synthetic `238D` `EvoV6SampleRecord` for export parity."""
    rng = np.random.default_rng(seed)
    seq_len, k = 24, int(k_neighbors)
    nf = np.zeros((seq_len, EVO_V8_NODE_IN_DIM), dtype=np.float32)
    for sh in range(NUM_PHYLO_SHELLS_V4):
        nf[:, sh * 20 : (sh + 1) * 20] = np.sqrt(rng.dirichlet(np.ones(20), size=seq_len).astype(np.float32))
        nf[:, 100 + sh] = 1.0
        nf[:, 105 + sh] = np.float32(math.log1p(25.0 + 10.0 * sh) / 6.0)
    nf[:, 110] = np.float32(math.log1p(128.0) / 6.0)
    nf[:, 111:115] = rng.uniform(0.1, 0.9, size=(seq_len, 4)).astype(np.float32)
    nf[:, 115:117] = 1.0
    nf[:, 117:121] = rng.uniform(0.0, 0.3, size=(seq_len, 4)).astype(np.float32)
    nf[:, 121:125] = rng.uniform(-0.2, 0.2, size=(seq_len, 4)).astype(np.float32)
    nf[:, 125:129] = rng.uniform(-2.0, 0.5, size=(seq_len, 4)).astype(np.float32)
    nf[:, 129:169] = rng.uniform(0.0, 1.0, size=(seq_len, 40)).astype(np.float32)
    nf[:, 169:209] = rng.normal(0.0, 0.8, size=(seq_len, 40)).astype(np.float32)
    lw7_cls_vals = rng.normal(0.0, 0.8, size=(seq_len, 7)).astype(np.float32)
    nf[:, EVO_V8_OFF_E_IND : EVO_V8_OFF_E_IND + 20] = lw7_cls_vals[:, list(LW7_CLASS_LUT)]
    nf[:, EVO_V8_OFF_GAUSS_DCA_SUMMARY : EVO_V8_OFF_GAUSS_DCA_SUMMARY + 3] = np.array([1.0, 0.8, 0.4], dtype=np.float32)
    pos = np.arange(seq_len, dtype=np.float32)
    dist_c = np.float32(seq_len - 1) - pos
    nf[:, EVO_V8_OFF_POS : EVO_V8_OFF_POS + 6] = np.stack([np.exp(-pos / 10.0), np.exp(-pos / 40.0), np.exp(-dist_c / 10.0), np.exp(-dist_c / 40.0), pos / np.float32(seq_len - 1), np.full(seq_len, math.log1p(seq_len) / 8.0, dtype=np.float32)], axis=-1)

    nbr_idx = np.zeros((seq_len, k), dtype=np.int32)
    edge_mask = np.zeros((seq_len, k), dtype=np.bool_)
    apc = np.zeros((seq_len, k), dtype=np.float32)
    gfrob = np.zeros((seq_len, k), dtype=np.float32)
    is_loc = np.zeros((seq_len, k), dtype=np.float32)
    edge_stats = np.zeros((seq_len, k, 4), dtype=np.float32)
    pca4 = np.zeros((seq_len, k, PVVEP08_EVO_BLOSUM_PCA4_EDGE_DIM), dtype=np.float32) if use_blosum_pca4_edge else None
    for i in range(seq_len):
        for s_idx, j in enumerate([x for x in range(seq_len) if x != i][:k]):
            nbr_idx[i, s_idx], edge_mask[i, s_idx] = j, True
            is_loc[i, s_idx] = 1.0 if abs(j - i) <= 6 else 0.0
            apc[i, s_idx], gfrob[i, s_idx] = 0.05 + 0.02 * ((i + j) % 5), 0.1 + 0.03 * ((i * 3 + j) % 7)
    rev_slot = np.full((seq_len, k), -1, dtype=np.int16)
    for i in range(seq_len):
        for s_idx in range(k):
            if edge_mask[i, s_idx]:
                j = int(nbr_idx[i, s_idx])
                for t_idx in range(k):
                    if edge_mask[j, t_idx] and int(nbr_idx[j, t_idx]) == i:
                        rev_slot[i, s_idx] = t_idx
                        break
    gu, gv, gkf, gkr, gj = [], [], [], [], []
    for i in range(seq_len):
        for s_idx in range(k):
            if edge_mask[i, s_idx] and i < int(nbr_idx[i, s_idx]) and rev_slot[i, s_idx] >= 0 and ((i + int(nbr_idx[i, s_idx])) % 3 == 0):
                j, rev = int(nbr_idx[i, s_idx]), int(rev_slot[i, s_idx])
                raw = rng.normal(0.0, 0.25, size=(20, 20)).astype(np.float64)
                jb = (raw - raw.mean(axis=0, keepdims=True) - raw.mean(axis=1, keepdims=True)).astype(np.float32)
                st = compute_gauss_dca_j_edge_stats_single_numpy(jb)
                edge_stats[i, s_idx] = edge_stats[j, rev] = st
                if pca4 is not None:
                    bf = compute_blosum62_pca4_bilinear_single_numpy(jb)
                    pca4[i, s_idx], pca4[j, rev] = bf, bf.reshape(4, 4).T.reshape(16)
                gu.append(i)
                gv.append(j)
                gkf.append(s_idx)
                gkr.append(rev)
                gj.append(jb)
    return EvoV6SampleRecord(
        "SYNTH_EVO_V6", 0, 0, True, 128.0, seq_len, nf, nbr_idx, edge_mask, rev_slot, apc, gfrob, is_loc, edge_stats, pca4,
        np.asarray(gu, dtype=np.int32), np.asarray(gv, dtype=np.int32), np.asarray(gkf, dtype=np.int16), np.asarray(gkr, dtype=np.int16),
        np.stack(gj, axis=0).astype(np.float32) if gj else np.zeros((0, 20, 20), dtype=np.float32),
        rng.integers(0, 20, size=seq_len, dtype=np.uint8), rng.integers(0, 20, size=(4, seq_len), dtype=np.uint8),
        np.ones((4,), dtype=np.bool_), rng.dirichlet(np.ones(20), size=seq_len).astype(np.float32),
        np.ones((seq_len,), dtype=np.bool_), np.full((seq_len,), 0.5, dtype=np.float32),
        np.full((seq_len, NUM_INDEL_HMM_CHANNELS), 0.1, dtype=np.float32),
        np.full(seq_len, 0x0F, dtype=np.uint8), np.full((seq_len, 20), 12, dtype=np.uint8),
        np.zeros((seq_len,), dtype=np.uint16), np.zeros(seq_len, dtype=np.bool_), False, False,
        128.0, np.array([math.log1p(25.0 + 10.0 * s) for s in range(NUM_PHYLO_SHELLS_V4)], dtype=np.float32),
    )
