# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pure-NumPy zero-`torch` `Struct3dTowerV4` sample builder, dropout configs & synthetic parity generator."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt

from ..constants import (
    INDEL_SS_CA_BRIDGE_VALID_BIT,
    INDEL_SS_CLASS_MAX,
    MAX_PARTNER_RESIDUES,
    MAX_VEP_SEQ_LEN,
    NUM_AA_CHANNELS,
    NUM_INDEL_HMM_CHANNELS,
    PVVEP08_STRUCT3D_BASE_NODE_DIM,
    S3D_OFF_CLOSURE_SS,
    S3D_OFF_COFACTOR,
    S3D_OFF_COORD_MASK,
    S3D_OFF_GNM,
    S3D_OFF_IS_PARTNER,
    S3D_OFF_POS,
    STATE3DI_UNMODELED_CODE,
    UNKNOWN_OR_GAP_AA_U8,
    VEP_DEFAULT_K_NEIGHBORS,
    VEP_DEFAULT_PARTNER_CUTOFF_ANGSTROM,
    VEP_DEFAULT_PARTNER_K_NEIGHBORS,
    AuxPresenceFlags,
    CofactorPocketBits,
    MsaDepthTier,
    ResidueAuxBits,
    StructureModality,
    VepCorpusStratum,
    encode_struct3d_gnm_block_numpy,
)
from .graph import (
    apply_symmetric_3d_edge_dropout_numpy,
    build_struct3d_knn_graph_numpy,
    compute_query_to_partner_knn,
)
from .shards import PvvshdSampleView

MAX_HOMOLOGS_S3D: Final[int] = 8


@dataclass(frozen=True, slots=True)
class ModalityDropoutConfig:
    """Anti-shortcut modality dropout, MSA corruption & 3D coordinate noise configuration."""

    msa_col_mask_prob: float = 0.15
    shallow_shell_drop_prob: float = 0.0
    msa_span_mask_frac: float = 0.0
    edge_3d_drop_prob: float = 0.0
    token_3di_drop_prob: float = 0.0
    msa_depth_thin_prob: float = 0.0
    coord_noise_min_angstrom: float = 0.02
    coord_noise_max_angstrom: float = 0.30
    tier_probs: tuple[float, float, float] = (0.25, 0.35, 0.40)
    max_train_crop_len: int = 512
    sample_random_conformer: bool = True

    def __post_init__(self) -> None:
        if not (0.0 <= self.msa_col_mask_prob < 1.0):
            raise ValueError(f"msa_col_mask_prob must be in [0, 1), got {self.msa_col_mask_prob}")
        for name, val in (
            ("shallow_shell_drop_prob", self.shallow_shell_drop_prob),
            ("msa_span_mask_frac", self.msa_span_mask_frac),
            ("edge_3d_drop_prob", self.edge_3d_drop_prob),
            ("token_3di_drop_prob", self.token_3di_drop_prob),
            ("msa_depth_thin_prob", self.msa_depth_thin_prob),
        ):
            if (not math.isfinite(val)) or not (0.0 <= val <= 1.0):
                raise ValueError(f"{name} must be finite in [0, 1], got {val}")
        if self.coord_noise_min_angstrom < 0.0 or self.coord_noise_max_angstrom < self.coord_noise_min_angstrom:
            raise ValueError("Invalid coord noise bounds")
        if any((not math.isfinite(p)) or p < 0.0 for p in self.tier_probs):
            raise ValueError(f"tier_probs must be 3 finite non-negative floats, got {self.tier_probs}")
        if not math.isclose(sum(self.tier_probs), 1.0, abs_tol=1.0e-6):
            raise ValueError(f"tier_probs must sum to 1.0, got {self.tier_probs}")
        if not (32 <= self.max_train_crop_len <= MAX_VEP_SEQ_LEN):
            raise ValueError(f"max_train_crop_len must be in [32, {MAX_VEP_SEQ_LEN}]")


DEFAULT_MODALITY_DROPOUT: Final[ModalityDropoutConfig] = ModalityDropoutConfig()


@dataclass(frozen=True, slots=True)
class StratumWeightsConfig:
    pdb100: float = 1.2
    afdb_swissprot: float = 1.0
    msa_only: float = 1.0

    def __post_init__(self) -> None:
        if min(self.pdb100, self.afdb_swissprot, self.msa_only) <= 0.0:
            raise ValueError("All stratum weights must be strictly positive")

    def weight_for(self, stratum: int) -> float:
        if stratum == int(VepCorpusStratum.PDB100):
            return self.pdb100
        if stratum == int(VepCorpusStratum.AFDB_SWISSPROT):
            return self.afdb_swissprot
        return self.msa_only


@dataclass(frozen=True, slots=True)
class UnsupervisedTargets:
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


def extract_unsupervised_targets(
    sample: PvvshdSampleView, sl: slice, crop_len: int, aux_flags: int, *, max_homologs: int = MAX_HOMOLOGS_S3D
) -> UnsupervisedTargets:
    """Extracts strictly unsupervised target arrays (never fed to encoders)."""
    aa_u8 = np.array(sample.aa_u8[sl], dtype=np.uint8, copy=True)
    homolog_aa = np.full((max_homologs, crop_len), UNKNOWN_OR_GAP_AA_U8, dtype=np.uint8)
    homolog_valid = np.zeros(max_homologs, dtype=np.bool_)
    if sample.homolog_aa_u8 is not None and sample.homolog_aa_u8.shape[0] > 0:
        n_h = min(int(sample.homolog_aa_u8.shape[0]), max_homologs)
        homolog_aa[:n_h] = sample.homolog_aa_u8[:n_h, sl]
        homolog_valid[:n_h] = True
    aux_site_flags = np.array(sample.aux_site_flags_u16[sl], dtype=np.uint16, copy=True)
    has_msa = (sample.deep_aa_target_f16 is not None) and ((aux_flags & int(AuxPresenceFlags.HAS_MSA)) != 0)
    if sample.deep_aa_target_f16 is not None and has_msa:
        deep_aa = np.clip(np.nan_to_num(sample.deep_aa_target_f16[sl].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.0)
        deep_sum = deep_aa.sum(axis=-1)
        deep_valid = ((aux_site_flags & int(ResidueAuxBits.HAS_MSA_COL)) != 0) & (deep_sum > 0.5)
        deep_aa = np.where(deep_valid[:, None], deep_aa / np.maximum(deep_sum[:, None], np.float32(1.0e-8)), np.float32(0.0)).astype(np.float32)
    else:
        deep_aa = np.zeros((crop_len, NUM_AA_CHANNELS), dtype=np.float32)
        deep_valid = np.zeros(crop_len, dtype=np.bool_)
    deep_t_jet = np.zeros(crop_len, dtype=np.float32)
    if has_msa:
        full_sc = sample.tier_scalars_f16(MsaDepthTier.FULL)
        if full_sc is not None:
            raw_t = full_sc[sl, 0].astype(np.float32)
            ok_t = ((aux_site_flags & int(ResidueAuxBits.HAS_MSA_COL)) != 0) & np.isfinite(raw_t)
            deep_t_jet = np.clip(np.where(ok_t, raw_t, np.float32(0.0)), 0.0, 1.0).astype(np.float32)
    if sample.indel_hmm_trans_f16 is not None and sample.indel_hmm_valid_u8 is not None and has_msa:
        indel_hmm = np.clip(np.nan_to_num(sample.indel_hmm_trans_f16[sl].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.0).astype(np.float32)
        indel_val = np.array(sample.indel_hmm_valid_u8[sl], dtype=np.uint8, copy=True)
    else:
        indel_hmm = np.zeros((crop_len, NUM_INDEL_HMM_CHANNELS), dtype=np.float32)
        indel_val = np.zeros(crop_len, dtype=np.uint8)
    indel_ins = (
        np.array(sample.indel_ins_aa_u8[sl], dtype=np.uint8, copy=True)
        if (sample.indel_ins_aa_u8 is not None and has_msa)
        else np.zeros((crop_len, NUM_AA_CHANNELS), dtype=np.uint8)
    )
    return UnsupervisedTargets(aa_u8, homolog_aa, homolog_valid, deep_aa, deep_valid, deep_t_jet, indel_hmm, indel_val, indel_ins, aux_site_flags)


@dataclass(frozen=True, slots=True)
class Struct3dSampleRecord:
    """Pure-3D `PVVSHD04` sample record for `Struct3dTowerV4` (71D base + 9D torsions; zero MSA/aux)."""

    accession: str
    stratum: int
    aux_flags: int
    has_msa: bool
    n_eff_full: float
    query_len: int
    partner_len: int
    base_node_feat: npt.NDArray[np.float32]
    coord_n_ca_c_o: npt.NDArray[np.float32]
    coord_mask: npt.NDArray[np.bool_]
    torsion_pair_contig: npt.NDArray[np.bool_]
    nbr_idx: npt.NDArray[np.int32]
    edge_mask: npt.NDArray[np.bool_]
    has_3d_edge: npt.NDArray[np.bool_]
    rev_edge_slot: npt.NDArray[np.int16]
    same_chain: npt.NDArray[np.float32]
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


def build_struct3d_v4_sample_numpy(
    sample: PvvshdSampleView,
    *,
    is_training: bool,
    k_neighbors: int = VEP_DEFAULT_K_NEIGHBORS,
    partner_k_neighbors: int = VEP_DEFAULT_PARTNER_K_NEIGHBORS,
    max_partner_nodes: int = MAX_PARTNER_RESIDUES,
    partner_cutoff_angstrom: float = VEP_DEFAULT_PARTNER_CUTOFF_ANGSTROM,
    dropout_cfg: ModalityDropoutConfig = DEFAULT_MODALITY_DROPOUT,
    partner_dropout_prob: float = 0.50,
    pocket_dropout_prob: float = 0.50,
    rng: np.random.Generator | None = None,
) -> Struct3dSampleRecord:
    """Zero-`torch` pure-3D `PVVSHD04` feature builder (bit-exact with frozen oracle)."""
    rec = sample.record
    orig_len, aux_flags, stratum, modality = int(rec["seq_len"]), int(rec["aux_flags"]), int(rec["stratum"]), int(rec["modality"])
    has_msa = (sample.deep_aa_target_f16 is not None) and ((aux_flags & int(AuxPresenceFlags.HAS_MSA)) != 0)
    n_eff_full = float(np.nan_to_num(np.float32(rec["n_eff_tier_f16"][int(MsaDepthTier.FULL)]), nan=0.0, posinf=1.0e4, neginf=0.0)) if has_msa else 0.0

    if is_training and orig_len > dropout_cfg.max_train_crop_len:
        crop_len = int(dropout_cfg.max_train_crop_len)
        crop_start = int(rng.integers(0, orig_len - crop_len + 1)) if rng is not None else 0
    else:
        crop_len, crop_start = orig_len, 0
    crop_end = crop_start + crop_len
    sl = slice(crop_start, crop_end)

    sigma_noise = 0.0
    if sample.coord_n_ca_c_o_f32 is not None and sample.coord_mask_u8 is not None:
        num_conf = int(rec["num_conformers"])
        if is_training and dropout_cfg.sample_random_conformer and rng is not None and num_conf > 1 and sample.sec_conf_n_ca_c_o_f32 is not None and sample.sec_conf_mask_u8 is not None:
            c_idx = int(rng.integers(0, num_conf))
            raw_coord = np.array(sample.coord_n_ca_c_o_f32[sl] if c_idx == 0 else sample.sec_conf_n_ca_c_o_f32[c_idx - 1, sl], dtype=np.float32, copy=True)
            raw_cmask = np.array(sample.coord_mask_u8[sl] if c_idx == 0 else sample.sec_conf_mask_u8[c_idx - 1, sl], dtype=np.bool_, copy=True)
        else:
            raw_coord = np.array(sample.coord_n_ca_c_o_f32[sl], dtype=np.float32, copy=True)
            raw_cmask = np.array(sample.coord_mask_u8[sl], dtype=np.bool_, copy=True)
        q_coords = raw_coord.reshape(crop_len, 4, 3)
        q_cmask = raw_cmask & np.all(np.isfinite(q_coords), axis=(1, 2))
        q_coords = np.where(q_cmask[:, None, None], q_coords, np.float32(0.0)).astype(np.float32)
        if is_training and rng is not None and dropout_cfg.coord_noise_max_angstrom > 0.0:
            lo = max(dropout_cfg.coord_noise_min_angstrom, 1.0e-6)
            hi = max(dropout_cfg.coord_noise_max_angstrom, lo)
            sigma_noise = float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
            q_coords = np.where(q_cmask[:, None, None], q_coords + rng.normal(0.0, sigma_noise, size=q_coords.shape).astype(np.float32), np.float32(0.0))
    else:
        q_coords = np.zeros((crop_len, 4, 3), dtype=np.float32)
        q_cmask = np.zeros(crop_len, dtype=np.bool_)

    drop_partner = bool(is_training and rng is not None and partner_dropout_prob > 0.0 and float(rng.random()) < partner_dropout_prob)
    drop_pocket = bool(is_training and rng is not None and pocket_dropout_prob > 0.0 and float(rng.random()) < pocket_dropout_prob)

    if (not drop_partner) and max_partner_nodes > 0 and partner_k_neighbors > 0 and sample.partner_coord_n_ca_c_o_f32 is not None and sample.partner_meta_u32 is not None and len(sample.partner_meta_u32) > 0:
        p_len = min(len(sample.partner_meta_u32), int(max_partner_nodes))
        p_coords = np.array(sample.partner_coord_n_ca_c_o_f32[:p_len], dtype=np.float32, copy=True).reshape(p_len, 4, 3)
        p_meta = np.array(sample.partner_meta_u32[:p_len], dtype=np.uint32, copy=True)
        p_cmask = np.all(np.isfinite(p_coords), axis=(1, 2))
        p_coords = np.where(p_cmask[:, None, None], p_coords, np.float32(0.0)).astype(np.float32)
        if sigma_noise > 0.0 and rng is not None:
            p_coords = np.where(p_cmask[:, None, None], p_coords + rng.normal(0.0, sigma_noise, size=p_coords.shape).astype(np.float32), np.float32(0.0))
    else:
        p_len = 0
        p_coords, p_meta, p_cmask = np.zeros((0, 4, 3), dtype=np.float32), np.zeros((0,), dtype=np.uint32), np.zeros((0,), dtype=np.bool_)

    total_nodes = crop_len + p_len
    base = np.zeros((total_nodes, PVVEP08_STRUCT3D_BASE_NODE_DIM), dtype=np.float32)
    q_cm_f = q_cmask.astype(np.float32)
    rows_idx = np.arange(crop_len)
    if bool(np.any(q_cmask)):
        if sample.dssp_3di_u8 is not None:
            packed = sample.dssp_3di_u8[sl]
            dssp_c = np.where(q_cmask, packed & 0x03, 0)
            s3di_c = np.where(q_cmask, np.minimum((packed >> 2) & 0x1F, STATE3DI_UNMODELED_CODE), STATE3DI_UNMODELED_CODE)
        else:
            dssp_c = np.zeros(crop_len, dtype=np.uint8)
            s3di_c = np.full(crop_len, STATE3DI_UNMODELED_CODE, dtype=np.uint8)
        if is_training and rng is not None and dropout_cfg.token_3di_drop_prob > 0.0:
            drop_3di = q_cmask & (rng.random(crop_len) < dropout_cfg.token_3di_drop_prob)
            dssp_c = np.where(drop_3di, 0, dssp_c)
            s3di_c = np.where(drop_3di, STATE3DI_UNMODELED_CODE, s3di_c)
        base[rows_idx, dssp_c] = q_cm_f
        base[rows_idx, 4 + s3di_c] = q_cm_f
        if sample.hse_up_down_f16 is not None:
            base[:crop_len, 26:28] = np.clip(np.nan_to_num(sample.hse_up_down_f16[sl].astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0) * q_cm_f[:, None]
        if modality == int(StructureModality.ALPHAFOLD) and sample.coord_qual_f16 is not None:
            plddt = np.nan_to_num(sample.coord_qual_f16[sl].astype(np.float32), nan=0.0, posinf=100.0, neginf=0.0)
            base[:crop_len, 28] = np.clip(plddt / 100.0, 0.0, 1.0) * q_cm_f
            base[:crop_len, 29] = q_cm_f
        base[:crop_len, 30 + (modality if 0 <= modality <= 2 else 0)] = q_cm_f
        if modality == int(StructureModality.EXPERIMENTAL) and int(rec["resolution_hundredths"]) > 0:
            base[:crop_len, 33] = min(float(int(rec["resolution_hundredths"])) / 400.0, 1.0) * q_cm_f
        base[:crop_len, S3D_OFF_COORD_MASK] = q_cm_f

    pos_orig = np.arange(crop_start, crop_end, dtype=np.float32)
    dist_c = np.float32(max(orig_len - 1, 1)) - pos_orig
    base[:crop_len, S3D_OFF_POS + 0] = np.exp(-pos_orig / np.float32(10.0))
    base[:crop_len, S3D_OFF_POS + 1] = np.exp(-pos_orig / np.float32(40.0))
    base[:crop_len, S3D_OFF_POS + 2] = np.exp(-dist_c / np.float32(10.0))
    base[:crop_len, S3D_OFF_POS + 3] = np.exp(-dist_c / np.float32(40.0))
    base[:crop_len, S3D_OFF_POS + 4] = pos_orig / np.float32(max(orig_len - 1, 1))
    base[:crop_len, S3D_OFF_POS + 5] = np.float32(math.log1p(orig_len) / 8.0)

    if (not drop_pocket) and bool(np.any(q_cmask)) and sample.cofactor_class_mask_u16 is not None and sample.cofactor_geom_f16 is not None:
        cof_m = sample.cofactor_class_mask_u16[sl].astype(np.uint16) & np.uint16(CofactorPocketBits.KNOWN_MASK)
        for bit in range(10):
            base[:crop_len, S3D_OFF_COFACTOR + bit] = (((cof_m >> bit) & 1) != 0).astype(np.float32) * q_cm_f
        cof_g = np.clip(np.nan_to_num(sample.cofactor_geom_f16[sl].astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
        base[:crop_len, S3D_OFF_COFACTOR + 10 : S3D_OFF_COFACTOR + 12] = cof_g * ((cof_m != 0).astype(np.float32) * q_cm_f)[:, None]

    if bool(np.any(q_cmask)) and sample.closure_3d_f16 is not None and sample.indel_ss_class_u8 is not None:
        cl_raw = np.nan_to_num(sample.closure_3d_f16[sl].astype(np.float32), nan=0.0, posinf=1.5, neginf=0.0)
        cl_clean = np.empty((crop_len, 5), dtype=np.float32)
        cl_clean[:, :2] = np.clip(cl_raw[:, :2], 0.0, 1.5)
        cl_clean[:, 2:] = np.clip(cl_raw[:, 2:], 0.0, 1.0)
        base[:crop_len, S3D_OFF_CLOSURE_SS : S3D_OFF_CLOSURE_SS + 5] = cl_clean * q_cm_f[:, None]
        ss_raw = sample.indel_ss_class_u8[sl]
        base[rows_idx, S3D_OFF_CLOSURE_SS + 5 + np.minimum(ss_raw & 0x7F, INDEL_SS_CLASS_MAX)] = q_cm_f
        base[:crop_len, S3D_OFF_CLOSURE_SS + 12] = ((ss_raw & INDEL_SS_CA_BRIDGE_VALID_BIT) != 0).astype(np.float32) * q_cm_f

    if p_len > 0:
        p_cm_f = p_cmask.astype(np.float32)
        base[crop_len:, S3D_OFF_COORD_MASK] = p_cm_f
        base[crop_len:, S3D_OFF_IS_PARTNER] = p_cm_f

    has_gnm = (aux_flags & int(AuxPresenceFlags.HAS_GNM_DYNAMICS)) != 0
    raw_gnm = sample.gnm_dynamics_f16[sl] if (sample.gnm_dynamics_f16 is not None and has_gnm) else None
    base[:crop_len, S3D_OFF_GNM : S3D_OFF_GNM + 4] = encode_struct3d_gnm_block_numpy(raw_gnm, q_cmask, has_gnm_flag=has_gnm)

    all_coords = np.concatenate([q_coords, p_coords], axis=0) if p_len > 0 else q_coords
    all_cmask = np.concatenate([q_cmask, p_cmask], axis=0) if p_len > 0 else q_cmask
    torsion_contig = np.zeros(max(total_nodes - 1, 0), dtype=np.bool_)
    if crop_len >= 2:
        torsion_contig[: crop_len - 1] = q_cmask[:-1] & q_cmask[1:]
    if p_len >= 2:
        p_ch, p_res = p_meta & np.uint32(0xFFFF), p_meta >> np.uint32(16)
        torsion_contig[crop_len : crop_len + p_len - 1] = (p_ch[1:] == p_ch[:-1]) & (p_res[1:] == p_res[:-1] + np.uint32(1)) & p_cmask[:-1] & p_cmask[1:]

    nbr_q, mask_q, h3d_q, rev_q = build_struct3d_knn_graph_numpy(crop_len, q_coords[:, 1, :], q_cmask, k_neighbors=k_neighbors)
    if is_training and rng is not None and dropout_cfg.edge_3d_drop_prob > 0.0:
        nbr_q, mask_q, h3d_q, rev_q = apply_symmetric_3d_edge_dropout_numpy(nbr_q, mask_q, h3d_q, rev_q, dropout_cfg.edge_3d_drop_prob, rng)

    k_q, k_p = int(k_neighbors), int(partner_k_neighbors)
    k_tot = k_q + k_p
    nbr_idx = np.zeros((crop_len, k_tot), dtype=np.int32)
    edge_mask = np.zeros((crop_len, k_tot), dtype=np.bool_)
    has_3d_edge = np.zeros((crop_len, k_tot), dtype=np.bool_)
    rev_edge_slot = np.full((crop_len, k_tot), -1, dtype=np.int16)
    same_chain = np.zeros((crop_len, k_tot), dtype=np.float32)
    nbr_idx[:, :k_q], edge_mask[:, :k_q], has_3d_edge[:, :k_q], rev_edge_slot[:, :k_q], same_chain[:, :k_q] = (
        nbr_q, mask_q, h3d_q, rev_q, mask_q.astype(np.float32)
    )
    if k_p > 0 and p_len > 0:
        p_nbr, p_mask = compute_query_to_partner_knn(
            q_coords[:, 1, :], q_cmask, p_coords[:, 1, :], p_cmask,
            partner_k=k_p, cutoff_angstrom=partner_cutoff_angstrom, partner_offset_idx=crop_len,
        )
        nbr_idx[:, k_q:], edge_mask[:, k_q:], has_3d_edge[:, k_q:] = p_nbr, p_mask, p_mask

    tgt = extract_unsupervised_targets(sample, sl, crop_len, aux_flags, max_homologs=MAX_HOMOLOGS_S3D)
    return Struct3dSampleRecord(
        sample.accession, stratum, aux_flags, has_msa, n_eff_full, crop_len, p_len,
        base, all_coords, all_cmask, torsion_contig, nbr_idx, edge_mask, has_3d_edge, rev_edge_slot, same_chain,
        tgt.aa_u8, tgt.homolog_aa_u8, tgt.homolog_valid, tgt.deep_aa_target, tgt.deep_msa_valid,
        tgt.deep_t_jet, tgt.indel_hmm_trans, tgt.indel_hmm_valid, tgt.indel_ins_aa_u8, tgt.aux_site_flags,
    )


def build_synthetic_struct3d_v4_sample(
    *, k_neighbors: int = VEP_DEFAULT_K_NEIGHBORS, partner_k_neighbors: int = VEP_DEFAULT_PARTNER_K_NEIGHBORS, seed: int = 2026
) -> Struct3dSampleRecord:
    """Deterministic synthetic `Struct3dSampleRecord` (with active partner & 80D GNM) for export parity."""
    rng = np.random.default_rng(seed)
    l_q, p_len = 24, 6 if partner_k_neighbors > 0 else 0
    n_tot = l_q + p_len
    t = np.arange(n_tot, dtype=np.float32)
    ca = np.stack([3.8 * np.cos(0.4 * t), 3.8 * np.sin(0.4 * t), 1.5 * t], axis=-1)
    coords = np.stack([ca + np.array([-1.2, 0.3, -0.4], dtype=np.float32), ca, ca + np.array([1.2, -0.3, 0.4], dtype=np.float32), ca + np.array([1.2, -1.2, 0.8], dtype=np.float32)], axis=1).astype(np.float32)
    if p_len > 0:
        coords[l_q:] += np.array([5.5, 0.0, -20.0], dtype=np.float32)
    cmask = np.ones((n_tot,), dtype=np.bool_)
    torsion_contig = np.ones((n_tot - 1,), dtype=np.bool_)
    if p_len > 0:
        torsion_contig[l_q - 1] = False
    base = np.zeros((n_tot, PVVEP08_STRUCT3D_BASE_NODE_DIM), dtype=np.float32)
    base[:l_q, 1] = (np.arange(l_q) % 2 == 0).astype(np.float32)
    base[:l_q, 2] = (np.arange(l_q) % 2 == 1).astype(np.float32)
    base[:l_q, S3D_OFF_COORD_MASK] = 1.0
    base[:l_q, S3D_OFF_CLOSURE_SS : S3D_OFF_CLOSURE_SS + 5] = rng.uniform(0.1, 0.9, size=(l_q, 5)).astype(np.float32)
    base[:l_q, S3D_OFF_GNM : S3D_OFF_GNM + 3] = rng.uniform(0.1, 2.0, size=(l_q, 3)).astype(np.float32)
    base[:l_q, S3D_OFF_GNM + 3] = 1.0
    if p_len > 0:
        base[l_q:, S3D_OFF_COORD_MASK] = 1.0
        base[l_q:, S3D_OFF_IS_PARTNER] = 1.0
    nbr_q, mask_q, h3d_q, rev_q = build_struct3d_knn_graph_numpy(l_q, coords[:l_q, 1, :], cmask[:l_q], k_neighbors=k_neighbors)
    k_tot = k_neighbors + partner_k_neighbors
    nbr_idx = np.zeros((l_q, k_tot), dtype=np.int32)
    edge_mask = np.zeros((l_q, k_tot), dtype=np.bool_)
    has_3d_edge = np.zeros((l_q, k_tot), dtype=np.bool_)
    rev_slot = np.full((l_q, k_tot), -1, dtype=np.int16)
    same_chain = np.zeros((l_q, k_tot), dtype=np.float32)
    nbr_idx[:, :k_neighbors], edge_mask[:, :k_neighbors], has_3d_edge[:, :k_neighbors], rev_slot[:, :k_neighbors], same_chain[:, :k_neighbors] = (
        nbr_q, mask_q, h3d_q, rev_q, mask_q.astype(np.float32)
    )
    if partner_k_neighbors > 0 and p_len > 0:
        pn, pm = compute_query_to_partner_knn(coords[:l_q, 1, :], cmask[:l_q], coords[l_q:, 1, :], cmask[l_q:], partner_k=partner_k_neighbors, cutoff_angstrom=22.0, partner_offset_idx=l_q)
        nbr_idx[:, k_neighbors:], edge_mask[:, k_neighbors:], has_3d_edge[:, k_neighbors:] = pn, pm, pm
    return Struct3dSampleRecord(
        "SYNTH_S3D_V4", 1, int(AuxPresenceFlags.HAS_3D_COORDS | AuxPresenceFlags.HAS_GNM_DYNAMICS), True, 128.0, l_q, p_len,
        base, coords, cmask, torsion_contig, nbr_idx, edge_mask, has_3d_edge, rev_slot, same_chain,
        rng.integers(0, NUM_AA_CHANNELS, size=l_q, dtype=np.uint8),
        rng.integers(0, NUM_AA_CHANNELS, size=(MAX_HOMOLOGS_S3D, l_q), dtype=np.uint8),
        np.ones((MAX_HOMOLOGS_S3D,), dtype=np.bool_),
        rng.dirichlet(np.ones(NUM_AA_CHANNELS), size=l_q).astype(np.float32),
        np.ones((l_q,), dtype=np.bool_), np.full((l_q,), 0.5, dtype=np.float32),
        np.full((l_q, NUM_INDEL_HMM_CHANNELS), 0.1, dtype=np.float32),
        np.full((l_q,), 0x0F, dtype=np.uint8), np.full((l_q, NUM_AA_CHANNELS), 12, dtype=np.uint8),
        np.zeros((l_q,), dtype=np.uint16),
    )
