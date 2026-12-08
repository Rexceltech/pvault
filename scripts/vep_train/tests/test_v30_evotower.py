# SPDX-License-Identifier: AGPL-3.0-or-later
"""Comprehensive verification suite for PVVEP03 (v3.0) EvoTowerV3, PVVSHD03, CTMC, Speedups A/B/C, and Exporter."""

from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path
import struct
import tempfile
from typing import Any, Callable
import unittest

import numpy as np
import torch

from vep_train.constants import (
    AuxPresenceFlags,
    HEADER_PREFIX_STRUCT,
    MsaDepthTier,
    NUM_AA_CHANNELS,
    PVVEP02_FLAG_EVO_USE_CLADE_SKIP,
    PVVEP02_FLAG_EVO_USE_CTMC_PRIOR,
    PVVEP02_FLAG_EVO_USE_GEMME_WTFREE,
    PVVEP02_FLAG_EVO_USE_JS_SHRINK,
    PVVEP02_FLAG_EVO_USE_LOW_RANK_J,
    PVVEP02_FLAG_EVO_USE_PSSM_BLOSUM,
    PVVEP02_FLAG_EVO_USE_PSSM_SKIP,
    PVVEP02_FLAG_HAS_EVO,
    PVVEP02_FLAG_HAS_STRUCT3D,
    PVVEP02_FUSION_C3D_GATED_ADDITIVE_CONS,
    PVVEP02_HEADER_BYTES,
    PVVSHD_HEADER_BYTES,
    PVVSHD_V2_RECORD_BYTES,
    PVVSHD_V3_MAGIC,
    PVVSHD_V3_NUM_SECTIONS,
    PVVSHD_V3_RECORD_BYTES,
    PVVSHD_V3_VERSION,
    ResidueAuxBits,
    SECTION_DESC_STRUCT,
    SECTION_NAMES_V3,
    StructureModality,
    crc32c,
)
from vep_train.dataset import PvvshdCorpus, PvvshdShard
from vep_train.export_pvvep import (
    MmapPvvep02Model,
    Pvvep02Header,
    _prepare_evo_export_state_dict,
    export_pvvep02_binary,
)
from vep_train.features import ModalityDropoutConfig
from vep_train.model import symmetrize_and_gauge_potts
from vep_train.model_v2 import (
    EVO_V2_MODEL_ARCH,
    EVO_V3_GEMME_EPI_OFF,
    EVO_V3_NODE_IN_DIM,
    EvoTowerV2,
    EvoTowerV2Config,
    IndependentTowerKind,
    STRUCT3D_V2_MODEL_ARCH,
    Struct3dTowerV2,
    Struct3dTowerV2Config,
    V2FusionMode,
    V2LossWeights,
    _SymExpmMatvecFn,
    _build_blosum62_ctmc_init,
    _build_ctmc_offdiag_buffers,
    _build_ctmc_pi_and_m,
    build_evo_v2_sample_numpy,
    collate_evo_v2_batch,
    compute_shell_conservation_from_node_feat_numpy,
    compute_shell_conservation_from_sample_numpy,
    compute_v2_c3d_gated_additive_cons_fusion_weights,
    compute_v2_c3d_gated_additive_fusion_weights,
    compute_v2_tower_losses,
    extract_canonical_reciprocal_pairs_numpy,
    lowrank_exact_j_l2_masked,
    score_evo_v2_samples_with_rms,
)
from vep_train.tests.test_pvvshd02 import (
    _align64,
    _build_synthetic_v2_data,
    _write_v2_corpus,
)
from vep_train.train import build_optimizer
from vep_train.verify_shards import verify_pvvshd_corpus


def _write_synthetic_v3_shard(
    out_dir: Path,
    filename: str = "shard_v3_000.pvvshd",
    *,
    shard_index: int = 0,
    fold_ids: list[int] | None = None,
    mutate: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Writes a valid 35-section PVVSHD03 shard with non-zero WT-free GEMME tracks."""
    data = _build_synthetic_v2_data(fold_ids=fold_ids)
    n_evo_rows = int(data["evo_clade_jump_u8"].shape[0])
    rng = np.random.default_rng(12345 + shard_index)
    epi = rng.normal(0.0, 2.0, size=(n_evo_rows, NUM_AA_CHANNELS)).astype(np.float32)
    epi -= epi.mean(axis=-1, keepdims=True)
    ind = rng.normal(0.0, 1.5, size=(n_evo_rows, NUM_AA_CHANNELS)).astype(np.float32)
    ind -= ind.mean(axis=-1, keepdims=True)
    data["evo_gemme_epi_f16"] = epi.astype("<f2")
    data["evo_gemme_ind_f16"] = ind.astype("<f2")

    # Set HAS_GEMME_WTFREE on all MSA-bearing records
    for r_idx in range(len(data["records"])):
        if (int(data["records"][r_idx]["aux_flags"]) & int(AuxPresenceFlags.HAS_MSA)) != 0:
            data["records"][r_idx]["aux_flags"] = np.uint32(
                int(data["records"][r_idx]["aux_flags"]) | int(AuxPresenceFlags.HAS_GEMME_WTFREE)
            )

    if mutate is not None:
        mutate(data)

    elem_sizes = (
        PVVSHD_V3_RECORD_BYTES,
        4, 1, 1, 2, 2, 4, 1, 2, 4, 1,
        1, 2, 2, 2, 1, 4, 2, 2, 2, 1, 2,
        1, 1, 2, 1, 1, 4, 4, 2, 2, 2, 1,
        2, 2,
    )
    assert len(elem_sizes) == PVVSHD_V3_NUM_SECTIONS

    body = bytearray()
    descs: list[tuple[int, int, int, int]] = []
    sec_manifest: list[dict[str, Any]] = []
    cursor = PVVSHD_HEADER_BYTES
    for idx, name in enumerate(SECTION_NAMES_V3):
        raw = data[name].tobytes()
        esize = elem_sizes[idx]
        off = _align64(cursor)
        body.extend(b"\x00" * (off - cursor))
        body.extend(raw)
        end = off + len(raw)
        padded_end = _align64(end)
        body.extend(b"\x00" * (padded_end - end))
        crc = crc32c(raw)
        descs.append((off, len(raw), crc, esize))
        sec_manifest.append(
            {
                "name": name,
                "offset": off,
                "byte_len": len(raw),
                "elem_size": esize,
                "dtype": str(data[name].dtype),
                "crc32c": crc,
            }
        )
        cursor = padded_end

    n_rec = len(data["records"])
    total_res = len(data["aa_u8"])
    total_3d = len(data["coord_mask_u8"])
    total_msa = len(data["deep_aa_target_f16"])
    total_apc = len(data["apc_mi_edge_dst_u16"])

    payload_sha = hashlib.sha256(body).digest()
    hdr = bytearray(PVVSHD_HEADER_BYTES)
    HEADER_PREFIX_STRUCT.pack_into(
        hdr,
        0,
        PVVSHD_V3_MAGIC,
        PVVSHD_V3_VERSION,
        shard_index,
        n_rec,
        PVVSHD_V3_NUM_SECTIONS,
        0,
        PVVSHD_V3_RECORD_BYTES,
        total_res,
        total_3d,
        total_msa,
        total_apc,
        payload_sha,
        b"\x00" * 28,
        0,
    )
    for idx, (off, blen, crc, esize) in enumerate(descs):
        SECTION_DESC_STRUCT.pack_into(hdr, 128 + idx * 24, off, blen, crc, esize)
    hdr_crc = crc32c(hdr)
    struct.pack_into("<I", hdr, 124, hdr_crc)

    full_bytes = bytes(hdr) + bytes(body)
    shard_path = out_dir / filename
    shard_path.write_bytes(full_bytes)
    return {
        "filename": filename,
        "shard_index": shard_index,
        "num_records": n_rec,
        "total_residues": total_res,
        "total_3d_residues": total_3d,
        "total_msa_residues": total_msa,
        "total_apc_edges": total_apc,
        "total_partner_residues": len(data["partner_meta_u32"]),
        "total_evo_tier_residues": len(data["evo_clade_jump_u8"]),
        "byte_len": len(full_bytes),
        "sha256_hex": hashlib.sha256(full_bytes).hexdigest(),
        "payload_sha256_hex": payload_sha.hex(),
        "header_crc32c": hdr_crc,
        "sections": sec_manifest,
    }


def _write_v3_corpus(
    root: Path,
    fold_ids: list[int] | None = None,
    mutate: Callable[[dict[str, Any]], None] | None = None,
) -> Path:
    entry = _write_synthetic_v3_shard(root, "shard_v3_000.pvvshd", fold_ids=fold_ids, mutate=mutate)
    manifest = {
        "format_magic": "PVVSHD03",
        "format_version": PVVSHD_V3_VERSION,
        "header_bytes": PVVSHD_HEADER_BYTES,
        "record_bytes": PVVSHD_V3_RECORD_BYTES,
        "num_sections": PVVSHD_V3_NUM_SECTIONS,
        "hub_cap": {},
        "shards": [entry],
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root / entry["filename"]


def _make_synthetic_evo_batch(
    *,
    bsz: int = 2,
    seq_len: int = 40,
    k_neighbors: int = 16,
    use_gemme_wtfree: bool = True,
    zero_recip: bool = False,
    seed: int = 7,
) -> dict[str, Any]:
    """Constructs a clean collated EvoTowerV3 batch (with optional `P == 0` zero-reciprocal edge case)."""
    rng = np.random.default_rng(seed)
    node_dim = EVO_V3_NODE_IN_DIM if use_gemme_wtfree else 119
    node_feat = np.zeros((bsz, seq_len, node_dim), dtype=np.float32)
    res_mask = np.ones((bsz, seq_len), dtype=np.bool_)
    msa_col_masked = np.zeros((bsz, seq_len), dtype=np.bool_)
    msa_col_masked[:, 3] = True
    msa_col_masked[:, 11] = True
    active = ~msa_col_masked

    for sh in range(3):
        p = rng.dirichlet(np.ones(NUM_AA_CHANNELS), size=(bsz, seq_len)).astype(np.float32)
        node_feat[:, :, sh * 20 : (sh + 1) * 20] = p * active[:, :, None]
        node_feat[:, :, 60 + sh] = active.astype(np.float32)
        node_feat[:, :, 63 + sh] = (0.4 + 0.2 * sh) * active.astype(np.float32)
    node_feat[:, :, 66] = 0.8 * active.astype(np.float32)
    node_feat[:, :, 67:71] = rng.uniform(0.05, 0.7, size=(bsz, seq_len, 4)).astype(np.float32) * active[:, :, None]
    node_feat[:, :, 71] = active.astype(np.float32)
    node_feat[:, :, 72] = active.astype(np.float32)
    node_feat[:, :, 73:93] = rng.uniform(0.0, 1.0, size=(bsz, seq_len, 20)).astype(np.float32) * active[:, :, None]
    node_feat[:, :, 93:113] = rng.uniform(0.0, 1.0, size=(bsz, seq_len, 20)).astype(np.float32) * active[:, :, None]
    pos = np.arange(seq_len, dtype=np.float32)[None, :]
    node_feat[:, :, 113] = np.exp(-pos / 10.0)
    node_feat[:, :, 114] = np.exp(-pos / 40.0)
    node_feat[:, :, 115] = np.exp(-(seq_len - 1 - pos) / 10.0)
    node_feat[:, :, 116] = np.exp(-(seq_len - 1 - pos) / 40.0)
    node_feat[:, :, 117] = pos / float(max(seq_len - 1, 1))
    node_feat[:, :, 118] = float(math.log1p(seq_len) / 8.0)
    if use_gemme_wtfree:
        epi = rng.normal(0.0, 2.0, size=(bsz, seq_len, 20)).astype(np.float32)
        epi -= epi.mean(axis=-1, keepdims=True)
        ind = rng.normal(0.0, 1.5, size=(bsz, seq_len, 20)).astype(np.float32)
        ind -= ind.mean(axis=-1, keepdims=True)
        node_feat[:, :, 119:139] = epi * active[:, :, None]
        node_feat[:, :, 139:159] = ind * active[:, :, None]

    # Build symmetric local neighbor graph
    nbr_idx = np.zeros((bsz, seq_len, k_neighbors), dtype=np.int64)
    edge_mask = np.zeros((bsz, seq_len, k_neighbors), dtype=np.bool_)
    rev_edge_slot = np.full((bsz, seq_len, k_neighbors), -1, dtype=np.int64)
    apc_mi_val = np.zeros((bsz, seq_len, k_neighbors), dtype=np.float32)
    is_local_seq = np.zeros((bsz, seq_len, k_neighbors), dtype=np.float32)

    half_k = k_neighbors // 2
    offsets = [d for d in range(-half_k, half_k + 1) if d != 0][:k_neighbors]
    for i in range(seq_len):
        for s_idx, d_off in enumerate(offsets):
            j = i + d_off
            if 0 <= j < seq_len:
                nbr_idx[:, i, s_idx] = j
                edge_mask[:, i, s_idx] = True
                is_local_seq[:, i, s_idx] = 1.0
                apc_mi_val[:, i, s_idx] = 0.1
                if not zero_recip:
                    rev_off = -d_off
                    if rev_off in offsets:
                        rev_edge_slot[:, i, s_idx] = offsets.index(rev_off)

    canon = extract_canonical_reciprocal_pairs_numpy(nbr_idx, rev_edge_slot, edge_mask)
    aa_u8 = rng.integers(0, NUM_AA_CHANNELS, size=(bsz, seq_len), dtype=np.int64)
    homolog_aa = rng.integers(0, NUM_AA_CHANNELS, size=(bsz, 4, seq_len), dtype=np.int64)
    homolog_valid = np.ones((bsz, 4), dtype=np.bool_)
    deep_aa = rng.dirichlet(np.ones(NUM_AA_CHANNELS), size=(bsz, seq_len)).astype(np.float32)
    deep_msa_valid = np.ones((bsz, seq_len), dtype=np.bool_)
    deep_t_jet = rng.uniform(0.1, 0.9, size=(bsz, seq_len)).astype(np.float32)
    indel_hmm_trans = rng.uniform(0.05, 0.5, size=(bsz, seq_len, 4)).astype(np.float32)
    indel_hmm_valid = np.full((bsz, seq_len), 0x0F, dtype=np.int64)
    indel_ins_aa = np.zeros((bsz, seq_len, NUM_AA_CHANNELS), dtype=np.int64)
    indel_ins_aa[:, :, 0] = 255
    aux_site_flags = np.full((bsz, seq_len), int(ResidueAuxBits.HAS_MSA_COL), dtype=np.int32)

    return {
        "accessions": [f"syn_{b}" for b in range(bsz)],
        "lengths": torch.full((bsz,), seq_len, dtype=torch.long),
        "strata": torch.full((bsz,), 3, dtype=torch.long),
        "aux_flags": torch.full((bsz,), int(AuxPresenceFlags.HAS_MSA | AuxPresenceFlags.HAS_GEMME_WTFREE), dtype=torch.long),
        "has_msa": torch.ones((bsz,), dtype=torch.bool),
        "n_eff_full": torch.full((bsz,), 128.0, dtype=torch.float32),
        "res_mask": torch.from_numpy(res_mask),
        "node_feat": torch.from_numpy(node_feat),
        "nbr_idx": torch.from_numpy(nbr_idx),
        "edge_mask": torch.from_numpy(edge_mask),
        "rev_edge_slot": torch.from_numpy(rev_edge_slot),
        "apc_mi_val": torch.from_numpy(apc_mi_val),
        "is_local_seq": torch.from_numpy(is_local_seq),
        "aa_u8": torch.from_numpy(aa_u8),
        "homolog_aa_u8": torch.from_numpy(homolog_aa),
        "homolog_valid": torch.from_numpy(homolog_valid),
        "deep_aa_target": torch.from_numpy(deep_aa),
        "deep_msa_valid": torch.from_numpy(deep_msa_valid),
        "deep_t_jet": torch.from_numpy(deep_t_jet),
        "indel_hmm_trans": torch.from_numpy(indel_hmm_trans),
        "indel_hmm_valid": torch.from_numpy(indel_hmm_valid),
        "indel_ins_aa_u8": torch.from_numpy(indel_ins_aa),
        "aux_site_flags": torch.from_numpy(aux_site_flags),
        "msa_col_masked": torch.from_numpy(msa_col_masked),
        "is_superres_tier": torch.zeros((bsz,), dtype=torch.bool),
        **canon,
    }


class TestPvvshd03AndEvoTowerV3(unittest.TestCase):
    def test_pvvshd03_reader_verifier_and_v2_backward_compat(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            v3_dir = Path(tmp) / "v3"
            v3_dir.mkdir()
            _write_v3_corpus(v3_dir, fold_ids=[0, 1, 2])
            summary = verify_pvvshd_corpus(v3_dir)
            self.assertEqual(summary.format_version, PVVSHD_V3_VERSION)
            self.assertTrue(summary.zero_copy_owndata_false)
            self.assertEqual(summary.total_records, 3)

            with PvvshdCorpus(v3_dir) as corpus:
                self.assertEqual(corpus.format_version, 3)
                s0 = corpus[0]
                epi0 = s0.gemme_epi_wtfree_f16(MsaDepthTier.FULL)
                ind0 = s0.gemme_ind_wtfree_f16(MsaDepthTier.FULL)
                self.assertIsNotNone(epi0)
                self.assertIsNotNone(ind0)
                assert epi0 is not None and ind0 is not None
                self.assertFalse(epi0.flags.owndata)
                self.assertFalse(ind0.flags.owndata)
                self.assertEqual(epi0.shape, (36, 20))
                self.assertEqual(ind0.shape, (36, 20))
                self.assertGreater(float(np.abs(epi0.astype(np.float32)).max()), 0.1)

                # Record 2 is 3D-only (no MSA) -> None
                s2 = corpus[2]
                self.assertIsNone(s2.gemme_epi_wtfree_f16(MsaDepthTier.FULL))
                self.assertIsNone(s2.gemme_ind_wtfree_f16(MsaDepthTier.FULL))

            # Backward-compatibility: V2 shard returns None for gemme views
            v2_dir = Path(tmp) / "v2"
            v2_dir.mkdir()
            _write_v2_corpus(v2_dir, fold_ids=[0, 1, 2])
            with PvvshdCorpus(v2_dir) as c2:
                self.assertEqual(c2.format_version, 2)
                self.assertIsNone(c2[0].gemme_epi_wtfree_f16(MsaDepthTier.FULL))
                self.assertIsNone(c2[0].gemme_ind_wtfree_f16(MsaDepthTier.FULL))

            # Fail-closed: non-finite value in evo_gemme_epi_f16 rejected by verifier
            v3_bad = Path(tmp) / "v3_bad"
            v3_bad.mkdir()

            def _inject_nan(d: dict[str, Any]) -> None:
                d["evo_gemme_epi_f16"][0, 0] = np.float16(np.nan)

            _write_v3_corpus(v3_bad, fold_ids=[0, 1], mutate=_inject_nan)
            with self.assertRaisesRegex(ValueError, "non-finite"):
                verify_pvvshd_corpus(v3_bad)

    def test_evo_v3_gemme_inputs_atomic_masking_and_unpenalized_skip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            v3_dir = Path(tmp) / "v3"
            v3_dir.mkdir()

            def _inject_extremes(d: dict[str, Any]) -> None:
                # Extreme value clamped to [-20, 20]
                d["evo_gemme_epi_f16"][0, 0] = np.float16(50.0)
                d["evo_gemme_ind_f16"][0, 1] = np.float16(-50.0)

            _write_v3_corpus(v3_dir, fold_ids=[0, 1], mutate=_inject_extremes)
            cfg = EvoTowerV2Config.for_hidden_dim(
                32,
                num_layers=1,
                k_neighbors=16,
                use_pssm_skip=True,
                use_pssm_ctmc=True,
                use_clade_skip=True,
                use_gemme_wtfree=True,
                use_fast_potts=True,
            )
            self.assertEqual(cfg.node_in_dim, EVO_V3_NODE_IN_DIM)

            with PvvshdCorpus(v3_dir) as corpus:
                rec_s = build_evo_v2_sample_numpy(
                    corpus[0],
                    is_training=True,
                    model_cfg=cfg,
                    dropout_cfg=ModalityDropoutConfig(msa_col_mask_prob=0.35),
                    rng=np.random.default_rng(99),
                )
                self.assertEqual(rec_s.node_feat.shape, (36, 159))
                self.assertLessEqual(float(np.abs(rec_s.node_feat[:, 119:159]).max()), 20.0)
                self.assertTrue(bool(rec_s.msa_col_masked.any()))
                # Masked columns MUST have identically zero [119:159]
                self.assertEqual(float(np.abs(rec_s.node_feat[rec_s.msa_col_masked, 119:159]).max()), 0.0)

                model = EvoTowerV2(cfg)
                batch = collate_evo_v2_batch([rec_s])
                # Verify gemme_skip is strictly 0 on masked columns
                gemme_out = model._compute_gemme_skip_logits(batch["node_feat"], batch["res_mask"])
                masked_idx = batch["msa_col_masked"][0]
                self.assertEqual(float(gemme_out[0, masked_idx].abs().max().item()), 0.0)

                # Verify gemme_skip is unpenalized by w_h_gnn_l2!
                model.train()
                out = model(batch)
                lw = V2LossWeights(
                    w_potts_wt=0.0,
                    w_homolog_nll=0.0,
                    w_deep_msa_kl=0.0,
                    w_indel_hmm=0.0,
                    w_ins_aa=0.0,
                    w_gauge_l2=0.0,
                    w_h_gnn_l2=1.0,
                )
                bd = compute_v2_tower_losses(out, batch, lw, tower_kind=IndependentTowerKind.EVO_MSA)
                bd.total.backward()
                assert model.gemme_gate_fc1 is not None and model.gemme_gate_fc2 is not None
                for g_p in (
                    model.gemme_gate_fc1.weight.grad,
                    model.gemme_gate_fc1.bias.grad,
                    model.gemme_gate_fc2.weight.grad,
                    model.gemme_gate_fc2.bias.grad,
                ):
                    if g_p is not None:
                        self.assertEqual(float(g_p.abs().max().item()), 0.0)

    def test_ctmc_init_and_degeneracy_safe_frechet_gradients(self) -> None:
        # 1. Verify BLOSUM62 CTMC initialization properties & eigenvalue gap > 1e-4
        pi_init, s_raw_init = _build_blosum62_ctmc_init()
        off_idx, off_mask = _build_ctmc_offdiag_buffers()
        pi, m_mat = _build_ctmc_pi_and_m(pi_init, s_raw_init, off_idx, off_mask)
        self.assertAlmostEqual(float(pi.sum().item()), 1.0, places=6)
        # Reversibility: M is symmetric
        self.assertLess(float((m_mat - m_mat.T).abs().max().item()), 1e-6)
        # Unit expected substitution rate: -sum_a pi_a Q_aa == 1.0 (since diag(M) == diag(Q))
        exp_rate = float(-(pi * torch.diagonal(m_mat)).sum().item())
        self.assertAlmostEqual(exp_rate, 1.0, places=5)
        # Non-degenerate eigenvalues: min_{i != j} |lam_i - lam_j| > 1e-4
        lam, _ = torch.linalg.eigh(m_mat)
        min_gap = float(torch.diff(lam).min().item())
        self.assertGreater(min_gap, 1e-4)

        # 2. Optimizer excludes ctmc_pi_logits and ctmc_s_raw_sym from weight decay
        cfg = EvoTowerV2Config.for_hidden_dim(
            16, num_layers=1, k_neighbors=8, use_pssm_skip=True, use_pssm_ctmc=True
        )
        model = EvoTowerV2(cfg)
        opt = build_optimizer(model, lr=1e-3, weight_decay=1e-2)
        no_decay_ids = {id(p) for p in opt.param_groups[1]["params"]}
        self.assertIn(id(model.ctmc_pi_logits), no_decay_ids)
        self.assertIn(id(model.ctmc_s_raw_sym), no_decay_ids)

        # 3. Config validation: mutual exclusion & pssm_skip requirement
        with self.assertRaises(ValueError):
            EvoTowerV2Config(use_pssm_skip=False, use_pssm_ctmc=True)
        with self.assertRaises(ValueError):
            EvoTowerV2Config(use_pssm_skip=True, use_pssm_blosum=True, use_pssm_ctmc=True)

        # 4. Exact Fréchet gradients vs central finite differences across:
        #    (a) non-degenerate M, (b) forced exact 2-fold degeneracy, (c) forced exact 20-fold degeneracy!
        torch.manual_seed(42)
        n_rows = 6
        x_base = torch.randn(n_rows, NUM_AA_CHANNELS, dtype=torch.float64)
        t_base = torch.linspace(0.05, 1.8, n_rows, dtype=torch.float64)
        g_proj = torch.randn(n_rows, NUM_AA_CHANNELS, dtype=torch.float64)

        # Orthogonal basis for constructing controlled degenerate symmetric matrices
        q_orth, _ = torch.linalg.qr(torch.randn(NUM_AA_CHANNELS, NUM_AA_CHANNELS, dtype=torch.float64))

        lam_nondeg = -torch.linspace(0.05, 1.5, NUM_AA_CHANNELS, dtype=torch.float64)
        lam_2fold = lam_nondeg.clone()
        lam_2fold[2] = lam_2fold[1]  # exact 2-fold degeneracy
        lam_2fold[8] = lam_2fold[7] + 1.0e-7  # near-degenerate (< 1e-5)
        lam_20fold = torch.full((NUM_AA_CHANNELS,), -0.65, dtype=torch.float64)  # exact 20-fold degeneracy!

        for label, lam_case in (
            ("non_degenerate", lam_nondeg),
            ("forced_2fold_degenerate", lam_2fold),
            ("forced_20fold_degenerate", lam_20fold),
        ):
            m_case = q_orth @ torch.diag(lam_case) @ q_orth.T
            m_case = 0.5 * (m_case + m_case.T)

            x = x_base.clone().requires_grad_(True)
            m = m_case.clone().requires_grad_(True)
            t = t_base.clone().requires_grad_(True)

            y = _SymExpmMatvecFn.apply(x, m, t)
            loss = (y * g_proj).sum()
            loss.backward()

            assert x.grad is not None and m.grad is not None and t.grad is not None
            self.assertTrue(bool(torch.all(torch.isfinite(x.grad))), msg=f"{label}: non-finite grad_x")
            self.assertTrue(bool(torch.all(torch.isfinite(m.grad))), msg=f"{label}: non-finite grad_m")
            self.assertTrue(bool(torch.all(torch.isfinite(t.grad))), msg=f"{label}: non-finite grad_t")

            # Verify grad_m against central finite differences on symmetric perturbations E_ab + E_ba
            eps = 1.0e-6
            max_err_m = 0.0
            for a, b in ((0, 0), (0, 1), (1, 2), (3, 7), (10, 15), (19, 19)):
                dm = torch.zeros_like(m_case)
                dm[a, b] = 1.0
                dm[b, a] = 1.0
                # Note: forward uses eigh of symmetric M + eps*dm
                with torch.no_grad():
                    y_plus = _SymExpmMatvecFn.apply(x_base, m_case + eps * dm, t_base)
                    y_minus = _SymExpmMatvecFn.apply(x_base, m_case - eps * dm, t_base)
                    fd = float(((y_plus - y_minus) * g_proj).sum().item()) / (2.0 * eps)
                ad = float((m.grad * dm).sum().item())
                max_err_m = max(max_err_m, abs(fd - ad))
            self.assertLess(max_err_m, 1.0e-4, msg=f"{label}: grad_m finite-diff error {max_err_m}")

            # Verify gradcheck (fp64) through symmetric wrapper `0.5 * (M + M^T)`
            def _sym_fn(xx: torch.Tensor, mm: torch.Tensor, tt: torch.Tensor) -> torch.Tensor:
                return _SymExpmMatvecFn.apply(xx, 0.5 * (mm + mm.T), tt)

            self.assertTrue(
                torch.autograd.gradcheck(
                    _sym_fn,
                    (
                        x_base[:2].clone().requires_grad_(True),
                        m_case.clone().requires_grad_(True),
                        t_base[:2].clone().requires_grad_(True),
                    ),
                    eps=1e-6,
                    atol=1e-4,
                    rtol=1e-3,
                ),
                msg=f"{label}: torch.autograd.gradcheck failed",
            )

        # 5. End-to-end reversible CTMC (pi_logits, s_raw_sym) finite-diff parity (with exact lam_max == 0.0!)
        pi_l = pi_init.clone().requires_grad_(True)
        s_r = s_raw_init.clone().requires_grad_(True)
        p_in = torch.softmax(torch.randn(4, NUM_AA_CHANNELS), dim=-1)
        t_in = torch.tensor([0.1, 0.5, 1.0, 2.0], dtype=torch.float32)
        g_out = torch.randn(4, NUM_AA_CHANNELS)

        def _ctmc_fwd(pl: torch.Tensor, sr: torch.Tensor) -> torch.Tensor:
            pi_v, m_v = _build_ctmc_pi_and_m(pl, sr, off_idx, off_mask)
            y_v = _SymExpmMatvecFn.apply(p_in * torch.rsqrt(pi_v), m_v, t_in)
            return y_v * torch.sqrt(pi_v)

        loss_e2e = (_ctmc_fwd(pi_l, s_r) * g_out).sum()
        loss_e2e.backward()
        assert pi_l.grad is not None and s_r.grad is not None
        self.assertTrue(bool(torch.all(torch.isfinite(pi_l.grad))))
        self.assertTrue(bool(torch.all(torch.isfinite(s_r.grad))))
        eps_fd = 1.0e-3
        with torch.no_grad():
            for idx_p in (0, 5, 19):
                dp = torch.zeros_like(pi_l)
                dp[idx_p] = eps_fd
                fd_p = float(((_ctmc_fwd(pi_l + dp, s_r) - _ctmc_fwd(pi_l - dp, s_r)) * g_out).sum().item()) / (2.0 * eps_fd)
                self.assertLess(abs(fd_p - float(pi_l.grad[idx_p].item())), 1.0e-3)
            for idx_s in (0, 42, 189):
                ds_v = torch.zeros_like(s_r)
                ds_v[idx_s] = eps_fd
                fd_s = float(((_ctmc_fwd(pi_l, s_r + ds_v) - _ctmc_fwd(pi_l, s_r - ds_v)) * g_out).sum().item()) / (2.0 * eps_fd)
                self.assertLess(abs(fd_s - float(s_r.grad[idx_s].item())), 1.0e-3)

    def test_speedups_abc_exact_parity_and_p0_fallback(self) -> None:
        torch.manual_seed(11)
        batch = _make_synthetic_evo_batch(bsz=2, seq_len=36, k_neighbors=16, use_gemme_wtfree=True)
        lw = V2LossWeights(
            w_potts_wt=0.0,
            w_homolog_nll=1.0,
            w_deep_msa_kl=0.5,
            w_indel_hmm=0.25,
            w_ins_aa=0.15,
            w_gauge_l2=1.0e-4,
            w_h_l2=1.0e-3,
            w_j_l2=2.0e-2,
            w_h_gnn_l2=2.0e-3,
            w_unmasked_wt_kl=0.2,
        )

        # ---- Arm A: Dense r=0 fast canonical (210+190) vs materialized dense J_ij ----
        cfg_a = EvoTowerV2Config.for_hidden_dim(
            32,
            num_layers=1,
            k_neighbors=16,
            dropout=0.0,
            use_pssm_skip=True,
            use_pssm_ctmc=True,
            use_clade_skip=True,
            use_js_shrink=True,
            use_gemme_wtfree=True,
            use_fast_potts=True,
            j_low_rank=0,
        )
        m_a = EvoTowerV2(cfg_a)
        assert m_a.head_j2_anti is not None
        self.assertIsNone(m_a.head_j2_anti.bias)

        m_a.train()
        out_fast = m_a(batch)
        self.assertIsNone(out_fast.J_ij)  # NEVER materializes dense [B, L, K, 20, 20] in training!
        self.assertIsNotNone(out_fast.j_p)
        bd_fast = compute_v2_tower_losses(out_fast, batch, lw, tower_kind=IndependentTowerKind.EVO_MSA)
        bd_fast.total.backward()
        grads_fast = {k: p.grad.clone() for k, p in m_a.named_parameters() if p.grad is not None}

        m_a.zero_grad(set_to_none=True)
        out_dense = m_a(batch, materialize_dense_j=True)
        self.assertIsNotNone(out_dense.J_ij)
        bd_dense = compute_v2_tower_losses(out_dense, batch, lw, tower_kind=IndependentTowerKind.EVO_MSA)
        bd_dense.total.backward()
        grads_dense = {k: p.grad.clone() for k, p in m_a.named_parameters() if p.grad is not None}

        self.assertLess(abs(float(bd_fast.total.item()) - float(bd_dense.total.item())), 1.0e-5)
        self.assertLess(abs(float(bd_fast.potts_homolog_nll.item()) - float(bd_dense.potts_homolog_nll.item())), 1.0e-5)
        self.assertLess(abs(float(bd_fast.gauge_l2.item()) - float(bd_dense.gauge_l2.item())), 1.0e-5)
        self.assertLess(abs(float(bd_fast.unmasked_wt_kl.item()) - float(bd_dense.unmasked_wt_kl.item())), 1.0e-5)
        for k in grads_fast:
            diff = float((grads_fast[k] - grads_dense[k]).abs().max().item())
            self.assertLess(diff, 1.0e-5, msg=f"Arm A grad mismatch on {k}: {diff}")

        # Verify Arm A lossless fold into standard dense head_j2 matches eval J_ij < 1e-5
        m_a.eval()
        with torch.no_grad():
            out_a_eval = m_a(batch)
            assert out_a_eval.J_ij is not None
            sd_np = {k: v.detach().cpu().numpy() for k, v in m_a.state_dict().items()}
            folded = _prepare_evo_export_state_dict(sd_np, use_ctmc_prior=True, j_low_rank=0)
            _, e_out = m_a.encode_backbone(
                batch["node_feat"],
                batch["nbr_idx"],
                batch["res_mask"],
                batch["edge_mask"],
                batch["rev_edge_slot"],
                batch["apc_mi_val"],
                batch["is_local_seq"],
            )
            u_all = torch.nn.functional.gelu(m_a.head_j1(e_out))
            j_raw_folded = torch.nn.functional.linear(
                u_all, torch.from_numpy(folded["head_j2.weight"]), torch.from_numpy(folded["head_j2.bias"])
            )
            _, j_fold_un = symmetrize_and_gauge_potts(
                m_a.head_h(torch.zeros_like(e_out[:, :, 0, :])),
                j_raw_folded,
                batch["nbr_idx"],
                batch["rev_edge_slot"],
                batch["res_mask"],
                batch["edge_mask"],
            )
            assert out_a_eval.j_ij_unshrunk is not None
            fold_diff = float((j_fold_un - out_a_eval.j_ij_unshrunk).abs().max().item())
            self.assertLess(fold_diff, 1.0e-5)

        # ---- Arm B: Low-Rank r=8 direct O(r) Potts & O(r^3) Gram Frobenius vs dense ----
        cfg_b = EvoTowerV2Config.for_hidden_dim(
            32,
            num_layers=1,
            k_neighbors=16,
            dropout=0.0,
            use_pssm_skip=True,
            use_pssm_ctmc=True,
            use_clade_skip=True,
            use_js_shrink=True,
            use_gemme_wtfree=True,
            use_fast_potts=True,
            j_low_rank=8,
        )
        m_b = EvoTowerV2(cfg_b)
        assert m_b.head_c_anti is not None
        self.assertIsNone(m_b.head_c_anti.bias)

        m_b.train()
        out_b_fast = m_b(batch)
        self.assertIsNone(out_b_fast.J_ij)  # NEVER materializes [B, L, K, 20, 20]
        self.assertIsNone(out_b_fast.j_p)  # NEVER materializes [P, 20, 20]
        self.assertIsNotNone(out_b_fast.j_u_dc)
        self.assertIsNotNone(out_b_fast.j_c_p)
        assert out_b_fast.j_u_dc is not None
        self.assertLess(float(out_b_fast.j_u_dc.sum(dim=0).abs().max().item()), 1.0e-5)
        bd_b_fast = compute_v2_tower_losses(out_b_fast, batch, lw, tower_kind=IndependentTowerKind.EVO_MSA)
        bd_b_fast.total.backward()
        grads_b_fast = {k: p.grad.clone() for k, p in m_b.named_parameters() if p.grad is not None}

        m_b.zero_grad(set_to_none=True)
        out_b_dense = m_b(batch, materialize_dense_j=True)
        assert out_b_dense.J_ij is not None
        # Exact double-centering by construction
        self.assertLess(float(out_b_dense.J_ij.sum(dim=-1).abs().max().item()), 1.0e-5)
        self.assertLess(float(out_b_dense.J_ij.sum(dim=-2).abs().max().item()), 1.0e-5)
        bd_b_dense = compute_v2_tower_losses(out_b_dense, batch, lw, tower_kind=IndependentTowerKind.EVO_MSA)
        bd_b_dense.total.backward()
        grads_b_dense = {k: p.grad.clone() for k, p in m_b.named_parameters() if p.grad is not None}

        self.assertLess(abs(float(bd_b_fast.total.item()) - float(bd_b_dense.total.item())), 1.0e-5)
        self.assertLess(abs(float(bd_b_fast.potts_homolog_nll.item()) - float(bd_b_dense.potts_homolog_nll.item())), 1.0e-5)
        self.assertLess(abs(float(bd_b_fast.gauge_l2.item()) - float(bd_b_dense.gauge_l2.item())), 1.0e-5)
        self.assertLess(abs(float(bd_b_fast.unmasked_wt_kl.item()) - float(bd_b_dense.unmasked_wt_kl.item())), 1.0e-5)
        for k in grads_b_fast:
            diff = float((grads_b_fast[k] - grads_b_dense[k]).abs().max().item())
            self.assertLess(diff, 1.0e-5, msg=f"Arm B grad mismatch on {k}: {diff}")

        # ---- P == 0 edge case (no reciprocal pairs -> dummy 1-entry pair_mask=[False]) ----
        batch_p0 = _make_synthetic_evo_batch(bsz=2, seq_len=24, k_neighbors=16, use_gemme_wtfree=True, zero_recip=True)
        self.assertEqual(int(batch_p0["pair_mask"].numel()), 1)
        self.assertFalse(bool(batch_p0["pair_mask"][0].item()))
        for model_case in (m_a, m_b):
            model_case.train()
            model_case.zero_grad(set_to_none=True)
            out_p0 = model_case(batch_p0)
            bd_p0 = compute_v2_tower_losses(out_p0, batch_p0, lw, tower_kind=IndependentTowerKind.EVO_MSA)
            self.assertTrue(bool(torch.isfinite(bd_p0.total).item()))
            bd_p0.total.backward()
            for p in model_case.parameters():
                if p.grad is not None:
                    self.assertTrue(bool(torch.all(torch.isfinite(p.grad)).item()))
            model_case.eval()
            with torch.no_grad():
                out_p0_ev = model_case(batch_p0)
                assert out_p0_ev.J_ij is not None
                self.assertEqual(float(out_p0_ev.J_ij.abs().max().item()), 0.0)

    def test_torch_compile_zero_graph_breaks_arm_a_and_arm_b(self) -> None:
        if not hasattr(torch, "compile"):
            self.skipTest("torch.compile unavailable")

        lw = V2LossWeights(
            w_potts_wt=0.0,
            w_homolog_nll=1.0,
            w_deep_msa_kl=0.5,
            w_indel_hmm=0.25,
            w_ins_aa=0.15,
            w_gauge_l2=1.0e-4,
            w_h_gnn_l2=2.0e-3,
            w_unmasked_wt_kl=0.1,
        )
        batches = [
            _make_synthetic_evo_batch(bsz=2, seq_len=36, k_neighbors=16, use_gemme_wtfree=True, seed=1),
            _make_synthetic_evo_batch(bsz=3, seq_len=48, k_neighbors=16, use_gemme_wtfree=True, seed=2),
            _make_synthetic_evo_batch(bsz=2, seq_len=32, k_neighbors=16, use_gemme_wtfree=True, zero_recip=True, seed=3),
        ]

        for label, low_rank in (("ArmA_Dense", 0), ("ArmB_LowRank8", 8)):
            cfg = EvoTowerV2Config.for_hidden_dim(
                32,
                num_layers=1,
                k_neighbors=16,
                dropout=0.0,
                use_pssm_skip=True,
                use_pssm_ctmc=True,
                use_clade_skip=True,
                use_js_shrink=True,
                use_gemme_wtfree=True,
                use_fast_potts=True,
                j_low_rank=low_rank,
            )
            model = EvoTowerV2(cfg)
            model.train()

            def _step_fn(b: dict[str, Any]) -> torch.Tensor:
                out = model(b, return_aux=False)
                bd = compute_v2_tower_losses(out, b, lw, tower_kind=IndependentTowerKind.EVO_MSA)
                return bd.total

            compiled_step = torch.compile(_step_fn, backend="aot_eager", fullgraph=True, dynamic=True)
            for b_idx, b in enumerate(batches):
                model.zero_grad(set_to_none=True)
                loss = compiled_step(b)
                self.assertTrue(bool(torch.isfinite(loss).item()), msg=f"{label} batch {b_idx} non-finite loss")
                loss.backward()
                for pname, p in model.named_parameters():
                    if p.grad is not None:
                        self.assertTrue(
                            bool(torch.all(torch.isfinite(p.grad)).item()),
                            msg=f"{label} batch {b_idx} non-finite grad on {pname}",
                        )

    def test_conservation_gated_late_fusion_mode3_invariants(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            v3_dir = Path(tmp) / "v3"
            v3_dir.mkdir()
            _write_v3_corpus(v3_dir, fold_ids=[0, 1])
            cfg = EvoTowerV2Config.for_hidden_dim(32, num_layers=1, k_neighbors=16, use_gemme_wtfree=True)

            with PvvshdCorpus(v3_dir) as corpus:
                view = corpus[0]
                rec_s = build_evo_v2_sample_numpy(view, is_training=False, model_cfg=cfg)
                cons_sample = compute_shell_conservation_from_sample_numpy(view)
                cons_nf = compute_shell_conservation_from_node_feat_numpy(rec_s.node_feat)
                self.assertEqual(cons_sample.shape, (36,))
                self.assertTrue(bool(np.all((cons_sample >= 0.0) & (cons_sample <= 1.0))))
                # Exact parity between sample-based and node_feat-based shell_cons
                self.assertLess(float(np.max(np.abs(cons_sample - cons_nf))), 1.0e-5)

            # Equal-present fallback when shell_log1p_neff == 0 & explicit 0.0 when !has_msa_col or empty
            nf_edge = np.zeros((4, 119), dtype=np.float32)
            # Site 0: sharp shell 0 (all mass on AA 0), shell_log1p_neff = 0 -> equal-present fallback -> cons = 1.0
            nf_edge[0, 0] = 1.0
            nf_edge[0, 60] = 1.0
            nf_edge[0, 71] = 1.0
            # Site 1: uniform shell 0 -> cons = 0.0
            nf_edge[1, :20] = 1.0 / 20.0
            nf_edge[1, 60] = 1.0
            nf_edge[1, 71] = 1.0
            # Site 2: !has_msa_col -> explicit 0.0
            nf_edge[2, 0] = 1.0
            nf_edge[2, 60] = 1.0
            nf_edge[2, 71] = 0.0
            # Site 3: has_msa_col=1 but empty shells -> explicit 0.0
            nf_edge[3, 71] = 1.0
            cons_edge = compute_shell_conservation_from_node_feat_numpy(nf_edge)
            self.assertAlmostEqual(float(cons_edge[0]), 1.0, places=5)
            self.assertAlmostEqual(float(cons_edge[1]), 0.0, places=5)
            self.assertEqual(float(cons_edge[2]), 0.0)
            self.assertEqual(float(cons_edge[3]), 0.0)

            # fusion_cons_lambda == 0.0 matches mode 2 bit-identically
            cm = np.ones(4, dtype=np.uint8)
            cq = np.array([90.0, 50.0, 80.0, 40.0], dtype=np.float16)
            a2, b2 = compute_v2_c3d_gated_additive_fusion_weights(
                cm, cq, int(StructureModality.ALPHAFOLD), 120.0, True, fusion_weight=2.0
            )
            a3_0, b3_0 = compute_v2_c3d_gated_additive_cons_fusion_weights(
                cm, cq, int(StructureModality.ALPHAFOLD), cons_edge, 120.0, True,
                fusion_weight=2.0, fusion_cons_lambda=0.0,
            )
            np.testing.assert_array_equal(a2, a3_0)
            np.testing.assert_array_equal(b2, b3_0)

            # fusion_cons_lambda == 0.5 scales beta_evo by (0.5 + 0.5 * cons)
            a3_h, b3_h = compute_v2_c3d_gated_additive_cons_fusion_weights(
                cm, cq, int(StructureModality.ALPHAFOLD), cons_edge, 120.0, True,
                fusion_weight=2.0, fusion_cons_lambda=0.5,
            )
            np.testing.assert_array_equal(a2, a3_h)
            np.testing.assert_allclose(b3_h, b2 * (0.5 + 0.5 * cons_edge), atol=1e-6)

            # Orphan fallback (1.0, 0.0)
            a_orp, b_orp = compute_v2_c3d_gated_additive_cons_fusion_weights(
                cm, cq, int(StructureModality.ALPHAFOLD), cons_edge, 0.0, False,
                fusion_weight=2.0, fusion_cons_lambda=0.5,
            )
            np.testing.assert_array_equal(a_orp, np.ones(4, dtype=np.float32))
            np.testing.assert_array_equal(b_orp, np.zeros(4, dtype=np.float32))

            # score_evo_v2_samples_with_rms accepts C3D_GATED_ADDITIVE_CONS and matches mode 2 RMS
            m = EvoTowerV2(cfg)
            with PvvshdCorpus(v3_dir) as corpus:
                s = build_evo_v2_sample_numpy(corpus[0], is_training=False, model_cfg=cfg)
            _, sig2 = score_evo_v2_samples_with_rms(m, torch.device("cpu"), [s], fusion_mode=V2FusionMode.C3D_GATED_ADDITIVE)
            _, sig3 = score_evo_v2_samples_with_rms(m, torch.device("cpu"), [s], fusion_mode=V2FusionMode.C3D_GATED_ADDITIVE_CONS)
            self.assertAlmostEqual(sig2[s.accession], sig3[s.accession], places=6)

    def test_pvvep02_v30_export_parity_sizes_and_fail_closed_header(self) -> None:
        torch.manual_seed(2026)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # Full production d=128 geometry to verify exact <= 16.0 MiB binary sizes!
            s3d_cfg = Struct3dTowerV2Config.for_hidden_dim(128, num_layers=4, dropout=0.0)
            s3d_model = Struct3dTowerV2(s3d_cfg)
            s3d_ckpt = root / "s3d_d128.pt"
            torch.save(
                {
                    "model_arch": STRUCT3D_V2_MODEL_ARCH,
                    "model_config": s3d_cfg.to_dict(),
                    "model_state_dict": s3d_model.state_dict(),
                },
                s3d_ckpt,
            )

            # Arm A: Dense (r=0, fast canonical 210+190) + CTMC + GEMME + clade + JS shrink + mode 3
            evo_a_cfg = EvoTowerV2Config.for_hidden_dim(
                128,
                num_layers=3,
                dropout=0.0,
                use_pssm_skip=True,
                use_pssm_ctmc=True,
                ctmc_k=16.0,
                use_clade_skip=True,
                use_js_shrink=True,
                use_gemme_wtfree=True,
                gemme_skip_hidden=16,
                gemme_skip_max_scale=3.0,
                use_fast_potts=True,
                j_low_rank=0,
            )
            evo_a_model = EvoTowerV2(evo_a_cfg)
            evo_a_ckpt = root / "evo_armA.pt"
            torch.save(
                {
                    "model_arch": EVO_V2_MODEL_ARCH,
                    "model_config": evo_a_cfg.to_dict(),
                    "model_state_dict": evo_a_model.state_dict(),
                },
                evo_a_ckpt,
            )

            out_a = root / "pvvep03_armA.pvvep"
            meta_a = export_pvvep02_binary(
                struct3d_checkpoints=[s3d_ckpt],
                evo_checkpoints=[evo_a_ckpt],
                out_path=out_a,
                fusion_mode="c3d_gated_additive_cons",
                fusion_weight=2.0,
                fusion_cons_lambda=0.5,
                parity_tol=1.0e-5,
            )
            size_a_mib = meta_a["file_bytes"] / float(1024 * 1024)
            self.assertLessEqual(size_a_mib, 16.0)
            self.assertGreater(size_a_mib, 14.5)
            self.assertLess(meta_a["parity"]["overall_max_abs_diff"], 1.0e-5)
            expected_flags_a = (
                PVVEP02_FLAG_HAS_STRUCT3D
                | PVVEP02_FLAG_HAS_EVO
                | PVVEP02_FLAG_EVO_USE_PSSM_SKIP
                | PVVEP02_FLAG_EVO_USE_CLADE_SKIP
                | PVVEP02_FLAG_EVO_USE_JS_SHRINK
                | PVVEP02_FLAG_EVO_USE_GEMME_WTFREE
                | PVVEP02_FLAG_EVO_USE_CTMC_PRIOR
            )
            self.assertEqual(meta_a["flags"], expected_flags_a)
            self.assertEqual(meta_a["fusion"]["fusion_mode"], PVVEP02_FUSION_C3D_GATED_ADDITIVE_CONS)
            self.assertAlmostEqual(meta_a["fusion"]["fusion_cons_lambda"], 0.5, places=6)

            # Verify exact raw header bytes [288..308) and zero reserved [308..512)
            raw_a = out_a.read_bytes()
            ctmc_k_b, gemme_h_b, gemme_max_b, low_rank_b, cons_lam_b = struct.unpack_from("<fIfIf", raw_a, 288)
            self.assertAlmostEqual(ctmc_k_b, 16.0, places=6)
            self.assertEqual(gemme_h_b, 16)
            self.assertAlmostEqual(gemme_max_b, 3.0, places=6)
            self.assertEqual(low_rank_b, 0)
            self.assertAlmostEqual(cons_lam_b, 0.5, places=6)
            self.assertEqual(raw_a[308:512], b"\x00" * 204)

            with MmapPvvep02Model(out_a) as mm_a:
                evo_t = mm_a.evo_members[0].tensors
                self.assertIn("head_j2.weight", evo_t)
                self.assertIn("ctmc_v", evo_t)
                self.assertIn("ctmc_lambda", evo_t)
                self.assertIn("ctmc_pi", evo_t)
                self.assertIn("gemme_gate_fc1.weight", evo_t)
                self.assertIn("gemme_gate_fc2.weight", evo_t)
                self.assertFalse(evo_t["ctmc_v"].flags.owndata)

            # Arm B: Low-Rank r=8 + CTMC + GEMME + clade + JS shrink + mode 3
            evo_b_cfg = EvoTowerV2Config.for_hidden_dim(
                128,
                num_layers=3,
                dropout=0.0,
                use_pssm_skip=True,
                use_pssm_ctmc=True,
                ctmc_k=16.0,
                use_clade_skip=True,
                use_js_shrink=True,
                use_gemme_wtfree=True,
                gemme_skip_hidden=16,
                gemme_skip_max_scale=3.0,
                use_fast_potts=True,
                j_low_rank=8,
            )
            evo_b_model = EvoTowerV2(evo_b_cfg)
            evo_b_ckpt = root / "evo_armB.pt"
            torch.save(
                {
                    "model_arch": EVO_V2_MODEL_ARCH,
                    "model_config": evo_b_cfg.to_dict(),
                    "model_state_dict": evo_b_model.state_dict(),
                },
                evo_b_ckpt,
            )

            out_b = root / "pvvep03_armB.pvvep"
            meta_b = export_pvvep02_binary(
                struct3d_checkpoints=[s3d_ckpt],
                evo_checkpoints=[evo_b_ckpt],
                out_path=out_b,
                fusion_mode="c3d_gated_additive_cons",
                fusion_weight=2.0,
                fusion_cons_lambda=0.5,
                parity_tol=1.0e-5,
            )
            size_b_mib = meta_b["file_bytes"] / float(1024 * 1024)
            self.assertLessEqual(size_b_mib, 16.0)
            self.assertLess(size_b_mib, size_a_mib)
            self.assertLess(meta_b["parity"]["overall_max_abs_diff"], 1.0e-5)
            self.assertEqual(meta_b["flags"], expected_flags_a | PVVEP02_FLAG_EVO_USE_LOW_RANK_J)
            raw_b = out_b.read_bytes()
            _, _, _, low_rank_b2, _ = struct.unpack_from("<fIfIf", raw_b, 288)
            self.assertEqual(low_rank_b2, 8)
            self.assertEqual(raw_b[308:512], b"\x00" * 204)

            with MmapPvvep02Model(out_b) as mm_b:
                evo_tb = mm_b.evo_members[0].tensors
                self.assertIn("j_u_dc", evo_tb)
                self.assertIn("head_c_sym.weight", evo_tb)
                self.assertIn("head_c_sym.bias", evo_tb)
                self.assertIn("head_c_anti.weight", evo_tb)
                self.assertNotIn("head_c_anti.bias", evo_tb)
                self.assertNotIn("head_j2.weight", evo_tb)

            # Fail-closed header corruption checks on Arm B bytes
            def _rehash_header(buf: bytearray) -> bytes:
                hdr_crc = crc32c(memoryview(buf)[72:PVVEP02_HEADER_BYTES], init=crc32c(memoryview(buf)[0:68]))
                struct.pack_into("<I", buf, 68, hdr_crc)
                return bytes(buf)

            # (a) Unknown flag bit 9 -> rejected
            b_unk = bytearray(raw_b[:PVVEP02_HEADER_BYTES])
            old_f = struct.unpack_from("<I", b_unk, 12)[0]
            struct.pack_into("<I", b_unk, 12, old_f | (1 << 9))
            with self.assertRaises(ValueError):
                Pvvep02Header.from_bytes(_rehash_header(b_unk))

            # (b) Both BLOSUM (bit 4) and CTMC (bit 7) set -> rejected
            b_both = bytearray(raw_b[:PVVEP02_HEADER_BYTES])
            struct.pack_into("<I", b_both, 12, old_f | PVVEP02_FLAG_EVO_USE_PSSM_BLOSUM)
            struct.pack_into("<f", b_both, 280, 16.0)
            with self.assertRaises(ValueError):
                Pvvep02Header.from_bytes(_rehash_header(b_both))

            # (c) Non-zero byte in reserved[200] ([312..512)) -> rejected
            b_res = bytearray(raw_b[:PVVEP02_HEADER_BYTES])
            b_res[312] = 0x01
            with self.assertRaisesRegex(ValueError, "reserved"):
                Pvvep02Header.from_bytes(_rehash_header(b_res))

            # (d) Negative zero (-0.0) in fusion_cons_lambda when fusion_mode != 3 -> rejected
            b_neg0 = bytearray(raw_b[:PVVEP02_HEADER_BYTES])
            struct.pack_into("<I", b_neg0, 252, 2)  # fusion_mode = 2
            struct.pack_into("<I", b_neg0, 304, 0x8000_0000)  # -0.0
            with self.assertRaises(ValueError):
                Pvvep02Header.from_bytes(_rehash_header(b_neg0))

    def test_pvvep02_v31_fusion_gemme_alpha_export_parse_and_parity(self) -> None:
        from vep_train.export_pvvep import (
            numpy_blend_evo_with_prod_gemme,
            numpy_fuse_pvvep02_multi_mutant,
            numpy_fuse_pvvep02_single_mutant,
            numpy_infer_pvvep02_evo,
            numpy_infer_pvvep02_struct3d,
            numpy_single_mutant_delta_e,
            numpy_tower_rms_scale,
            quarantine_struct3d_query_edges_numpy,
        )

        torch.manual_seed(3100)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s3d_cfg = Struct3dTowerV2Config.for_hidden_dim(32, num_layers=1, k_neighbors=16, dropout=0.0)
            s3d_ckpt = root / "s3d_d32.pt"
            torch.save(
                {
                    "model_arch": STRUCT3D_V2_MODEL_ARCH,
                    "model_config": s3d_cfg.to_dict(),
                    "model_state_dict": Struct3dTowerV2(s3d_cfg).state_dict(),
                },
                s3d_ckpt,
            )
            evo_cfg = EvoTowerV2Config.for_hidden_dim(
                32,
                num_layers=1,
                k_neighbors=16,
                dropout=0.0,
                use_pssm_skip=True,
                use_pssm_blosum=True,
                use_clade_skip=True,
                use_js_shrink=True,
            )
            evo_ckpt = root / "evo_v21_d32.pt"
            torch.save(
                {
                    "model_arch": EVO_V2_MODEL_ARCH,
                    "model_config": evo_cfg.to_dict(),
                    "model_state_dict": EvoTowerV2(evo_cfg).state_dict(),
                },
                evo_ckpt,
            )

            out_v31 = root / "pvvep03_v31_alpha070.pvvep"
            meta = export_pvvep02_binary(
                struct3d_checkpoints=[s3d_ckpt],
                evo_checkpoints=[evo_ckpt],
                out_path=out_v31,
                fusion_mode="c3d_gated_additive_cons",
                fusion_weight=2.0,
                fusion_cons_lambda=0.5,
                fusion_gemme_alpha=0.70,
                parity_tol=1.0e-5,
            )
            self.assertAlmostEqual(meta["fusion"]["fusion_gemme_alpha"], 0.70, places=6)
            self.assertLess(meta["parity"]["overall_max_abs_diff"], 1.0e-5)

            raw = out_v31.read_bytes()
            wire_alpha = struct.unpack_from("<f", raw, 308)[0]
            self.assertAlmostEqual(wire_alpha, 0.70, places=6)
            self.assertEqual(raw[312:512], b"\x00" * 200)

            with MmapPvvep02Model(out_v31) as mm:
                self.assertAlmostEqual(mm.header.fusion_gemme_alpha, 0.70, places=6)

            # Fail-closed rejections: alpha < 0, > 1, NaN, -0.0, and alpha > 0 without Evo
            def _rehash(buf: bytearray) -> bytes:
                hdr_crc = crc32c(memoryview(buf)[72:PVVEP02_HEADER_BYTES], init=crc32c(memoryview(buf)[0:68]))
                struct.pack_into("<I", buf, 68, hdr_crc)
                return bytes(buf)

            for bad_alpha in (-0.01, 1.01, float("nan"), float("inf")):
                b = bytearray(raw[:PVVEP02_HEADER_BYTES])
                struct.pack_into("<f", b, 308, bad_alpha)
                with self.assertRaises(ValueError):
                    Pvvep02Header.from_bytes(_rehash(b))

            b_neg0 = bytearray(raw[:PVVEP02_HEADER_BYTES])
            struct.pack_into("<I", b_neg0, 308, 0x8000_0000)
            with self.assertRaises(ValueError):
                Pvvep02Header.from_bytes(_rehash(b_neg0))

            with self.assertRaises(ValueError):
                export_pvvep02_binary(
                    struct3d_checkpoints=[s3d_ckpt],
                    evo_checkpoints=None,
                    out_path=root / "bad_s3d_only.pvvep",
                    fusion_gemme_alpha=0.70,
                )

            # Verify NumPy single + multi-mutant + msa_only + fallback invariants
            rng = np.random.default_rng(3105)
            l_len = 20
            wt_aa = (np.arange(l_len, dtype=np.uint8) * 3) % 20
            de_3d = rng.normal(0.0, 1.5, size=(l_len, 20)).astype(np.float32)
            de_evo = rng.normal(0.0, 1.2, size=(l_len, 20)).astype(np.float32)
            prod_g = rng.normal(-1.0, 0.8, size=(l_len, 20)).astype(np.float32)
            for i in range(l_len):
                de_3d[i, wt_aa[i]] = 0.0
                de_evo[i, wt_aa[i]] = 0.0
                prod_g[i, wt_aa[i]] = 0.0
            a3 = np.full(l_len, 0.35, dtype=np.float32)
            be = np.full(l_len, 0.65, dtype=np.float32)
            sw = np.ones(l_len, dtype=np.float32)
            sw[4] = 0.0

            # Fallback when prod_gemme_delta_e is None or all-zero matches alpha=0.0 bit-identically
            s_zero, sg0, se0, ae0 = numpy_fuse_pvvep02_single_mutant(
                de_3d=de_3d, sigma_3d=1.5, de_evo=de_evo, sigma_evo=1.2,
                alpha_3d=a3, beta_evo=be, wt_aa=wt_aa, prod_gemme_delta_e=prod_g,
                fusion_gemme_alpha=0.0, evo_site_weights=sw,
            )
            self.assertIsNone(sg0)
            self.assertEqual(ae0, 0.0)
            s_none, sgn, _, aen = numpy_fuse_pvvep02_single_mutant(
                de_3d=de_3d, sigma_3d=1.5, de_evo=de_evo, sigma_evo=1.2,
                alpha_3d=a3, beta_evo=be, wt_aa=wt_aa, prod_gemme_delta_e=None,
                fusion_gemme_alpha=0.70, evo_site_weights=sw,
            )
            self.assertIsNone(sgn)
            self.assertEqual(aen, 0.0)
            np.testing.assert_array_equal(s_zero, s_none)

            s_all0, sg_all0, _, ae_all0 = numpy_fuse_pvvep02_single_mutant(
                de_3d=de_3d, sigma_3d=1.5, de_evo=de_evo, sigma_evo=1.2,
                alpha_3d=a3, beta_evo=be, wt_aa=wt_aa, prod_gemme_delta_e=np.zeros_like(prod_g),
                fusion_gemme_alpha=0.70, evo_site_weights=sw,
            )
            self.assertIsNone(sg_all0)
            self.assertEqual(ae_all0, 0.0)
            np.testing.assert_array_equal(s_zero, s_all0)

            # Active alpha=0.70 single + multi-mutant k=1 identity
            s_act, sg_act, se_act, ae_act = numpy_fuse_pvvep02_single_mutant(
                de_3d=de_3d, sigma_3d=1.5, de_evo=de_evo, sigma_evo=1.2,
                alpha_3d=a3, beta_evo=be, wt_aa=wt_aa, prod_gemme_delta_e=prod_g,
                fusion_gemme_alpha=0.70, evo_site_weights=sw,
            )
            self.assertIsNotNone(sg_act)
            self.assertIsNotNone(se_act)
            self.assertAlmostEqual(ae_act, 0.70, places=6)
            self.assertGreater(float(np.max(np.abs(s_act - s_zero))), 1.0e-2)
            m1 = numpy_fuse_pvvep02_multi_mutant(
                single_delta_e=s_act, wt_aa=wt_aa, mutations=[(3, 7)],
                alpha_3d=a3, beta_evo=be, alpha_eff=ae_act, sigma_evo_eff=se_act,
            )
            self.assertAlmostEqual(m1, float(s_act[3, 7]), places=6)

            # Keep helper imports exercised
            self.assertIsNotNone(numpy_blend_evo_with_prod_gemme)
            self.assertIsNotNone(numpy_infer_pvvep02_evo)
            self.assertIsNotNone(numpy_infer_pvvep02_struct3d)
            self.assertIsNotNone(numpy_single_mutant_delta_e)
            self.assertIsNotNone(numpy_tower_rms_scale)
            self.assertIsNotNone(quarantine_struct3d_query_edges_numpy)

    def test_python_310_ast_compatibility_all_vep_train_files(self) -> None:
        vep_dir = Path(__file__).resolve().parents[1]
        py_files = sorted(vep_dir.rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 15)
        for p in py_files:
            src = p.read_text(encoding="utf-8")
            ast.parse(src, filename=str(p), feature_version=(3, 10))


if __name__ == "__main__":
    unittest.main()
