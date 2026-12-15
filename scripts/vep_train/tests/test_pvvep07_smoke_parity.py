# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pre-GPU 1-epoch deterministic smoke train & Rust<->PyTorch<->NumPy `< 1e-5` parity gate for `PVVEP07`.

Exercises the full Wave 2 pipeline end-to-end:
- `PVVSHD04` 2-shard corpus with fail-closed `PVVSHD_FOLD_OVERRIDE_V2`
- `Struct3dTowerV3` (80D + `RM-184` native 3D buried backbone H-bond indel head)
- `EvoTowerV5-1A` (`4L, d=128, k=24, r=16, edge_in=75` with 4D WT-free `GaussDCA` edge scalars)
- Clean-break `PVVEP07` export (`default_indel_mode="unified_mdi"`, 3-way softmax M-state simplex,
  uniform `1/sigma_t` scaling, zero `- c_junc` on insertions, Wave 1 `pillar_{3d,evo}_nn_scale`)
- Fail-closed reserved header bytes `[360..512)` and `evo_reserved_f32` `[288..292)`
- Golden parity fixture dumper consumed directly by Rust `pvault/crates/core/tests/pvvep_golden_parity.rs`.
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import struct
import tempfile
from typing import Any
import unittest

import numpy as np
import torch

from vep_train.constants import (
    AA_ALPHABET,
    AuxPresenceFlags,
    MsaDepthTier,
    NUM_AA_CHANNELS,
    NUM_PHYLO_SHELLS_V4,
    PVVEP07_HEADER_BYTES,
    PVVEP07_INDEL_MODE_UNIFIED_MDI,
    PVVEP07_MAGIC,
    PVVEP07_VERSION,
    ResidueAuxBits,
    compute_evo_v4_shell_conservation_from_node_feat_numpy,
    crc32c,
)
from vep_train.dataset import PvvshdCorpus, PvvshdShard
from vep_train.evo_v5 import (
    EVO_V5_MODEL_ARCH,
    EvoTowerV5,
    EvoTowerV5Config,
    build_evo_v5_sample_numpy,
    collate_evo_v5_batch,
)
from vep_train.export_pvvep import (
    MmapPvvep07Model,
    Pvvep07Header,
    compute_pvvep07_afdb_packing_c3d_numpy,
    export_pvvep07_binary,
    numpy_fuse_pvvep07_multi_mutant,
    numpy_infer_pvvep07_evo,
    numpy_infer_pvvep07_struct3d,
    numpy_pvvep07_fuse_towers,
    numpy_pvvep07_single_mutant_delta_e,
    numpy_pvvep07_tower_rms_scale,
    quarantine_struct3d_query_edges_numpy,
    score_pvvep07_fused_indel_edit_s2_numpy,
    score_pvvep07_fused_indel_edit_unified_mdi_numpy,
)
from vep_train.features import ModalityDropoutConfig, TokenBatchConfig
from vep_train.fold_override import FOLD_OVERRIDE_SCHEMA_VERSION, compute_seq_hash64_sha256
from vep_train.indel_math import (
    indel_transition_simplex_numpy,
    score_tower_insertion_span_unified_mdi_numpy,
)
from vep_train.model_v2 import (
    IndependentTowerKind,
    Struct3dTowerV3,
    Struct3dTowerV3Config,
    V2LossWeights,
    build_struct3d_v2_sample_numpy,
    collate_struct3d_v2_batch,
    compute_evo_v4_conditional_and_rms_padded,
)
from vep_train.tests.test_v40_evotower import _write_synthetic_pvvshd04_corpus
from vep_train.train_v2 import V2TrainConfig, train_v2_model


def _build_fold_override_v2_for_corpus(
    shard_dir: Path,
    *,
    out_path: Path,
) -> Path:
    """Writes a valid `PVVSHD_FOLD_OVERRIDE_V2` JSON assigning balanced folds (0=train, 1=val)."""
    manifest_bytes = (shard_dir / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    shard_entries = []
    total_records = 0
    for s_idx, entry in enumerate(manifest["shards"]):
        fname = str(entry["filename"])
        with PvvshdShard(shard_dir / fname) as shard:
            seq_sha = compute_seq_hash64_sha256(shard.records["seq_hash64"])
            n_rec = len(shard)
        # Ensure at least one fold-1 validation record and multiple fold-0 training records
        fids = [1 if (i == n_rec - 1) else 0 for i in range(n_rec)]
        shard_entries.append(
            {
                "shard_index": s_idx,
                "filename": fname,
                "num_records": n_rec,
                "seq_hash64_sha256": seq_sha,
                "fold_ids": fids,
            }
        )
        total_records += n_rec

    payload = {
        "schema_version": FOLD_OVERRIDE_SCHEMA_VERSION,
        "num_folds": 5,
        "total_records": total_records,
        "num_shards": len(shard_entries),
        "source_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "shards": shard_entries,
    }
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    return out_path


def _mutate_seq_str(wt_seq: str, edit_kind: str, pos0: int, span_len: int = 1, ins_str: str = "") -> str:
    if edit_kind == "del":
        return wt_seq[:pos0] + wt_seq[pos0 + span_len :]
    if edit_kind == "ins":
        return wt_seq[:pos0] + ins_str + wt_seq[pos0:]
    if edit_kind == "delins":
        return wt_seq[:pos0] + ins_str + wt_seq[pos0 + span_len :]
    raise ValueError(f"Unknown edit_kind={edit_kind!r}")


def dump_pvvep07_golden_parity_fixture(
    *,
    pvvep_path: Path,
    s3d_ckpt_path: Path,
    evo_ckpt_path: Path,
    shards_dir: Path,
    out_dir: Path,
    max_cases: int = 2,
    use_raw_weights: bool = False,
) -> dict[str, Any]:
    """Dumps complete `PVVEP07` golden reference tensors & edit cases for Rust `pvvep_golden_parity.rs`."""
    from vep_train.export_pvvep import load_checkpoint_weights_for_export

    out_dir.mkdir(parents=True, exist_ok=True)
    s3d_cfg_d, s3d_sd = load_checkpoint_weights_for_export(
        s3d_ckpt_path, use_raw_weights=use_raw_weights, expected_arch="pvvep07_struct3d"
    )
    evo_cfg_d, evo_sd = load_checkpoint_weights_for_export(
        evo_ckpt_path, use_raw_weights=use_raw_weights, expected_arch=EVO_V5_MODEL_ARCH
    )
    s3d_cfg = Struct3dTowerV3Config.from_dict(s3d_cfg_d)
    evo_cfg = EvoTowerV5Config.from_dict(evo_cfg_d)
    s3d_pt = Struct3dTowerV3(s3d_cfg)
    s3d_pt.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in s3d_sd.items()}, strict=False)
    s3d_pt.eval()
    evo_pt = EvoTowerV5(evo_cfg)
    evo_pt.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in evo_sd.items()}, strict=False)
    evo_pt.eval()

    cases_meta: list[dict[str, Any]] = []
    pt_vs_np_diffs: dict[str, float] = {
        "s3d_h": 0.0,
        "s3d_j": 0.0,
        "s3d_hmm": 0.0,
        "s3d_ins": 0.0,
        "evo_h": 0.0,
        "evo_j": 0.0,
        "evo_hop_w": 0.0,
        "evo_hmm": 0.0,
        "evo_ins": 0.0,
        "fused_single_de": 0.0,
    }
    drop_cfg = ModalityDropoutConfig()
    rng_gemme = np.random.default_rng(77001)

    with MmapPvvep07Model(pvvep_path, verify_checksums=True) as mm, PvvshdCorpus(shards_dir) as corpus:
        hdr = mm.header
        picked = 0
        for idx in range(len(corpus)):
            if picked >= max_cases:
                break
            view = corpus[idx]
            rec = view.record
            flags = int(rec["aux_flags"])
            has_3d = (flags & int(AuxPresenceFlags.HAS_3D_COORDS)) != 0
            has_msa = (flags & int(AuxPresenceFlags.HAS_MSA)) != 0
            seq_len = int(rec["seq_len"])
            if not (has_3d and has_msa and 24 <= seq_len <= 256):
                continue

            case_name = f"case_{picked}_{view.accession}"
            cdir = out_dir / case_name
            cdir.mkdir(parents=True, exist_ok=True)
            picked += 1

            # Build samples matching Rust raw inputs (zero dropout, Full tier)
            s3d_rec = build_struct3d_v2_sample_numpy(
                view,
                is_training=False,
                model_cfg=s3d_cfg,
                dropout_cfg=drop_cfg,
                partner_dropout_prob=0.0,
                pocket_dropout_prob=0.0,
            )
            evo_rec = build_evo_v5_sample_numpy(
                view,
                is_training=False,
                model_cfg=evo_cfg,
                dropout_cfg=drop_cfg,
                boltz_wt_gamma0=hdr.boltz_wt_gamma0,
            )

            # Write raw inputs consumed by Rust `pvvep_golden_parity.rs`
            aa_u8 = np.asarray(view.aa_u8, dtype=np.uint8)
            wt_seq = "".join(AA_ALPHABET[int(a)] for a in aa_u8)
            (cdir / "aa_u8.bin").write_bytes(aa_u8.tobytes())
            coords = np.asarray(view.coord_n_ca_c_o_f32, dtype=np.float32).reshape(seq_len, 4, 3)
            (cdir / "coord_n_ca_c_o.bin").write_bytes(coords.astype(np.float32).tobytes())
            cm_u8 = np.asarray(view.coord_mask_u8, dtype=np.uint8)
            (cdir / "coord_mask_u8.bin").write_bytes(cm_u8.tobytes())
            cq = (
                np.nan_to_num(np.asarray(view.coord_qual_f16, dtype=np.float32), nan=0.0, posinf=100.0, neginf=0.0)
                if view.coord_qual_f16 is not None
                else np.zeros((seq_len,), dtype=np.float32)
            )
            (cdir / "coord_qual_f32.bin").write_bytes(cq.astype(np.float32).tobytes())
            dssp = (
                np.asarray(view.dssp_3di_u8, dtype=np.uint8)
                if view.dssp_3di_u8 is not None
                else np.zeros((seq_len,), dtype=np.uint8)
            )
            (cdir / "dssp_3di_u8.bin").write_bytes(dssp.tobytes())
            hse = (
                np.asarray(view.hse_up_down_f16, dtype=np.float32)
                if view.hse_up_down_f16 is not None
                else np.zeros((seq_len, 2), dtype=np.float32)
            )
            (cdir / "hse_up_down_f32.bin").write_bytes(hse.astype(np.float32).tobytes())
            cof_m = (
                np.asarray(view.cofactor_class_mask_u16, dtype=np.uint16)
                if view.cofactor_class_mask_u16 is not None
                else np.zeros((seq_len,), dtype=np.uint16)
            )
            (cdir / "cofactor_class_mask_u16.bin").write_bytes(cof_m.tobytes())
            cof_g = (
                np.asarray(view.cofactor_geom_f16, dtype=np.float16).view(np.uint16)
                if view.cofactor_geom_f16 is not None
                else np.zeros((seq_len, 2), dtype=np.uint16)
            )
            (cdir / "cofactor_geom_f16.bin").write_bytes(cof_g.tobytes())
            cl3d = (
                np.asarray(view.closure_3d_f16, dtype=np.float16).view(np.uint16)
                if view.closure_3d_f16 is not None
                else np.zeros((seq_len, 5), dtype=np.uint16)
            )
            (cdir / "closure_3d_f16.bin").write_bytes(cl3d.tobytes())
            iss = (
                np.asarray(view.indel_ss_class_u8, dtype=np.uint8)
                if view.indel_ss_class_u8 is not None
                else np.zeros((seq_len,), dtype=np.uint8)
            )
            (cdir / "indel_ss_class_u8.bin").write_bytes(iss.tobytes())
            if view.gnm_dynamics_f16 is not None and (flags & int(AuxPresenceFlags.HAS_GNM_DYNAMICS)) != 0:
                (cdir / "gnm_dynamics_f16.bin").write_bytes(
                    np.asarray(view.gnm_dynamics_f16, dtype=np.float16).view(np.uint16).tobytes()
                )
            phys_ddg_np: np.ndarray | None = None
            if view.phys_ddg_f16 is not None and (flags & int(AuxPresenceFlags.HAS_PHYS_DDG)) != 0:
                phys_ddg_f16 = np.asarray(view.phys_ddg_f16, dtype=np.float16)
                (cdir / "phys_ddg_f16.bin").write_bytes(phys_ddg_f16.view(np.uint16).tobytes())
                phys_ddg_np = phys_ddg_f16.astype(np.float32)

            if (
                view.partner_coord_n_ca_c_o_f32 is not None
                and view.partner_meta_u32 is not None
                and len(view.partner_meta_u32) > 0
            ):
                p_len = min(int(len(view.partner_meta_u32)), int(s3d_cfg.max_partner_nodes))
                p_coords = np.asarray(view.partner_coord_n_ca_c_o_f32[:p_len], dtype=np.float32).reshape(p_len, 4, 3)
                p_cmask = np.all(np.isfinite(p_coords), axis=(1, 2)).astype(np.uint8)
                p_meta = np.asarray(view.partner_meta_u32[:p_len], dtype=np.uint32)
            else:
                p_coords = np.zeros((0, 4, 3), dtype=np.float32)
                p_cmask = np.zeros((0,), dtype=np.uint8)
                p_meta = np.zeros((0,), dtype=np.uint32)
            (cdir / "partner_coords.bin").write_bytes(p_coords.tobytes())
            (cdir / "partner_cmask.bin").write_bytes(p_cmask.tobytes())
            (cdir / "partner_meta.bin").write_bytes(p_meta.tobytes())

            # Evo MSA raw inputs (Full tier)
            msa_tier = MsaDepthTier.FULL
            has_msa_col = ((view.aux_site_flags_u16 & int(ResidueAuxBits.HAS_MSA_COL)) != 0).astype(np.uint8)
            (cdir / "has_msa_col_u8.bin").write_bytes(has_msa_col.tobytes())
            shell_present = []
            for sh in range(NUM_PHYLO_SHELLS_V4):
                sp = view.shell_profile_u8(msa_tier, sh)
                if sp is not None:
                    shell_present.append(True)
                    (cdir / f"shell_{sh}_u8.bin").write_bytes(np.asarray(sp, dtype=np.uint8).tobytes())
                else:
                    shell_present.append(False)
            sh_log = view.shell_log1p_neff_f16_for_tier(msa_tier)
            shell_log1p_neff = (
                [float(x) for x in np.asarray(sh_log, dtype=np.float32)]
                if sh_log is not None
                else [0.0] * NUM_PHYLO_SHELLS_V4
            )
            tier_neff = float(np.float32(rec["n_eff_tier_f16"][int(msa_tier)]))
            t_sc = view.tier_scalars_f16(msa_tier)
            t_sc_f32 = (
                np.asarray(t_sc, dtype=np.float32) if t_sc is not None else np.zeros((seq_len, 4), dtype=np.float32)
            )
            (cdir / "tier_scalars_f32.bin").write_bytes(t_sc_f32.tobytes())
            tkf = view.tkf91_indel_f16(msa_tier)
            if tkf is not None and (flags & int(AuxPresenceFlags.HAS_TKF91_INDEL)) != 0:
                (cdir / "tkf91_indel_f16.bin").write_bytes(
                    np.asarray(tkf, dtype=np.float16).view(np.uint16).tobytes()
                )
            cj = view.evo_clade_jump_u8(msa_tier)
            (cdir / "evo_clade_jump_u8.bin").write_bytes(
                (np.asarray(cj, dtype=np.uint8) if cj is not None else np.zeros((seq_len, 20), dtype=np.uint8)).tobytes()
            )
            cd = view.evo_clade_depth_u8(msa_tier)
            (cdir / "evo_clade_depth_u8.bin").write_bytes(
                (np.asarray(cd, dtype=np.uint8) if cd is not None else np.zeros((seq_len, 20), dtype=np.uint8)).tobytes()
            )
            b4 = view.boltz_loo_b4_f16(msa_tier)
            if b4 is not None and (flags & int(AuxPresenceFlags.HAS_BOLTZ_LOO)) != 0:
                (cdir / "boltz_loo_b4_f16.bin").write_bytes(
                    np.asarray(b4, dtype=np.float16).view(np.uint16).tobytes()
                )
            b16 = view.boltz_loo_b16_f16(msa_tier)
            if b16 is not None and (flags & int(AuxPresenceFlags.HAS_BOLTZ_LOO)) != 0:
                (cdir / "boltz_loo_b16_f16.bin").write_bytes(
                    np.asarray(b16, dtype=np.float16).view(np.uint16).tobytes()
                )
            eind = view.gemme_ind_wtfree_f16(msa_tier)
            if eind is not None:
                (cdir / "e_ind_wtfree_f16.bin").write_bytes(
                    np.asarray(eind, dtype=np.float16).view(np.uint16).tobytes()
                )

            # Synthetic analytical prod_gemme_delta_e to actively exercise Wave 1 pillar_evo_nn_scale!
            prod_gemme = rng_gemme.normal(0.0, 1.2, size=(seq_len, NUM_AA_CHANNELS)).astype(np.float32)
            prod_gemme[np.arange(seq_len), aa_u8] = 0.0
            (cdir / "prod_gemme_delta_e.bin").write_bytes(prod_gemme.tobytes())

            apc = view.apc_mi_csr(msa_tier)
            if apc is not None:
                ro = (apc.row_offsets.astype(np.int64) - int(apc.base_offset)).astype(np.uint32)
                (cdir / "apc_row_offsets_u32.bin").write_bytes(ro.tobytes())
                (cdir / "apc_edge_dst_u16.bin").write_bytes(apc.edge_dst.astype(np.uint16).tobytes())
                (cdir / "apc_edge_val_f32.bin").write_bytes(apc.edge_val_f16.astype(np.float32).tobytes())
            else:
                (cdir / "apc_row_offsets_u32.bin").write_bytes(b"")
                (cdir / "apc_edge_dst_u16.bin").write_bytes(b"")
                (cdir / "apc_edge_val_f32.bin").write_bytes(b"")

            gdca = view.gauss_dca_csr(msa_tier)
            has_gauss_dca = bool((flags & int(AuxPresenceFlags.HAS_GAUSS_DCA)) != 0 and gdca is not None)
            if has_gauss_dca and gdca is not None:
                ro_g = (gdca.row_offsets.astype(np.int64) - int(gdca.base_offset)).astype(np.uint32)
                (cdir / "gauss_dca_row_offsets_u32.bin").write_bytes(ro_g.tobytes())
                (cdir / "gauss_dca_edge_dst_u16.bin").write_bytes(gdca.edge_dst.astype(np.uint16).tobytes())
                (cdir / "gauss_dca_edge_frob_f16.bin").write_bytes(
                    np.asarray(gdca.edge_val_f16, dtype=np.float16).view(np.uint16).tobytes()
                )
            jpairs = view.gauss_dca_j_pairs
            (cdir / "gauss_dca_j_pairs.bin").write_bytes(
                jpairs.tobytes() if (jpairs is not None and len(jpairs) > 0) else b""
            )

            # PyTorch forward
            b_s3d = collate_struct3d_v2_batch([s3d_rec])
            b_evo = collate_evo_v5_batch([evo_rec])
            with torch.no_grad():
                o_s3d = s3d_pt(b_s3d, return_aux=False)
                o_evo = evo_pt(b_evo, return_aux=False, materialize_dense_j=True)
            h3_pt = o_s3d.h_i[0, :seq_len].numpy()
            j3_pt = o_s3d.J_ij[0, :seq_len].numpy()
            hmm3_pt = o_s3d.indel_hmm_logits[0, :seq_len].numpy()
            ins3_pt = o_s3d.ins_aa_logits[0, :seq_len].numpy()
            he_pt = o_evo.h_i[0, :seq_len].numpy()
            je_pt = o_evo.J_ij[0, :seq_len].numpy()
            hw_pt = o_evo.hopfield_w[0, :seq_len].numpy()
            hmme_pt = o_evo.indel_hmm_logits[0, :seq_len].numpy()
            inse_pt = o_evo.ins_aa_logits[0, :seq_len].numpy()

            # NumPy mmap PVVEP07 forward
            h3_np, j3_np, hmm3_np, ins3_np = numpy_infer_pvvep07_struct3d(
                mm,
                base_node_feat=s3d_rec.base_node_feat,
                coord_n_ca_c_o=s3d_rec.coord_n_ca_c_o,
                coord_mask=s3d_rec.coord_mask,
                torsion_pair_contig=s3d_rec.torsion_pair_contig,
                query_len=s3d_rec.query_len,
                nbr_idx=s3d_rec.nbr_idx,
                edge_mask=s3d_rec.edge_mask,
                has_3d_edge=s3d_rec.has_3d_edge,
                rev_edge_slot=s3d_rec.rev_edge_slot,
                same_chain=s3d_rec.same_chain,
            )
            he_np, je_np, hw_np, hg_np, hmme_np, inse_np = numpy_infer_pvvep07_evo(
                mm,
                node_feat=evo_rec.node_feat,
                nbr_idx=evo_rec.nbr_idx,
                edge_mask=evo_rec.edge_mask,
                rev_edge_slot=evo_rec.rev_edge_slot,
                apc_mi_val=evo_rec.apc_mi_val,
                gauss_dca_frob=evo_rec.gauss_dca_frob,
                is_local_seq=evo_rec.is_local_seq,
                gauss_dca_edge_stats=evo_rec.gauss_dca_edge_stats,
                gdca_u=evo_rec.gdca_u,
                gdca_v=evo_rec.gdca_v,
                gdca_k_fwd=evo_rec.gdca_k_fwd,
                gdca_k_rev=evo_rec.gdca_k_rev,
                gdca_j=evo_rec.gdca_j,
            )

            pt_vs_np_diffs["s3d_h"] = max(pt_vs_np_diffs["s3d_h"], float(np.max(np.abs(h3_pt - h3_np))))
            pt_vs_np_diffs["s3d_j"] = max(pt_vs_np_diffs["s3d_j"], float(np.max(np.abs(j3_pt - j3_np))))
            pt_vs_np_diffs["s3d_hmm"] = max(pt_vs_np_diffs["s3d_hmm"], float(np.max(np.abs(hmm3_pt - hmm3_np))))
            pt_vs_np_diffs["s3d_ins"] = max(pt_vs_np_diffs["s3d_ins"], float(np.max(np.abs(ins3_pt - ins3_np))))
            pt_vs_np_diffs["evo_h"] = max(pt_vs_np_diffs["evo_h"], float(np.max(np.abs(he_pt - he_np))))
            pt_vs_np_diffs["evo_j"] = max(pt_vs_np_diffs["evo_j"], float(np.max(np.abs(je_pt - je_np))))
            pt_vs_np_diffs["evo_hop_w"] = max(pt_vs_np_diffs["evo_hop_w"], float(np.max(np.abs(hw_pt - hw_np))))
            pt_vs_np_diffs["evo_hmm"] = max(pt_vs_np_diffs["evo_hmm"], float(np.max(np.abs(hmme_pt - hmme_np))))
            pt_vs_np_diffs["evo_ins"] = max(pt_vs_np_diffs["evo_ins"], float(np.max(np.abs(inse_pt - inse_np))))

            # Query-only S3D graph & single-mutant delta_e
            nq, eq, rq = quarantine_struct3d_query_edges_numpy(
                s3d_rec.nbr_idx,
                s3d_rec.edge_mask,
                s3d_rec.rev_edge_slot,
                s3d_rec.same_chain,
                s3d_rec.query_len,
                hdr.s3d_k_neighbors,
            )
            c3_np, de3_np = numpy_pvvep07_single_mutant_delta_e(h3_np, j3_np, nq, eq, aa_u8)
            sig3_unw = numpy_pvvep07_tower_rms_scale(c3_np, eps=hdr.rms_eps, min_scale=hdr.rms_min_scale)
            ce_np, dee_np = numpy_pvvep07_single_mutant_delta_e(
                he_np, je_np, evo_rec.nbr_idx, evo_rec.edge_mask, aa_u8, hopfield_w=hw_np, hopfield_gamma_eff=hg_np
            )
            sige_unw = numpy_pvvep07_tower_rms_scale(ce_np, eps=hdr.rms_eps, min_scale=hdr.rms_min_scale)

            # Also compute PyTorch direct single-mutant delta_e for 3-way Rust<->PyTorch<->NumPy check!
            c3_pt, de3_pt = numpy_pvvep07_single_mutant_delta_e(h3_pt, j3_pt, nq, eq, aa_u8)
            ce_pt_t, dee_pt_t, _ = compute_evo_v4_conditional_and_rms_padded(o_evo, b_evo)
            ce_pt = ce_pt_t[0, :seq_len].numpy()
            dee_pt = dee_pt_t[0, :seq_len].numpy()

            # Write tower reference binaries
            (cdir / "s3d_nbr_idx.bin").write_bytes(nq.astype(np.int32).tobytes())
            (cdir / "s3d_edge_mask.bin").write_bytes(eq.astype(np.uint8).tobytes())
            (cdir / "s3d_h_i.bin").write_bytes(h3_np.astype(np.float32).tobytes())
            (cdir / "s3d_J_ij.bin").write_bytes(j3_np.astype(np.float32).tobytes())
            (cdir / "s3d_indel_hmm.bin").write_bytes(hmm3_np.astype(np.float32).tobytes())
            (cdir / "s3d_ins_aa.bin").write_bytes(ins3_np.astype(np.float32).tobytes())
            (cdir / "s3d_single_de.bin").write_bytes(de3_np.astype(np.float32).tobytes())

            (cdir / "evo_nbr_idx.bin").write_bytes(evo_rec.nbr_idx.astype(np.int32).tobytes())
            (cdir / "evo_edge_mask.bin").write_bytes(evo_rec.edge_mask.astype(np.uint8).tobytes())
            (cdir / "evo_h_i.bin").write_bytes(he_np.astype(np.float32).tobytes())
            (cdir / "evo_J_ij.bin").write_bytes(je_np.astype(np.float32).tobytes())
            (cdir / "evo_hopfield_w.bin").write_bytes(hw_np.astype(np.float32).tobytes())
            (cdir / "evo_hopfield_gamma_eff.bin").write_bytes(hg_np.astype(np.float32).tobytes())
            (cdir / "evo_indel_hmm.bin").write_bytes(hmme_np.astype(np.float32).tobytes())
            (cdir / "evo_ins_aa.bin").write_bytes(inse_np.astype(np.float32).tobytes())
            (cdir / "evo_single_de.bin").write_bytes(dee_np.astype(np.float32).tobytes())

            # Hierarchical 3-pillar fusion: Dual (Vault), Standalone 3D-only, Standalone MSA-only
            valid_12 = (cm_u8 > 0) & np.all(np.isfinite(coords.reshape(seq_len, 12)), axis=-1)
            modality = int(rec["modality"])
            c3d = compute_pvvep07_afdb_packing_c3d_numpy(
                coords[:, 1, :],
                valid_12,
                modality=modality,
                plddt=cq if modality == 2 else None,
                fusion_afdb_pack_k=hdr.fusion_afdb_pack_k,
            )
            hmc_bool = has_msa_col > 0
            shell_cons = compute_evo_v4_shell_conservation_from_node_feat_numpy(evo_rec.node_feat)
            gap_frac = t_sc_f32[:, 2]

            sig3_w = numpy_pvvep07_tower_rms_scale(
                c3_np, site_weights=c3d, eps=hdr.rms_eps, min_scale=hdr.rms_min_scale
            )
            sige_w = numpy_pvvep07_tower_rms_scale(
                ce_np, site_weights=hmc_bool.astype(np.float32), eps=hdr.rms_eps, min_scale=hdr.rms_min_scale
            )
            fused_dual = numpy_pvvep07_fuse_towers(
                de_3d=de3_np,
                de_evo=dee_np,
                c_3d=c3d,
                coord_mask=valid_12,
                phys_ddg=phys_ddg_np,
                has_msa_col=hmc_bool,
                neff=tier_neff,
                gap_frac=gap_frac,
                prod_gemme_delta_e=prod_gemme,
                shell_cons=shell_cons,
                fusion_weight=hdr.fusion_weight,
                neff_ramp_k=hdr.neff_ramp_k,
                fusion_cons_lambda=hdr.fusion_cons_lambda,
                fusion_phys_ddg_alpha=hdr.fusion_phys_ddg_alpha,
                fusion_gemme_alpha_max=hdr.fusion_gemme_alpha_max,
                fusion_gemme_neff_mid=hdr.fusion_gemme_neff_mid,
                fusion_gemme_gap_power=hdr.fusion_gemme_gap_power,
                fusion_msa_ic_floor=hdr.fusion_msa_ic_floor,
                rms_eps=hdr.rms_eps,
                rms_min_scale=hdr.rms_min_scale,
                sigma_3d=sig3_w,
                sigma_evo=sige_w,
            )
            fused_dual_pt = numpy_pvvep07_fuse_towers(
                de_3d=de3_pt,
                de_evo=dee_pt,
                c_3d=c3d,
                coord_mask=valid_12,
                phys_ddg=phys_ddg_np,
                has_msa_col=hmc_bool,
                neff=tier_neff,
                gap_frac=gap_frac,
                prod_gemme_delta_e=prod_gemme,
                shell_cons=shell_cons,
                fusion_weight=hdr.fusion_weight,
                neff_ramp_k=hdr.neff_ramp_k,
                fusion_cons_lambda=hdr.fusion_cons_lambda,
                fusion_phys_ddg_alpha=hdr.fusion_phys_ddg_alpha,
                fusion_gemme_alpha_max=hdr.fusion_gemme_alpha_max,
                fusion_gemme_neff_mid=hdr.fusion_gemme_neff_mid,
                fusion_gemme_gap_power=hdr.fusion_gemme_gap_power,
                fusion_msa_ic_floor=hdr.fusion_msa_ic_floor,
                rms_eps=hdr.rms_eps,
                rms_min_scale=hdr.rms_min_scale,
                sigma_3d=numpy_pvvep07_tower_rms_scale(
                    c3_pt, site_weights=c3d, eps=hdr.rms_eps, min_scale=hdr.rms_min_scale
                ),
                sigma_evo=numpy_pvvep07_tower_rms_scale(
                    ce_pt, site_weights=hmc_bool.astype(np.float32), eps=hdr.rms_eps, min_scale=hdr.rms_min_scale
                ),
            )
            pt_vs_np_diffs["fused_single_de"] = max(
                pt_vs_np_diffs["fused_single_de"],
                float(np.max(np.abs(fused_dual["fused_single_de"] - fused_dual_pt["fused_single_de"]))),
            )

            fused_3d = numpy_pvvep07_fuse_towers(
                de_3d=de3_np,
                de_evo=None,
                c_3d=c3d,
                coord_mask=valid_12,
                phys_ddg=phys_ddg_np,
                fusion_weight=hdr.fusion_weight,
                neff_ramp_k=hdr.neff_ramp_k,
                fusion_cons_lambda=hdr.fusion_cons_lambda,
                fusion_phys_ddg_alpha=hdr.fusion_phys_ddg_alpha,
                rms_eps=hdr.rms_eps,
                rms_min_scale=hdr.rms_min_scale,
                sigma_3d=sig3_w,
            )
            fused_msa = numpy_pvvep07_fuse_towers(
                de_3d=None,
                de_evo=dee_np,
                has_msa_col=hmc_bool,
                neff=tier_neff,
                gap_frac=gap_frac,
                prod_gemme_delta_e=prod_gemme,
                shell_cons=shell_cons,
                fusion_weight=hdr.fusion_weight,
                neff_ramp_k=hdr.neff_ramp_k,
                fusion_cons_lambda=hdr.fusion_cons_lambda,
                fusion_gemme_alpha_max=hdr.fusion_gemme_alpha_max,
                fusion_gemme_neff_mid=hdr.fusion_gemme_neff_mid,
                fusion_gemme_gap_power=hdr.fusion_gemme_gap_power,
                fusion_msa_ic_floor=hdr.fusion_msa_ic_floor,
                rms_eps=hdr.rms_eps,
                rms_min_scale=hdr.rms_min_scale,
                sigma_evo=sige_w,
            )

            (cdir / "fused_single_de.bin").write_bytes(fused_dual["fused_single_de"].astype(np.float32).tobytes())
            (cdir / "pt_fused_single_de.bin").write_bytes(fused_dual_pt["fused_single_de"].astype(np.float32).tobytes())
            (cdir / "fused_w3d.bin").write_bytes(fused_dual["alpha_3d"].astype(np.float32).tobytes())
            (cdir / "fused_wevo.bin").write_bytes(fused_dual["beta_evo"].astype(np.float32).tobytes())

            # Multi-mutant D2..D5+ suite across Vault Dual + Standalone 3D-only + Standalone MSA-only
            mut_d2 = [(2, (int(aa_u8[2]) + 1) % 20), (8, (int(aa_u8[8]) + 3) % 20)]
            mut_d3 = mut_d2 + [(12, (int(aa_u8[12]) + 5) % 20)]
            mut_d4 = mut_d3 + [(16, (int(aa_u8[16]) + 7) % 20)]
            mut_d5 = mut_d4 + [(20, (int(aa_u8[20]) + 11) % 20)]

            def _score_mm(
                fd: dict[str, Any],
                muts: list[tuple[int, int]],
                *,
                has_s3d: bool,
                has_evo: bool,
            ) -> float:
                return numpy_fuse_pvvep07_multi_mutant(
                    fused_single_de=fd["fused_single_de"],
                    wt_aa=aa_u8,
                    mutations=muts,
                    alpha_3d=fd["alpha_3d"],
                    beta_evo=fd["beta_evo"],
                    s3d_potts=(j3_np, nq, eq, float(fd["sigma_3d"])) if has_s3d else None,
                    evo_potts=(
                        je_np,
                        evo_rec.nbr_idx,
                        evo_rec.edge_mask,
                        float(fd["sigma_evo"]),
                        hw_np,
                        hg_np,
                    )
                    if has_evo
                    else None,
                    pillar_3d_nn_scale=fd["pillar_3d_nn_scale"] if has_s3d else None,
                    pillar_evo_nn_scale=fd["pillar_evo_nn_scale"] if has_evo else None,
                )

            fused_multi_de = _score_mm(fused_dual, mut_d3, has_s3d=True, has_evo=True)
            multi_mutant_cases = [
                {"name": "d2_dual", "regime": "dual", "mutations": mut_d2, "score": _score_mm(fused_dual, mut_d2, has_s3d=True, has_evo=True)},
                {"name": "d3_dual", "regime": "dual", "mutations": mut_d3, "score": fused_multi_de},
                {"name": "d4_dual", "regime": "dual", "mutations": mut_d4, "score": _score_mm(fused_dual, mut_d4, has_s3d=True, has_evo=True)},
                {"name": "d5_dual", "regime": "dual", "mutations": mut_d5, "score": _score_mm(fused_dual, mut_d5, has_s3d=True, has_evo=True)},
                {"name": "d3_3d_only", "regime": "3d_only", "mutations": mut_d3, "score": _score_mm(fused_3d, mut_d3, has_s3d=True, has_evo=False)},
                {"name": "d5_msa_only", "regime": "msa_only", "mutations": mut_d5, "score": _score_mm(fused_msa, mut_d5, has_s3d=False, has_evo=True)},
            ]

            # Indel suite: 1-del, 3-del, 1-ins, 2-ins, delins, equal-length replacement
            edits = [
                ("del_1_core", _mutate_seq_str(wt_seq, "del", 4, 1)),
                ("del_3_mid", _mutate_seq_str(wt_seq, "del", 9, 3)),
                ("ins_1_mid", _mutate_seq_str(wt_seq, "ins", 7, ins_str="G")),
                ("ins_2_mid", _mutate_seq_str(wt_seq, "ins", 13, ins_str="AC")),
                ("delins_3_to_1", _mutate_seq_str(wt_seq, "delins", 15, 3, "W")),
                ("eq_repl_2", _mutate_seq_str(wt_seq, "delins", 5, 2, "AG")),
            ]

            aa_to_idx = {ch: idx for idx, ch in enumerate(AA_ALPHABET)}

            def _minimal_diff(mut_seq_str: str) -> tuple[int, int, np.ndarray]:
                l_wt = len(wt_seq)
                l_mut = len(mut_seq_str)
                min_l = min(l_wt, l_mut)
                pref = 0
                while pref < min_l and wt_seq[pref].upper() == mut_seq_str[pref].upper():
                    pref += 1
                max_suf = min(l_wt - pref, l_mut - pref)
                suf = 0
                while suf < max_suf and wt_seq[l_wt - 1 - suf].upper() == mut_seq_str[l_mut - 1 - suf].upper():
                    suf += 1
                ds0 = min(pref, l_wt)
                de0 = min(max(l_wt - suf, ds0), l_wt)
                ins_end = max(l_mut - suf, pref)
                ins_str = mut_seq_str[pref:ins_end]
                ins_arr = np.array([aa_to_idx[c.upper()] for c in ins_str], dtype=np.int64)
                return ds0, de0, ins_arr

            def _make_s3d_tower(fd: dict[str, Any]) -> dict[str, Any]:
                return {
                    "h_i": h3_np,
                    "cond_logits": c3_np,
                    "j_ij": j3_np,
                    "nbr_idx": nq,
                    "edge_mask": eq,
                    "indel_hmm_logits": hmm3_np,
                    "ins_aa_logits": ins3_np,
                    "sigma": float(fd["sigma_3d"]),
                    "pillar_nn_scale": fd["pillar_3d_nn_scale"],
                }

            def _make_evo_tower(fd: dict[str, Any]) -> dict[str, Any]:
                return {
                    "h_i": he_np,
                    "cond_logits": ce_np,
                    "j_ij": je_np,
                    "nbr_idx": evo_rec.nbr_idx,
                    "edge_mask": evo_rec.edge_mask,
                    "hopfield_w": hw_np,
                    "hopfield_gamma_eff": hg_np,
                    "indel_hmm_logits": hmme_np,
                    "ins_aa_logits": inse_np,
                    "sigma": float(fd["sigma_evo"]),
                    "pillar_nn_scale": fd["pillar_evo_nn_scale"],
                }

            def _score_umdi(fd: dict[str, Any], mut_seq_str: str, *, has_s3d: bool, has_evo: bool) -> float:
                ds0, de0, ins_arr = _minimal_diff(mut_seq_str)
                return score_pvvep07_fused_indel_edit_unified_mdi_numpy(
                    wt_aa=aa_u8,
                    del_start=ds0,
                    del_end=de0,
                    ins_aa=ins_arr,
                    fused_single_de=fd["fused_single_de"],
                    alpha_3d=fd["alpha_3d"],
                    beta_evo=fd["beta_evo"],
                    s3d_tower=_make_s3d_tower(fd) if has_s3d else None,
                    evo_tower=_make_evo_tower(fd) if has_evo else None,
                    pillar_3d_nn_scale=fd["pillar_3d_nn_scale"] if has_s3d else None,
                    pillar_evo_nn_scale=fd["pillar_evo_nn_scale"] if has_evo else None,
                    s3d_potts_temp=hdr.s3d_potts_temp,
                    evo_potts_temp=hdr.evo_potts_temp,
                    indel_reg_beta=hdr.indel_reg_beta,
                    indel_reg_half_win=hdr.indel_reg_half_win,
                    rms_min_scale=hdr.rms_min_scale,
                )

            def _score_default(fd: dict[str, Any], mut_seq_str: str) -> float:
                if hdr.default_indel_mode == PVVEP07_INDEL_MODE_UNIFIED_MDI:
                    return _score_umdi(fd, mut_seq_str, has_s3d=True, has_evo=True)
                ds0, de0, ins_arr = _minimal_diff(mut_seq_str)
                return score_pvvep07_fused_indel_edit_s2_numpy(
                    wt_aa=aa_u8,
                    del_start=ds0,
                    del_end=de0,
                    ins_aa=ins_arr,
                    fused_single_de=fd["fused_single_de"],
                    alpha_3d=fd["alpha_3d"],
                    beta_evo=fd["beta_evo"],
                    s3d_tower=_make_s3d_tower(fd),
                    evo_tower=_make_evo_tower(fd),
                    pillar_3d_nn_scale=fd["pillar_3d_nn_scale"],
                    pillar_evo_nn_scale=fd["pillar_evo_nn_scale"],
                    indel_reg_beta=hdr.indel_reg_beta,
                    indel_reg_half_win=hdr.indel_reg_half_win,
                    rms_min_scale=hdr.rms_min_scale,
                )

            indel_cases = [{"name": n, "mut_seq": ms, "score": _score_default(fused_dual, ms)} for n, ms in edits]
            umdi_cases = [
                {"name": n, "mut_seq": ms, "score": _score_umdi(fused_dual, ms, has_s3d=True, has_evo=True)}
                for n, ms in edits
            ]
            standalone_3d_cases = [
                {"name": n, "mut_seq": ms, "score": _score_umdi(fused_3d, ms, has_s3d=True, has_evo=False)}
                for n, ms in edits
            ]
            standalone_msa_cases = [
                {"name": n, "mut_seq": ms, "score": _score_umdi(fused_msa, ms, has_s3d=False, has_evo=True)}
                for n, ms in edits
            ]

            cases_meta.append(
                {
                    "name": case_name,
                    "seq_len": seq_len,
                    "modality": modality,
                    "resolution_hundredths": int(rec["resolution_hundredths"]),
                    "tier_neff": tier_neff,
                    "has_gauss_dca": has_gauss_dca,
                    "shell_log1p_neff": shell_log1p_neff,
                    "shell_present": shell_present,
                    "s3d_sigma": float(sig3_unw),
                    "evo_sigma": float(sige_unw),
                    "multi_mutations": mut_d3,
                    "fused_multi_de": float(fused_multi_de),
                    "multi_mutant_cases": multi_mutant_cases,
                    "indel_cases": indel_cases,
                    "unified_mdi_indel_cases": umdi_cases,
                    "standalone_3d_unified_mdi_cases": standalone_3d_cases,
                    "standalone_msa_unified_mdi_cases": standalone_msa_cases,
                }
            )

    (out_dir / "meta.json").write_text(json.dumps({"cases": cases_meta}, indent=2), encoding="utf-8")
    return {"num_cases": len(cases_meta), "pt_vs_np_diffs": pt_vs_np_diffs}


class TestPvvep07PreGpuSmokeAndParity(unittest.TestCase):
    def test_1epoch_smoke_train_fold_override_export_and_pytorch_vs_numpy_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shard_dir = root / "shards"
            specs = [
                ("SMK001", 32, 0, 256.0),
                ("SMK002", 36, 0, 320.0),
                ("SMK003", 30, 0, 192.0),
                ("SMK004", 34, 1, 280.0),
                ("SMK005", 28, 0, 224.0),
                ("SMK006", 32, 1, 256.0),
            ]
            _write_synthetic_pvvshd04_corpus(shard_dir, specs=specs, seed=70701)
            fold_override_p = _build_fold_override_v2_for_corpus(shard_dir, out_path=root / "fold_override_v2.json")

            # 1. Deterministic 1-epoch smoke train (--disable-all-aux, --fold-override) for Struct3dTowerV3
            s3d_cfg = Struct3dTowerV3Config.for_hidden_dim(
                hidden_dim=64, num_layers=2, k_neighbors=16, partner_k_neighbors=4, max_partner_nodes=8, dropout=0.0
            )
            s3d_lw = replace(
                V2LossWeights.for_tower(IndependentTowerKind.STRUCT_3D),
                w_indel_hmm=1.0,
                w_ins_aa=0.5,
                w_unified_indel=0.25,
                w_aux_interface=0.0,
                w_aux_func_sites=0.0,
                w_aux_dynamics=0.0,
                w_aux_pvtopo=0.0,
                w_aux_phylo_rate=0.0,
                w_aux_burial_hse=0.0,
                w_aux_dssp_ss=0.0,
                w_aux_gnm_dynamics=0.0,
                w_aux_phys_ddg=0.0,
            )
            s3d_tcfg = V2TrainConfig(
                tower_kind=IndependentTowerKind.STRUCT_3D,
                val_fold=1,
                epochs=1,
                lr=1.0e-3,
                lr_min=2.0e-5,
                warmup_steps=0,
                eval_every=1,
                dev_eval_epochs=(),
                amp="none",
                num_workers=0,
                seed=7071,
                batch=TokenBatchConfig(max_tokens=1024, max_batch_size=4, eval_max_tokens=1024),
                dropout_cfg=ModalityDropoutConfig(),
                loss_weights=s3d_lw,
                fold_override=str(fold_override_p),
            )
            s3d_out = root / "s3d_out"
            s3d_res = train_v2_model(
                shards_dir=shard_dir,
                out_dir=s3d_out,
                model_cfg=s3d_cfg,
                train_cfg=s3d_tcfg,
                device=torch.device("cpu"),
            )
            self.assertEqual(s3d_res["epochs_completed"], 1)
            s3d_ckpt_loaded = torch.load(s3d_out / "best.pt", map_location="cpu", weights_only=False)
            s3d_fo_sha = s3d_ckpt_loaded.get("fold_override_sha256")
            self.assertIsNotNone(s3d_fo_sha)

            # 2. Deterministic 1-epoch smoke train (--disable-all-aux, --fold-override) for EvoTowerV5
            evo_cfg = EvoTowerV5Config.for_hidden_dim(
                hidden_dim=64,
                num_layers=2,
                k_neighbors=24,
                j_low_rank=16,
                hopfield_rank=8,
                use_gauss_dca_skip=False,
                use_priv3d_aux=False,
                dropout=0.0,
            )
            evo_lw = replace(
                V2LossWeights.for_tower(IndependentTowerKind.EVO_V5),
                w_indel_hmm=1.0,
                w_ins_aa=0.5,
                w_unified_indel=0.25,
                w_aux_interface=0.0,
                w_aux_func_sites=0.0,
                w_aux_dynamics=0.0,
                w_aux_pvtopo=0.0,
                w_aux_phylo_rate=0.0,
                w_aux_burial_hse=0.0,
                w_aux_dssp_ss=0.0,
                w_aux_gnm_dynamics=0.0,
                w_aux_phys_ddg=0.0,
            )
            evo_tcfg = V2TrainConfig(
                tower_kind=IndependentTowerKind.EVO_V5,
                val_fold=1,
                epochs=1,
                lr=1.0e-3,
                lr_min=2.0e-5,
                warmup_steps=0,
                eval_every=1,
                dev_eval_epochs=(),
                amp="none",
                num_workers=0,
                seed=7072,
                batch=TokenBatchConfig(max_tokens=1024, max_batch_size=4, eval_max_tokens=1024),
                dropout_cfg=ModalityDropoutConfig(),
                loss_weights=evo_lw,
                pack_tokens=True,
                pack_pad_multiple=64,
                fold_override=str(fold_override_p),
            )
            evo_out = root / "evo_out"
            evo_res = train_v2_model(
                shards_dir=shard_dir,
                out_dir=evo_out,
                model_cfg=evo_cfg,
                train_cfg=evo_tcfg,
                device=torch.device("cpu"),
            )
            self.assertEqual(evo_res["epochs_completed"], 1)
            evo_ckpt_loaded = torch.load(evo_out / "best.pt", map_location="cpu", weights_only=False)
            self.assertEqual(evo_ckpt_loaded.get("fold_override_sha256"), s3d_fo_sha)

            # 3. Export PVVEP07 with UnifiedMdi + non-zero 3-pillar fusion weights (exercises Wave 1 pillar_nn_scale)
            pvvep_p = root / "smoke_pvvep07.pvvep"
            meta = export_pvvep07_binary(
                struct3d_checkpoints=[s3d_out / "best.pt"],
                evo_checkpoints=[evo_out / "best.pt"],
                out_path=pvvep_p,
                default_indel_mode="unified_mdi",
                fusion_phys_ddg_alpha=0.20,
                fusion_gemme_alpha_max=0.30,
                fusion_gemme_neff_mid=32.0,
                fusion_afdb_pack_k=4.0,
                fusion_msa_ic_floor=0.25,
                parity_tol=1.0e-5,
            )
            self.assertEqual(meta["format"], "PVVEP07")
            self.assertEqual(meta["version"], PVVEP07_VERSION)
            self.assertEqual(meta["default_indel_mode"], PVVEP07_INDEL_MODE_UNIFIED_MDI)
            self.assertEqual(meta["evo_edge_in_dim"], 75)
            self.assertEqual(meta["evo_j_low_rank"], 16)

            # 4. Dump golden parity fixture & assert PyTorch<->NumPy < 1e-5 across every tensor
            ref_dir = root / "golden_ref"
            rep = dump_pvvep07_golden_parity_fixture(
                pvvep_path=pvvep_p,
                s3d_ckpt_path=s3d_out / "best.pt",
                evo_ckpt_path=evo_out / "best.pt",
                shards_dir=shard_dir,
                out_dir=ref_dir,
                max_cases=2,
            )
            self.assertEqual(rep["num_cases"], 2)
            for k_name, diff in rep["pt_vs_np_diffs"].items():
                self.assertLess(diff, 1.0e-5, f"PyTorch<->NumPy {k_name} diff={diff:.3e} >= 1e-5")

            # 5. Verify 3-way simplex & zero positive insertion reward when p_MI < p_MM on exported model
            with MmapPvvep07Model(pvvep_p, verify_checksums=True) as mm:
                hb_w = mm.s3d_members[0].tensors["indel_hb_weights"]
                self.assertEqual(hb_w.shape, (2,))
                self.assertTrue(bool(np.all(np.isfinite(hb_w)) and np.all(hb_w >= 0.0)))

            # Verify zero positive insertion reward when z_MI < 0 (p_MI < p_MM) & uniform ins_aa
            hmm_neg = np.array([[-1.0, -0.5, -0.8, -0.5]] * 12, dtype=np.float32)
            ins_unif = np.zeros((12, NUM_AA_CHANNELS), dtype=np.float32)
            s_ins = score_tower_insertion_span_unified_mdi_numpy(
                hmm_neg, ins_unif, np.ones(12, dtype=np.float32), 2.5, 5, [0, 3]
            )
            self.assertLess(s_ins, 0.0)
            lp_mm, lp_md, lp_mi, _, _, _, _ = indel_transition_simplex_numpy(
                np.array([-1.0, -0.5, -0.8, -0.5], dtype=np.float64)
            )
            self.assertAlmostEqual(
                math.exp(float(lp_mm)) + math.exp(float(lp_md)) + math.exp(float(lp_mi)),
                1.0,
                places=12,
            )

            # 6. Verify fail-closed reserved header bytes [360..512) and evo_reserved_f32 [288..292)
            raw_hdr = bytearray(pvvep_p.read_bytes()[:PVVEP07_HEADER_BYTES])
            self.assertEqual(bytes(raw_hdr[:8]), PVVEP07_MAGIC)
            for off in (360, 420, PVVEP07_HEADER_BYTES - 1):
                bad = bytearray(raw_hdr)
                bad[off] ^= 0x01
                hc = crc32c(bytes(bad[:68]) + bytes(bad[72:]))
                struct.pack_into("<I", bad, 68, hc)
                with self.assertRaises(ValueError):
                    Pvvep07Header.unpack_and_validate(bytes(bad))
            bad_f32 = bytearray(raw_hdr)
            struct.pack_into("<f", bad_f32, 288, 1.0)
            hc = crc32c(bytes(bad_f32[:68]) + bytes(bad_f32[72:]))
            struct.pack_into("<I", bad_f32, 68, hc)
            with self.assertRaises(ValueError):
                Pvvep07Header.unpack_and_validate(bytes(bad_f32))


if __name__ == "__main__":
    unittest.main()
