# SPDX-License-Identifier: AGPL-3.0-or-later
"""Dedicated single-tower GPU/CPU trainer for `PVVEP02` Independent Dual-Tower Potts GNN
(`--train-tower struct3d | evo`) over 33-section `PVVSHD02` shards.

Implements:
- Hard-coded single-thread BLAS/OMP pinning at startup AND inside DataLoader `worker_init_fn`
- Strict `PVVSHD02` (`format_version == 2`) fail-closed validation at startup
- Self-contained partner-aware `V2SampleIndexMeta` / `V2TokenBudgetBatchSampler` enforcing
  `B * (L_q + P)_max <= max_tokens` unconditionally without modifying `features.py`
- `--smoke-step` worst-case padded-batch VRAM & finite-grad pre-flight (`< max_smoke_vram_gib`)
- Startup preload of `--dev-dir` (`pvvshd02` 102-protein panel) before Epoch 1
- Tower-specific anti-copy `V2SelectMetric` (`struct3d_wt_nll` / `evo_masked_composite` / `evo_homolog_nll`)
- Epoch-end persistence ordering: validation -> atomic `last.pt`/`best.pt` -> failure-isolated
  diagnostic on-GPU `vep_disjoint_dev` at `--dev-eval-epochs` -> atomic `metrics.jsonl` & HF sync
- Graceful `SIGTERM` epoch-end checkpoint + HF flush recovery & config-verified `--resume`
- Authoritative post-training `eval_best.json` finalization from `best.pt` EMA weights
"""

from __future__ import annotations

import os

_BLAS_SINGLE_THREAD_ENV_KEYS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def _pin_single_thread_blas_env() -> None:
    """Unconditionally pins BLAS/OpenMP thread env vars to 1 prior to library init / forkserver."""
    for _blas_env_key in _BLAS_SINGLE_THREAD_ENV_KEYS:
        os.environ[_blas_env_key] = "1"


# Pin BLAS/OpenMP threads BEFORE importing NumPy/PyTorch or priming forkserver workers.
_pin_single_thread_blas_env()

import argparse
import contextlib
import csv
from dataclasses import asdict, dataclass, field, replace
import gzip
import json
import math
from pathlib import Path
import shutil
import signal
import sys
import threading
import time
from typing import Any, Iterator

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .constants import (
    AA_ALPHABET,
    AuxPresenceFlags,
    MAX_PARTNER_RESIDUES,
    MsaDepthTier,
    MsaSupervisionPolicy,
    NUM_AA_CHANNELS,
    NUM_CV_FOLDS,
    NUM_INDEL_HMM_CHANNELS,
    PVVEP02_DEFAULT_EVO_CTMC_K,
    PVVEP02_DEFAULT_GEMME_SKIP_HIDDEN,
    PVVEP02_DEFAULT_GEMME_SKIP_MAX_SCALE,
    PVVEP02_DEFAULT_JS_SHRINK_K,
    PVVEP02_DEFAULT_PSSM_BLOSUM_K,
    PVVEP07_DEFAULT_J_LOW_RANK,
    PVVEP07_DEFAULT_RMS_MIN_SCALE,
    PVVEP07_EVO_DEFAULT_K_NEIGHBORS,
    PVVEP07_EVO_DEFAULT_NUM_LAYERS,
    PVVEP07_UNIFIED_MDI_PROB_EPS,
    PVVEP07_UNIFIED_MDI_TARGET_DEEP_EPS,
    PVVEP07_UNIFIED_MDI_TARGET_HMM_EPS,
    PVVSHD_V2_VERSION,
    PVVSHD_V3_VERSION,
    PVVSHD_V4_VERSION,
    ResidueAuxBits,
)
from .dataset import PvvshdCorpus, PvvshdShard
from .fold_override import (
    FoldOverrideMap,
    load_fold_override,
    validate_fold_override_sha256_match,
)
from .indel_math import (
    compute_indel_hmm_simplex_loss_torch,
    compute_unified_mdi_1site_indel_loss_torch,
    eval_pvvep08_sqrtw_mm_epistasis_raw_nats_numpy,
)
from .eval_disjoint_dev import (
    DisjointDevDataset,
    S669_HIGH_NEFF_THRESHOLD,
    _evaluate_clinvar_slice,
    _evaluate_s669_slice,
    load_disjoint_dev_dataset,
)
from .evaluate import (
    MASKED_MSA_PROBE_PROB,
    MASKED_MSA_PROBE_SEED,
    shutdown_dataloader_workers,
)
from .features import (
    EpochSampleIndex,
    LazyWorkerShardCache,
    ModalityDropoutConfig,
    StratumWeightsConfig,
    TokenBatchConfig,
    make_sample_rng,
)
from .evo_v5 import (
    EVO_V5_MODEL_ARCH,
    EvoTowerV5,
    EvoTowerV5Config,
    EvoV5SampleRecord,
    build_evo_v5_sample_numpy,
    collate_evo_v5_batch,
    collate_evo_v5_packed,
)
from .pvvep08 import (
    EvoTowerV6,
    EvoTowerV6Config,
    EvoV6SampleRecord,
    Struct3dTowerV4,
    Struct3dTowerV4Config,
    build_evo_v6_sample_numpy,
    collate_evo_v6_batch,
    collate_evo_v6_packed,
)
from .model import potts_conditional_logits
from .model_v2 import (
    EVO_V2_MODEL_ARCH,
    EVO_V4_MODEL_ARCH,
    EvoTowerV2,
    EvoTowerV2Config,
    EvoTowerV4,
    EvoTowerV4Config,
    EvoV2SampleRecord,
    EvoV4SampleRecord,
    IndependentTowerKind,
    STRUCT3D_V2_MODEL_ARCH,
    STRUCT3D_V3_MODEL_ARCH,
    Struct3dTowerV2,
    Struct3dTowerV2Config,
    Struct3dTowerV3,
    Struct3dTowerV3Config,
    Struct3dV2SampleRecord,
    TOWER_KIND_CHOICES,
    V2_LOSS_TERM_KEYS,
    V2_SELECT_METRIC_CHOICES,
    V2LossWeights,
    V2SelectMetric,
    _compute_same_protein_right_idx_padded,
    build_evo_v2_sample_numpy,
    build_evo_v4_sample_numpy,
    build_struct3d_v2_sample_numpy,
    clean_v2_state_dict,
    collate_evo_v2_batch,
    collate_evo_v4_batch,
    collate_evo_v4_packed,
    collate_struct3d_v2_batch,
    compute_evo_v4_conditional_and_rms_padded,
    compute_evo_v4_losses,
    compute_tower_rms_scale,
    compute_v2_tower_losses,
    count_v2_parameters,
    default_select_metric_for_tower,
    hopfield_conditional_logits_padded,
    quarantine_struct3d_query_edges,
    score_evo_v2_samples_with_rms,
    score_evo_v4_samples_with_rms,
    score_struct3d_v2_samples_with_rms,
    validate_select_metric_for_tower,
)
from .train import (
    ModelEma,
    SingleFlightHfSyncer,
    _atomic_write_bytes,
    _fsync_parent_dir,
    atomic_save_checkpoint,
    atomic_write_metrics_jsonl,
    build_cosine_scheduler,
    build_optimizer,
    canonical_state_dict,
    capture_rng_state,
    load_optimizer_state_dict_compat,
    load_validated_metrics_jsonl,
    prime_forkserver,
    restore_rng_state,
    seed_everything,
    sweep_orphan_temps,
    unwrap_model,
)

_KL_EPS: float = 1.0e-7
_LOG_UNIF_20_F32: float = -math.log(float(NUM_AA_CHANNELS))
_BACKBONE_MODULE_PREFIXES: tuple[str, ...] = (
    "node_proj",
    "node_ln",
    "edge_proj",
    "edge_ln",
    "layers",
    "out_node_ln",
    "out_edge_ln",
)
_WARM_START_BACKBONE_LR_SCALE: float = 0.1
DEFAULT_DEV_EVAL_EPOCHS: tuple[int, ...] = (10, 25, 50, 100)
DEFAULT_MAX_SMOKE_VRAM_GIB: float = 34.0


def is_v2_backbone_param_name(name: str) -> bool:
    """Returns True iff parameter `name` belongs to the GNN backbone (projections/layers/norms), False for heads/skips/aux."""
    clean = name[len("_orig_mod."):] if name.startswith("_orig_mod.") else name
    return clean.split(".", 1)[0] in _BACKBONE_MODULE_PREFIXES


def _is_v2_aux_state_key(key: str) -> bool:
    clean = key[len("_orig_mod."):] if key.startswith("_orig_mod.") else key
    return clean.startswith("aux_") or clean.startswith("head_aux_")


# ---------------------------------------------------------------------------
# Picklable DataLoader Worker BLAS/OMP Single-Thread Initializer
# ---------------------------------------------------------------------------


def v2_dataloader_worker_init(_worker_id: int) -> None:
    """Pins BLAS/OpenMP/PyTorch intra-op threads to 1 inside every DataLoader worker."""
    _pin_single_thread_blas_env()
    torch.set_num_threads(1)


# ---------------------------------------------------------------------------
# Self-Contained Partner-Aware PVVSHD02 Metadata Scanner & Token-Budget Sampler
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class V2SampleIndexMeta:
    """Picklable per-record metadata including `partner_count` read directly from `PVVSHD02`."""

    shard_idx: int
    record_idx: int
    seq_len: int
    partner_count: int
    stratum: int
    fold_id: int
    has_3d: bool
    has_msa: bool


def scan_v2_corpus_metadata(
    shard_dir: str | Path,
    *,
    tower_kind: IndependentTowerKind,
    folds: set[int] | None = None,
    max_samples: int | None = None,
    max_partner_nodes: int = MAX_PARTNER_RESIDUES,
    verify_checksums: bool = False,
    fold_override: FoldOverrideMap | str | Path | None = None,
) -> tuple[tuple[str, ...], list[V2SampleIndexMeta]]:
    """Reads `PVVSHD02`/`PVVSHD03`/`PVVSHD04` record headers in a single pass, failing closed on `PVVSHD01` shards.

    When `fold_override` is supplied, validates exact corpus shard coverage, record counts, and
    per-shard `seq_hash64` SHA-256 digests fail-closed BEFORE sampling any record (never silently
    falling back to embedded shard `fold_id`).
    """
    root = Path(shard_dir)
    manifest_path = root / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    allowed_versions = (PVVSHD_V2_VERSION, PVVSHD_V3_VERSION, PVVSHD_V4_VERSION)
    if manifest.get("format_version") is not None and int(manifest["format_version"]) not in allowed_versions:
        raise ValueError(
            f"train_v2 requires PVVSHD02/03/04 (format_version in {allowed_versions}), "
            f"got manifest format_version={manifest.get('format_version')} in {manifest_path}"
        )
    shard_files = tuple(str(entry["filename"]) for entry in manifest["shards"])
    resolved_override_folds: dict[str, list[int]] | None = None
    if fold_override is not None:
        override_map = (
            fold_override
            if isinstance(fold_override, FoldOverrideMap)
            else load_fold_override(fold_override, expected_num_folds=None)
        )
        resolved_override_folds = override_map.validate_corpus_complete(
            root,
            shard_files,
            manifest_bytes=manifest_bytes,
            verify_checksums=verify_checksums,
        )
    metas: list[V2SampleIndexMeta] = []

    for s_idx, fname in enumerate(shard_files):
        with PvvshdShard(root / fname, verify_checksums=verify_checksums) as shard:
            if shard.format_version not in allowed_versions:
                raise ValueError(
                    f"train_v2 requires PVVSHD02/03/04 (format_version in {allowed_versions}), "
                    f"got format_version={shard.format_version} in shard {fname!r}"
                )
            n_rec = len(shard)
            if resolved_override_folds is not None:
                fold_list = resolved_override_folds[fname]
            else:
                fold_list = shard.records["fold_id"].tolist()
            len_list = shard.records["seq_len"].tolist()
            partner_list = shard.records["partner_count"].tolist()
            stratum_list = shard.records["stratum"].tolist()
            flags_list = shard.records["aux_flags"].tolist()

        for r_idx in range(n_rec):
            f_val = int(fold_list[r_idx])
            if folds is not None and f_val not in folds:
                continue
            fl = int(flags_list[r_idx])
            has_3d = (fl & int(AuxPresenceFlags.HAS_3D_COORDS)) != 0
            has_msa = (fl & int(AuxPresenceFlags.HAS_MSA)) != 0
            if tower_kind is IndependentTowerKind.STRUCT_3D and not has_3d:
                continue
            if tower_kind.is_evo and not has_msa:
                continue
            p_cnt = min(int(partner_list[r_idx]), int(max_partner_nodes))
            metas.append(
                V2SampleIndexMeta(
                    shard_idx=s_idx,
                    record_idx=r_idx,
                    seq_len=int(len_list[r_idx]),
                    partner_count=p_cnt,
                    stratum=int(stratum_list[r_idx]),
                    fold_id=f_val,
                    has_3d=has_3d,
                    has_msa=has_msa,
                )
            )
            if max_samples is not None and len(metas) >= max_samples:
                return shard_files, metas
    return shard_files, metas


class V2TokenBudgetBatchSampler:
    """Partner-aware dynamic batch sampler strictly enforcing `B * (L_q + P)_max <= max_tokens`."""

    def __init__(
        self,
        metas: list[V2SampleIndexMeta],
        *,
        tower_kind: IndependentTowerKind,
        max_tokens: int,
        max_batch_size: int = 32,
        max_effective_len: int | None = None,
        max_partner_nodes: int = MAX_PARTNER_RESIDUES,
        stratum_weights: StratumWeightsConfig | None = None,
        shuffle: bool = True,
        seed: int = 42,
        bucket_jitter: float = 0.05,
        include_epoch: bool = False,
        pack_mode: bool = False,
    ) -> None:
        self.metas = metas
        self.tower_kind = tower_kind
        self.max_tokens = int(max_tokens)
        self.max_batch_size = int(max_batch_size)
        self.max_effective_len = max_effective_len
        self.max_partner_nodes = int(max_partner_nodes)
        self.stratum_weights = stratum_weights
        self.shuffle = shuffle
        self.seed = int(seed)
        self.bucket_jitter = float(bucket_jitter)
        self.include_epoch = bool(include_epoch)
        self.pack_mode = bool(pack_mode)
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def set_max_effective_len(self, max_effective_len: int | None) -> None:
        self.max_effective_len = None if max_effective_len is None else int(max_effective_len)

    def effective_len(self, meta: V2SampleIndexMeta) -> int:
        q_len = min(meta.seq_len, self.max_effective_len) if self.max_effective_len is not None else meta.seq_len
        p_len = (
            min(meta.partner_count, self.max_partner_nodes)
            if self.tower_kind is IndependentTowerKind.STRUCT_3D
            else 0
        )
        return q_len + p_len

    def build_batches(self) -> list[list[int]]:
        n = len(self.metas)
        if n == 0:
            return []

        rng = np.random.Generator(np.random.PCG64(self.seed + 1_000_003 * self._epoch))
        if self.shuffle and self.stratum_weights is not None:
            w = np.array([self.stratum_weights.weight_for(m.stratum) for m in self.metas], dtype=np.float64)
            w /= w.sum()
            selected = rng.choice(n, size=n, replace=True, p=w).tolist()
        else:
            selected = list(range(n))

        if self.shuffle and self.bucket_jitter > 0.0:
            jitter = rng.uniform(1.0 - self.bucket_jitter, 1.0 + self.bucket_jitter, size=len(selected))
            keys = [self.effective_len(self.metas[idx]) * float(j) for idx, j in zip(selected, jitter)]
            order = np.argsort(keys)
            ordered = [selected[int(i)] for i in order]
        else:
            ordered = sorted(selected, key=lambda idx: (self.effective_len(self.metas[idx]), idx))

        batches: list[list[int]] = []
        cur: list[int] = []
        cur_max_len = 0
        cur_sum_len = 0
        for idx in ordered:
            l_eff = self.effective_len(self.metas[idx])
            if self.pack_mode:
                # WA-1 uncapped token packing: pack strictly by sum(L_b) <= max_tokens (no max_batch_size cap!)
                if cur and (cur_sum_len + l_eff > self.max_tokens):
                    batches.append(cur)
                    cur = [idx]
                    cur_sum_len = l_eff
                else:
                    cur.append(idx)
                    cur_sum_len += l_eff
            else:
                cand_max = max(cur_max_len, l_eff)
                cand_size = len(cur) + 1
                if cur and (cand_size > self.max_batch_size or cand_size * cand_max > self.max_tokens):
                    batches.append(cur)
                    cur = [idx]
                    cur_max_len = l_eff
                else:
                    cur.append(idx)
                    cur_max_len = cand_max
        if cur:
            batches.append(cur)

        if self.shuffle:
            perm = rng.permutation(len(batches))
            batches = [batches[int(i)] for i in perm]
        return batches

    def __iter__(self) -> Iterator[list[Any]]:
        batches = self.build_batches()
        if self.include_epoch:
            ep = self._epoch
            for batch in batches:
                yield [EpochSampleIndex(idx, ep, None) for idx in batch]
        else:
            yield from batches

    def __len__(self) -> int:
        return len(self.build_batches())


# ---------------------------------------------------------------------------
# Picklable Lazy PVVSHD02 Single-Tower Dataset
# ---------------------------------------------------------------------------


class V2TowerShardDataset:
    """Picklable lazy-mmap PyTorch Dataset emitting `Struct3dV2SampleRecord` or `EvoV2SampleRecord`."""

    def __init__(
        self,
        shard_dir: str | Path,
        shard_files: tuple[str, ...],
        metas: list[V2SampleIndexMeta],
        *,
        tower_kind: IndependentTowerKind,
        model_cfg: Struct3dTowerV2Config | EvoTowerV2Config | EvoTowerV4Config,
        is_training: bool,
        dropout_cfg: ModalityDropoutConfig,
        partner_dropout_prob: float = 0.50,
        pocket_dropout_prob: float = 0.50,
        base_seed: int = 42,
        eval_msa_col_mask_prob: float = 0.0,
        homolog_k_sub: int = 8,
        decoupled_masking: bool = True,
        masked_view_prob: float = 0.50,
        progressive_crop_len: int | None = None,
        progressive_crop_until_epoch: int = 0,
        evo_shell0_dropout_prob: float = 0.0,
    ) -> None:
        self.shard_dir = str(Path(shard_dir))
        self.shard_files = shard_files
        self.metas = metas
        self.tower_kind = tower_kind
        self.model_cfg = model_cfg
        self.is_training = is_training
        self.dropout_cfg = dropout_cfg
        self.partner_dropout_prob = float(partner_dropout_prob)
        self.pocket_dropout_prob = float(pocket_dropout_prob)
        self.base_seed = int(base_seed)
        self.eval_msa_col_mask_prob = float(eval_msa_col_mask_prob)
        self.homolog_k_sub = int(homolog_k_sub)
        self.decoupled_masking = bool(decoupled_masking)
        self.masked_view_prob = float(masked_view_prob)
        self.progressive_crop_len = None if progressive_crop_len is None else int(progressive_crop_len)
        self.progressive_crop_until_epoch = int(progressive_crop_until_epoch)
        self.evo_shell0_dropout_prob = float(evo_shell0_dropout_prob)
        self.epoch = 0
        self._cache: LazyWorkerShardCache | None = None

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _get_cache(self) -> LazyWorkerShardCache:
        if self._cache is None:
            self._cache = LazyWorkerShardCache(self.shard_dir, self.shard_files)
        return self._cache

    def close(self) -> None:
        if self._cache is not None:
            self._cache.close()
            self._cache = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_cache"] = None
        return state

    def __len__(self) -> int:
        return len(self.metas)

    def __getitem__(
        self,
        item: int | EpochSampleIndex | tuple[int, ...],
    ) -> Struct3dV2SampleRecord | EvoV2SampleRecord | EvoV4SampleRecord:
        if isinstance(item, EpochSampleIndex):
            idx = item.sample_idx
            epoch = item.epoch
        elif isinstance(item, tuple):
            idx = int(item[0])
            epoch = int(item[1]) if len(item) >= 2 else self.epoch
        else:
            idx = int(item)
            epoch = self.epoch

        meta = self.metas[idx]
        shard = self._get_cache().get_shard(meta.shard_idx)
        sample = shard.sample(meta.record_idx)
        if self.is_training:
            rng: np.random.Generator | None = make_sample_rng(self.base_seed, epoch, idx)
        elif self.eval_msa_col_mask_prob > 0.0:
            rng = make_sample_rng(self.base_seed, 0, idx)
        else:
            rng = None

        # WA-5a worker-safe progressive crop derived strictly from EpochSampleIndex.epoch!
        eff_dropout_cfg = self.dropout_cfg
        if (
            self.is_training
            and self.progressive_crop_len is not None
            and self.progressive_crop_until_epoch > 0
            and epoch <= self.progressive_crop_until_epoch
        ):
            eff_dropout_cfg = replace(self.dropout_cfg, max_train_crop_len=int(self.progressive_crop_len))

        if self.tower_kind is IndependentTowerKind.STRUCT_3D:
            assert isinstance(self.model_cfg, Struct3dTowerV2Config)
            return build_struct3d_v2_sample_numpy(
                sample,
                is_training=self.is_training,
                model_cfg=self.model_cfg,
                dropout_cfg=eff_dropout_cfg,
                partner_dropout_prob=self.partner_dropout_prob if self.is_training else 0.0,
                pocket_dropout_prob=self.pocket_dropout_prob if self.is_training else 0.0,
                rng=rng,
            )
        if self.tower_kind is IndependentTowerKind.EVO_V6:
            assert isinstance(self.model_cfg, EvoTowerV6Config)
            return build_evo_v6_sample_numpy(
                sample,
                is_training=self.is_training,
                model_cfg=self.model_cfg,
                dropout_cfg=eff_dropout_cfg,
                rng=rng,
                homolog_k_sub=self.homolog_k_sub,
                decoupled_masking=self.decoupled_masking,
                masked_view_prob=self.masked_view_prob,
                eval_msa_col_mask_prob=self.eval_msa_col_mask_prob,
                shell0_dropout_prob=self.evo_shell0_dropout_prob if self.is_training else 0.0,
            )
        if self.tower_kind is IndependentTowerKind.EVO_V5:
            assert isinstance(self.model_cfg, EvoTowerV5Config)
            return build_evo_v5_sample_numpy(
                sample,
                is_training=self.is_training,
                model_cfg=self.model_cfg,
                dropout_cfg=self.dropout_cfg,
                rng=rng,
                homolog_k_sub=self.homolog_k_sub,
                decoupled_masking=self.decoupled_masking,
                masked_view_prob=self.masked_view_prob,
                eval_msa_col_mask_prob=self.eval_msa_col_mask_prob,
            )
        if self.tower_kind is IndependentTowerKind.EVO_V4:
            assert isinstance(self.model_cfg, EvoTowerV4Config)
            return build_evo_v4_sample_numpy(
                sample,
                is_training=self.is_training,
                model_cfg=self.model_cfg,
                dropout_cfg=eff_dropout_cfg,
                rng=rng,
                homolog_k_sub=self.homolog_k_sub,
                decoupled_masking=self.decoupled_masking,
                masked_view_prob=self.masked_view_prob,
                eval_msa_col_mask_prob=self.eval_msa_col_mask_prob,
            )
        assert isinstance(self.model_cfg, EvoTowerV2Config)
        return build_evo_v2_sample_numpy(
            sample,
            is_training=self.is_training,
            model_cfg=self.model_cfg,
            dropout_cfg=eff_dropout_cfg,
            rng=rng,
            eval_msa_col_mask_prob=self.eval_msa_col_mask_prob,
        )


# ---------------------------------------------------------------------------
# Startup-Preloaded Diagnostic On-GPU `vep_disjoint_dev` Panel
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PreloadedV2DevPanel:
    """In-RAM preloaded `pvvshd02`/`pvvshd03`/`pvvshd04` disjoint dev panel (`< 80 MiB` RAM)."""

    tower_kind: IndependentTowerKind
    regime_name: str  # "3d_only" for struct3d, "msa_only" for evo/evo_v4
    dataset: DisjointDevDataset
    samples: tuple[Struct3dV2SampleRecord | EvoV2SampleRecord | EvoV4SampleRecord, ...]
    s669_slices: dict[str, set[str]]
    clinvar_slices: dict[str, set[str]]
    megascale_subs: dict[str, tuple[tuple[tuple[tuple[int, int], ...], int, float], ...]] = field(
        default_factory=dict
    )
    megascale_origin: dict[str, str] = field(default_factory=dict)


_AA_TO_IDX: dict[str, int] = {aa: i for i, aa in enumerate(AA_ALPHABET)}


def _parse_megascale_mutant_spec(mutant_str: str) -> tuple[tuple[int, int], ...]:
    """Parses colon-separated 1-based MegaScale mutant specs (e.g. `A12C` or `A12C:G15V`) -> `((pos0, mut_idx), ...)`."""
    out: list[tuple[int, int]] = []
    for tok in mutant_str.strip().split(":"):
        tok = tok.strip().upper()
        if len(tok) < 3:
            continue
        mt = _AA_TO_IDX.get(tok[-1])
        wt = _AA_TO_IDX.get(tok[0])
        if mt is None or wt is None:
            return ()
        try:
            pos0 = int(tok[1:-1]) - 1
        except ValueError:
            return ()
        if pos0 < 0:
            return ()
        out.append((pos0, mt))
    return tuple(out)


def _rank_spearman_np(preds: list[float], targets: list[float]) -> float | None:
    """Pure-NumPy tie-averaged Spearman rank correlation (returns None if <2 finite points or constant)."""
    if len(preds) < 2 or len(preds) != len(targets):
        return None
    x = np.asarray(preds, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    if int(ok.sum()) < 2:
        return None
    x = x[ok]
    y = y[ok]

    def _avg_ranks(arr: np.ndarray) -> np.ndarray:
        order = np.argsort(arr, kind="mergesort")
        s = arr[order]
        ranks = np.empty_like(s, dtype=np.float64)
        n = len(s)
        i = 0
        while i < n:
            j = i + 1
            while j < n and s[j] == s[i]:
                j += 1
            avg_r = 0.5 * (float(i) + float(j - 1))
            ranks[order[i:j]] = avg_r
            i = j
        return ranks

    rx = _avg_ranks(x)
    ry = _avg_ranks(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = math.sqrt(float(np.dot(rx, rx)) * float(np.dot(ry, ry)))
    if denom <= 0.0:
        return None
    return float(np.dot(rx, ry) / denom)


def _resolve_dev_pvvshd_dir(
    dev_root: Path,
    *,
    prefer_v4: bool,
    prefer_v3: bool,
    dev_pvvshd_dir: str | Path | None = None,
) -> tuple[str, Path]:
    """Resolves the dev PVVSHD shard dir (supporting explicit `--dev-pvvshd-dir` and `dev_v4_oof` fallback)."""
    if dev_pvvshd_dir is not None:
        explicit = Path(dev_pvvshd_dir).resolve()
        if not (explicit / "manifest.json").is_file():
            raise FileNotFoundError(f"--dev-pvvshd-dir missing manifest.json: {explicit}")
        return str(explicit), explicit

    candidates: list[tuple[str, Path, bool]] = []
    if prefer_v4:
        candidates.append(("pvvshd04", dev_root / "pvvshd04", False))
        sibling_v4 = dev_root.parent / "vep_disjoint_dev_v4_oof" / "pvvshd04"
        candidates.append((str(sibling_v4.resolve()), sibling_v4, True))
    if prefer_v3:
        candidates.append(("pvvshd03", dev_root / "pvvshd03", False))
    candidates.extend(
        [
            ("pvvshd02", dev_root / "pvvshd02", False),
            ("pvvshd04", dev_root / "pvvshd04", False),
            ("pvvshd03", dev_root / "pvvshd03", False),
        ]
    )
    for subdir_arg, cand_path, is_fallback in candidates:
        if (cand_path / "manifest.json").is_file():
            if is_fallback:
                print(
                    f"[train_v2] Notice: {dev_root / 'pvvshd04'} absent; falling back to {cand_path}",
                    file=sys.stderr,
                    flush=True,
                )
            return subdir_arg, cand_path
    return "pvvshd02", dev_root / "pvvshd02"


def preload_v2_dev_panel(
    dev_dir: str | Path,
    *,
    tower_kind: IndependentTowerKind,
    model_cfg: Struct3dTowerV2Config | EvoTowerV2Config | EvoTowerV4Config,
    dev_pvvshd_dir: str | Path | None = None,
) -> PreloadedV2DevPanel:
    """Loads `pvvshd04`/`pvvshd03`/`pvvshd02` disjoint dev records once at startup (fail-fast before Epoch 1)."""
    dev_root = Path(dev_dir)
    prefer_v4 = (
        tower_kind.is_evo_v4_or_v5
        or isinstance(model_cfg, EvoTowerV4Config)
        or (isinstance(model_cfg, Struct3dTowerV2Config) and model_cfg.use_gnm_dynamics)
    )
    prefer_v3 = isinstance(model_cfg, EvoTowerV2Config) and model_cfg.use_gemme_wtfree
    chosen_subdir, _ = _resolve_dev_pvvshd_dir(
        dev_root,
        prefer_v4=prefer_v4,
        prefer_v3=prefer_v3,
        dev_pvvshd_dir=dev_pvvshd_dir,
    )
    ds = load_disjoint_dev_dataset(dev_dir, pvvshd_subdir=chosen_subdir)
    shard_dir = ds.pvvshd_dir if ds.pvvshd_dir is not None else ds.pvvshd01_dir
    drop_cfg = ModalityDropoutConfig()

    megascale_subs: dict[str, tuple[tuple[tuple[tuple[int, int], ...], int, float], ...]] = {}
    megascale_origin: dict[str, str] = {}
    ms_csv = dev_root / "megascale_disjoint_subs.csv"
    if tower_kind is IndependentTowerKind.STRUCT_3D and ms_csv.is_file():
        ms_tmp: dict[str, list[tuple[tuple[tuple[int, int], ...], int, float]]] = {}
        with ms_csv.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                acc = row["accession"].strip()
                megascale_origin[acc] = row.get("domain_origin", "").strip().lower()
                muts = _parse_megascale_mutant_spec(row.get("mutant", ""))
                if not muts:
                    continue
                ms_tmp.setdefault(acc, []).append((muts, len(muts), float(row["ddg_ml"])))
        megascale_subs = {acc: tuple(rows) for acc, rows in ms_tmp.items()}

    bimodal_accs: set[str] = set()
    high_neff_accs: set[str] = set()
    loaded_3d_accs: set[str] = set()
    samples: list[Struct3dV2SampleRecord | EvoV2SampleRecord | EvoV4SampleRecord] = []

    with PvvshdCorpus(shard_dir) as corpus:
        if corpus.format_version not in (PVVSHD_V2_VERSION, PVVSHD_V3_VERSION, PVVSHD_V4_VERSION):
            raise ValueError(
                f"--dev-dir {chosen_subdir} requires PVVSHD02/03/04 (format_version in (2, 3, 4)), "
                f"got format_version={corpus.format_version} in {shard_dir}"
            )
        for idx in range(len(corpus)):
            view = corpus[idx]
            acc = view.accession
            flags = int(view.record["aux_flags"])
            has_3d = (flags & int(AuxPresenceFlags.HAS_3D_COORDS)) != 0
            has_msa = (flags & int(AuxPresenceFlags.HAS_MSA)) != 0
            in_panel = (acc in ds.proteins) or (acc in megascale_subs)
            admit = (
                (in_panel and has_3d)
                if tower_kind is IndependentTowerKind.STRUCT_3D
                else (acc in ds.proteins and has_3d and has_msa)
            )
            if admit:
                if has_3d:
                    loaded_3d_accs.add(acc)
                if acc in ds.proteins and has_3d and has_msa:
                    bimodal_accs.add(acc)
                    n_eff_full = float(view.record["n_eff_tier_f16"][int(MsaDepthTier.FULL)])
                    if math.isfinite(n_eff_full) and n_eff_full >= S669_HIGH_NEFF_THRESHOLD:
                        high_neff_accs.add(acc)
                if tower_kind is IndependentTowerKind.STRUCT_3D:
                    assert isinstance(model_cfg, Struct3dTowerV2Config)
                    samples.append(
                        build_struct3d_v2_sample_numpy(
                            view,
                            is_training=False,
                            model_cfg=model_cfg,
                            dropout_cfg=drop_cfg,
                            partner_dropout_prob=0.0,
                            pocket_dropout_prob=0.0,
                        )
                    )
                elif tower_kind is IndependentTowerKind.EVO_V6:
                    assert isinstance(model_cfg, EvoTowerV6Config)
                    samples.append(
                        build_evo_v6_sample_numpy(
                            view,
                            is_training=False,
                            model_cfg=model_cfg,
                            dropout_cfg=drop_cfg,
                        )
                    )
                elif tower_kind is IndependentTowerKind.EVO_V5:
                    assert isinstance(model_cfg, EvoTowerV5Config)
                    samples.append(
                        build_evo_v5_sample_numpy(
                            view,
                            is_training=False,
                            model_cfg=model_cfg,
                            dropout_cfg=drop_cfg,
                        )
                    )
                elif tower_kind is IndependentTowerKind.EVO_V4:
                    assert isinstance(model_cfg, EvoTowerV4Config)
                    samples.append(
                        build_evo_v4_sample_numpy(
                            view,
                            is_training=False,
                            model_cfg=model_cfg,
                            dropout_cfg=drop_cfg,
                        )
                    )
                else:
                    assert isinstance(model_cfg, EvoTowerV2Config)
                    samples.append(
                        build_evo_v2_sample_numpy(
                            view,
                            is_training=False,
                            model_cfg=model_cfg,
                            dropout_cfg=drop_cfg,
                        )
                    )
            del view

    if not samples:
        raise ValueError(f"Preloaded dev panel at {dev_dir} yielded 0 matching proteins from {shard_dir}")

    # Filter MegaScale subs to domains present in the loaded 3D shards
    if megascale_subs:
        megascale_subs = {acc: rows for acc, rows in megascale_subs.items() if acc in loaded_3d_accs}
        megascale_origin = {acc: megascale_origin.get(acc, "") for acc in megascale_subs}

    s669_slices = {
        "all": {acc for acc in bimodal_accs if ds.proteins[acc].axis == "s669"},
        "high_neff": {acc for acc in bimodal_accs if ds.proteins[acc].axis == "s669" and acc in high_neff_accs},
        "unseen_fold_only": {
            acc for acc in bimodal_accs if ds.proteins[acc].axis == "s669" and ds.proteins[acc].is_fold_held_out
        },
        "unseen_strict_30pct": {
            acc for acc in bimodal_accs if ds.proteins[acc].axis == "s669" and ds.proteins[acc].is_unseen_strict
        },
    }
    clinvar_slices = {
        "all": {acc for acc in bimodal_accs if ds.proteins[acc].axis == "clinvar"},
        "unseen_fold_only": {
            acc for acc in bimodal_accs if ds.proteins[acc].axis == "clinvar" and ds.proteins[acc].is_fold_held_out
        },
        "unseen_strict_30pct": {
            acc for acc in bimodal_accs if ds.proteins[acc].axis == "clinvar" and ds.proteins[acc].is_unseen_strict
        },
    }
    regime_name = "3d_only" if tower_kind is IndependentTowerKind.STRUCT_3D else "msa_only"
    return PreloadedV2DevPanel(
        tower_kind=tower_kind,
        regime_name=regime_name,
        dataset=ds,
        samples=tuple(samples),
        s669_slices=s669_slices,
        clinvar_slices=clinvar_slices,
        megascale_subs=megascale_subs,
        megascale_origin=megascale_origin,
    )


@torch.no_grad()
def _score_struct3d_v2_samples_with_epistasis(
    model: Struct3dTowerV2,
    device: torch.device,
    samples: list[Struct3dV2SampleRecord],
    megascale_subs: dict[str, tuple[tuple[tuple[tuple[int, int], ...], int, float], ...]],
    megascale_origin: dict[str, str],
    *,
    amp_mode: str = "none",
    max_tokens: int = 8_192,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, float], dict[str, Any] | None]:
    """Single-pass `Struct3dTower` dev scoring returning single-mutant maps + exact 2-body `J_ij` MegaScale metrics."""
    ordered = sorted(samples, key=lambda s: s.query_len + s.partner_len)
    batches: list[list[Struct3dV2SampleRecord]] = []
    cur: list[Struct3dV2SampleRecord] = []
    for s in ordered:
        n_tok = s.query_len + s.partner_len
        if cur and (len(cur) + 1) * n_tok > max_tokens:
            batches.append(cur)
            cur = [s]
        else:
            cur.append(s)
    if cur:
        batches.append(cur)

    was_training = model.training
    model.eval()
    amp_enabled = amp_mode == "bf16" and device.type == "cuda"
    smap: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    sigma_map: dict[str, float] = {}
    ms_all_sp: list[float] = []
    ms_nat_sp: list[float] = []
    ms_dn_sp: list[float] = []
    ms_sin_sp: list[float] = []
    ms_dbl_sp: list[float] = []
    ms_all_vars = ms_nat_vars = ms_dn_vars = ms_sin_vars = ms_dbl_vars = 0

    try:
        for grp in batches:
            batch_cpu = collate_struct3d_v2_batch(grp)
            batch = {
                k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                for k, v in batch_cpu.items()
            }
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                out = model(batch, return_aux=False)
            k_q = int(out.J_ij.shape[2])
            nbr_q, q_em, _ = quarantine_struct3d_query_edges(
                nbr_idx=batch["nbr_idx"],
                edge_mask=batch["edge_mask"].to(torch.bool),
                rev_edge_slot=batch["rev_edge_slot"],
                same_chain=batch["same_chain"],
                query_lengths=batch["query_lengths"],
                k_query=k_q,
            )
            l_q_max = int(nbr_q.shape[1])
            q_mask = batch["query_mask"][:, :l_q_max].to(torch.bool)
            aa_q = batch["aa_u8"][:, :l_q_max].to(torch.long)
            cond = potts_conditional_logits(out.h_i.to(torch.float32), out.J_ij.to(torch.float32), nbr_q, q_em, aa_q)
            sigma = compute_tower_rms_scale(
                out.h_i.to(torch.float32), out.J_ij.to(torch.float32), nbr_q, q_em, aa_q, q_mask
            )
            safe_wt = aa_q.clamp(0, NUM_AA_CHANNELS - 1)
            wt_logit = torch.gather(cond, -1, safe_wt.unsqueeze(-1))
            delta_e = (cond - wt_logit).cpu().numpy()
            sigma_cpu = sigma.cpu().numpy()

            need_j_in_batch = any(s.accession in megascale_subs for s in grp)
            j_cpu = out.J_ij.to(torch.float32).cpu().numpy() if need_j_in_batch else None
            nbr_cpu = nbr_q.cpu().numpy() if need_j_in_batch else None
            em_cpu = q_em.cpu().numpy() if need_j_in_batch else None

            for b_idx, smp in enumerate(grp):
                lq = smp.query_len
                de_p = delta_e[b_idx, :lq].copy()
                wt_p = smp.aa_u8[:lq].copy()
                smap[smp.accession] = (de_p, wt_p)
                sigma_map[smp.accession] = float(sigma_cpu[b_idx])

                ms_rows = megascale_subs.get(smp.accession)
                if ms_rows and j_cpu is not None and nbr_cpu is not None and em_cpu is not None:
                    j_p = j_cpu[b_idx, :lq]
                    nbr_p = nbr_cpu[b_idx, :lq]
                    em_p = em_cpu[b_idx, :lq]
                    unit_w = np.ones((lq,), dtype=np.float64)
                    wt_i64 = wt_p.astype(np.int64)
                    all_pr: list[float] = []
                    all_tg: list[float] = []
                    sin_pr: list[float] = []
                    sin_tg: list[float] = []
                    dbl_pr: list[float] = []
                    dbl_tg: list[float] = []
                    for muts, n_m, tg in ms_rows:
                        if any(p < 0 or p >= lq for p, _ in muts):
                            continue
                        sc = 0.0
                        for p, m in muts:
                            sc += float(de_p[p, m])
                        if n_m >= 2:
                            sc += eval_pvvep08_sqrtw_mm_epistasis_raw_nats_numpy(
                                j_p, nbr_p, em_p, unit_w, wt_i64, list(muts)
                            )
                        all_pr.append(sc)
                        all_tg.append(tg)
                        if n_m == 1:
                            sin_pr.append(sc)
                            sin_tg.append(tg)
                        else:
                            dbl_pr.append(sc)
                            dbl_tg.append(tg)
                    sp_all = _rank_spearman_np(all_pr, all_tg)
                    if sp_all is not None:
                        ms_all_sp.append(sp_all)
                        ms_all_vars += len(all_pr)
                        orig = megascale_origin.get(smp.accession, "")
                        if orig == "natural":
                            ms_nat_sp.append(sp_all)
                            ms_nat_vars += len(all_pr)
                        elif orig in ("de_novo", "denovo"):
                            ms_dn_sp.append(sp_all)
                            ms_dn_vars += len(all_pr)
                    sp_sin = _rank_spearman_np(sin_pr, sin_tg)
                    if sp_sin is not None:
                        ms_sin_sp.append(sp_sin)
                        ms_sin_vars += len(sin_pr)
                    sp_dbl = _rank_spearman_np(dbl_pr, dbl_tg)
                    if sp_dbl is not None:
                        ms_dbl_sp.append(sp_dbl)
                        ms_dbl_vars += len(dbl_pr)
    finally:
        if was_training:
            model.train()

    ms_summary: dict[str, Any] | None = None
    if megascale_subs:
        def _pack(vals: list[float], n_vars: int) -> dict[str, Any]:
            return {
                "spearman_per_protein_mean": (float(np.mean(vals)) if vals else None),
                "num_domains": len(vals),
                "num_variants": n_vars,
            }

        ms_summary = {
            "all": _pack(ms_all_sp, ms_all_vars),
            "natural": _pack(ms_nat_sp, ms_nat_vars),
            "denovo": _pack(ms_dn_sp, ms_dn_vars),
            "singles": _pack(ms_sin_sp, ms_sin_vars),
            "doubles": _pack(ms_dbl_sp, ms_dbl_vars),
        }
    return smap, sigma_map, ms_summary


@torch.no_grad()
def evaluate_preloaded_v2_dev_panel(
    model: Struct3dTowerV2 | EvoTowerV2 | EvoTowerV4,
    dev_panel: PreloadedV2DevPanel,
    *,
    device: torch.device,
    amp_mode: str = "none",
    max_tokens: int = 8_192,
) -> dict[str, Any]:
    """Runs fast in-process on-GPU diagnostic `vep_disjoint_dev` evaluation (~1-3s on A100)."""
    t0 = time.perf_counter()
    megascale_res: dict[str, Any] | None = None
    if dev_panel.tower_kind is IndependentTowerKind.STRUCT_3D:
        assert isinstance(model, Struct3dTowerV2)
        if dev_panel.megascale_subs:
            smap, sigma_map, megascale_res = _score_struct3d_v2_samples_with_epistasis(
                model,
                device,
                list(dev_panel.samples),  # type: ignore[arg-type]
                dev_panel.megascale_subs,
                dev_panel.megascale_origin,
                amp_mode=amp_mode,
                max_tokens=max_tokens,
            )
        else:
            smap, sigma_map = score_struct3d_v2_samples_with_rms(
                model,
                device,
                list(dev_panel.samples),  # type: ignore[arg-type]
                amp_mode=amp_mode,
                max_tokens=max_tokens,
            )
    elif dev_panel.tower_kind.is_evo_v4_or_v5:
        assert isinstance(model, EvoTowerV4)
        smap, sigma_map = score_evo_v4_samples_with_rms(
            model,
            device,
            list(dev_panel.samples),  # type: ignore[arg-type]
            amp_mode=amp_mode,
            max_tokens=max_tokens,
        )
    else:
        assert isinstance(model, EvoTowerV2)
        smap, sigma_map = score_evo_v2_samples_with_rms(
            model,
            device,
            list(dev_panel.samples),  # type: ignore[arg-type]
            amp_mode=amp_mode,
            max_tokens=max_tokens,
        )

    s669_res = {
        sl_name: _evaluate_s669_slice(list(dev_panel.dataset.s669_mutations), smap, sl_accs)
        for sl_name, sl_accs in dev_panel.s669_slices.items()
    }
    clin_res = {
        sl_name: _evaluate_clinvar_slice(list(dev_panel.dataset.clinvar_mutations), smap, sl_accs)
        for sl_name, sl_accs in dev_panel.clinvar_slices.items()
    }
    sig_vals = list(sigma_map.values())
    out_dict: dict[str, Any] = {
        "regime": dev_panel.regime_name,
        "num_proteins": len(smap),
        "logit_rms_mean": float(np.mean(sig_vals)) if sig_vals else None,
        "elapsed_secs": round(time.perf_counter() - t0, 3),
        "s669": s669_res,
        "clinvar_disjoint_50": clin_res,
    }
    if megascale_res is not None:
        out_dict["megascale"] = megascale_res
    return out_dict


# ---------------------------------------------------------------------------
# Unseen-Fold Validation & Scale/WT-Sharpening Vital Signs
# ---------------------------------------------------------------------------


def _move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


class _EvoV4PackedCollateFn:
    """Picklable packed collator callable for `DataLoader` workers (`WA-1`)."""

    def __init__(self, pad_multiple: int = 256) -> None:
        self.pad_multiple = int(pad_multiple)

    def __call__(self, items: list[EvoV4SampleRecord]) -> dict[str, Any]:
        return collate_evo_v4_packed(items, pad_multiple=self.pad_multiple)


class _EvoV5PackedCollateFn:
    """Picklable packed collator callable for `EvoTowerV5` `DataLoader` workers (`WA-1`)."""

    def __init__(self, pad_multiple: int = 256) -> None:
        self.pad_multiple = int(pad_multiple)

    def __call__(self, items: list[EvoV5SampleRecord]) -> dict[str, Any]:
        return collate_evo_v5_packed(items, pad_multiple=self.pad_multiple)


class _EvoV6PackedCollateFn:
    """Picklable packed collator callable for `EvoTowerV6` `DataLoader` workers (`WA-1`)."""

    def __init__(self, pad_multiple: int = 256) -> None:
        self.pad_multiple = int(pad_multiple)

    def __call__(self, items: list[EvoV6SampleRecord]) -> dict[str, Any]:
        return collate_evo_v6_packed(items, pad_multiple=self.pad_multiple)


def _collate_for_tower(
    tower_kind: IndependentTowerKind,
    *,
    pack_tokens: bool = False,
    pad_multiple: int = 256,
) -> Any:
    if tower_kind is IndependentTowerKind.STRUCT_3D:
        return collate_struct3d_v2_batch
    if tower_kind is IndependentTowerKind.EVO_V6:
        return _EvoV6PackedCollateFn(pad_multiple=pad_multiple) if pack_tokens else collate_evo_v6_batch
    if tower_kind is IndependentTowerKind.EVO_V5:
        return _EvoV5PackedCollateFn(pad_multiple=pad_multiple) if pack_tokens else collate_evo_v5_batch
    if tower_kind is IndependentTowerKind.EVO_V4:
        return _EvoV4PackedCollateFn(pad_multiple=pad_multiple) if pack_tokens else collate_evo_v4_batch
    return collate_evo_v2_batch


@torch.no_grad()
def evaluate_v2_masked_msa_probe(
    model: EvoTowerV2 | EvoTowerV4,
    shard_dir: str | Path,
    shard_files: tuple[str, ...],
    val_metas: list[V2SampleIndexMeta],
    *,
    device: torch.device,
    eval_max_tokens: int = 16_384,
    max_batch_size: int = 32,
    num_workers: int = 0,
    use_bf16: bool = False,
    multiprocessing_context: Any = None,
    mask_prob: float = MASKED_MSA_PROBE_PROB,
    seed: int = MASKED_MSA_PROBE_SEED,
) -> dict[str, Any]:
    """Deterministic fixed-seed 25%-masked `deep_msa_kl` probe on unseen `val_fold` for `EvoTowerV2`/`EvoTowerV4`."""
    if not val_metas:
        return {
            "mask_prob": float(mask_prob),
            "seed": int(seed),
            "num_proteins": 0,
            "num_masked_residues": 0,
            "val_masked_msa_probe_kl": None,
        }

    probe_kind = (
        IndependentTowerKind.EVO_V6
        if isinstance(model, EvoTowerV6)
        else (
            IndependentTowerKind.EVO_V5
            if isinstance(model, EvoTowerV5)
            else (IndependentTowerKind.EVO_V4 if isinstance(model, EvoTowerV4) else IndependentTowerKind.EVO_MSA)
        )
    )
    ds = V2TowerShardDataset(
        shard_dir=shard_dir,
        shard_files=shard_files,
        metas=val_metas,
        tower_kind=probe_kind,
        model_cfg=model.cfg,
        is_training=False,
        dropout_cfg=ModalityDropoutConfig(),
        base_seed=seed,
        eval_msa_col_mask_prob=mask_prob,
    )
    sampler = V2TokenBudgetBatchSampler(
        metas=val_metas,
        tower_kind=probe_kind,
        max_tokens=eval_max_tokens,
        max_batch_size=max_batch_size,
        max_effective_len=None,
        stratum_weights=None,
        shuffle=False,
        bucket_jitter=0.0,
    )
    loader = DataLoader(
        ds,
        batch_sampler=sampler,
        num_workers=num_workers,
        collate_fn=_collate_for_tower(probe_kind, pack_tokens=False),
        pin_memory=(device.type == "cuda"),
        worker_init_fn=(v2_dataloader_worker_init if num_workers > 0 else None),
        multiprocessing_context=(multiprocessing_context if num_workers > 0 else None),
    )

    was_training = model.training
    model.eval()
    num_proteins = 0
    kl_sum = 0.0
    kl_cnt = 0.0
    amp_enabled = use_bf16 and device.type == "cuda"
    try:
        for batch_cpu in loader:
            batch = _move_batch(batch_cpu, device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                outputs = model(batch, return_aux=False)
            res_mask = batch["res_mask"]
            msa_col_masked = batch["msa_col_masked"].to(torch.bool)
            wt_cond = potts_conditional_logits(
                outputs.h_i, outputs.J_ij, batch["nbr_idx"], batch["edge_mask"], batch["aa_u8"]
            )
            if outputs.hopfield_w is not None and outputs.hopfield_gamma_eff is not None:
                wt_cond = wt_cond + hopfield_conditional_logits_padded(
                    outputs.hopfield_w, outputs.hopfield_gamma_eff, batch["aa_u8"], res_mask
                )
            log_p = F.log_softmax(wt_cond, dim=-1)
            deep_aa = batch["deep_aa_target"]
            deep_valid = (
                batch["deep_msa_valid"]
                & res_mask
                & batch["has_msa"].unsqueeze(1)
                & torch.all(torch.isfinite(deep_aa), dim=-1)
                & msa_col_masked
            )
            safe_q = torch.where(deep_valid.unsqueeze(-1), deep_aa.clamp(0.0, 1.0), torch.zeros_like(deep_aa))
            q_c = safe_q.clamp_min(_KL_EPS)
            kl = torch.where(safe_q > 0.0, safe_q * (torch.log(q_c) - log_p), torch.zeros_like(log_p)).sum(dim=-1)
            df = deep_valid.to(torch.float32)
            s_val, c_val = torch.stack([(kl * df).sum(), df.sum()]).cpu().tolist()
            kl_sum += s_val
            kl_cnt += c_val
            num_proteins += int(res_mask.shape[0])
    finally:
        shutdown_dataloader_workers(loader)
        ds.close()
        if was_training:
            model.train()

    return {
        "mask_prob": float(mask_prob),
        "seed": int(seed),
        "num_proteins": num_proteins,
        "num_masked_residues": int(kl_cnt),
        "val_masked_msa_probe_kl": (kl_sum / kl_cnt) if kl_cnt > 0.0 else None,
    }


@torch.no_grad()
def evaluate_v2_tower_validation(
    model: Struct3dTowerV2 | EvoTowerV2 | EvoTowerV4,
    shard_dir: str | Path,
    shard_files: tuple[str, ...],
    val_metas: list[V2SampleIndexMeta],
    *,
    tower_kind: IndependentTowerKind,
    device: torch.device,
    eval_max_tokens: int = 16_384,
    max_batch_size: int = 32,
    num_workers: int = 0,
    use_bf16: bool = False,
    multiprocessing_context: Any = None,
) -> dict[str, Any]:
    """Runs full unseen-fold validation & logs scale/WT-sharpening vital signs + masked probe (Evo)."""
    if not val_metas:
        return {
            "tower_kind": tower_kind.value,
            "num_proteins": 0,
            "val_wt_nll": None,
            "val_wt_ppl": None,
            "val_wt_rec": None,
            "val_homolog_nll": None,
            "val_deep_msa_kl": None,
            "val_indel_hmm_bce": None,
            "val_ins_aa_kl": None,
            "val_unified_indel_loss": None,
            "val_logit_rms": None,
            "val_masked_msa_probe_kl": None,
        }

    max_p = model.cfg.max_partner_nodes if isinstance(model, Struct3dTowerV2) else 0
    ds = V2TowerShardDataset(
        shard_dir=shard_dir,
        shard_files=shard_files,
        metas=val_metas,
        tower_kind=tower_kind,
        model_cfg=model.cfg,
        is_training=False,
        dropout_cfg=ModalityDropoutConfig(),
        partner_dropout_prob=0.0,
        pocket_dropout_prob=0.0,
    )
    sampler = V2TokenBudgetBatchSampler(
        metas=val_metas,
        tower_kind=tower_kind,
        max_tokens=eval_max_tokens,
        max_batch_size=max_batch_size,
        max_effective_len=None,
        max_partner_nodes=max_p,
        stratum_weights=None,
        shuffle=False,
        bucket_jitter=0.0,
    )
    loader = DataLoader(
        ds,
        batch_sampler=sampler,
        num_workers=num_workers,
        collate_fn=_collate_for_tower(tower_kind),
        pin_memory=(device.type == "cuda"),
        worker_init_fn=(v2_dataloader_worker_init if num_workers > 0 else None),
        multiprocessing_context=(multiprocessing_context if num_workers > 0 else None),
    )

    was_training = model.training
    model.eval()
    amp_enabled = use_bf16 and device.type == "cuda"

    num_proteins = 0
    wt_nll_sum = 0.0
    wt_correct = 0.0
    wt_cnt = 0.0
    hom_nll_sum = 0.0
    hom_cnt = 0.0
    deep_kl_sum = 0.0
    deep_cnt = 0.0
    hmm_bce_sum = 0.0
    hmm_cnt = 0.0
    ins_kl_sum = 0.0
    ins_cnt = 0.0
    uni_del_sum = 0.0
    uni_del_cnt = 0.0
    uni_ins_sum = 0.0
    uni_ins_cnt = 0.0
    rms_sum = 0.0
    rms_cnt = 0

    try:
        for batch_cpu in loader:
            batch = _move_batch(batch_cpu, device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                outputs = model(batch, return_aux=False)

            res_mask = batch["res_mask"]
            aa_u8 = batch["aa_u8"]
            has_msa = batch["has_msa"]
            aux_site_flags = batch["aux_site_flags"]
            k_q = int(outputs.J_ij.shape[2])

            if tower_kind is IndependentTowerKind.STRUCT_3D:
                nbr_q, edge_q, _ = quarantine_struct3d_query_edges(
                    nbr_idx=batch["nbr_idx"],
                    edge_mask=batch["edge_mask"],
                    rev_edge_slot=batch["rev_edge_slot"],
                    same_chain=batch["same_chain"],
                    query_lengths=batch["query_lengths"],
                    k_query=k_q,
                )
            else:
                nbr_q = batch["nbr_idx"]
                edge_q = batch["edge_mask"]

            num_proteins += int(res_mask.shape[0])

            # 1. WT conditional logits + RMS vital sign + WT NLL / rec
            if tower_kind.is_evo_v4_or_v5:
                wt_cond, _, sigmas = compute_evo_v4_conditional_and_rms_padded(outputs, batch)
            else:
                wt_cond = potts_conditional_logits(outputs.h_i, outputs.J_ij, nbr_q, edge_q, aa_u8)
                sigmas = compute_tower_rms_scale(outputs.h_i, outputs.J_ij, nbr_q, edge_q, aa_u8, res_mask)
            wt_log_p = F.log_softmax(wt_cond, dim=-1)
            wt_valid = res_mask & (aa_u8 >= 0) & (aa_u8 < NUM_AA_CHANNELS)
            safe_wt = torch.where(wt_valid, aa_u8, torch.zeros_like(aa_u8))
            wt_nll = -torch.gather(wt_log_p, dim=-1, index=safe_wt.unsqueeze(-1)).squeeze(-1)
            wt_vf = wt_valid.to(torch.float32)
            wt_cor = ((wt_cond.argmax(dim=-1) == safe_wt) & wt_valid).to(torch.float32)

            # 2. Multi-homolog NLL
            homolog_aa = batch["homolog_aa_u8"]
            homolog_valid = batch["homolog_valid"]
            active_slots = [
                s for s in range(int(batch_cpu["homolog_valid"].shape[1]))
                if bool(batch_cpu["homolog_valid"][:, s].any().item())
            ]
            h_nll_acc = wt_cond.new_tensor(0.0)
            h_cnt_acc = wt_cond.new_tensor(0.0)
            for slot in active_slots:
                row_ok = homolog_valid[:, slot] & has_msa
                h_seq = homolog_aa[:, slot, :]
                h_v = res_mask & row_ok.unsqueeze(1) & (h_seq >= 0) & (h_seq < NUM_AA_CHANNELS)
                safe_h = torch.where(h_v, h_seq, torch.zeros_like(h_seq))
                h_cond = potts_conditional_logits(outputs.h_i, outputs.J_ij, nbr_q, edge_q, h_seq)
                if outputs.hopfield_w is not None and outputs.hopfield_gamma_eff is not None:
                    h_cond = h_cond + hopfield_conditional_logits_padded(
                        outputs.hopfield_w, outputs.hopfield_gamma_eff, h_seq, res_mask
                    )
                h_lp = F.log_softmax(h_cond, dim=-1)
                h_n = -torch.gather(h_lp, dim=-1, index=safe_h.unsqueeze(-1)).squeeze(-1)
                hf = h_v.to(torch.float32)
                h_nll_acc = h_nll_acc + (h_n * hf).sum()
                h_cnt_acc = h_cnt_acc + hf.sum()

            # 3. Deep-MSA KL
            deep_aa = batch["deep_aa_target"]
            deep_v = (
                batch["deep_msa_valid"]
                & res_mask
                & has_msa.unsqueeze(1)
                & torch.all(torch.isfinite(deep_aa), dim=-1)
            )
            safe_q = torch.where(deep_v.unsqueeze(-1), deep_aa.clamp(0.0, 1.0), torch.zeros_like(deep_aa))
            q_c = safe_q.clamp_min(_KL_EPS)
            dk = torch.where(safe_q > 0.0, safe_q * (torch.log(q_c) - wt_log_p), torch.zeros_like(wt_log_p)).sum(dim=-1)
            df = deep_v.to(torch.float32)

            # 4. Affine Durbin Profile-HMM 3-way simplex CE + D->D / I->I BCE (`indel_math.py` SSOT)
            has_col = (aux_site_flags & int(ResidueAuxBits.HAS_MSA_COL)) != 0
            hmm_raw = batch["indel_hmm_trans"]
            hmm_u8 = batch["indel_hmm_valid"].to(torch.long)
            indel_base_v = res_mask & has_msa.unsqueeze(1) & has_col
            _, hmm_loss_sum_v, hmm_cnt_v = compute_indel_hmm_simplex_loss_torch(
                indel_hmm_logits=outputs.indel_hmm_logits,
                indel_hmm_raw=hmm_raw,
                indel_hmm_valid=hmm_u8,
                indel_base_ok=indel_base_v,
            )

            # 5. Insertion AA KL
            ins_u8 = batch["indel_ins_aa_u8"].to(torch.long)
            ins_v = res_mask & has_msa.unsqueeze(1) & has_col & (ins_u8.sum(dim=-1) == 255)
            q_ins = torch.where(
                ins_v.unsqueeze(-1), ins_u8.to(torch.float32) * (1.0 / 255.0), torch.zeros_like(outputs.ins_aa_logits)
            )
            ins_lp = F.log_softmax(outputs.ins_aa_logits, dim=-1)
            q_ic = q_ins.clamp_min(_KL_EPS)
            ik = torch.where(q_ins > 0.0, q_ins * (torch.log(q_ic) - ins_lp), torch.zeros_like(ins_lp)).sum(dim=-1)
            ivf = ins_v.to(torch.float32)

            # 6. UnifiedMdi 1-site deletion + insertion log-odds consistency loss (strictly in nats, `indel_math.py` SSOT)
            _, u_del_sum_v, u_del_cnt_v, u_ins_sum_v, u_ins_cnt_v = compute_unified_mdi_1site_indel_loss_torch(
                indel_hmm_logits=outputs.indel_hmm_logits,
                wt_cond=wt_cond,
                wt_aa=aa_u8,
                indel_hmm_raw=hmm_raw,
                indel_hmm_valid=hmm_u8,
                deep_aa_raw=deep_aa,
                indel_base_ok=indel_base_v,
                deep_v=deep_v,
                target_hmm_eps=PVVEP07_UNIFIED_MDI_TARGET_HMM_EPS,
                target_deep_eps=PVVEP07_UNIFIED_MDI_TARGET_DEEP_EPS,
            )

            vals = torch.stack(
                [
                    (wt_nll * wt_vf).sum(),
                    wt_cor.sum(),
                    wt_vf.sum(),
                    h_nll_acc,
                    h_cnt_acc,
                    (dk * df).sum(),
                    df.sum(),
                    hmm_loss_sum_v,
                    hmm_cnt_v,
                    (ik * ivf).sum(),
                    ivf.sum(),
                    u_del_sum_v,
                    u_del_cnt_v,
                    u_ins_sum_v,
                    u_ins_cnt_v,
                    sigmas.sum(),
                ]
            ).cpu().tolist()

            wt_nll_sum += vals[0]
            wt_correct += vals[1]
            wt_cnt += vals[2]
            hom_nll_sum += vals[3]
            hom_cnt += vals[4]
            deep_kl_sum += vals[5]
            deep_cnt += vals[6]
            hmm_bce_sum += vals[7]
            hmm_cnt += vals[8]
            ins_kl_sum += vals[9]
            ins_cnt += vals[10]
            uni_del_sum += vals[11]
            uni_del_cnt += vals[12]
            uni_ins_sum += vals[13]
            uni_ins_cnt += vals[14]
            rms_sum += vals[15]
            rms_cnt += int(sigmas.numel())
    finally:
        shutdown_dataloader_workers(loader)
        ds.close()
        if was_training:
            model.train()

    val_wt_nll = (wt_nll_sum / wt_cnt) if wt_cnt > 0.0 else None
    val_wt_ppl = float(math.exp(min(val_wt_nll, 20.0))) if val_wt_nll is not None else None
    val_wt_rec = (wt_correct / wt_cnt) if wt_cnt > 0.0 else None
    val_hom_nll = (hom_nll_sum / hom_cnt) if hom_cnt > 0.0 else None
    val_deep_kl = (deep_kl_sum / deep_cnt) if deep_cnt > 0.0 else None
    val_hmm_bce = (hmm_bce_sum / hmm_cnt) if hmm_cnt > 0.0 else None
    val_ins_kl = (ins_kl_sum / ins_cnt) if ins_cnt > 0.0 else None
    val_uni_del = (uni_del_sum / uni_del_cnt) if uni_del_cnt > 0.0 else None
    val_uni_ins = (uni_ins_sum / uni_ins_cnt) if uni_ins_cnt > 0.0 else None
    if val_uni_del is not None and val_uni_ins is not None:
        val_uni_indel: float | None = 0.5 * (val_uni_del + val_uni_ins)
    elif val_uni_del is not None:
        val_uni_indel = val_uni_del
    else:
        val_uni_indel = val_uni_ins
    val_logit_rms = (rms_sum / float(rms_cnt)) if rms_cnt > 0 else None

    masked_probe: dict[str, Any] | None = None
    val_masked_probe_kl: float | None = None
    if tower_kind.is_evo:
        assert isinstance(model, (EvoTowerV2, EvoTowerV4))
        masked_probe = evaluate_v2_masked_msa_probe(
            model=model,
            shard_dir=shard_dir,
            shard_files=shard_files,
            val_metas=val_metas,
            device=device,
            eval_max_tokens=eval_max_tokens,
            max_batch_size=max_batch_size,
            num_workers=num_workers,
            use_bf16=use_bf16,
            multiprocessing_context=multiprocessing_context,
        )
        val_masked_probe_kl = masked_probe.get("val_masked_msa_probe_kl")

    return {
        "tower_kind": tower_kind.value,
        "num_proteins": num_proteins,
        "val_wt_nll": val_wt_nll,
        "val_wt_ppl": val_wt_ppl,
        "val_wt_rec": val_wt_rec,
        "val_homolog_nll": val_hom_nll,
        "val_deep_msa_kl": val_deep_kl,
        "val_indel_hmm_bce": val_hmm_bce,
        "val_ins_aa_kl": val_ins_kl,
        "val_unified_indel_loss": val_uni_indel,
        "val_logit_rms": val_logit_rms,
        "val_masked_msa_probe_kl": val_masked_probe_kl,
        "masked_msa_probe": masked_probe,
    }


def compute_v2_select_metric(val_report: dict[str, Any], select_metric: V2SelectMetric | str) -> float:
    """Computes lower-is-better tower-specific checkpoint selection scalar (`INV-V2-SELECT-METRIC-4`)."""
    metric = select_metric if isinstance(select_metric, V2SelectMetric) else V2SelectMetric(str(select_metric))
    if metric is V2SelectMetric.STRUCT3D_WT_NLL:
        v = val_report.get("val_wt_nll")
        return float(v) if (v is not None and math.isfinite(float(v))) else float("inf")
    if metric is V2SelectMetric.STRUCT3D_HOMOLOG_PLUS_KL:
        h = val_report.get("val_homolog_nll")
        k = val_report.get("val_deep_msa_kl")
        if h is not None and k is not None and math.isfinite(float(h)) and math.isfinite(float(k)) and float(h) > 0.0:
            return float(h) + 0.5 * float(k)
        v = val_report.get("val_wt_nll")
        return float(v) if (v is not None and math.isfinite(float(v))) else float("inf")
    if metric is V2SelectMetric.EVO_HOMOLOG_NLL:
        v = val_report.get("val_homolog_nll")
        return float(v) if (v is not None and math.isfinite(float(v))) else float("inf")
    if metric is V2SelectMetric.EVO_MASKED_COMPOSITE:
        h = val_report.get("val_homolog_nll")
        m = val_report.get("val_masked_msa_probe_kl")
        if h is None or m is None:
            return float("inf")
        hf, mf = float(h), float(m)
        if not (math.isfinite(hf) and math.isfinite(mf)):
            return float("inf")
        return hf + 0.5 * mf
    raise ValueError(f"Unsupported V2SelectMetric: {select_metric!r}")


# ---------------------------------------------------------------------------
# WA-4 MuonWithAdamW Optimizer & WSD Learning-Rate Schedule
# ---------------------------------------------------------------------------


def zeropower_via_newtonschulz5(g: Tensor, steps: int = 5) -> Tensor:
    """Quintic Newton-Schulz orthogonalization (`bf16` on CUDA, `fp32` on CPU) for Muon (`WA-4`)."""
    assert g.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    work_dtype = torch.bfloat16 if g.is_cuda else torch.float32
    x = g.to(work_dtype)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x / (x.norm() + 1.0e-7)
    for _ in range(int(steps)):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.T
    return x.to(g.dtype)


def zeropower_via_newtonschulz5_batched(g_batch: Tensor, steps: int = 5) -> Tensor:
    """Batched `[B, m, n]` quintic Newton-Schulz orthogonalization via `torch.bmm` (exact mirror of 2D)."""
    assert g_batch.ndim == 3
    a, b, c = 3.4445, -4.7750, 2.0315
    work_dtype = torch.bfloat16 if g_batch.is_cuda else torch.float32
    x = g_batch.to(work_dtype)
    transposed = x.shape[1] > x.shape[2]
    if transposed:
        x = x.transpose(1, 2).contiguous()
    norms = x.flatten(1).norm(dim=1).view(-1, 1, 1)
    x = x / (norms + 1.0e-7)
    for _ in range(int(steps)):
        a_mat = torch.bmm(x, x.transpose(1, 2))
        b_mat = b * a_mat + c * torch.bmm(a_mat, a_mat)
        x = a * x + torch.bmm(b_mat, x)
    if transposed:
        x = x.transpose(1, 2).contiguous()
    return x.to(g_batch.dtype)


def partition_params_for_muon(
    model: nn.Module,
) -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]:
    """Splits parameters into `(muon_2d_hidden_layers, adamw_decay, adamw_nodecay)` (`WA-4`).

    Muon applies ONLY to 2D hidden `layers.*` linear weight matrices (`min(m, n) >= 16`).
    Input/output projections, Potts/Hopfield/indel/aux heads, skip MLPs, CTMC, and 1D params use AdamW.
    """
    unwrapped = unwrap_model(model)
    muon_params: list[nn.Parameter] = []
    adamw_decay: list[nn.Parameter] = []
    adamw_nodecay: list[nn.Parameter] = []
    for name, p in unwrapped.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("layers.") and p.ndim == 2 and min(p.shape[0], p.shape[1]) >= 16:
            muon_params.append(p)
        elif p.ndim >= 2 and ("ln" not in name) and ("norm" not in name) and ("ctmc" not in name):
            adamw_decay.append(p)
        else:
            adamw_nodecay.append(p)
    return muon_params, adamw_decay, adamw_nodecay


class MuonWithAdamW(torch.optim.Optimizer):
    """Unified `Muon` (2D hidden `layers.*`) + `AdamW` (projections/heads/skips/CTMC/1D) optimizer (`WA-4`).

    Inherits from `torch.optim.Optimizer` with standard `param_groups` and per-param `state` so
    `state_dict()`, `load_state_dict()`, and PyTorch `LambdaLR` schedulers work natively across `--resume`.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        muon_lr: float = 0.02,
        muon_momentum: float = 0.95,
        muon_nesterov: bool = True,
        muon_ns_steps: int = 5,
        muon_weight_decay: float = 0.01,
        adamw_lr: float = 1.0e-3,
        adamw_betas: tuple[float, float] = (0.9, 0.999),
        adamw_eps: float = 1.0e-8,
        adamw_weight_decay: float = 0.01,
        split_head_backbone: bool = False,
    ) -> None:
        groups: list[dict[str, Any]] = []
        if split_head_backbone:
            unwrapped = unwrap_model(model)
            head_dec: list[nn.Parameter] = []
            head_nodec: list[nn.Parameter] = []
            bb_muon: list[nn.Parameter] = []
            bb_dec: list[nn.Parameter] = []
            bb_nodec: list[nn.Parameter] = []
            for name, p in unwrapped.named_parameters():
                if not p.requires_grad:
                    continue
                is_bb = is_v2_backbone_param_name(name)
                if name.startswith("layers.") and p.ndim == 2 and min(p.shape[0], p.shape[1]) >= 16:
                    bb_muon.append(p)
                elif p.ndim >= 2 and ("ln" not in name) and ("norm" not in name) and ("ctmc" not in name):
                    (bb_dec if is_bb else head_dec).append(p)
                else:
                    (bb_nodec if is_bb else head_nodec).append(p)
            for params_g, wd_g, role_g in (
                (head_dec, float(adamw_weight_decay), "head"),
                (head_nodec, 0.0, "head"),
                (bb_dec, float(adamw_weight_decay), "backbone"),
                (bb_nodec, 0.0, "backbone"),
            ):
                if params_g:
                    groups.append(
                        {
                            "params": params_g,
                            "use_muon": False,
                            "param_role": role_g,
                            "lr": float(adamw_lr),
                            "betas": tuple(float(x) for x in adamw_betas),
                            "eps": float(adamw_eps),
                            "weight_decay": wd_g,
                        }
                    )
            if bb_muon:
                groups.append(
                    {
                        "params": bb_muon,
                        "use_muon": True,
                        "param_role": "backbone",
                        "lr": float(muon_lr),
                        "momentum": float(muon_momentum),
                        "nesterov": bool(muon_nesterov),
                        "ns_steps": int(muon_ns_steps),
                        "weight_decay": float(muon_weight_decay),
                    }
                )
        else:
            muon_p, adamw_dec, adamw_nodec = partition_params_for_muon(model)
            if muon_p:
                groups.append(
                    {
                        "params": muon_p,
                        "use_muon": True,
                        "lr": float(muon_lr),
                        "momentum": float(muon_momentum),
                        "nesterov": bool(muon_nesterov),
                        "ns_steps": int(muon_ns_steps),
                        "weight_decay": float(muon_weight_decay),
                    }
                )
            if adamw_dec:
                groups.append(
                    {
                        "params": adamw_dec,
                        "use_muon": False,
                        "lr": float(adamw_lr),
                        "betas": tuple(float(x) for x in adamw_betas),
                        "eps": float(adamw_eps),
                        "weight_decay": float(adamw_weight_decay),
                    }
                )
            if adamw_nodec:
                groups.append(
                    {
                        "params": adamw_nodec,
                        "use_muon": False,
                        "lr": float(adamw_lr),
                        "betas": tuple(float(x) for x in adamw_betas),
                        "eps": float(adamw_eps),
                        "weight_decay": 0.0,
                    }
                )
        super().__init__(groups, defaults={})

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            if group.get("use_muon", False):
                mom = float(group["momentum"])
                nesterov = bool(group["nesterov"])
                ns_steps = int(group["ns_steps"])
                buckets: dict[tuple[torch.device, torch.dtype, tuple[int, int]], list[tuple[Tensor, Tensor, Tensor]]] = {}
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad.to(torch.float32)
                    st = self.state[p]
                    if "momentum_buffer" not in st:
                        st["momentum_buffer"] = torch.zeros_like(g)
                    buf = st["momentum_buffer"]
                    buckets.setdefault((p.device, p.dtype, (int(p.shape[0]), int(p.shape[1]))), []).append((p, g, buf))
                for (_dev, p_dtype, shape_mn), items in buckets.items():
                    ps = [it[0] for it in items]
                    gs = [it[1] for it in items]
                    bufs = [it[2] for it in items]
                    torch._foreach_mul_(bufs, mom)
                    torch._foreach_add_(bufs, gs)
                    us = torch._foreach_add(gs, bufs, alpha=mom) if nesterov else bufs
                    u_stack = torch.stack(us, dim=0)
                    u_ortho = zeropower_via_newtonschulz5_batched(u_stack, steps=ns_steps)
                    u_updates = [t.to(p_dtype) for t in u_ortho.unbind(0)]
                    rms_scale = math.sqrt(max(1.0, float(shape_mn[0]) / float(shape_mn[1])))
                    if wd > 0.0:
                        torch._foreach_mul_(ps, 1.0 - lr * wd)
                    torch._foreach_add_(ps, u_updates, alpha=-lr * rms_scale)
            else:
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])
                adam_buckets: dict[tuple[torch.device, torch.dtype, int], list[tuple[Tensor, Tensor, Tensor, Tensor]]] = {}
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad.to(torch.float32)
                    st = self.state[p]
                    if len(st) == 0:
                        st["step"] = 0
                        st["exp_avg"] = torch.zeros_like(g)
                        st["exp_avg_sq"] = torch.zeros_like(g)
                    st["step"] += 1
                    step_t = int(st["step"])
                    adam_buckets.setdefault((p.device, p.dtype, step_t), []).append(
                        (p, g, st["exp_avg"], st["exp_avg_sq"])
                    )
                for (_dev, p_dtype, step_t), items in adam_buckets.items():
                    ps = [it[0] for it in items]
                    gs = [it[1] for it in items]
                    exp_avgs = [it[2] for it in items]
                    exp_avg_sqs = [it[3] for it in items]
                    torch._foreach_mul_(exp_avgs, beta1)
                    torch._foreach_add_(exp_avgs, gs, alpha=1.0 - beta1)
                    torch._foreach_mul_(exp_avg_sqs, beta2)
                    torch._foreach_addcmul_(exp_avg_sqs, gs, gs, value=1.0 - beta2)
                    bc1 = 1.0 - (beta1**step_t)
                    bc2 = 1.0 - (beta2**step_t)
                    if wd > 0.0:
                        torch._foreach_mul_(ps, 1.0 - lr * wd)
                    denoms = torch._foreach_sqrt(exp_avg_sqs)
                    torch._foreach_div_(denoms, math.sqrt(bc2))
                    torch._foreach_add_(denoms, eps)
                    if p_dtype == torch.float32:
                        torch._foreach_addcdiv_(ps, exp_avgs, denoms, value=-lr / bc1)
                    else:
                        ea_cast = [t.to(p_dtype) for t in exp_avgs]
                        dn_cast = [t.to(p_dtype) for t in denoms]
                        torch._foreach_addcdiv_(ps, ea_cast, dn_cast, value=-lr / bc1)
        return loss


def build_wsd_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    total_steps: int,
    warmup_frac: float = 0.02,
    decay_frac: float = 0.20,
    lr_min_ratio: float = 0.02,
    decay_type: str = "cosine",
    warmup_steps_override: int | None = None,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Warmup-Stable-Decay (`2%` warmup -> `78%` stable -> `20%` cosine/1-sqrt decay) (`WA-4`)."""
    tot = max(int(total_steps), 1)
    if warmup_steps_override is not None and int(warmup_steps_override) > 0:
        w_steps = min(int(warmup_steps_override), tot)
    else:
        w_steps = max(1, int(round(float(warmup_frac) * tot))) if tot > 1 else 0
    d_steps = max(1, int(round(float(decay_frac) * tot))) if tot > 2 else 0
    if w_steps + d_steps > tot:
        d_steps = max(tot - w_steps, 0)
    stable_end = tot - d_steps
    min_r = float(lr_min_ratio)
    d_type = str(decay_type)
    if d_type not in ("cosine", "1-sqrt"):
        raise ValueError(f"Unsupported wsd decay_type={decay_type!r}; expected 'cosine' or '1-sqrt'")

    def _lr_lambda(step: int) -> float:
        s = max(int(step), 0)
        if w_steps > 0 and s < w_steps:
            return max(float(s + 1) / float(w_steps), 1.0e-4)
        if d_steps <= 0 or s < stable_end:
            return 1.0
        prog = min(max(float(s - stable_end) / float(max(d_steps, 1)), 0.0), 1.0)
        if d_type == "1-sqrt":
            rem = 1.0 - math.sqrt(prog)
        else:
            rem = 0.5 * (1.0 + math.cos(math.pi * prog))
        return min_r + (1.0 - min_r) * rem

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


# ---------------------------------------------------------------------------
# Typed Training Config, Strict `--resume`, `--smoke-step` & Main Loop
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class V2TrainConfig:
    """Immutable single-tower training configuration persisted inside `PVVEP02`/`PVVEP04` checkpoints."""

    tower_kind: IndependentTowerKind = IndependentTowerKind.STRUCT_3D
    val_fold: int = 1
    epochs: int = 100
    lr: float = 1.0e-3
    lr_min: float = 2.0e-5
    warmup_steps: int = 500
    weight_decay: float = 1.0e-2
    grad_clip_norm: float = 1.0
    ema_decay: float = 0.999
    amp: str = "bf16"
    compile_model: bool = False
    seed: int = 42
    num_workers: int = 8
    max_nonfinite_steps: int = 20
    eval_every: int = 5
    dev_eval_epochs: tuple[int, ...] = DEFAULT_DEV_EVAL_EPOCHS
    save_snapshot_epochs: tuple[int, ...] = ()
    select_metric: V2SelectMetric | None = None
    partner_dropout_prob: float = 0.50
    pocket_dropout_prob: float = 0.50
    max_smoke_vram_gib: float = DEFAULT_MAX_SMOKE_VRAM_GIB
    max_train_samples: int | None = None
    max_val_samples: int | None = None
    batch: TokenBatchConfig = TokenBatchConfig()
    stratum_weights: StratumWeightsConfig = StratumWeightsConfig()
    dropout_cfg: ModalityDropoutConfig = ModalityDropoutConfig(
        msa_col_mask_prob=0.25,
        shallow_shell_drop_prob=0.50,
    )
    loss_weights: V2LossWeights | None = None
    # WA-1/2/4/5a controls (EvoTowerV4)
    optimizer_kind: str = "adamw"  # "adamw" | "muon"
    muon_lr: float = 0.02
    muon_momentum: float = 0.95
    muon_ns_steps: int = 5
    scheduler_kind: str = "cosine"  # "cosine" | "wsd"
    wsd_warmup_frac: float = 0.02
    wsd_decay_frac: float = 0.20
    wsd_decay_type: str = "cosine"
    pack_tokens: bool = False
    pack_pad_multiple: int = 256
    decoupled_masking: bool = True
    masked_view_prob: float = 0.50
    homolog_k_sub: int = 8
    progressive_crop_len: int | None = None
    progressive_crop_until_epoch: int = 0
    warm_start_ckpt: str | None = None
    head_warmup_epochs: int = 2
    fold_override: str | None = None
    fold_override_sha256: str | None = None
    evo_shell0_dropout_prob: float = 0.0
    profile_steps: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.tower_kind, IndependentTowerKind):
            object.__setattr__(self, "tower_kind", IndependentTowerKind(str(self.tower_kind)))
        if isinstance(self.val_fold, bool) or not isinstance(self.val_fold, int):
            raise ValueError(f"val_fold must be an integer, got {self.val_fold!r}")
        if self.fold_override is None:
            if not (0 <= self.val_fold < NUM_CV_FOLDS):
                raise ValueError(f"val_fold must be in 0..{NUM_CV_FOLDS - 1}, got {self.val_fold}")
        elif self.val_fold < 0:
            raise ValueError(f"val_fold must be >= 0, got {self.val_fold}")
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        if self.amp not in ("bf16", "none"):
            raise ValueError(f"amp must be 'bf16' or 'none', got {self.amp!r}")
        if not (0.0 <= self.ema_decay < 1.0):
            raise ValueError(f"ema_decay must be in [0.0, 1.0), got {self.ema_decay}")
        if self.lr_min <= 0.0 or self.lr_min > self.lr:
            raise ValueError(f"Invalid LR bounds lr={self.lr}, lr_min={self.lr_min}")
        if self.max_nonfinite_steps < 1:
            raise ValueError("max_nonfinite_steps must be >= 1")
        if self.eval_every < 1:
            raise ValueError(f"eval_every must be >= 1, got {self.eval_every}")
        if not (0.0 <= self.partner_dropout_prob <= 1.0):
            raise ValueError(f"partner_dropout_prob must be in [0, 1], got {self.partner_dropout_prob}")
        if not (0.0 <= self.pocket_dropout_prob <= 1.0):
            raise ValueError(f"pocket_dropout_prob must be in [0, 1], got {self.pocket_dropout_prob}")
        if not (0.0 <= self.evo_shell0_dropout_prob <= 1.0):
            raise ValueError(f"evo_shell0_dropout_prob must be in [0, 1], got {self.evo_shell0_dropout_prob}")
        if self.profile_steps < 0:
            raise ValueError(f"profile_steps must be >= 0, got {self.profile_steps}")
        if not math.isfinite(self.max_smoke_vram_gib) or self.max_smoke_vram_gib <= 0.0:
            raise ValueError(f"max_smoke_vram_gib must be finite > 0, got {self.max_smoke_vram_gib}")
        if self.optimizer_kind not in ("adamw", "muon"):
            raise ValueError(f"optimizer_kind must be 'adamw' or 'muon', got {self.optimizer_kind!r}")
        if self.scheduler_kind not in ("cosine", "wsd"):
            raise ValueError(f"scheduler_kind must be 'cosine' or 'wsd', got {self.scheduler_kind!r}")
        if self.homolog_k_sub < 1:
            raise ValueError(f"homolog_k_sub must be >= 1, got {self.homolog_k_sub}")
        if self.head_warmup_epochs < 0:
            raise ValueError(f"head_warmup_epochs must be >= 0, got {self.head_warmup_epochs}")
        if self.fold_override is None and self.fold_override_sha256 is not None:
            raise ValueError(
                "fold_override_sha256 cannot be set when fold_override is None "
                "(refusing to stamp fold_override_sha256 while reading embedded shard fold_ids)"
            )

        metric = (
            default_select_metric_for_tower(self.tower_kind)
            if self.select_metric is None
            else validate_select_metric_for_tower(self.tower_kind, self.select_metric)
        )
        object.__setattr__(self, "select_metric", metric)

        lw = V2LossWeights.for_tower(self.tower_kind) if self.loss_weights is None else self.loss_weights
        if self.tower_kind.is_evo:
            if lw.w_potts_wt != 0.0:
                raise ValueError(f"{self.tower_kind.value} requires w_potts_wt == 0.0, got {lw.w_potts_wt}")
            if lw.msa_supervision_policy is not MsaSupervisionPolicy.NO_UNMASKED_FULL_COPY:
                raise ValueError(f"{self.tower_kind.value} requires MsaSupervisionPolicy.NO_UNMASKED_FULL_COPY")
        object.__setattr__(self, "loss_weights", lw)

    @property
    def resolved_select_metric(self) -> V2SelectMetric:
        assert self.select_metric is not None
        return self.select_metric

    @property
    def resolved_loss_weights(self) -> V2LossWeights:
        assert self.loss_weights is not None
        return self.loss_weights

    def effective_crop_len_for_epoch(self, epoch: int) -> int:
        if (
            self.progressive_crop_len is not None
            and self.progressive_crop_until_epoch > 0
            and int(epoch) <= int(self.progressive_crop_until_epoch)
        ):
            return int(self.progressive_crop_len)
        return int(self.dropout_cfg.max_train_crop_len)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tower_kind": self.tower_kind.value,
            "val_fold": self.val_fold,
            "epochs": self.epochs,
            "lr": self.lr,
            "lr_min": self.lr_min,
            "warmup_steps": self.warmup_steps,
            "weight_decay": self.weight_decay,
            "grad_clip_norm": self.grad_clip_norm,
            "ema_decay": self.ema_decay,
            "amp": self.amp,
            "compile_model": self.compile_model,
            "seed": self.seed,
            "num_workers": self.num_workers,
            "max_nonfinite_steps": self.max_nonfinite_steps,
            "eval_every": self.eval_every,
            "dev_eval_epochs": list(self.dev_eval_epochs),
            "save_snapshot_epochs": list(self.save_snapshot_epochs),
            "select_metric": self.resolved_select_metric.value,
            "partner_dropout_prob": self.partner_dropout_prob,
            "pocket_dropout_prob": self.pocket_dropout_prob,
            "max_smoke_vram_gib": self.max_smoke_vram_gib,
            "max_train_samples": self.max_train_samples,
            "max_val_samples": self.max_val_samples,
            "batch": asdict(self.batch),
            "stratum_weights": asdict(self.stratum_weights),
            "dropout_cfg": asdict(self.dropout_cfg),
            "loss_weights": self.resolved_loss_weights.to_dict(),
            "optimizer_kind": self.optimizer_kind,
            "muon_lr": self.muon_lr,
            "muon_momentum": self.muon_momentum,
            "muon_ns_steps": self.muon_ns_steps,
            "scheduler_kind": self.scheduler_kind,
            "wsd_warmup_frac": self.wsd_warmup_frac,
            "wsd_decay_frac": self.wsd_decay_frac,
            "wsd_decay_type": self.wsd_decay_type,
            "pack_tokens": self.pack_tokens,
            "pack_pad_multiple": self.pack_pad_multiple,
            "decoupled_masking": self.decoupled_masking,
            "masked_view_prob": self.masked_view_prob,
            "homolog_k_sub": self.homolog_k_sub,
            "progressive_crop_len": self.progressive_crop_len,
            "progressive_crop_until_epoch": self.progressive_crop_until_epoch,
            "warm_start_ckpt": self.warm_start_ckpt,
            "head_warmup_epochs": self.head_warmup_epochs,
            "fold_override": self.fold_override,
            "fold_override_sha256": self.fold_override_sha256,
            "evo_shell0_dropout_prob": self.evo_shell0_dropout_prob,
            "profile_steps": self.profile_steps,
        }


def _model_arch_for_cfg(
    tower_kind: IndependentTowerKind,
    model_cfg: Struct3dTowerV2Config | EvoTowerV2Config | EvoTowerV4Config,
) -> str:
    if isinstance(model_cfg, Struct3dTowerV2Config):
        return model_cfg.model_arch
    return tower_kind.model_arch


def _effective_dropout_cfg_for_model(
    model_cfg: Struct3dTowerV2Config | EvoTowerV2Config | EvoTowerV4Config,
    dropout_cfg: ModalityDropoutConfig,
) -> ModalityDropoutConfig:
    """Forces CPU `coord_noise_* = 0.0` whenever GPU-side coordinate jitter is active (zero double-noise)."""
    if isinstance(model_cfg, Struct3dTowerV2Config) and model_cfg.gpu_coord_noise_max > 0.0:
        if dropout_cfg.coord_noise_max_angstrom != 0.0 or dropout_cfg.coord_noise_min_angstrom != 0.0:
            return replace(
                dropout_cfg,
                coord_noise_min_angstrom=0.0,
                coord_noise_max_angstrom=0.0,
            )
    return dropout_cfg


def _build_v2_model(
    tower_kind: IndependentTowerKind,
    model_cfg: Struct3dTowerV2Config | EvoTowerV2Config | EvoTowerV4Config,
) -> Struct3dTowerV2 | EvoTowerV2 | EvoTowerV4:
    if tower_kind is IndependentTowerKind.STRUCT_3D:
        if not isinstance(model_cfg, Struct3dTowerV2Config):
            raise TypeError(f"Expected Struct3dTowerV2Config, got {type(model_cfg).__name__}")
        if isinstance(model_cfg, Struct3dTowerV4Config):
            return Struct3dTowerV4(model_cfg)
        return Struct3dTowerV3(model_cfg) if model_cfg.use_gnm_dynamics else Struct3dTowerV2(model_cfg)
    if tower_kind is IndependentTowerKind.EVO_V6:
        if not isinstance(model_cfg, EvoTowerV6Config):
            raise TypeError(f"Expected EvoTowerV6Config, got {type(model_cfg).__name__}")
        return EvoTowerV6(model_cfg)
    if tower_kind is IndependentTowerKind.EVO_V5:
        if not isinstance(model_cfg, EvoTowerV5Config):
            raise TypeError(f"Expected EvoTowerV5Config, got {type(model_cfg).__name__}")
        return EvoTowerV5(model_cfg)
    if tower_kind is IndependentTowerKind.EVO_V4:
        if not isinstance(model_cfg, EvoTowerV4Config):
            raise TypeError(f"Expected EvoTowerV4Config, got {type(model_cfg).__name__}")
        return EvoTowerV4(model_cfg)
    if not isinstance(model_cfg, EvoTowerV2Config):
        raise TypeError(f"Expected EvoTowerV2Config, got {type(model_cfg).__name__}")
    return EvoTowerV2(model_cfg)


def _build_adamw_split_head_backbone(
    model: nn.Module,
    *,
    lr: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    """AdamW optimizer partitioned into explicit `(head, backbone)` param groups for warm-start head warmup."""
    head_dec: list[nn.Parameter] = []
    head_nodec: list[nn.Parameter] = []
    bb_dec: list[nn.Parameter] = []
    bb_nodec: list[nn.Parameter] = []
    for name, param in unwrap_model(model).named_parameters():
        if not param.requires_grad:
            continue
        no_decay = (
            param.ndim < 2
            or name.endswith(".bias")
            or name.endswith("pssm_blosum_logits")
            or name.endswith("ctmc_pi_logits")
            or name.endswith("ctmc_s_raw_sym")
            or "ln" in name
            or "norm" in name
            or "emb" in name
        )
        is_bb = is_v2_backbone_param_name(name)
        if is_bb:
            (bb_nodec if no_decay else bb_dec).append(param)
        else:
            (head_nodec if no_decay else head_dec).append(param)

    param_groups: list[dict[str, Any]] = []
    for params_g, wd_g, role_g in (
        (head_dec, float(weight_decay), "head"),
        (head_nodec, 0.0, "head"),
        (bb_dec, float(weight_decay), "backbone"),
        (bb_nodec, 0.0, "backbone"),
    ):
        if params_g:
            param_groups.append({"params": params_g, "weight_decay": wd_g, "param_role": role_g})

    all_params = head_dec + head_nodec + bb_dec + bb_nodec
    use_fused = bool(all_params) and all(p.is_cuda for p in all_params)
    if use_fused:
        try:
            return torch.optim.AdamW(
                param_groups,
                lr=lr,
                betas=(0.9, 0.98),
                eps=1.0e-8,
                fused=True,
            )
        except (RuntimeError, ValueError, TypeError):
            pass
    return torch.optim.AdamW(
        param_groups,
        lr=lr,
        betas=(0.9, 0.98),
        eps=1.0e-8,
    )


def _build_v2_optimizer(
    model: nn.Module,
    train_cfg: V2TrainConfig,
    *,
    split_head_backbone: bool = False,
) -> torch.optim.Optimizer:
    if train_cfg.optimizer_kind == "muon":
        return MuonWithAdamW(
            model,
            muon_lr=train_cfg.muon_lr,
            muon_momentum=train_cfg.muon_momentum,
            muon_ns_steps=train_cfg.muon_ns_steps,
            muon_weight_decay=train_cfg.weight_decay,
            adamw_lr=train_cfg.lr,
            adamw_weight_decay=train_cfg.weight_decay,
            split_head_backbone=split_head_backbone,
        )
    if split_head_backbone:
        return _build_adamw_split_head_backbone(model, lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)
    return build_optimizer(model, lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)


def _build_v2_scheduler(
    optimizer: torch.optim.Optimizer,
    train_cfg: V2TrainConfig,
    total_steps_est: int,
    *,
    epoch_state: dict[str, int] | None = None,
    head_warmup_epochs: int = 0,
    backbone_lr_scale: float = _WARM_START_BACKBONE_LR_SCALE,
) -> torch.optim.lr_scheduler.LambdaLR:
    lr_min_ratio = train_cfg.lr_min / train_cfg.lr
    has_backbone_split = (
        head_warmup_epochs > 0
        and epoch_state is not None
        and any(g.get("param_role") == "backbone" for g in optimizer.param_groups)
    )
    if not has_backbone_split:
        if train_cfg.scheduler_kind == "wsd":
            return build_wsd_scheduler(
                optimizer,
                total_steps=total_steps_est,
                warmup_frac=train_cfg.wsd_warmup_frac,
                decay_frac=train_cfg.wsd_decay_frac,
                lr_min_ratio=lr_min_ratio,
                decay_type=train_cfg.wsd_decay_type,
            )
        return build_cosine_scheduler(
            optimizer,
            warmup_steps=train_cfg.warmup_steps,
            total_steps=total_steps_est,
            lr_min_ratio=lr_min_ratio,
        )

    tot = max(int(total_steps_est), 1)
    min_r = float(lr_min_ratio)
    if train_cfg.scheduler_kind == "wsd":
        w_steps = max(1, int(round(float(train_cfg.wsd_warmup_frac) * tot))) if tot > 1 else 0
        d_steps = max(1, int(round(float(train_cfg.wsd_decay_frac) * tot))) if tot > 2 else 0
        if w_steps + d_steps > tot:
            d_steps = max(tot - w_steps, 0)
        stable_end = tot - d_steps
        d_type = str(train_cfg.wsd_decay_type)

        def _base_lambda(step: int) -> float:
            s = max(int(step), 0)
            if w_steps > 0 and s < w_steps:
                return max(float(s + 1) / float(w_steps), 1.0e-4)
            if d_steps <= 0 or s < stable_end:
                return 1.0
            prog = min(max(float(s - stable_end) / float(max(d_steps, 1)), 0.0), 1.0)
            rem = (1.0 - math.sqrt(prog)) if d_type == "1-sqrt" else (0.5 * (1.0 + math.cos(math.pi * prog)))
            return min_r + (1.0 - min_r) * rem
    else:
        warm = min(max(int(train_cfg.warmup_steps), 0), tot)

        def _base_lambda(step: int) -> float:
            s = max(int(step), 0)
            if warm > 0 and s < warm:
                return float(s + 1) / float(warm)
            denom = max(tot - warm, 1)
            prog = min(max(float(s - warm) / float(denom), 0.0), 1.0)
            return min_r + 0.5 * (1.0 - min_r) * (1.0 + math.cos(math.pi * prog))

    assert epoch_state is not None
    hw_ep = int(head_warmup_epochs)
    bb_sc = float(backbone_lr_scale)

    def _head_lambda(step: int) -> float:
        return _base_lambda(step)

    def _backbone_lambda(step: int) -> float:
        mult = bb_sc if int(epoch_state["epoch"]) <= hw_ep else 1.0
        return _base_lambda(step) * mult

    lambdas = [
        (_backbone_lambda if g.get("param_role") == "backbone" else _head_lambda)
        for g in optimizer.param_groups
    ]
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambdas)


def load_warm_start_checkpoint(
    model: nn.Module,
    ckpt_path: str | Path,
    *,
    tower_kind: IndependentTowerKind,
    model_cfg: Struct3dTowerV2Config | EvoTowerV2Config | EvoTowerV4Config,
    ema: ModelEma | None = None,
    device: torch.device | None = None,
    use_raw_weights: bool = False,
) -> dict[str, Any]:
    """Fail-closed warm-start loader (`INV-V60-TRAIN-2`): verifies architecture/keys & initializes EMA from loaded weights."""
    cp = Path(ckpt_path)
    ckpt = torch.load(cp, map_location="cpu", weights_only=False)
    expected_arch = _model_arch_for_cfg(tower_kind, model_cfg)
    saved_arch = ckpt.get("model_arch")
    if saved_arch is not None and str(saved_arch) != expected_arch:
        raise ValueError(
            f"--warm-start-ckpt model_arch mismatch: checkpoint has {saved_arch!r}, expected {expected_arch!r}"
        )
    saved_tower = ckpt.get("tower_kind")
    if saved_tower is not None and str(saved_tower) != tower_kind.value:
        raise ValueError(
            f"--warm-start-ckpt tower_kind mismatch: checkpoint has {saved_tower!r}, expected {tower_kind.value!r}"
        )
    saved_m = ckpt.get("model_config")
    if isinstance(saved_m, dict):
        cur_m = model_cfg.to_dict()
        for key in ("hidden_dim", "msg_dim", "ffn_dim", "j_head_hidden", "num_layers", "k_neighbors"):
            if key in saved_m and saved_m[key] != cur_m.get(key):
                raise ValueError(
                    f"--warm-start-ckpt model_config mismatch on {key}: checkpoint has {saved_m[key]}, current has {cur_m.get(key)}"
                )
        if tower_kind is IndependentTowerKind.STRUCT_3D:
            if "use_gnm_dynamics" in saved_m and bool(saved_m["use_gnm_dynamics"]) != bool(cur_m.get("use_gnm_dynamics")):
                raise ValueError(
                    f"--warm-start-ckpt model_config mismatch on use_gnm_dynamics: "
                    f"checkpoint has {saved_m['use_gnm_dynamics']}, current has {cur_m.get('use_gnm_dynamics')}"
                )
        elif tower_kind.is_evo_v4_or_v5:
            for key in ("j_low_rank", "hopfield_rank", "use_gauss_dca_skip"):
                if key in saved_m and saved_m[key] != cur_m.get(key):
                    raise ValueError(
                        f"--warm-start-ckpt model_config mismatch on {key}: "
                        f"checkpoint has {saved_m[key]}, current has {cur_m.get(key)}"
                    )

    if use_raw_weights or ckpt.get("ema_state_dict") is None:
        if "model_state_dict" not in ckpt or ckpt["model_state_dict"] is None:
            raise ValueError(f"--warm-start-ckpt {cp} missing 'model_state_dict'")
        raw_sd = ckpt["model_state_dict"]
        weights_source = "raw" if use_raw_weights else str(ckpt.get("weights_source", "model_state_dict"))
    else:
        raw_sd = ckpt["ema_state_dict"]
        weights_source = "ema"

    src_sd = clean_v2_state_dict(raw_sd)
    missing, unexpected = unwrap_model(model).load_state_dict(src_sd, strict=False)
    bad_missing = [k for k in missing if not _is_v2_aux_state_key(k)]
    bad_unexpected = [k for k in unexpected if not _is_v2_aux_state_key(k)]
    if bad_missing or bad_unexpected:
        raise ValueError(
            f"--warm-start-ckpt {cp} unexpected architectural key mismatch: "
            f"missing_non_aux={bad_missing}, unexpected_non_aux={bad_unexpected}"
        )

    if ema is not None:
        dev = device if device is not None else next(unwrap_model(model).parameters()).device
        live_params = dict(unwrap_model(model).named_parameters())
        for name, sp in ema.shadow.items():
            if name in live_params:
                sp.copy_(live_params[name].detach().to(dtype=torch.float32, device=dev))
        ema.num_updates = 0

    return {
        "warm_start_ckpt": str(cp),
        "weights_source": weights_source,
        "source_epoch": ckpt.get("epoch"),
        "missing_aux_keys": list(missing),
        "unexpected_aux_keys": list(unexpected),
    }


def _estimate_total_steps(train_sampler: V2TokenBudgetBatchSampler, train_cfg: V2TrainConfig) -> int:
    """Exact two-phase total_steps accounting for WA-5a progressive crop & resume parity."""
    orig_max_len = train_sampler.max_effective_len
    try:
        if (
            train_cfg.progressive_crop_len is not None
            and train_cfg.progressive_crop_until_epoch > 0
            and int(train_cfg.progressive_crop_len) != int(train_cfg.dropout_cfg.max_train_crop_len)
        ):
            n_p1 = min(int(train_cfg.epochs), int(train_cfg.progressive_crop_until_epoch))
            n_p2 = max(int(train_cfg.epochs) - n_p1, 0)
            train_sampler.set_max_effective_len(int(train_cfg.progressive_crop_len))
            s_p1 = max(len(train_sampler), 1)
            train_sampler.set_max_effective_len(int(train_cfg.dropout_cfg.max_train_crop_len))
            s_p2 = max(len(train_sampler), 1)
            return max(n_p1 * s_p1 + n_p2 * s_p2, 1)
        train_sampler.set_max_effective_len(int(train_cfg.dropout_cfg.max_train_crop_len))
        return max(len(train_sampler), 1) * int(train_cfg.epochs)
    finally:
        train_sampler.set_max_effective_len(orig_max_len)


def validate_v2_resume_compat(
    ckpt: dict[str, Any],
    model_cfg: Struct3dTowerV2Config | EvoTowerV2Config | EvoTowerV4Config,
    train_cfg: V2TrainConfig,
    *,
    current_fold_override_sha256: str | None = None,
) -> None:
    """Fail-closed `--resume` compatibility check over `(model_arch, tower_kind, model_config, val_fold, select_metric_name)`."""
    expected_arch = _model_arch_for_cfg(train_cfg.tower_kind, model_cfg)
    saved_arch = ckpt.get("model_arch") or (ckpt.get("model_config") or {}).get("model_arch")
    if saved_arch != expected_arch:
        raise ValueError(
            f"--resume model_arch mismatch: checkpoint has {saved_arch!r}, expected {expected_arch!r}"
        )
    saved_tower = ckpt.get("tower_kind") or (ckpt.get("model_config") or {}).get("tower_kind")
    if saved_tower != train_cfg.tower_kind.value:
        raise ValueError(
            f"--resume tower_kind mismatch: checkpoint has {saved_tower!r}, expected {train_cfg.tower_kind.value!r}"
        )

    saved_m = ckpt.get("model_config", {})
    cur_m = model_cfg.to_dict()
    compare_keys = [
        "hidden_dim",
        "msg_dim",
        "ffn_dim",
        "j_head_hidden",
        "global_ctx_bottleneck",
        "num_layers",
        "k_neighbors",
        "max_rel_pos",
    ]
    if train_cfg.tower_kind is IndependentTowerKind.STRUCT_3D:
        compare_keys.extend(["partner_k_neighbors", "max_partner_nodes", "num_rbf"])
    elif train_cfg.tower_kind.is_evo_v4_or_v5:
        compare_keys.extend(["j_low_rank", "hopfield_rank"])
    for key in compare_keys:
        if int(saved_m.get(key, -1)) != int(cur_m[key]):
            raise ValueError(
                f"--resume model_config mismatch on {key}: checkpoint has {saved_m.get(key)}, current has {cur_m[key]}"
            )
    if train_cfg.tower_kind is IndependentTowerKind.STRUCT_3D:
        if bool(saved_m.get("use_gnm_dynamics", False)) != bool(cur_m.get("use_gnm_dynamics", False)):
            raise ValueError(
                f"--resume model_config mismatch on use_gnm_dynamics: "
                f"checkpoint has {saved_m.get('use_gnm_dynamics', False)}, current has {cur_m.get('use_gnm_dynamics', False)}"
            )
    if train_cfg.tower_kind.is_evo_v4_or_v5:
        if bool(saved_m.get("use_gauss_dca_skip", False)) != bool(cur_m.get("use_gauss_dca_skip", False)):
            raise ValueError(
                f"--resume model_config mismatch on use_gauss_dca_skip: "
                f"checkpoint has {saved_m.get('use_gauss_dca_skip')}, current has {cur_m.get('use_gauss_dca_skip')}"
            )
        if bool(saved_m.get("use_blosum_pca4_edge", False)) != bool(cur_m.get("use_blosum_pca4_edge", False)):
            raise ValueError(
                f"--resume model_config mismatch on use_blosum_pca4_edge: "
                f"checkpoint has {saved_m.get('use_blosum_pca4_edge', False)}, "
                f"current has {cur_m.get('use_blosum_pca4_edge', False)}"
            )
    if train_cfg.tower_kind is IndependentTowerKind.EVO_MSA:
        for bkey in (
            "use_pssm_skip",
            "use_clade_skip",
            "use_pssm_blosum",
            "use_js_shrink",
            "use_gemme_wtfree",
            "use_pssm_ctmc",
            "use_fast_potts",
        ):
            if bool(saved_m.get(bkey, False)) != bool(cur_m.get(bkey, False)):
                raise ValueError(
                    f"--resume model_config mismatch on {bkey}: "
                    f"checkpoint has {saved_m.get(bkey, False)}, current has {cur_m.get(bkey, False)}"
                )
        if int(saved_m.get("j_low_rank", 0)) != int(cur_m.get("j_low_rank", 0)):
            raise ValueError(
                f"--resume model_config mismatch on j_low_rank: "
                f"checkpoint has {saved_m.get('j_low_rank', 0)}, current has {cur_m.get('j_low_rank', 0)}"
            )

    saved_t = ckpt.get("train_config", {})
    if int(saved_t.get("val_fold", -1)) != train_cfg.val_fold:
        raise ValueError(
            f"--resume val_fold mismatch: checkpoint has {saved_t.get('val_fold')}, current has {train_cfg.val_fold}"
        )
    if str(saved_t.get("optimizer_kind", "adamw")) != train_cfg.optimizer_kind:
        raise ValueError(
            f"--resume optimizer_kind mismatch: checkpoint has {saved_t.get('optimizer_kind', 'adamw')!r}, "
            f"current has {train_cfg.optimizer_kind!r}"
        )

    saved_metric = ckpt.get("select_metric_name", saved_t.get("select_metric"))
    if saved_metric != train_cfg.resolved_select_metric.value:
        raise ValueError(
            f"--resume select_metric_name mismatch: checkpoint has {saved_metric!r}, "
            f"current has {train_cfg.resolved_select_metric.value!r}"
        )

    saved_fo_sha = ckpt.get("fold_override_sha256") or saved_t.get("fold_override_sha256")
    eff_cur_fo_sha = (
        current_fold_override_sha256
        if current_fold_override_sha256 is not None
        else train_cfg.fold_override_sha256
    )
    validate_fold_override_sha256_match(saved_fo_sha, eff_cur_fo_sha, context="--resume")


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    _atomic_write_bytes(path, (json.dumps(payload, indent=2) + "\n").encode("utf-8"))


def is_authoritative_v2_eval_best(
    eval_best_path: Path,
    best_ckpt_path: Path,
    *,
    expected_arch: str,
    expected_select_metric: str,
) -> bool:
    if not eval_best_path.is_file() or not best_ckpt_path.is_file():
        return False
    try:
        data = json.loads(eval_best_path.read_text(encoding="utf-8"))
        best_ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
    except Exception:
        return False
    if not isinstance(data, dict) or not isinstance(best_ckpt, dict):
        return False
    meta = data.get("checkpoint_meta")
    if not isinstance(meta, dict):
        return False
    ckpt_fo_sha = best_ckpt.get("fold_override_sha256") or (best_ckpt.get("train_config") or {}).get(
        "fold_override_sha256"
    )
    return (
        meta.get("model_arch") == expected_arch
        and meta.get("select_metric_name") == expected_select_metric
        and meta.get("best_epoch") == best_ckpt.get("best_epoch", best_ckpt.get("epoch"))
        and meta.get("best_step") == best_ckpt.get("best_step", best_ckpt.get("global_step"))
        and meta.get("fold_override_sha256") == ckpt_fo_sha
    )


def finalize_v2_eval_best_json(
    *,
    out_dir: Path,
    tower_kind: IndependentTowerKind,
    model_cfg: Struct3dTowerV2Config | EvoTowerV2Config,
    train_cfg: V2TrainConfig,
    shard_dir: str | Path,
    shard_files: tuple[str, ...],
    val_metas: list[V2SampleIndexMeta],
    device: torch.device,
    use_bf16: bool,
    dev_panel: PreloadedV2DevPanel | None = None,
    multiprocessing_context: Any = None,
) -> dict[str, Any] | None:
    """Authoritative post-training `eval_best.json` finalization from `best.pt` EMA weights."""
    best_ckpt_path = out_dir / "best.pt"
    eval_best_path = out_dir / "eval_best.json"
    if not best_ckpt_path.is_file():
        return None
    expected_arch = _model_arch_for_cfg(tower_kind, model_cfg)
    if is_authoritative_v2_eval_best(
        eval_best_path,
        best_ckpt_path,
        expected_arch=expected_arch,
        expected_select_metric=train_cfg.resolved_select_metric.value,
    ):
        return json.loads(eval_best_path.read_text(encoding="utf-8"))

    best_ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
    eval_model = _build_v2_model(tower_kind, model_cfg).to(device)
    raw_sd = best_ckpt.get("ema_state_dict") or best_ckpt["model_state_dict"]
    eval_model.load_state_dict(clean_v2_state_dict(raw_sd), strict=True)
    eval_model.eval()

    val_report = evaluate_v2_tower_validation(
        model=eval_model,
        shard_dir=shard_dir,
        shard_files=shard_files,
        val_metas=val_metas,
        tower_kind=tower_kind,
        device=device,
        eval_max_tokens=train_cfg.batch.eval_max_tokens,
        max_batch_size=train_cfg.batch.max_batch_size,
        num_workers=train_cfg.num_workers,
        use_bf16=use_bf16,
        multiprocessing_context=multiprocessing_context,
    )
    dev_report: dict[str, Any] | None = None
    dev_error: str | None = None
    if dev_panel is not None:
        try:
            dev_report = evaluate_preloaded_v2_dev_panel(
                eval_model,
                dev_panel,
                device=device,
                amp_mode="bf16" if use_bf16 else "none",
                max_tokens=train_cfg.batch.eval_max_tokens,
            )
        except Exception as err:
            dev_error = f"{type(err).__name__}: {err}"
            print(f"[train_v2] WARNING: final dev_eval failed: {dev_error}", file=sys.stderr, flush=True)

    final_report: dict[str, Any] = {
        "schema_version": "PVVEP02_EVAL_BEST_V1",
        "model_arch": expected_arch,
        "tower_kind": tower_kind.value,
        "checkpoint_meta": {
            "model_arch": expected_arch,
            "tower_kind": tower_kind.value,
            "best_epoch": best_ckpt.get("best_epoch", best_ckpt.get("epoch")),
            "best_step": best_ckpt.get("best_step", best_ckpt.get("global_step")),
            "weights_source": (
                "ema" if best_ckpt.get("ema_state_dict") is not None else best_ckpt.get("weights_source", "raw")
            ),
            "select_metric_name": best_ckpt.get("select_metric_name"),
            "best_val_metric": best_ckpt.get("best_val_metric"),
            "fold_override_sha256": best_ckpt.get("fold_override_sha256")
            or (best_ckpt.get("train_config") or {}).get("fold_override_sha256"),
        },
        "param_counts": count_v2_parameters(eval_model),
        "val": val_report,
        "dev_eval": dev_report,
        "dev_eval_error": dev_error,
    }
    _write_json_atomic(eval_best_path, final_report)
    del eval_model
    return final_report


def run_v2_smoke_step(
    *,
    shards_dir: str | Path,
    model_cfg: Struct3dTowerV2Config | EvoTowerV2Config | EvoTowerV4Config,
    train_cfg: V2TrainConfig,
    device: torch.device,
) -> dict[str, Any]:
    """Runs 1 worst-case padded/packed-token forward + backward + grad-clip + finiteness check."""
    torch.set_num_threads(1)
    seed_everything(train_cfg.seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    tower_kind = train_cfg.tower_kind
    model_arch = _model_arch_for_cfg(tower_kind, model_cfg)
    eff_dropout_cfg = _effective_dropout_cfg_for_model(model_cfg, train_cfg.dropout_cfg)
    use_pack = tower_kind.is_evo_v4_or_v5 and bool(train_cfg.pack_tokens)
    max_p = model_cfg.max_partner_nodes if isinstance(model_cfg, Struct3dTowerV2Config) else 0
    active_fold_override: FoldOverrideMap | None = (
        load_fold_override(train_cfg.fold_override, expected_num_folds=None)
        if train_cfg.fold_override is not None
        else None
    )
    if active_fold_override is not None:
        active_fold_override.validate_val_fold(train_cfg.val_fold)
        eff_num_folds = active_fold_override.num_folds
    else:
        eff_num_folds = NUM_CV_FOLDS
    train_folds = {f for f in range(eff_num_folds) if f != train_cfg.val_fold}
    if active_fold_override is not None and train_cfg.fold_override_sha256 is not None:
        validate_fold_override_sha256_match(
            train_cfg.fold_override_sha256,
            active_fold_override.sha256_hex,
            context="--smoke-step",
        )
    shard_files, train_metas = scan_v2_corpus_metadata(
        shards_dir,
        tower_kind=tower_kind,
        folds=train_folds,
        max_samples=train_cfg.max_train_samples,
        max_partner_nodes=max_p,
        fold_override=active_fold_override,
    )
    if not train_metas:
        raise ValueError(f"No {tower_kind.value} training records found in {shards_dir} for folds={sorted(train_folds)}")

    train_ds = V2TowerShardDataset(
        shard_dir=shards_dir,
        shard_files=shard_files,
        metas=train_metas,
        tower_kind=tower_kind,
        model_cfg=model_cfg,
        is_training=True,
        dropout_cfg=eff_dropout_cfg,
        partner_dropout_prob=train_cfg.partner_dropout_prob,
        pocket_dropout_prob=train_cfg.pocket_dropout_prob,
        base_seed=train_cfg.seed,
        homolog_k_sub=train_cfg.homolog_k_sub,
        decoupled_masking=train_cfg.decoupled_masking,
        masked_view_prob=train_cfg.masked_view_prob,
        progressive_crop_len=train_cfg.progressive_crop_len,
        progressive_crop_until_epoch=train_cfg.progressive_crop_until_epoch,
        evo_shell0_dropout_prob=train_cfg.evo_shell0_dropout_prob,
    )
    sampler = V2TokenBudgetBatchSampler(
        metas=train_metas,
        tower_kind=tower_kind,
        max_tokens=train_cfg.batch.max_tokens,
        max_batch_size=train_cfg.batch.max_batch_size,
        max_effective_len=train_cfg.effective_crop_len_for_epoch(1),
        max_partner_nodes=max_p,
        stratum_weights=train_cfg.stratum_weights,
        shuffle=True,
        seed=train_cfg.seed,
        bucket_jitter=train_cfg.batch.bucket_jitter,
        include_epoch=True,
        pack_mode=use_pack,
    )
    sampler.set_epoch(1)
    batches = sampler.build_batches()
    if not batches:
        raise RuntimeError("Empty training sampler during --smoke-step")

    def _cost(idxs: list[int]) -> int:
        if use_pack:
            return sum(sampler.effective_len(train_metas[i]) for i in idxs)
        max_l = max(sampler.effective_len(train_metas[i]) for i in idxs)
        return len(idxs) * max_l

    ranked_batches = sorted(batches, key=_cost, reverse=True)
    peak_idxs = ranked_batches[0]
    smoke_batches_cpu = [
        _collate_for_tower(tower_kind, pack_tokens=use_pack, pad_multiple=train_cfg.pack_pad_multiple)(
            [train_ds[EpochSampleIndex(i, 1, None)] for i in peak_idxs]
        )
    ]
    if train_cfg.compile_model and len(ranked_batches) >= 2:
        second_idxs = ranked_batches[1]
        smoke_batches_cpu.append(
            _collate_for_tower(tower_kind, pack_tokens=use_pack, pad_multiple=train_cfg.pack_pad_multiple)(
                [train_ds[EpochSampleIndex(i, 1, None)] for i in second_idxs]
            )
        )
    train_ds.close()
    batch_cpu = smoke_batches_cpu[0]

    model = _build_v2_model(tower_kind, model_cfg).to(device)
    if train_cfg.warm_start_ckpt is not None:
        load_warm_start_checkpoint(
            model,
            train_cfg.warm_start_ckpt,
            tower_kind=tower_kind,
            model_cfg=model_cfg,
            device=device,
        )
    model.train()
    use_head_warmup = (train_cfg.warm_start_ckpt is not None) and (int(train_cfg.head_warmup_epochs) > 0)
    optimizer = _build_v2_optimizer(model, train_cfg, split_head_backbone=use_head_warmup)
    amp_enabled = (train_cfg.amp == "bf16") and (device.type == "cuda")
    lw = train_cfg.resolved_loss_weights
    use_aux = (
        ((tower_kind is IndependentTowerKind.STRUCT_3D) or bool(getattr(model_cfg, "use_priv3d_aux", False)))
        and lw.any_aux_enabled()
    )
    fwd_callable: Any = (
        torch.compile(model, dynamic=True)
        if (train_cfg.compile_model and hasattr(torch, "compile"))
        else model
    )

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    step_finite = True
    grad_norm = torch.tensor(0.0, device=device)
    total_loss_smoke = torch.tensor(0.0, device=device)
    for cur_batch_cpu in smoke_batches_cpu:
        optimizer.zero_grad(set_to_none=True)
        batch = _move_batch(cur_batch_cpu, device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            outputs = fwd_callable(batch, return_aux=use_aux)
        if tower_kind.is_evo_v4_or_v5:
            loss_bd = compute_evo_v4_losses(outputs, batch, lw, decoupled_masking=train_cfg.decoupled_masking)
        else:
            active_h = tuple(
                s
                for s in range(int(cur_batch_cpu["homolog_valid"].shape[1]))
                if bool(cur_batch_cpu["homolog_valid"][:, s].any().item())
            )
            loss_bd = compute_v2_tower_losses(
                outputs, batch, lw, tower_kind=tower_kind, active_homolog_slots=active_h
            )
        raw_model_smoke = unwrap_model(model)
        total_loss_smoke = loss_bd.total
        if isinstance(raw_model_smoke, Struct3dTowerV4):
            total_loss_smoke = total_loss_smoke + raw_model_smoke.compute_phys_skip_l2_anchor_loss()
        total_loss_smoke.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=train_cfg.grad_clip_norm)
        cur_finite = bool((torch.isfinite(total_loss_smoke.detach()) & torch.isfinite(grad_norm)).item())
        step_finite = step_finite and cur_finite
        if cur_finite:
            optimizer.step()
        else:
            optimizer.zero_grad(set_to_none=True)
            break

    if device.type == "cuda":
        torch.cuda.synchronize()
        peak_vram_gib = float(torch.cuda.max_memory_allocated(device)) / float(1024 ** 3)
    else:
        peak_vram_gib = 0.0
    elapsed = time.perf_counter() - t0

    if use_pack:
        bsz_s = int(batch_cpu["num_proteins"])
        nmax_s = int(batch_cpu["n_pad"])
        padded_tokens = int(batch_cpu["n_pad"])
    else:
        bsz_s = int(batch_cpu["res_mask"].shape[0])
        nmax_s = (
            int(batch_cpu["query_mask"].shape[1])
            if tower_kind is IndependentTowerKind.STRUCT_3D
            else int(batch_cpu["res_mask"].shape[1])
        )
        padded_tokens = bsz_s * nmax_s
    summary = {
        "smoke_step": True,
        "model_arch": model_arch,
        "tower_kind": tower_kind.value,
        "cpu_coord_noise_max_angstrom": float(eff_dropout_cfg.coord_noise_max_angstrom),
        "gpu_coord_noise_max_angstrom": (
            float(model_cfg.gpu_coord_noise_max) if isinstance(model_cfg, Struct3dTowerV2Config) else 0.0
        ),
        "param_counts": count_v2_parameters(model),
        "batch_size": bsz_s,
        "padded_node_len_max": nmax_s,
        "padded_tokens": padded_tokens,
        "loss_total": float(loss_bd.total.detach().item()),
        "loss_terms": loss_bd.as_float_dict(),
        "grad_norm": float(grad_norm.detach().item()),
        "step_finite": step_finite,
        "peak_vram_gib": round(peak_vram_gib, 3),
        "max_smoke_vram_gib": float(train_cfg.max_smoke_vram_gib),
        "elapsed_secs": round(elapsed, 3),
    }
    if not step_finite:
        raise RuntimeError(f"--smoke-step detected non-finite loss or gradient: {summary}")
    if peak_vram_gib >= train_cfg.max_smoke_vram_gib:
        raise RuntimeError(
            f"--smoke-step exceeded VRAM cap ({peak_vram_gib:.3f} GiB >= {train_cfg.max_smoke_vram_gib:.3f} GiB): {summary}"
        )
    return summary


def _compute_v2_profile_schedule(profile_steps: int, steps_in_epoch: int) -> tuple[int, int, int]:
    """Returns `(wait, warmup, active)` for single-window Epoch-1 profiling (`wait=2, warmup=2` default)."""
    n_act = max(int(profile_steps), 1)
    total = max(int(steps_in_epoch), 1)
    if total >= 4 + n_act:
        return (2, 2, n_act)
    if total >= 2 + n_act:
        rem = total - n_act
        warmup = min(2, max(1, rem // 2))
        wait = rem - warmup
        return (wait, warmup, n_act)
    if total >= 2:
        return (0, 1, max(1, min(n_act, total - 1)))
    return (0, 0, 1)


def _atomic_export_profiler_stacks(prof: Any, target_path: Path, metric: str) -> bool:
    """Atomically writes collapsed flame-graph stacks via `prof.export_stacks` (`INV-VEP-PROFILE-1`)."""
    pid = os.getpid()
    tmp_path = target_path.parent / f".tmp_{target_path.name}.{pid}"
    try:
        prof.export_stacks(str(tmp_path), metric)
        if not tmp_path.is_file():
            tmp_path.write_text("", encoding="utf-8")
        with tmp_path.open("rb+") as fh:
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target_path)
        _fsync_parent_dir(target_path)
        return True
    except Exception as err:
        tmp_path.unlink(missing_ok=True)
        print(
            f"[train_v2] WARNING: profiler export_stacks({metric!r}) skipped: {type(err).__name__}: {err}",
            file=sys.stderr,
            flush=True,
        )
        return False


def _export_v2_profiler_artifacts(prof: Any, out_dir: Path, device: torch.device) -> None:
    """Atomically writes `profile_trace.json.gz`, `profile_summary.txt`, and flame-graph `.stacks`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pid = os.getpid()
    tmp_json = out_dir / f".tmp_profile_trace.json.{pid}"
    tmp_gz = out_dir / f".tmp_profile_trace.json.gz.{pid}"
    trace_gz = out_dir / "profile_trace.json.gz"
    try:
        prof.export_chrome_trace(str(tmp_json))
        with open(tmp_json, "rb") as src_fh, open(tmp_gz, "wb") as raw_gz_fh:
            with gzip.GzipFile(filename="profile_trace.json", mode="wb", fileobj=raw_gz_fh, compresslevel=6) as gz_fh:
                shutil.copyfileobj(src_fh, gz_fh, length=1 << 20)
            raw_gz_fh.flush()
            os.fsync(raw_gz_fh.fileno())
        os.replace(tmp_gz, trace_gz)
        _fsync_parent_dir(trace_gz)
    except BaseException:
        tmp_gz.unlink(missing_ok=True)
        raise
    finally:
        tmp_json.unlink(missing_ok=True)

    avgs = prof.key_averages()
    sections: list[str] = []
    if device.type == "cuda":
        sections.append("=== Top-25 Operators by self_cuda_time_total ===")
        sections.append(avgs.table(sort_by="self_cuda_time_total", row_limit=25))
    sections.append("=== Top-25 Operators by self_cpu_time_total ===")
    sections.append(avgs.table(sort_by="self_cpu_time_total", row_limit=25))
    sections.append("=== Top-25 Operators by cpu_time_total ===")
    sections.append(avgs.table(sort_by="cpu_time_total", row_limit=25))
    summary_text = "\n\n".join(sections) + "\n"
    _atomic_write_bytes(out_dir / "profile_summary.txt", summary_text.encode("utf-8"))

    _atomic_export_profiler_stacks(prof, out_dir / "profile_flame_cpu.stacks", "self_cpu_time_total")
    if device.type == "cuda":
        _atomic_export_profiler_stacks(prof, out_dir / "profile_flame_cuda.stacks", "self_cuda_time_total")


def _extract_s3d_v4_phys_skip_metrics(raw_model: nn.Module) -> tuple[dict[str, float], float] | None:
    """Returns `(phys_skip_weights_dict, phys_skip_anchor_loss)` for `Struct3dTowerV4`, else `None`."""
    if not isinstance(raw_model, Struct3dTowerV4):
        return None
    with torch.no_grad():
        vals = [float(x) for x in raw_model.effective_phys_skip_weights().detach().cpu().tolist()]
        anchor_val = float(raw_model.compute_phys_skip_l2_anchor_loss().detach().cpu().item())
    names = ("lambda_mj_h", "lambda_mj_j", "lambda_helix", "lambda_sheet", "lambda_pos_phi")
    return ({k: v for k, v in zip(names, vals)}, anchor_val)


def train_v2_model(
    *,
    shards_dir: str | Path,
    out_dir: str | Path,
    model_cfg: Struct3dTowerV2Config | EvoTowerV2Config | EvoTowerV4Config,
    train_cfg: V2TrainConfig,
    device: torch.device,
    dev_dir: str | Path | None = None,
    dev_pvvshd_dir: str | Path | None = None,
    resume_path: str | Path | None = None,
    warm_start_ckpt: str | Path | None = None,
    hf_checkpoint_repo: str | None = None,
    hf_subdir: str = "checkpoints",
) -> dict[str, Any]:
    """Runs crash-resumable single-tower `PVVEP02`/`PVVEP04` training with WA-1/2/4/5a, warm-start & dev eval."""
    eff_warm_start = warm_start_ckpt if warm_start_ckpt is not None else train_cfg.warm_start_ckpt
    if resume_path is not None and eff_warm_start is not None:
        raise ValueError("--resume and --warm-start-ckpt are mutually exclusive")
    _pin_single_thread_blas_env()
    torch.set_num_threads(1)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    sweep_orphan_temps(out_p)

    tower_kind = train_cfg.tower_kind
    model_arch = _model_arch_for_cfg(tower_kind, model_cfg)
    eff_dropout_cfg = _effective_dropout_cfg_for_model(model_cfg, train_cfg.dropout_cfg)
    use_pack = tower_kind.is_evo_v4_or_v5 and bool(train_cfg.pack_tokens)
    select_metric = train_cfg.resolved_select_metric
    lw = train_cfg.resolved_loss_weights
    max_p = model_cfg.max_partner_nodes if isinstance(model_cfg, Struct3dTowerV2Config) else 0

    # Fail-fast startup preload of `--dev-dir` BEFORE Epoch 1 & before spawning workers.
    dev_panel: PreloadedV2DevPanel | None = None
    if dev_dir is not None:
        dev_panel = preload_v2_dev_panel(
            dev_dir,
            tower_kind=tower_kind,
            model_cfg=model_cfg,
            dev_pvvshd_dir=dev_pvvshd_dir,
        )

    _pin_single_thread_blas_env()
    torch.set_num_threads(1)
    mp_ctx = prime_forkserver(train_cfg.num_workers)
    seed_everything(train_cfg.seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if train_cfg.fold_override is None and train_cfg.fold_override_sha256 is not None:
        raise ValueError(
            "train_v2_model: fold_override_sha256 cannot be set when fold_override is None"
        )
    active_fold_override: FoldOverrideMap | None = (
        load_fold_override(train_cfg.fold_override, expected_num_folds=None)
        if train_cfg.fold_override is not None
        else None
    )
    if active_fold_override is not None:
        active_fold_override.validate_val_fold(train_cfg.val_fold)
        eff_num_folds = active_fold_override.num_folds
    else:
        eff_num_folds = NUM_CV_FOLDS
    train_folds = {f for f in range(eff_num_folds) if f != train_cfg.val_fold}
    if active_fold_override is not None and train_cfg.fold_override_sha256 is not None:
        validate_fold_override_sha256_match(
            train_cfg.fold_override_sha256,
            active_fold_override.sha256_hex,
            context="--fold-override",
        )
    active_fo_sha: str | None = (
        active_fold_override.sha256_hex if active_fold_override is not None else None
    )
    shard_files, train_metas = scan_v2_corpus_metadata(
        shards_dir,
        tower_kind=tower_kind,
        folds=train_folds,
        max_samples=train_cfg.max_train_samples,
        max_partner_nodes=max_p,
        fold_override=active_fold_override,
    )
    _, val_metas = scan_v2_corpus_metadata(
        shards_dir,
        tower_kind=tower_kind,
        folds={train_cfg.val_fold},
        max_samples=train_cfg.max_val_samples,
        max_partner_nodes=max_p,
        fold_override=active_fold_override,
    )
    if not train_metas:
        raise ValueError(f"No {tower_kind.value} training records found in {shards_dir} for folds={sorted(train_folds)}")

    train_ds = V2TowerShardDataset(
        shard_dir=shards_dir,
        shard_files=shard_files,
        metas=train_metas,
        tower_kind=tower_kind,
        model_cfg=model_cfg,
        is_training=True,
        dropout_cfg=eff_dropout_cfg,
        partner_dropout_prob=train_cfg.partner_dropout_prob,
        pocket_dropout_prob=train_cfg.pocket_dropout_prob,
        base_seed=train_cfg.seed,
        homolog_k_sub=train_cfg.homolog_k_sub,
        decoupled_masking=train_cfg.decoupled_masking,
        masked_view_prob=train_cfg.masked_view_prob,
        progressive_crop_len=train_cfg.progressive_crop_len,
        progressive_crop_until_epoch=train_cfg.progressive_crop_until_epoch,
        evo_shell0_dropout_prob=train_cfg.evo_shell0_dropout_prob,
    )
    train_sampler = V2TokenBudgetBatchSampler(
        metas=train_metas,
        tower_kind=tower_kind,
        max_tokens=train_cfg.batch.max_tokens,
        max_batch_size=train_cfg.batch.max_batch_size,
        max_effective_len=train_cfg.effective_crop_len_for_epoch(1),
        max_partner_nodes=max_p,
        stratum_weights=train_cfg.stratum_weights,
        shuffle=True,
        seed=train_cfg.seed,
        bucket_jitter=train_cfg.batch.bucket_jitter,
        include_epoch=True,
        pack_mode=use_pack,
    )

    model = _build_v2_model(tower_kind, model_cfg).to(device)
    param_counts = count_v2_parameters(model)
    ema = ModelEma(model, decay=train_cfg.ema_decay) if train_cfg.ema_decay > 0.0 else None

    resume_ckpt: dict[str, Any] | None = None
    persisted_warm_start_ckpt: str | None = str(eff_warm_start) if eff_warm_start is not None else None
    eff_head_warmup_epochs = int(train_cfg.head_warmup_epochs) if eff_warm_start is not None else 0
    use_head_warmup = (eff_warm_start is not None) and (eff_head_warmup_epochs > 0)
    epoch_state: dict[str, int] = {"epoch": 1}

    warm_start_info: dict[str, Any] | None = None
    if resume_path is not None:
        rp = Path(resume_path)
        resume_ckpt = torch.load(rp, map_location="cpu", weights_only=False)
        validate_v2_resume_compat(
            resume_ckpt,
            model_cfg,
            train_cfg,
            current_fold_override_sha256=active_fo_sha,
        )
        saved_t = resume_ckpt.get("train_config") or {}
        saved_opt_groups = (resume_ckpt.get("optimizer_state_dict") or {}).get("param_groups") or []
        opt_has_roles = any(isinstance(g, dict) and ("param_role" in g) for g in saved_opt_groups)
        saved_ws_ckpt = saved_t.get("warm_start_ckpt")
        saved_hw_epochs = int(saved_t.get("head_warmup_epochs", train_cfg.head_warmup_epochs) or 0)
        if opt_has_roles or (saved_ws_ckpt is not None and saved_hw_epochs > 0):
            use_head_warmup = True
            eff_head_warmup_epochs = max(saved_hw_epochs, 0)
            persisted_warm_start_ckpt = str(saved_ws_ckpt) if saved_ws_ckpt is not None else None
        epoch_state["epoch"] = int(resume_ckpt["epoch"]) + 1
    elif eff_warm_start is not None:
        warm_start_info = load_warm_start_checkpoint(
            model,
            eff_warm_start,
            tower_kind=tower_kind,
            model_cfg=model_cfg,
            ema=ema,
            device=device,
        )

    fwd_callable: Any = (
        torch.compile(model, dynamic=True)
        if (train_cfg.compile_model and hasattr(torch, "compile"))
        else model
    )

    total_steps_est = _estimate_total_steps(train_sampler, train_cfg)
    optimizer = _build_v2_optimizer(model, train_cfg, split_head_backbone=use_head_warmup)
    scheduler = _build_v2_scheduler(
        optimizer,
        train_cfg,
        total_steps_est,
        epoch_state=epoch_state if use_head_warmup else None,
        head_warmup_epochs=eff_head_warmup_epochs if use_head_warmup else 0,
    )

    metrics_path = out_p / "metrics.jsonl"
    last_ckpt_path = out_p / "last.pt"
    best_ckpt_path = out_p / "best.pt"

    start_epoch = 1
    global_step = 0
    best_val_metric = float("inf")
    best_epoch: int | None = None
    best_step: int | None = None
    metrics_rows: list[dict[str, Any]] = []

    if resume_ckpt is not None:
        unwrap_model(model).load_state_dict(clean_v2_state_dict(resume_ckpt["model_state_dict"]), strict=True)
        if ema is not None:
            if resume_ckpt.get("ema_meta") is not None:
                ema.load_state_dict(resume_ckpt["ema_meta"], device=device)
            elif resume_ckpt.get("ema_state_dict") is not None:
                ema_sd = clean_v2_state_dict(resume_ckpt["ema_state_dict"])
                for name, sp in ema.shadow.items():
                    if name in ema_sd:
                        sp.copy_(ema_sd[name].to(dtype=torch.float32, device=device))
                ema.num_updates = max(int(resume_ckpt.get("global_step", 0)), 0)
            else:
                raw_params = dict(unwrap_model(model).named_parameters())
                for name, sp in ema.shadow.items():
                    if name in raw_params:
                        sp.copy_(raw_params[name].detach().to(dtype=torch.float32, device=device))
                ema.num_updates = max(int(resume_ckpt.get("global_step", 0)), 0)
        if resume_ckpt.get("optimizer_state_dict") is not None:
            if isinstance(optimizer, MuonWithAdamW):
                optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
            else:
                load_optimizer_state_dict_compat(optimizer, resume_ckpt["optimizer_state_dict"])
        if resume_ckpt.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(resume_ckpt["scheduler_state_dict"])
        if resume_ckpt.get("rng_state") is not None:
            restore_rng_state(resume_ckpt["rng_state"])
        start_epoch = int(resume_ckpt["epoch"]) + 1
        global_step = int(resume_ckpt.get("global_step", 0))
        best_val_metric = float(resume_ckpt.get("best_val_metric", float("inf")))
        best_epoch = resume_ckpt.get("best_epoch")
        best_step = resume_ckpt.get("best_step")
        metrics_rows = [r for r in load_validated_metrics_jsonl(metrics_path) if int(r.get("epoch", 0)) < start_epoch]

    hf_syncer = SingleFlightHfSyncer(hf_checkpoint_repo, out_p, subdir=hf_subdir)
    stop_requested = False

    def _handle_sigterm(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, _handle_sigterm)

    amp_enabled = (train_cfg.amp == "bf16") and (device.type == "cuda")
    use_aux = (
        ((tower_kind is IndependentTowerKind.STRUCT_3D) or bool(getattr(model_cfg, "use_priv3d_aux", False)))
        and lw.any_aux_enabled()
    )
    dev_eval_set = set(int(e) for e in train_cfg.dev_eval_epochs)
    snapshot_epoch_set = set(int(e) for e in train_cfg.save_snapshot_epochs)
    consecutive_nonfinite = 0
    last_eval: dict[str, Any] | None = None
    final_eval_best: dict[str, Any] | None = None

    train_loader = DataLoader(
        train_ds,
        batch_sampler=train_sampler,
        num_workers=train_cfg.num_workers,
        collate_fn=_collate_for_tower(tower_kind, pack_tokens=use_pack, pad_multiple=train_cfg.pack_pad_multiple),
        pin_memory=(device.type == "cuda"),
        persistent_workers=(train_cfg.num_workers > 0),
        worker_init_fn=(v2_dataloader_worker_init if train_cfg.num_workers > 0 else None),
        multiprocessing_context=(mp_ctx if train_cfg.num_workers > 0 else None),
    )

    active_profiler: Any = None
    _null_ctx = contextlib.nullcontext()
    _record_fn = torch.profiler.record_function if train_cfg.profile_steps > 0 else None

    try:
        for epoch in range(start_epoch, train_cfg.epochs + 1):
            t_ep0 = time.perf_counter()
            epoch_state["epoch"] = epoch
            if use_head_warmup:
                cur_step = max(int(scheduler.last_epoch), 0)
                for group, base_lr, lr_fn in zip(optimizer.param_groups, scheduler.base_lrs, scheduler.lr_lambdas):
                    group["lr"] = float(base_lr) * float(lr_fn(cur_step))
            train_ds.set_epoch(epoch)
            train_sampler.set_max_effective_len(train_cfg.effective_crop_len_for_epoch(epoch))
            train_sampler.set_epoch(epoch)
            model.train()

            profile_done = False
            trace_written = False
            if train_cfg.profile_steps > 0 and epoch == start_epoch:
                p_wait, p_warmup, p_active = _compute_v2_profile_schedule(
                    train_cfg.profile_steps,
                    len(train_sampler),
                )
                activities = [torch.profiler.ProfilerActivity.CPU]
                if device.type == "cuda":
                    activities.append(torch.profiler.ProfilerActivity.CUDA)

                def _on_trace_ready(prof: Any) -> None:
                    nonlocal profile_done, trace_written
                    if trace_written:
                        return
                    trace_written = True
                    _export_v2_profiler_artifacts(prof, out_p, device)
                    profile_done = True

                exp_cfg_cls = getattr(getattr(torch._C, "_profiler", None), "_ExperimentalConfig", None)
                prof_kwargs: dict[str, Any] = {
                    "activities": activities,
                    "schedule": torch.profiler.schedule(
                        wait=p_wait, warmup=p_warmup, active=p_active, repeat=1
                    ),
                    "on_trace_ready": _on_trace_ready,
                    "record_shapes": True,
                    "profile_memory": True,
                    "with_stack": True,
                }
                if exp_cfg_cls is not None:
                    prof_kwargs["experimental_config"] = exp_cfg_cls(verbose=True)
                active_profiler = torch.profiler.profile(**prof_kwargs)
                active_profiler.__enter__()

            t_train0 = time.perf_counter()
            ep_acc = torch.zeros(len(V2_LOSS_TERM_KEYS), device=device, dtype=torch.float64)
            ep_steps = 0
            ep_tokens = 0
            ep_skipped_nonfinite = 0
            ep_phys_anchor_acc = torch.zeros((), device=device, dtype=torch.float64)
            train_loop_ok = False

            try:
                for batch_cpu in train_loader:
                    prof_active = active_profiler is not None
                    with (_record_fn("h2d") if (prof_active and _record_fn is not None) else _null_ctx):
                        batch = _move_batch(batch_cpu, device)
                    optimizer.zero_grad(set_to_none=True)
                    with (_record_fn("forward") if (prof_active and _record_fn is not None) else _null_ctx):
                        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                            outputs = fwd_callable(batch, return_aux=use_aux)
                    with (_record_fn("loss") if (prof_active and _record_fn is not None) else _null_ctx):
                        if tower_kind.is_evo_v4_or_v5:
                            loss_bd = compute_evo_v4_losses(
                                outputs, batch, lw, decoupled_masking=train_cfg.decoupled_masking
                            )
                        else:
                            active_h = tuple(
                                s
                                for s in range(int(batch_cpu["homolog_valid"].shape[1]))
                                if bool(batch_cpu["homolog_valid"][:, s].any().item())
                            )
                            loss_bd = compute_v2_tower_losses(
                                outputs, batch, lw, tower_kind=tower_kind, active_homolog_slots=active_h
                            )
                        raw_model_step = unwrap_model(model)
                        total_loss_step = loss_bd.total
                        anc_t: Tensor | None = None
                        if isinstance(raw_model_step, Struct3dTowerV4):
                            anc_t = raw_model_step.compute_phys_skip_l2_anchor_loss()
                            total_loss_step = total_loss_step + anc_t
                    with (_record_fn("backward") if (prof_active and _record_fn is not None) else _null_ctx):
                        total_loss_step.backward()
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=train_cfg.grad_clip_norm)

                    # Single-sync atomic post-backward finiteness guard (`INV-V2-FINITE-DROP-6`)
                    step_finite = bool((torch.isfinite(total_loss_step.detach()) & torch.isfinite(grad_norm)).item())
                    if not step_finite:
                        optimizer.zero_grad(set_to_none=True)
                        consecutive_nonfinite += 1
                        ep_skipped_nonfinite += 1
                        print(
                            f"[nonfinite] tower={tower_kind.value} ep={epoch} step={global_step} "
                            f"consecutive={consecutive_nonfinite} loss={float(loss_bd.total.detach().item())} "
                            f"gn={float(grad_norm.detach().item())} accs={batch_cpu['accessions'][:4]}",
                            flush=True,
                        )
                        if consecutive_nonfinite >= train_cfg.max_nonfinite_steps:
                            raise RuntimeError(f"Aborted after {consecutive_nonfinite} consecutive non-finite steps")
                        if active_profiler is not None:
                            active_profiler.step()
                            if profile_done:
                                active_profiler.__exit__(None, None, None)
                                active_profiler = None
                        continue

                    with (_record_fn("opt_step") if (prof_active and _record_fn is not None) else _null_ctx):
                        optimizer.step()
                        if ema is not None:
                            ema.update(model)
                        scheduler.step()

                    consecutive_nonfinite = 0
                    global_step += 1
                    ep_steps += 1
                    ep_tokens += int(batch_cpu["lengths"].sum().item())
                    ep_acc.add_(loss_bd.as_detached_tensor().to(torch.float64))
                    if anc_t is not None:
                        ep_phys_anchor_acc.add_(anc_t.detach().to(torch.float64))

                    if active_profiler is not None:
                        active_profiler.step()
                        if profile_done:
                            active_profiler.__exit__(None, None, None)
                            active_profiler = None
                train_loop_ok = True
            finally:
                if active_profiler is not None:
                    prof_ref = active_profiler
                    active_profiler = None
                    try:
                        prof_ref.__exit__(None, None, None)
                        if train_loop_ok and not trace_written:
                            trace_written = True
                            _export_v2_profiler_artifacts(prof_ref, out_p, device)
                    except Exception as prof_exc:
                        if train_loop_ok:
                            raise
                        print(f"[profile] Skipping profiler teardown after training error: {prof_exc}", flush=True)

            if device.type == "cuda":
                torch.cuda.synchronize()
            train_elapsed = time.perf_counter() - t_train0
            mean_terms = {
                k: float(v) / max(ep_steps, 1)
                for k, v in zip(V2_LOSS_TERM_KEYS, ep_acc.cpu().tolist())
            }

            # ---- (a) Unseen-fold validation & selection metric ----
            run_val = (
                train_cfg.eval_every <= 1
                or epoch == 1
                or epoch == train_cfg.epochs
                or (epoch % train_cfg.eval_every) == 0
                or stop_requested
            )
            t_eval0 = time.perf_counter()
            val_report: dict[str, Any] | None = None
            val_metric: float | None = None
            is_best = False

            if run_val:
                val_ctx = ema.apply_to(model) if ema is not None else contextlib.nullcontext()
                with val_ctx:
                    val_report = evaluate_v2_tower_validation(
                        model=model,
                        shard_dir=shards_dir,
                        shard_files=shard_files,
                        val_metas=val_metas,
                        tower_kind=tower_kind,
                        device=device,
                        eval_max_tokens=train_cfg.batch.eval_max_tokens,
                        max_batch_size=train_cfg.batch.max_batch_size,
                        num_workers=train_cfg.num_workers,
                        use_bf16=amp_enabled,
                        multiprocessing_context=mp_ctx,
                    )
                last_eval = val_report
                val_metric = compute_v2_select_metric(val_report, select_metric)
                is_best = math.isfinite(val_metric) and (val_metric < best_val_metric)
                if is_best:
                    best_val_metric = val_metric
                    best_epoch = epoch
                    best_step = global_step
            if device.type == "cuda":
                torch.cuda.synchronize()
            eval_elapsed = time.perf_counter() - t_eval0

            # ---- (b) Atomic `last.pt` & (if improved) `best.pt` persistence BEFORE diagnostic dev eval ----
            raw_sd_cpu = {k: v.detach().cpu() for k, v in canonical_state_dict(model).items()}
            ema_full_sd = ema.full_model_state_dict(model) if ema is not None else None
            weights_source = "ema" if ema is not None else "raw"

            persisted_train_cfg = train_cfg.to_dict()
            persisted_train_cfg["fold_override_sha256"] = active_fo_sha
            if use_head_warmup:
                persisted_train_cfg["warm_start_ckpt"] = persisted_warm_start_ckpt
                persisted_train_cfg["head_warmup_epochs"] = eff_head_warmup_epochs

            last_payload: dict[str, Any] = {
                "model_arch": model_arch,
                "tower_kind": tower_kind.value,
                "epoch": epoch,
                "global_step": global_step,
                "select_metric_name": select_metric.value,
                "best_val_metric": best_val_metric,
                "best_epoch": best_epoch,
                "best_step": best_step,
                "weights_source": weights_source,
                "fold_override_sha256": active_fo_sha,
                "model_config": model_cfg.to_dict(),
                "train_config": persisted_train_cfg,
                "param_counts": param_counts,
                "model_state_dict": raw_sd_cpu,
                "ema_state_dict": ema_full_sd,
                "ema_meta": ema.state_dict() if ema is not None else None,
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "rng_state": capture_rng_state(),
            }
            atomic_save_checkpoint(last_ckpt_path, last_payload)

            if is_best:
                best_payload: dict[str, Any] = {
                    "model_arch": model_arch,
                    "tower_kind": tower_kind.value,
                    "epoch": epoch,
                    "global_step": global_step,
                    "select_metric_name": select_metric.value,
                    "best_val_metric": best_val_metric,
                    "best_epoch": best_epoch,
                    "best_step": best_step,
                    "weights_source": weights_source,
                    "fold_override_sha256": active_fo_sha,
                    "model_config": model_cfg.to_dict(),
                    "train_config": persisted_train_cfg,
                    "param_counts": param_counts,
                    "model_state_dict": ema_full_sd if ema_full_sd is not None else raw_sd_cpu,
                    "ema_state_dict": ema_full_sd,
                    "eval": val_report,
                }
                atomic_save_checkpoint(best_ckpt_path, best_payload)

            snapshot_fname: str | None = None
            if epoch in snapshot_epoch_set:
                snapshot_fname = f"epoch_{epoch:03d}.pt"
                snap_payload: dict[str, Any] = {
                    "model_arch": model_arch,
                    "tower_kind": tower_kind.value,
                    "epoch": epoch,
                    "global_step": global_step,
                    "select_metric_name": select_metric.value,
                    "best_val_metric": best_val_metric,
                    "best_epoch": best_epoch,
                    "best_step": best_step,
                    "weights_source": weights_source,
                    "fold_override_sha256": active_fo_sha,
                    "model_config": model_cfg.to_dict(),
                    "train_config": persisted_train_cfg,
                    "param_counts": param_counts,
                    "model_state_dict": ema_full_sd if ema_full_sd is not None else raw_sd_cpu,
                    "ema_state_dict": ema_full_sd,
                    "eval": val_report,
                }
                atomic_save_checkpoint(out_p / snapshot_fname, snap_payload)

            # ---- (c) Failure-isolated diagnostic on-GPU `vep_disjoint_dev` eval ----
            dev_eval_res: dict[str, Any] | None = None
            dev_eval_error: str | None = None
            if dev_panel is not None and (epoch in dev_eval_set):
                try:
                    val_ctx = ema.apply_to(model) if ema is not None else contextlib.nullcontext()
                    with val_ctx:
                        dev_eval_res = evaluate_preloaded_v2_dev_panel(
                            model,
                            dev_panel,
                            device=device,
                            amp_mode="bf16" if amp_enabled else "none",
                            max_tokens=train_cfg.batch.eval_max_tokens,
                        )
                except Exception as err:
                    dev_eval_error = f"{type(err).__name__}: {err}"
                    print(
                        f"[train_v2] WARNING: diagnostic dev_eval failed at ep={epoch}: {dev_eval_error}",
                        file=sys.stderr,
                        flush=True,
                    )

            # ---- (d) Atomic `metrics.jsonl` append & background HF sync ----
            ep_elapsed = time.perf_counter() - t_ep0
            head_lr_val = float(optimizer.param_groups[0]["lr"])
            bb_groups = [g for g in optimizer.param_groups if g.get("param_role") == "backbone"]
            bb_lr_val = float(bb_groups[0]["lr"]) if bb_groups else head_lr_val
            phys_skip_info = _extract_s3d_v4_phys_skip_metrics(unwrap_model(model))
            row: dict[str, Any] = {
                "epoch": epoch,
                "global_step": global_step,
                "model_arch": model_arch,
                "tower_kind": tower_kind.value,
                "lr": head_lr_val,
                "backbone_lr": bb_lr_val,
                "train_steps": ep_steps,
                "train_tokens": ep_tokens,
                "skipped_nonfinite": ep_skipped_nonfinite,
                "train_loss": mean_terms["total"],
                "train_terms": mean_terms,
                "select_metric_name": select_metric.value,
                "val_metric_value": val_metric,
                "best_val_metric": best_val_metric,
                "best_epoch": best_epoch,
                "best_step": best_step,
                "is_best": is_best,
                "eval": val_report,
                "dev_eval": dev_eval_res,
                "dev_eval_error": dev_eval_error,
                "train_secs": round(train_elapsed, 3),
                "eval_secs": round(eval_elapsed, 3),
                "elapsed_secs": round(ep_elapsed, 3),
                "train_tokens_per_sec": round(ep_tokens / max(train_elapsed, 1.0e-6), 1),
            }
            if phys_skip_info is not None:
                row["phys_skip_weights"] = phys_skip_info[0]
                row["phys_skip_anchor_loss"] = phys_skip_info[1]
                row["phys_skip_anchor_loss_mean"] = float(ep_phys_anchor_acc.item()) / max(ep_steps, 1)
            metrics_rows.append(row)
            atomic_write_metrics_jsonl(metrics_path, metrics_rows)
            snap_files = ["last.pt", "best.pt", "metrics.jsonl", "eval_best.json"]
            if snapshot_fname is not None:
                snap_files.append(snapshot_fname)
            hf_syncer.enqueue_epoch_snapshot(
                epoch,
                tuple(snap_files),
            )

            # Concise structured progress line
            v_str = f"{val_metric:.4f}" if val_metric is not None else "skip"
            rms_str = (
                f"{val_report['val_logit_rms']:.3f}"
                if (val_report is not None and val_report.get("val_logit_rms") is not None)
                else "-"
            )
            rec_str = (
                f"{val_report['val_wt_rec']:.3f}"
                if (val_report is not None and val_report.get("val_wt_rec") is not None)
                else "-"
            )
            dev_str = ""
            if dev_eval_res is not None:
                s669_sp = dev_eval_res["s669"]["all"].get("spearman_per_protein_mean")
                clin_auc = dev_eval_res["clinvar_disjoint_50"]["all"].get("auroc_per_gene_mean")
                s_fmt = f"{s669_sp:.3f}" if s669_sp is not None else "N/A"
                c_fmt = f"{clin_auc:.3f}" if clin_auc is not None else "N/A"
                ms_str = ""
                ms_block = dev_eval_res.get("megascale")
                if isinstance(ms_block, dict):
                    ms_a = ms_block["all"].get("spearman_per_protein_mean")
                    ms_n = ms_block["natural"].get("spearman_per_protein_mean")
                    ms_d = ms_block["denovo"].get("spearman_per_protein_mean")
                    ma = f"{ms_a:.3f}" if ms_a is not None else "N/A"
                    mn = f"{ms_n:.3f}" if ms_n is not None else "N/A"
                    md = f"{ms_d:.3f}" if ms_d is not None else "N/A"
                    ms_str = f",ms={ma}(nat={mn},dn={md})"
                dev_str = f" dev({dev_eval_res['regime']}:s669={s_fmt},clin={c_fmt}{ms_str})"
            elif dev_eval_error is not None:
                dev_str = f" dev_err={dev_eval_error}"

            phys_str = ""
            if phys_skip_info is not None:
                pw, pa = phys_skip_info
                phys_str = (
                    f" phys[h={pw['lambda_mj_h']:.4f},j={pw['lambda_mj_j']:.4f},"
                    f"H={pw['lambda_helix']:.4f},E={pw['lambda_sheet']:.4f},"
                    f"G={pw['lambda_pos_phi']:.4f},anc={pa:.2e}]"
                )

            uni_str = ""
            if lw.w_unified_indel > 0.0:
                v_u = (
                    f"{val_report['val_unified_indel_loss']:.4f}"
                    if (val_report is not None and val_report.get("val_unified_indel_loss") is not None)
                    else "-"
                )
                uni_str = f" uni={mean_terms['unified_indel_loss']:.4f}/v{v_u}"
            print(
                f"[v2-{tower_kind.value} ep {epoch}/{train_cfg.epochs}] step={global_step} "
                f"L={mean_terms['total']:.4f}{uni_str} val_{select_metric.value}={v_str} best={best_val_metric:.4f} "
                f"rms={rms_str} wt_rec={rec_str}{phys_str}{dev_str} "
                f"tok/s={row['train_tokens_per_sec']:.0f} (train={train_elapsed:.1f}s eval={eval_elapsed:.1f}s)",
                flush=True,
            )

            if stop_requested:
                print(
                    f"[train_v2] SIGTERM received at ep={epoch}; exiting cleanly after atomic checkpoint.",
                    flush=True,
                )
                break

        # Authoritative post-training `eval_best.json` finalization (skipped on SIGTERM)
        if (not stop_requested) and best_ckpt_path.is_file():
            final_eval_best = finalize_v2_eval_best_json(
                out_dir=out_p,
                tower_kind=tower_kind,
                model_cfg=model_cfg,
                train_cfg=train_cfg,
                shard_dir=shards_dir,
                shard_files=shard_files,
                val_metas=val_metas,
                device=device,
                use_bf16=amp_enabled,
                dev_panel=dev_panel,
                multiprocessing_context=mp_ctx,
            )
            if final_eval_best is not None:
                hf_syncer.enqueue_epoch_snapshot(
                    train_cfg.epochs,
                    ("last.pt", "best.pt", "metrics.jsonl", "eval_best.json"),
                )
    finally:
        shutdown_dataloader_workers(train_loader)
        train_ds.close()
        hf_syncer.flush_and_close(timeout_secs=300.0)
        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGTERM, prev_sigterm)

    return {
        "out_dir": str(out_p),
        "model_arch": model_arch,
        "tower_kind": tower_kind.value,
        "param_counts": param_counts,
        "epochs_completed": len(metrics_rows),
        "global_step": global_step,
        "select_metric_name": select_metric.value,
        "best_val_metric": best_val_metric,
        "best_epoch": best_epoch,
        "best_step": best_step,
        "stopped_by_sigterm": stop_requested,
        "last_eval": last_eval,
        "eval_best_finalized": final_eval_best is not None,
        "warm_start": warm_start_info,
    }


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def _parse_int_csv(raw: str) -> tuple[int, ...]:
    s = raw.strip()
    if not s:
        return ()
    return tuple(int(tok.strip()) for tok in s.split(",") if tok.strip())


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train independent PVVEP02 Struct3dTowerV2 or EvoTowerV2 on PVVSHD02 shards."
    )
    parser.add_argument("--shards-dir", required=True, help="Directory containing PVVSHD02 shards and manifest.json")
    parser.add_argument("--out-dir", required=True, help="Output directory for checkpoints, metrics.jsonl, eval_best.json")
    parser.add_argument(
        "--train-tower",
        "--tower",
        dest="train_tower",
        required=True,
        choices=TOWER_KIND_CHOICES,
        help="Independent tower to train: struct3d | evo | evo_v4 | evo_v5",
    )
    parser.add_argument("--val-fold", type=int, default=1)
    parser.add_argument(
        "--fold-override",
        default=None,
        help="Optional PVVSHD_FOLD_OVERRIDE_V2 JSON path (fail-closed zero-shard-rebuild fold reassignment)",
    )
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument(
        "--num-layers",
        type=int,
        default=None,
        help="MPNN layers (defaults: 4 for struct3d/evo_v5, 3 for evo/evo_v4)",
    )
    parser.add_argument(
        "--k-neighbors",
        type=int,
        default=None,
        help="kNN graph degree (defaults: 24 for evo_v5, 32 for struct3d/evo/evo_v4)",
    )
    parser.add_argument("--partner-k-neighbors", type=int, default=8)
    parser.add_argument("--max-partner-nodes", type=int, default=MAX_PARTNER_RESIDUES)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--max-tokens", type=int, default=16_384)
    parser.add_argument("--eval-max-tokens", type=int, default=16_384)
    parser.add_argument("--max-batch-size", type=int, default=32)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument(
        "--select-metric",
        default=None,
        choices=V2_SELECT_METRIC_CHOICES,
        help="Checkpoint selection metric (defaults: struct3d_wt_nll for struct3d, evo_masked_composite for evo)",
    )
    parser.add_argument("--dev-dir", default=None, help="Optional vep_disjoint_dev dir with pvvshd04/ preloaded at startup")
    parser.add_argument(
        "--dev-pvvshd-dir",
        default=None,
        help="Optional explicit PVVSHD02/03/04 shard directory override for --dev-dir",
    )
    parser.add_argument(
        "--dev-eval-epochs",
        default="10,25,50,100",
        help="Comma-separated epochs for diagnostic on-GPU vep_disjoint_dev evaluation",
    )
    parser.add_argument(
        "--diag-epochs",
        default="",
        help="Optional comma-separated strictly diagnostic epochs (e.g. 10,25,50) logging MegaScale DeNovo + S669 on dev_v5_oof (never influences checkpoint selection)",
    )
    parser.add_argument(
        "--save-snapshot-epochs",
        default="",
        help="Optional comma-separated epochs to persist standalone EMA snapshots (epoch_NNN.pt)",
    )
    parser.add_argument(
        "--evo-pssm-skip",
        action="store_true",
        help="Enable depth- & t_jet-gated 3-shell E_indep log-profile skip into EvoTowerV2 h_raw",
    )
    parser.add_argument(
        "--evo-pssm-blosum",
        action="store_true",
        help="Enable depth-adaptive BLOSUM62-initialized 20x20 substitution kernel inside EvoTowerV2 pssm_skip",
    )
    parser.add_argument(
        "--evo-pssm-blosum-k",
        type=float,
        default=PVVEP02_DEFAULT_PSSM_BLOSUM_K,
        help=f"N_eff half-weight scale for BLOSUM62 smoothing in pssm_skip (default: {PVVEP02_DEFAULT_PSSM_BLOSUM_K})",
    )
    parser.add_argument(
        "--evo-js-shrink",
        action="store_true",
        help="Enable active-tier N_eff James-Stein shrinkage s_j = N_eff / (N_eff + k_j) on EvoTowerV2 J_ij",
    )
    parser.add_argument(
        "--evo-js-shrink-k",
        type=float,
        default=PVVEP02_DEFAULT_JS_SHRINK_K,
        help=f"N_eff shrinkage scale k_j for EvoTowerV2 James-Stein J_ij (default: {PVVEP02_DEFAULT_JS_SHRINK_K})",
    )
    parser.add_argument(
        "--evo-clade-skip",
        action="store_true",
        help="Enable signed depth- & t_jet-gated E_comb clade-jump/depth skip into EvoTowerV2 h_raw",
    )
    parser.add_argument(
        "--evo-gemme-wtfree",
        action="store_true",
        help="Enable EvoTowerV3 WT-free LOO GEMME inputs (119->159 dims) + non-negative bounded gemme_skip",
    )
    parser.add_argument(
        "--evo-gemme-skip-hidden",
        type=int,
        default=PVVEP02_DEFAULT_GEMME_SKIP_HIDDEN,
        help=f"Hidden width for EvoTowerV3 gemme_skip gate MLP (default: {PVVEP02_DEFAULT_GEMME_SKIP_HIDDEN})",
    )
    parser.add_argument(
        "--evo-gemme-skip-max-scale",
        type=float,
        default=PVVEP02_DEFAULT_GEMME_SKIP_MAX_SCALE,
        help=f"Max scale for EvoTowerV3 gemme_skip gate (default: {PVVEP02_DEFAULT_GEMME_SKIP_MAX_SCALE})",
    )
    parser.add_argument(
        "--evo-pssm-ctmc",
        action="store_true",
        help="Enable EvoTowerV3 per-site reversible CTMC exp(t_i Q) prior in pssm_skip (mutually exclusive with --evo-pssm-blosum)",
    )
    parser.add_argument(
        "--evo-ctmc-k",
        type=float,
        default=PVVEP02_DEFAULT_EVO_CTMC_K,
        help=f"Site-local effective depth scale k_ctmc for t_i = k/(N_eff_i + k) (default: {PVVEP02_DEFAULT_EVO_CTMC_K})",
    )
    parser.add_argument(
        "--evo-fast-potts",
        action="store_true",
        help="Enable Speedup A+B canonical 210+190 pre-DC head_j2 + fused (1+H) Potts loss (zero dense J_ij in train)",
    )
    parser.add_argument(
        "--evo-j-low-rank",
        type=int,
        default=0,
        help="Enable Speedup C low-rank reciprocal bilinear J_ij (0=dense, 8=Arm B r=8)",
    )
    parser.add_argument(
        "--evo-priv3d-aux",
        action="store_true",
        help="Enable EvoTowerV3.1 / EvoTowerV4 training-only privileged 3D aux heads (dropped at .pvvep export -> 0 B runtime)",
    )
    # EvoTowerV4 (`PVVEP04`) & WA-1/2/4/5a flags
    parser.add_argument("--evo-hopfield-rank", type=int, default=8, help="Global Hopfield/RBM rank for evo_v4/v5/v6 (default: 8)")
    parser.add_argument("--evo-gauss-dca-skip", action="store_true", help="Enable Arm B GaussDCA pairwise skip for evo_v4/v5/v6")
    parser.add_argument(
        "--evo-use-blosum-pca4-edge",
        action="store_true",
        help="PVVEP08 EvoTowerV6: append 16D fixed BLOSUM62 PCA-4 bilinear summary U^T J U to FULL-tier GaussDCA edges (75D -> 91D)",
    )
    parser.add_argument(
        "--evo-shell0-dropout-prob",
        type=float,
        default=0.0,
        help="PVVEP08 EvoTowerV6: probability of Shell-0-only / cross-clade dropout augmentation during training (default: 0.0)",
    )
    parser.add_argument("--optimizer", default="adamw", choices=("adamw", "muon"), help="Optimizer (adamw | muon)")
    parser.add_argument("--muon-lr", type=float, default=0.02, help="Muon LR for 2D hidden layers (default: 0.02)")
    parser.add_argument("--muon-momentum", type=float, default=0.95)
    parser.add_argument("--muon-ns-steps", type=int, default=5)
    parser.add_argument(
        "--scheduler",
        "--lr-schedule",
        dest="scheduler",
        default="cosine",
        choices=("cosine", "wsd"),
        help="LR schedule (cosine | wsd)",
    )
    parser.add_argument("--wsd-warmup-frac", type=float, default=0.02)
    parser.add_argument("--wsd-decay-frac", type=float, default=0.20)
    parser.add_argument("--wsd-decay-type", default="cosine", choices=("cosine", "1-sqrt"))
    parser.add_argument("--pack-tokens", action="store_true", help="Enable WA-1 uncapped block-diagonal token packing (evo_v4)")
    parser.add_argument("--pack-pad-multiple", type=int, default=256)
    parser.add_argument("--no-decoupled-masking", action="store_true", help="Disable WA-2 0%%/15%% protein-level decoupled masking")
    parser.add_argument("--masked-view-prob", type=float, default=0.50)
    parser.add_argument("--homolog-k-sub", type=int, default=8)
    parser.add_argument("--progressive-crop-len", type=int, default=None, help="WA-5a initial crop length (e.g. 256)")
    parser.add_argument("--progressive-crop-until-epoch", type=int, default=0, help="WA-5a switch epoch (e.g. 15)")
    parser.add_argument("--w-aux-gnm-dynamics", type=float, default=None)
    parser.add_argument(
        "--w-aux-phys-ddg",
        "--w-phys-ddg-aux",
        dest="w_aux_phys_ddg",
        type=float,
        default=None,
        help="Training-only SmoothL1 weight for head_aux_phys_ddg (0 B exported; Struct3dTowerV3 & EvoTowerV4)",
    )
    # Struct3dTowerV3/V4 (`PVVEP07`/`PVVEP08`, 80D + RM-184 H-bond indel head + V4 WT-free MJ/DSSP/Gly skips)
    parser.add_argument(
        "--struct3d-version",
        default="auto",
        choices=("auto", "v2", "v3", "v4"),
        help="Struct3d layout: auto (v3 80D on PVVSHD04, v2 76D on PVVSHD02/03), v2 (76D), v3 (80D +4D GNM), or v4 (PVVEP08 WT-free MJ+DSSP/Gly skips)",
    )
    parser.add_argument(
        "--s3d-gpu-coord-noise-min",
        type=float,
        default=0.0,
        help="GPU-side per-protein log-uniform backbone jitter sigma_min in Angstroms (default: 0.0)",
    )
    parser.add_argument(
        "--s3d-gpu-coord-noise-max",
        type=float,
        default=0.0,
        help="GPU-side per-protein log-uniform backbone jitter sigma_max in Angstroms (forces CPU noise=0 when >0)",
    )
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--lr-min", type=float, default=2.0e-5)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--weight-decay", type=float, default=1.0e-2)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--amp", default="bf16", choices=("bf16", "none"))
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-nonfinite-steps", type=int, default=20)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--resume", default=None, help="Path to last.pt for crash-atomic resume")
    parser.add_argument(
        "--warm-start-ckpt",
        default=None,
        help="Path to pretrained checkpoint (.pt) for fresh-optimizer warm-start fine-tuning (mutually exclusive with --resume)",
    )
    parser.add_argument(
        "--head-warmup-epochs",
        type=int,
        default=2,
        help="Number of initial epochs under --warm-start-ckpt where backbone LR is scaled by 0.1x while heads run at 1.0x (default: 2)",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Enable single-window Epoch-1 PyTorch profiler + flame-graph stacks (10 active steps, wait=2, warmup=2; 0%% steady-state overhead)",
    )
    parser.add_argument(
        "--profile-steps",
        type=int,
        default=0,
        help="Explicit active step count for single-window Epoch-1 profiling (0 disables; --profile sets >= 10)",
    )
    parser.add_argument("--smoke-step", action="store_true", help="Run 1-batch VRAM/finite-grad check and exit")
    parser.add_argument("--max-smoke-vram-gib", type=float, default=DEFAULT_MAX_SMOKE_VRAM_GIB)
    parser.add_argument("--hf-checkpoint-repo", default=None)
    parser.add_argument("--hf-subdir", default="checkpoints")
    # Augmentation knobs
    parser.add_argument("--partner-dropout-prob", type=float, default=0.50)
    parser.add_argument("--pocket-dropout-prob", type=float, default=0.50)
    parser.add_argument("--msa-col-mask-prob", type=float, default=0.25)
    parser.add_argument("--msa-span-mask-frac", type=float, default=0.0)
    parser.add_argument("--shallow-shell-drop-prob", type=float, default=0.50)
    parser.add_argument("--edge-3d-drop-prob", type=float, default=0.0)
    parser.add_argument("--token-3di-drop-prob", type=float, default=0.0)
    parser.add_argument("--msa-depth-thin-prob", type=float, default=0.0)
    # Loss weight overrides (defaulting to canonical per-tower V2LossWeights)
    parser.add_argument("--w-potts-wt", type=float, default=None)
    parser.add_argument("--wt-label-smoothing", type=float, default=None)
    parser.add_argument("--w-homolog-nll", type=float, default=None)
    parser.add_argument("--w-deep-msa-kl", type=float, default=None)
    parser.add_argument("--w-indel-hmm", type=float, default=None)
    parser.add_argument("--w-ins-aa", type=float, default=None)
    parser.add_argument(
        "--w-unified-indel",
        type=float,
        default=None,
        help="Differentiable 1-site UnifiedMdi deletion log-odds consistency SmoothL1 loss weight (default: 0.0)",
    )
    parser.add_argument("--w-gauge-l2", type=float, default=None)
    parser.add_argument("--w-h-l2", type=float, default=None)
    parser.add_argument("--w-j-l2", type=float, default=None)
    parser.add_argument("--w-h-gnn-l2", type=float, default=None)
    parser.add_argument("--w-unmasked-wt-kl", type=float, default=None)
    parser.add_argument("--tjet-loss-alpha", type=float, default=None)
    parser.add_argument("--disable-all-aux", action="store_true")
    return parser


def _cli() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()

    tower_kind = IndependentTowerKind(args.train_tower)
    device = torch.device(
        "cuda"
        if (args.device == "auto" and torch.cuda.is_available())
        else ("cpu" if args.device == "auto" else args.device)
    )

    if tower_kind is IndependentTowerKind.STRUCT_3D:
        num_layers = 4 if args.num_layers is None else int(args.num_layers)
        if args.struct3d_version == "v4":
            use_gnm = True
            s3d_cls: type[Struct3dTowerV2Config] = Struct3dTowerV4Config
        elif args.struct3d_version == "v3":
            use_gnm = True
            s3d_cls = Struct3dTowerV3Config
        elif args.struct3d_version == "v2":
            use_gnm = False
            s3d_cls = Struct3dTowerV2Config
        else:
            manifest_p = Path(args.shards_dir) / "manifest.json"
            shard_fmt_ver = 2
            if manifest_p.is_file():
                try:
                    shard_fmt_ver = int(json.loads(manifest_p.read_text(encoding="utf-8")).get("format_version", 2))
                except Exception:
                    shard_fmt_ver = 2
            use_gnm = shard_fmt_ver >= PVVSHD_V4_VERSION
            s3d_cls = Struct3dTowerV3Config if use_gnm else Struct3dTowerV2Config
        k_nbr = 32 if args.k_neighbors is None else int(args.k_neighbors)
        model_cfg: Struct3dTowerV2Config | EvoTowerV2Config | EvoTowerV4Config = s3d_cls.for_hidden_dim(
            hidden_dim=args.hidden_dim,
            num_layers=num_layers,
            k_neighbors=k_nbr,
            partner_k_neighbors=args.partner_k_neighbors,
            max_partner_nodes=args.max_partner_nodes,
            dropout=args.dropout,
            use_gnm_dynamics=use_gnm,
            gpu_coord_noise_min=float(args.s3d_gpu_coord_noise_min),
            gpu_coord_noise_max=float(args.s3d_gpu_coord_noise_max),
        )
    elif tower_kind is IndependentTowerKind.EVO_V6:
        num_layers = PVVEP07_EVO_DEFAULT_NUM_LAYERS if args.num_layers is None else int(args.num_layers)
        k_nbr = PVVEP07_EVO_DEFAULT_K_NEIGHBORS if args.k_neighbors is None else int(args.k_neighbors)
        j_lr = PVVEP07_DEFAULT_J_LOW_RANK if int(args.evo_j_low_rank) <= 0 else int(args.evo_j_low_rank)
        model_cfg = EvoTowerV6Config.for_hidden_dim(
            hidden_dim=args.hidden_dim,
            num_layers=num_layers,
            k_neighbors=k_nbr,
            dropout=args.dropout,
            j_low_rank=j_lr,
            hopfield_rank=int(args.evo_hopfield_rank),
            use_gauss_dca_skip=bool(args.evo_gauss_dca_skip),
            use_blosum_pca4_edge=bool(args.evo_use_blosum_pca4_edge),
            use_priv3d_aux=bool(args.evo_priv3d_aux) and (not args.disable_all_aux),
            ctmc_k=float(args.evo_ctmc_k),
            js_shrink_k=float(args.evo_js_shrink_k),
        )
    elif tower_kind is IndependentTowerKind.EVO_V5:
        num_layers = PVVEP07_EVO_DEFAULT_NUM_LAYERS if args.num_layers is None else int(args.num_layers)
        k_nbr = PVVEP07_EVO_DEFAULT_K_NEIGHBORS if args.k_neighbors is None else int(args.k_neighbors)
        j_lr = PVVEP07_DEFAULT_J_LOW_RANK if int(args.evo_j_low_rank) <= 0 else int(args.evo_j_low_rank)
        model_cfg = EvoTowerV5Config.for_hidden_dim(
            hidden_dim=args.hidden_dim,
            num_layers=num_layers,
            k_neighbors=k_nbr,
            dropout=args.dropout,
            j_low_rank=j_lr,
            hopfield_rank=int(args.evo_hopfield_rank),
            use_gauss_dca_skip=bool(args.evo_gauss_dca_skip),
            use_priv3d_aux=bool(args.evo_priv3d_aux) and (not args.disable_all_aux),
            ctmc_k=float(args.evo_ctmc_k),
            js_shrink_k=float(args.evo_js_shrink_k),
        )
    elif tower_kind is IndependentTowerKind.EVO_V4:
        num_layers = 3 if args.num_layers is None else int(args.num_layers)
        k_nbr = 32 if args.k_neighbors is None else int(args.k_neighbors)
        j_lr = 8 if int(args.evo_j_low_rank) <= 0 else int(args.evo_j_low_rank)
        model_cfg = EvoTowerV4Config.for_hidden_dim(
            hidden_dim=args.hidden_dim,
            num_layers=num_layers,
            k_neighbors=k_nbr,
            dropout=args.dropout,
            j_low_rank=j_lr,
            hopfield_rank=int(args.evo_hopfield_rank),
            use_gauss_dca_skip=bool(args.evo_gauss_dca_skip),
            use_priv3d_aux=bool(args.evo_priv3d_aux) and (not args.disable_all_aux),
            ctmc_k=float(args.evo_ctmc_k),
            js_shrink_k=float(args.evo_js_shrink_k),
        )
    else:
        num_layers = 3 if args.num_layers is None else int(args.num_layers)
        k_nbr = 32 if args.k_neighbors is None else int(args.k_neighbors)
        model_cfg = EvoTowerV2Config.for_hidden_dim(
            hidden_dim=args.hidden_dim,
            num_layers=num_layers,
            k_neighbors=k_nbr,
            dropout=args.dropout,
            use_pssm_skip=bool(args.evo_pssm_skip),
            use_pssm_blosum=bool(args.evo_pssm_blosum),
            pssm_blosum_k=float(args.evo_pssm_blosum_k),
            use_js_shrink=bool(args.evo_js_shrink),
            js_shrink_k=float(args.evo_js_shrink_k),
            use_clade_skip=bool(args.evo_clade_skip),
            use_gemme_wtfree=bool(args.evo_gemme_wtfree),
            gemme_skip_hidden=int(args.evo_gemme_skip_hidden),
            gemme_skip_max_scale=float(args.evo_gemme_skip_max_scale),
            use_pssm_ctmc=bool(args.evo_pssm_ctmc),
            ctmc_k=float(args.evo_ctmc_k),
            use_fast_potts=bool(args.evo_fast_potts),
            j_low_rank=int(args.evo_j_low_rank),
            use_priv3d_aux=bool(args.evo_priv3d_aux),
        )

    base_lw = V2LossWeights.for_tower(tower_kind)
    evo_priv_aux = tower_kind.is_evo and bool(args.evo_priv3d_aux) and (not args.disable_all_aux)
    lw = V2LossWeights(
        w_potts_wt=base_lw.w_potts_wt if args.w_potts_wt is None else args.w_potts_wt,
        wt_label_smoothing=(
            base_lw.wt_label_smoothing if args.wt_label_smoothing is None else args.wt_label_smoothing
        ),
        w_homolog_nll=base_lw.w_homolog_nll if args.w_homolog_nll is None else args.w_homolog_nll,
        w_deep_msa_kl=base_lw.w_deep_msa_kl if args.w_deep_msa_kl is None else args.w_deep_msa_kl,
        w_indel_hmm=base_lw.w_indel_hmm if args.w_indel_hmm is None else args.w_indel_hmm,
        w_ins_aa=base_lw.w_ins_aa if args.w_ins_aa is None else args.w_ins_aa,
        w_unified_indel=base_lw.w_unified_indel if args.w_unified_indel is None else args.w_unified_indel,
        w_gauge_l2=base_lw.w_gauge_l2 if args.w_gauge_l2 is None else args.w_gauge_l2,
        w_h_l2=base_lw.w_h_l2 if args.w_h_l2 is None else args.w_h_l2,
        w_j_l2=base_lw.w_j_l2 if args.w_j_l2 is None else args.w_j_l2,
        w_h_gnn_l2=base_lw.w_h_gnn_l2 if args.w_h_gnn_l2 is None else args.w_h_gnn_l2,
        w_unmasked_wt_kl=base_lw.w_unmasked_wt_kl if args.w_unmasked_wt_kl is None else args.w_unmasked_wt_kl,
        tjet_loss_alpha=base_lw.tjet_loss_alpha if args.tjet_loss_alpha is None else args.tjet_loss_alpha,
        msa_supervision_policy=base_lw.msa_supervision_policy,
        w_aux_interface=0.0 if args.disable_all_aux else (0.10 if evo_priv_aux else base_lw.w_aux_interface),
        w_aux_func_sites=0.0 if args.disable_all_aux else (0.15 if evo_priv_aux else base_lw.w_aux_func_sites),
        w_aux_dynamics=0.0 if args.disable_all_aux else (0.10 if evo_priv_aux else base_lw.w_aux_dynamics),
        w_aux_pvtopo=0.0 if args.disable_all_aux else (0.10 if evo_priv_aux else base_lw.w_aux_pvtopo),
        w_aux_phylo_rate=0.0 if args.disable_all_aux else (0.05 if evo_priv_aux else base_lw.w_aux_phylo_rate),
        w_aux_burial_hse=0.20 if evo_priv_aux else 0.0,
        w_aux_dssp_ss=0.10 if evo_priv_aux else 0.0,
        w_aux_gnm_dynamics=(
            0.0
            if args.disable_all_aux
            else (
                float(args.w_aux_gnm_dynamics)
                if args.w_aux_gnm_dynamics is not None
                else (0.10 if (evo_priv_aux and tower_kind.is_evo_v4_or_v5) else 0.0)
            )
        ),
        w_aux_phys_ddg=(
            0.0
            if args.disable_all_aux
            else (
                float(args.w_aux_phys_ddg)
                if args.w_aux_phys_ddg is not None
                else (0.10 if (evo_priv_aux and tower_kind.is_evo_v4_or_v5) else 0.0)
            )
        ),
    )

    select_metric = (
        validate_select_metric_for_tower(tower_kind, args.select_metric)
        if args.select_metric is not None
        else default_select_metric_for_tower(tower_kind)
    )
    train_cfg = V2TrainConfig(
        tower_kind=tower_kind,
        val_fold=args.val_fold,
        epochs=args.epochs,
        lr=args.lr,
        lr_min=args.lr_min,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        grad_clip_norm=args.grad_clip_norm,
        ema_decay=args.ema_decay,
        amp=args.amp,
        compile_model=args.compile,
        seed=args.seed,
        num_workers=args.num_workers,
        max_nonfinite_steps=args.max_nonfinite_steps,
        eval_every=args.eval_every,
        dev_eval_epochs=tuple(
            sorted(set(_parse_int_csv(args.dev_eval_epochs)) | set(_parse_int_csv(args.diag_epochs)))
        ),
        save_snapshot_epochs=_parse_int_csv(args.save_snapshot_epochs),
        select_metric=select_metric,
        partner_dropout_prob=args.partner_dropout_prob,
        pocket_dropout_prob=args.pocket_dropout_prob,
        max_smoke_vram_gib=args.max_smoke_vram_gib,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        batch=TokenBatchConfig(
            max_tokens=args.max_tokens,
            max_batch_size=args.max_batch_size,
            eval_max_tokens=args.eval_max_tokens,
        ),
        dropout_cfg=_effective_dropout_cfg_for_model(
            model_cfg,
            ModalityDropoutConfig(
                msa_col_mask_prob=args.msa_col_mask_prob,
                msa_span_mask_frac=args.msa_span_mask_frac,
                shallow_shell_drop_prob=args.shallow_shell_drop_prob,
                edge_3d_drop_prob=args.edge_3d_drop_prob,
                token_3di_drop_prob=args.token_3di_drop_prob,
                msa_depth_thin_prob=args.msa_depth_thin_prob,
            ),
        ),
        loss_weights=lw,
        optimizer_kind=args.optimizer,
        muon_lr=args.muon_lr,
        muon_momentum=args.muon_momentum,
        muon_ns_steps=args.muon_ns_steps,
        scheduler_kind=args.scheduler,
        wsd_warmup_frac=args.wsd_warmup_frac,
        wsd_decay_frac=args.wsd_decay_frac,
        wsd_decay_type=args.wsd_decay_type,
        pack_tokens=(bool(args.pack_tokens) if tower_kind.is_evo_v4_or_v5 else False),
        pack_pad_multiple=int(args.pack_pad_multiple),
        decoupled_masking=(not bool(args.no_decoupled_masking)),
        masked_view_prob=float(args.masked_view_prob),
        homolog_k_sub=int(args.homolog_k_sub),
        progressive_crop_len=args.progressive_crop_len,
        progressive_crop_until_epoch=int(args.progressive_crop_until_epoch),
        warm_start_ckpt=args.warm_start_ckpt,
        head_warmup_epochs=int(args.head_warmup_epochs),
        fold_override=args.fold_override,
        evo_shell0_dropout_prob=float(args.evo_shell0_dropout_prob),
        profile_steps=(max(int(args.profile_steps), 10) if args.profile else int(args.profile_steps)),
    )

    if args.smoke_step:
        summary = run_v2_smoke_step(
            shards_dir=args.shards_dir,
            model_cfg=model_cfg,
            train_cfg=train_cfg,
            device=device,
        )
    else:
        summary = train_v2_model(
            shards_dir=args.shards_dir,
            out_dir=args.out_dir,
            model_cfg=model_cfg,
            train_cfg=train_cfg,
            device=device,
            dev_dir=args.dev_dir,
            dev_pvvshd_dir=args.dev_pvvshd_dir,
            resume_path=args.resume,
            warm_start_ckpt=args.warm_start_ckpt,
            hf_checkpoint_repo=args.hf_checkpoint_repo,
            hf_subdir=args.hf_subdir,
        )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    _cli()
