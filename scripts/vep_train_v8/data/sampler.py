# SPDX-License-Identifier: AGPL-3.0-or-later
"""Metadata scanner, token-budget sampler, and lazy per-worker `PVVSHD04` `Dataset`."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from ..constants import MAX_PARTNER_RESIDUES, PVVSHD_V4_VERSION, AuxPresenceFlags, TowerKind
from .evo_features import EvoV6SampleRecord, build_evo_v6_sample_numpy
from .fold_override import FoldOverrideMap, load_fold_override
from .graph import make_sample_rng
from .shards import PvvshdShard
from .struct3d_features import (
    ModalityDropoutConfig,
    StratumWeightsConfig,
    Struct3dSampleRecord,
    build_struct3d_v4_sample_numpy,
)


@dataclass(frozen=True, slots=True)
class EpochSampleIndex:
    sample_idx: int
    epoch: int


@dataclass(frozen=True, slots=True)
class SampleIndexMeta:
    shard_idx: int
    record_idx: int
    seq_len: int
    partner_count: int
    stratum: int
    fold_id: int
    has_3d: bool
    has_msa: bool


class LazyWorkerShardCache:
    """Per-worker lazy `mmap` cache of `PVVSHD04` shards."""

    def __init__(
        self,
        shard_dir: str | Path,
        shard_files: tuple[str, ...],
        *,
        gemme_ind_sidecar_dir: str | Path | None = None,
    ) -> None:
        self._dir = Path(shard_dir)
        self._files = shard_files
        self._gemme_ind_sidecar_dir: Path | None = Path(gemme_ind_sidecar_dir) if gemme_ind_sidecar_dir is not None else None
        self._open: dict[int, PvvshdShard] = {}

    def get_shard(self, shard_idx: int) -> PvvshdShard:
        sh = self._open.get(shard_idx)
        if sh is None:
            sh = PvvshdShard(
                self._dir / self._files[shard_idx],
                verify_checksums=False,
                gemme_ind_sidecar_dir=self._gemme_ind_sidecar_dir,
            )
            self._open[shard_idx] = sh
        return sh

    def close(self) -> None:
        for sh in self._open.values():
            sh.close()
        self._open.clear()


def scan_corpus_metadata(
    shard_dir: str | Path,
    *,
    tower_kind: TowerKind,
    folds: set[int] | None = None,
    max_samples: int | None = None,
    max_partner_nodes: int = MAX_PARTNER_RESIDUES,
    verify_checksums: bool = False,
    fold_override: FoldOverrideMap | str | Path | None = None,
) -> tuple[tuple[str, ...], list[SampleIndexMeta]]:
    root = Path(shard_dir)
    manifest_bytes = (root / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    if manifest.get("format_version") is not None and int(manifest["format_version"]) != PVVSHD_V4_VERSION:
        raise ValueError(f"Expected PVVSHD04 (format_version={PVVSHD_V4_VERSION}), got {manifest.get('format_version')}")
    shard_files = tuple(str(entry["filename"]) for entry in manifest["shards"])
    resolved_folds: dict[str, list[int]] | None = None
    if fold_override is not None:
        om = fold_override if isinstance(fold_override, FoldOverrideMap) else load_fold_override(fold_override)
        resolved_folds = om.validate_corpus_complete(root, shard_files, manifest_bytes=manifest_bytes, verify_checksums=verify_checksums)

    metas: list[SampleIndexMeta] = []
    for s_idx, fname in enumerate(shard_files):
        with PvvshdShard(root / fname, verify_checksums=verify_checksums) as shard:
            fids = resolved_folds[fname] if resolved_folds is not None else shard.records["fold_id"].tolist()
            lens = shard.records["seq_len"].tolist()
            pcnts = shard.records["partner_count"].tolist()
            strata = shard.records["stratum"].tolist()
            flags = shard.records["aux_flags"].tolist()
        for r_idx in range(len(lens)):
            fv = int(fids[r_idx])
            if folds is not None and fv not in folds:
                continue
            fl = int(flags[r_idx])
            h3d, hmsa = (fl & int(AuxPresenceFlags.HAS_3D_COORDS)) != 0, (fl & int(AuxPresenceFlags.HAS_MSA)) != 0
            if (tower_kind is TowerKind.STRUCT3D_V4 and not h3d) or (tower_kind is TowerKind.EVO_V6 and not hmsa):
                continue
            metas.append(SampleIndexMeta(s_idx, r_idx, int(lens[r_idx]), min(int(pcnts[r_idx]), int(max_partner_nodes)), int(strata[r_idx]), fv, h3d, hmsa))
            if max_samples is not None and len(metas) >= max_samples:
                return shard_files, metas
    return shard_files, metas


class TokenBudgetBatchSampler:
    """Partner-aware dynamic batch sampler (padded `B * (L_q + P)_max <= max_tokens` or packed `sum(L) <= max_tokens`)."""

    def __init__(
        self,
        metas: list[SampleIndexMeta],
        *,
        tower_kind: TowerKind,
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
        self.metas, self.tower_kind = metas, tower_kind
        self.max_tokens, self.max_batch_size = int(max_tokens), int(max_batch_size)
        self.max_effective_len, self.max_partner_nodes = max_effective_len, int(max_partner_nodes)
        self.stratum_weights, self.shuffle, self.seed = stratum_weights, shuffle, int(seed)
        self.bucket_jitter, self.include_epoch, self.pack_mode = float(bucket_jitter), bool(include_epoch), bool(pack_mode)
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def set_max_effective_len(self, max_effective_len: int | None) -> None:
        self.max_effective_len = None if max_effective_len is None else int(max_effective_len)

    def effective_len(self, meta: SampleIndexMeta) -> int:
        q_len = min(meta.seq_len, self.max_effective_len) if self.max_effective_len is not None else meta.seq_len
        p_len = min(meta.partner_count, self.max_partner_nodes) if self.tower_kind is TowerKind.STRUCT3D_V4 else 0
        return q_len + p_len

    def build_batches(self) -> list[list[int]]:
        n = len(self.metas)
        if n == 0:
            return []
        rng = np.random.Generator(np.random.PCG64(self.seed + 1_000_003 * self._epoch))
        if self.shuffle and self.stratum_weights is not None:
            w = np.array([self.stratum_weights.weight_for(m.stratum) for m in self.metas], dtype=np.float64)
            w /= w.sum()
            selected: list[int] = rng.choice(n, size=n, replace=True, p=w).tolist()
        else:
            selected = list(range(n))
        if self.shuffle and self.bucket_jitter > 0.0:
            jitter = rng.uniform(1.0 - self.bucket_jitter, 1.0 + self.bucket_jitter, size=len(selected))
            order = np.argsort([self.effective_len(self.metas[idx]) * float(j) for idx, j in zip(selected, jitter, strict=True)])
            ordered = [selected[int(i)] for i in order]
        else:
            ordered = sorted(selected, key=lambda idx: (self.effective_len(self.metas[idx]), idx))

        batches: list[list[int]] = []
        cur: list[int] = []
        cur_max = cur_sum = 0
        for idx in ordered:
            l_eff = self.effective_len(self.metas[idx])
            if self.pack_mode:
                if cur and (cur_sum + l_eff > self.max_tokens):
                    batches.append(cur)
                    cur, cur_sum = [idx], l_eff
                else:
                    cur.append(idx)
                    cur_sum += l_eff
            else:
                cand_max = max(cur_max, l_eff)
                if cur and (len(cur) + 1 > self.max_batch_size or (len(cur) + 1) * cand_max > self.max_tokens):
                    batches.append(cur)
                    cur, cur_max = [idx], l_eff
                else:
                    cur.append(idx)
                    cur_max = cand_max
        if cur:
            batches.append(cur)
        if self.shuffle:
            batches = [batches[int(i)] for i in rng.permutation(len(batches))]
        return batches

    def __iter__(self) -> Iterator[list[EpochSampleIndex]] | Iterator[list[int]]:
        batches = self.build_batches()
        if self.include_epoch:
            ep = self._epoch
            for b in batches:
                yield [EpochSampleIndex(idx, ep) for idx in b]
        else:
            yield from batches

    def __len__(self) -> int:
        return len(self.build_batches())


class TowerShardDataset(Dataset[Struct3dSampleRecord | EvoV6SampleRecord]):
    """Picklable lazy-mmap Dataset emitting `Struct3dSampleRecord` or `EvoV6SampleRecord`."""

    def __init__(
        self,
        shard_dir: str | Path,
        shard_files: tuple[str, ...],
        metas: list[SampleIndexMeta],
        *,
        tower_kind: TowerKind,
        k_neighbors: int,
        partner_k_neighbors: int = 8,
        max_partner_nodes: int = MAX_PARTNER_RESIDUES,
        partner_cutoff_angstrom: float = 22.0,
        use_gauss_dca_skip: bool = False,
        use_blosum_pca4_edge: bool = False,
        is_training: bool = True,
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
        evo_shell0_dropout_prob: float = 0.30,
        gemme_ind_sidecar_dir: str | Path | None = None,
    ) -> None:
        self.shard_dir, self.shard_files, self.metas = str(Path(shard_dir)), shard_files, metas
        self.gemme_ind_sidecar_dir: str | None = None if gemme_ind_sidecar_dir is None else str(Path(gemme_ind_sidecar_dir))
        self.tower_kind, self.k_neighbors = tower_kind, int(k_neighbors)
        self.partner_k_neighbors, self.max_partner_nodes = int(partner_k_neighbors), int(max_partner_nodes)
        self.partner_cutoff_angstrom = float(partner_cutoff_angstrom)
        self.use_gauss_dca_skip, self.use_blosum_pca4_edge = bool(use_gauss_dca_skip), bool(use_blosum_pca4_edge)
        self.is_training, self.dropout_cfg = bool(is_training), dropout_cfg
        self.partner_dropout_prob, self.pocket_dropout_prob = float(partner_dropout_prob), float(pocket_dropout_prob)
        self.base_seed, self.eval_msa_col_mask_prob = int(base_seed), float(eval_msa_col_mask_prob)
        self.homolog_k_sub, self.decoupled_masking = int(homolog_k_sub), bool(decoupled_masking)
        self.masked_view_prob, self.evo_shell0_dropout_prob = float(masked_view_prob), float(evo_shell0_dropout_prob)
        self.progressive_crop_len = None if progressive_crop_len is None else int(progressive_crop_len)
        self.progressive_crop_until_epoch = int(progressive_crop_until_epoch)
        self.epoch = 0
        self._cache: LazyWorkerShardCache | None = None

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _get_cache(self) -> LazyWorkerShardCache:
        if self._cache is None:
            self._cache = LazyWorkerShardCache(
                self.shard_dir,
                self.shard_files,
                gemme_ind_sidecar_dir=self.gemme_ind_sidecar_dir,
            )
        return self._cache

    def close(self) -> None:
        if self._cache is not None:
            self._cache.close()
            self._cache = None

    def __getstate__(self) -> dict[str, object]:
        st = self.__dict__.copy()
        st["_cache"] = None
        return st

    def __len__(self) -> int:
        return len(self.metas)

    def __getitem__(self, item: int | EpochSampleIndex) -> Struct3dSampleRecord | EvoV6SampleRecord:
        idx, ep = (item.sample_idx, item.epoch) if isinstance(item, EpochSampleIndex) else (int(item), self.epoch)
        meta = self.metas[idx]
        view = self._get_cache().get_shard(meta.shard_idx).sample(meta.record_idx)
        rng: np.random.Generator | None = (
            make_sample_rng(self.base_seed, ep, idx) if self.is_training
            else (make_sample_rng(self.base_seed, 0, idx) if self.eval_msa_col_mask_prob > 0.0 else None)
        )
        eff_drop = (
            replace(self.dropout_cfg, max_train_crop_len=int(self.progressive_crop_len))
            if (self.is_training and self.progressive_crop_len is not None and self.progressive_crop_until_epoch > 0 and ep <= self.progressive_crop_until_epoch)
            else self.dropout_cfg
        )
        if self.tower_kind is TowerKind.STRUCT3D_V4:
            return build_struct3d_v4_sample_numpy(
                view, is_training=self.is_training, k_neighbors=self.k_neighbors,
                partner_k_neighbors=self.partner_k_neighbors, max_partner_nodes=self.max_partner_nodes,
                partner_cutoff_angstrom=self.partner_cutoff_angstrom, dropout_cfg=eff_drop,
                partner_dropout_prob=self.partner_dropout_prob if self.is_training else 0.0,
                pocket_dropout_prob=self.pocket_dropout_prob if self.is_training else 0.0, rng=rng,
            )
        return build_evo_v6_sample_numpy(
            view, is_training=self.is_training, k_neighbors=self.k_neighbors,
            use_gauss_dca_skip=self.use_gauss_dca_skip, use_blosum_pca4_edge=self.use_blosum_pca4_edge,
            dropout_cfg=eff_drop, rng=rng, homolog_k_sub=self.homolog_k_sub,
            decoupled_masking=self.decoupled_masking, masked_view_prob=self.masked_view_prob,
            eval_msa_col_mask_prob=self.eval_msa_col_mask_prob,
            shell0_dropout_prob=self.evo_shell0_dropout_prob if self.is_training else 0.0,
        )
