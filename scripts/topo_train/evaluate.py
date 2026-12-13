# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fold-0 4-regime evaluation, adversarial N-term-3D guard, int8 preview, and latency benchmarks."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from .constants import (
    ArchKind,
    DEFAULT_FEATURE_CONFIG,
    FEATURE_DIM,
    FEATURE_DIM_V1_BIOPHYS,
    FEATURE_DIM_V2,
    FEATURE_DIM_V2_BIOPHYS,
    FeatureConfig,
    ModalityRegime,
    STRUCT_3D_CHANNELS_V2,
    TopoProteinClass,
)
from .crf import CrfGrammar
from .dataset import (
    ProteinIndexRef,
    TopoShardCorpus,
    collate_protein_batch,
    make_eval_batches,
)
from .metrics import EvaluatedSample, evaluate_predictions, evaluate_stratified
from .models import TopoCrfModel, build_model, compute_model_flops_and_budget
from .quantize import clone_with_int8_weight_preview, estimate_weight_footprint
from .train import atomic_write_json


def infer_feature_config_from_checkpoint(raw_ckpt: dict[str, Any]) -> FeatureConfig:
    """Extracts persisted FeatureConfig from v2 checkpoints or infers exact v1 layout."""
    if "feature_config" in raw_ckpt and isinstance(raw_ckpt["feature_config"], dict):
        return FeatureConfig.from_dict(raw_ckpt["feature_config"])
    in_ch = int(raw_ckpt.get("in_channels", FEATURE_DIM))
    if in_ch == FEATURE_DIM:
        return FeatureConfig(use_slab_channels=False, use_biophys_1d=False)
    if in_ch == FEATURE_DIM_V2:
        return FeatureConfig(use_slab_channels=True, use_biophys_1d=False)
    if in_ch == FEATURE_DIM_V1_BIOPHYS:
        return FeatureConfig(use_slab_channels=False, use_biophys_1d=True)
    if in_ch == FEATURE_DIM_V2_BIOPHYS:
        return FeatureConfig(use_slab_channels=True, use_biophys_1d=True)
    return DEFAULT_FEATURE_CONFIG


def load_checkpoint(ckpt_path: Path) -> tuple[TopoCrfModel, dict[str, Any]]:
    """Loads a trained v1 or v2 TopoCrfModel checkpoint on CPU in eval mode."""
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = ArchKind(str(raw["arch"]))
    grammar = CrfGrammar.from_manifest_dict(raw["grammar"])
    dropout = float(raw.get("dropout", 0.1))
    in_channels = int(raw.get("in_channels", FEATURE_DIM))
    raw_dilations = raw.get("dilations")
    dilations = tuple(int(d) for d in raw_dilations) if raw_dilations else None
    use_aux_head = bool(raw.get("use_aux_cleavage_head", False))
    min_tm_duration_aa = int(
        raw.get("min_tm_duration_aa", raw.get("config", {}).get("min_tm_duration_aa", 1))
    )
    model = build_model(
        arch,
        grammar,
        in_channels=in_channels,
        dropout=dropout,
        dilations=dilations,
        use_aux_cleavage_head=use_aux_head,
        min_tm_duration_aa=min_tm_duration_aa,
    )
    model.load_state_dict(raw["model_state_dict"])
    model.eval()
    return model, raw


@torch.no_grad()
def _decode_refs(
    model: TopoCrfModel,
    corpus: TopoShardCorpus,
    refs: list[ProteinIndexRef],
    *,
    regime: ModalityRegime,
    feature_cfg: FeatureConfig = DEFAULT_FEATURE_CONFIG,
    mask_slab_channels: bool = False,
    adversarial_mask_nterm_3d_aa: int = 0,
    max_tokens_per_batch: int = 16384,
) -> list[EvaluatedSample]:
    model.eval()
    batches = make_eval_batches(refs, max_tokens_per_batch=max_tokens_per_batch, max_batch_size=32)
    samples: list[EvaluatedSample] = []
    for batch_refs in batches:
        batch = collate_protein_batch(
            corpus,
            batch_refs,
            regime=regime,
            adversarial_mask_nterm_3d_aa=adversarial_mask_nterm_3d_aa,
            feature_cfg=feature_cfg,
            mask_slab_channels=mask_slab_channels,
        )
        emissions = model.emit(batch.features, batch.lengths)
        paths = model.crf.viterbi_decode(emissions, batch.lengths)
        for ref, path in zip(batch.refs, paths):
            _, lmask, _, _, _ = corpus.slice_protein_views(ref)
            samples.append(EvaluatedSample(ref=ref, label_masks=lmask.copy(), pred_path=path))
    return samples


def _check_monotonicity(regimes: dict[str, dict[str, Any]], stratum: str, tol: float = 0.005) -> dict[str, Any]:
    m_1d = float(regimes["1D-only"][stratum]["macro_mcc"])
    m_msa = float(regimes["1D+MSA"][stratum]["macro_mcc"])
    m_3d = float(regimes["1D+3D"][stratum]["macro_mcc"])
    m_all = float(regimes["1D+MSA+3D"][stratum]["macro_mcc"])
    ok_msa = m_msa >= m_1d - tol
    ok_3d = m_3d >= m_1d - tol
    ok_all = m_all >= max(m_msa, m_3d) - tol
    return {
        "macro_mcc_1d": m_1d,
        "macro_mcc_1d_msa": m_msa,
        "macro_mcc_1d_3d": m_3d,
        "macro_mcc_1d_msa_3d": m_all,
        "delta_msa_vs_1d": m_msa - m_1d,
        "delta_3d_vs_1d": m_3d - m_1d,
        "delta_all_vs_best_single": m_all - max(m_msa, m_3d),
        "strict_monotone": (m_msa >= m_1d) and (m_3d >= m_1d) and (m_all >= max(m_msa, m_3d)),
        "within_tol_monotone": ok_msa and ok_3d and ok_all,
        "tolerance": tol,
    }


def evaluate_checkpoint_full(
    ckpt_path: Path,
    shards_dir: Path,
    *,
    val_fold: int = 0,
    threads: int = 6,
    eval_int8: bool = True,
    verify_sha256: bool = True,
    recompute_transitive_folds: bool = True,
) -> dict[str, Any]:
    """Runs full Fold-0 evaluation across all 4 regimes, no-slab diagnostic, adversarial guard, and int8."""
    torch.set_num_threads(threads)
    model, raw_ckpt = load_checkpoint(ckpt_path)
    feature_cfg = infer_feature_config_from_checkpoint(raw_ckpt)
    footprint = estimate_weight_footprint(model)
    compute_budget = compute_model_flops_and_budget(model, seq_len=400)

    with TopoShardCorpus(shards_dir, verify_sha256=verify_sha256) as corpus:
        resolved_dim, effective_s3d, *_ = feature_cfg.resolve_for_shard_channels(
            corpus.struct3d_channels
        )
        if resolved_dim != model.in_channels:
            raise ValueError(
                f"Checkpoint in_channels ({model.in_channels}) mismatches resolved FeatureConfig "
                f"dimension ({resolved_dim}) for shard struct3d_channels={corpus.struct3d_channels}"
            )
        _, val_refs = corpus.split_train_val(
            val_fold=val_fold,
            recompute_transitive_folds=recompute_transitive_folds,
        )
        glob_val_refs = [r for r in val_refs if r.primary_class == int(TopoProteinClass.GLOBULAR)]

        fp32_regimes: dict[str, dict[str, Any]] = {}
        for regime in ModalityRegime:
            samples = _decode_refs(
                model, corpus, val_refs, regime=regime, feature_cfg=feature_cfg
            )
            fp32_regimes[regime.value] = evaluate_stratified(samples, corpus.grammar)

        # Anti-circularity diagnostic: evaluate 1D+MSA+3D with slab ch6..9 zeroed strictly when effective_s3d == 10.
        diagnostic_no_slab_ch: dict[str, Any] | None = None
        if effective_s3d == STRUCT_3D_CHANNELS_V2:
            no_slab_samples = _decode_refs(
                model,
                corpus,
                val_refs,
                regime=ModalityRegime.SEQ_1D_MSA_3D,
                feature_cfg=feature_cfg,
                mask_slab_channels=True,
            )
            diagnostic_no_slab_ch = evaluate_stratified(no_slab_samples, corpus.grammar)

        # Adversarial missing-N-term-3D cytosolic FPR guard (0..min(30, L) masked on Fold-0 Globular)
        adv_guard: dict[str, dict[str, float | bool]] = {}
        for regime in (ModalityRegime.SEQ_1D_3D, ModalityRegime.SEQ_1D_MSA_3D):
            unmasked_fpr = float(fp32_regimes[regime.value]["all"]["globular_fpr"])
            masked_samples = _decode_refs(
                model,
                corpus,
                glob_val_refs,
                regime=regime,
                feature_cfg=feature_cfg,
                adversarial_mask_nterm_3d_aa=30,
            )
            masked_metrics = evaluate_predictions(masked_samples, corpus.grammar)
            masked_fpr = float(masked_metrics["globular_fpr"])
            delta_fpr = masked_fpr - unmasked_fpr
            adv_guard[regime.value] = {
                "globular_n": len(glob_val_refs),
                "fpr_unmasked_3d": unmasked_fpr,
                "fpr_masked_nterm30_3d": masked_fpr,
                "delta_fpr": delta_fpr,
                "pass_le_0_005": delta_fpr <= 0.005,
            }

        int8_out: dict[str, Any] = {}
        if eval_int8:
            q_model = clone_with_int8_weight_preview(model)
            q_model.eval()
            q_regimes: dict[str, dict[str, Any]] = {}
            deltas: dict[str, dict[str, float]] = {}
            for regime in ModalityRegime:
                q_samples = _decode_refs(
                    q_model, corpus, val_refs, regime=regime, feature_cfg=feature_cfg
                )
                q_strat = evaluate_stratified(q_samples, corpus.grammar)
                q_regimes[regime.value] = q_strat
                f_all = fp32_regimes[regime.value]["all"]
                q_all = q_strat["all"]
                deltas[regime.value] = {
                    "delta_macro_mcc": float(q_all["macro_mcc"]) - float(f_all["macro_mcc"]),
                    "delta_curated_macro_mcc": float(q_strat["swissprot_curated"]["macro_mcc"])
                    - float(fp32_regimes[regime.value]["swissprot_curated"]["macro_mcc"]),
                    "delta_topo_dom_acc": float(q_all["oriented_topo_dom"]["residue_accuracy"])
                    - float(f_all["oriented_topo_dom"]["residue_accuracy"]),
                    "delta_alpha_seg_f1": float(q_all["segments"]["AlphaTM"]["f1"])
                    - float(f_all["segments"]["AlphaTM"]["f1"]),
                    "delta_beta_seg_f1": float(q_all["segments"]["BetaOMP"]["f1"])
                    - float(f_all["segments"]["BetaOMP"]["f1"]),
                }
            int8_out = {
                "regimes": q_regimes,
                "deltas_vs_fp32": deltas,
                "mean_macro_mcc_int8": float(
                    np.mean([v["all"]["macro_mcc"] for v in q_regimes.values()])
                ),
            }

        mean_all = float(np.mean([v["all"]["macro_mcc"] for v in fp32_regimes.values()]))
        mean_curated = float(
            np.mean([v["swissprot_curated"]["macro_mcc"] for v in fp32_regimes.values()])
        )
        mean_gold_and_non_rule = float(
            np.mean([v["gold_and_non_rule"]["macro_mcc"] for v in fp32_regimes.values()])
        )
        return {
            "arch": model.arch.value,
            "in_channels": model.in_channels,
            "feature_config": feature_cfg.to_dict(),
            "dilations": list(model.dilations) if model.dilations else None,
            "min_tm_duration_aa": model.min_tm_duration_aa,
            "checkpoint": str(ckpt_path),
            "best_epoch": int(raw_ckpt.get("best_epoch", -1)),
            "val_fold": val_fold,
            "val_proteins": len(val_refs),
            "footprint": footprint.to_dict(),
            "compute_budget": compute_budget.to_dict(),
            "mean_macro_mcc_all": mean_all,
            "mean_macro_mcc_curated": mean_curated,
            "mean_macro_mcc_gold_and_non_rule": mean_gold_and_non_rule,
            "monotonicity_all": _check_monotonicity(fp32_regimes, "all"),
            "monotonicity_curated": _check_monotonicity(fp32_regimes, "swissprot_curated"),
            "monotonicity_gold_and_non_rule": _check_monotonicity(fp32_regimes, "gold_and_non_rule"),
            "adversarial_nterm30_3d_guard": adv_guard,
            "fp32_regimes": fp32_regimes,
            "diagnostic_no_slab_ch": diagnostic_no_slab_ch,
            "int8_preview": int8_out,
        }


@dataclass(frozen=True)
class LatencyStats:
    """Decomposed single-chain CPU latency statistics (ms)."""

    seq_len: int
    threads: int
    repeats: int
    backbone_median_ms: float
    backbone_p95_ms: float
    crf_viterbi_median_ms: float
    crf_viterbi_p95_ms: float
    total_median_ms: float
    total_p95_ms: float

    def to_dict(self) -> dict[str, float | int]:
        return {
            "seq_len": self.seq_len,
            "threads": self.threads,
            "repeats": self.repeats,
            "backbone_median_ms": self.backbone_median_ms,
            "backbone_p95_ms": self.backbone_p95_ms,
            "crf_viterbi_median_ms": self.crf_viterbi_median_ms,
            "crf_viterbi_p95_ms": self.crf_viterbi_p95_ms,
            "total_median_ms": self.total_median_ms,
            "total_p95_ms": self.total_p95_ms,
        }


@torch.no_grad()
def benchmark_single_chain_latency(
    model: TopoCrfModel,
    *,
    seq_lens: tuple[int, ...] = (400, 4000),
    thread_counts: tuple[int, ...] = (1, 6),
    warmup: int = 3,
    repeats_short: int = 25,
    repeats_long: int = 7,
) -> list[dict[str, float | int]]:
    """Measures decomposed single-chain backbone_ms, crf_viterbi_ms, and total_ms in fp32."""
    model.eval()
    rng = np.random.default_rng(12345)
    rows: list[dict[str, float | int]] = []

    for threads in thread_counts:
        torch.set_num_threads(threads)
        for seq_len in seq_lens:
            feats = torch.from_numpy(rng.random((1, seq_len, model.in_channels), dtype=np.float32))
            lengths = torch.tensor([seq_len], dtype=torch.int64)
            reps = repeats_short if seq_len <= 1000 else repeats_long

            for _ in range(warmup):
                em = model.emit(feats, lengths)
                _ = model.crf.viterbi_decode(em, lengths)

            bb_ms: list[float] = []
            crf_ms: list[float] = []
            tot_ms: list[float] = []
            for _ in range(reps):
                t0 = time.perf_counter()
                em = model.emit(feats, lengths)
                t1 = time.perf_counter()
                _ = model.crf.viterbi_decode(em, lengths)
                t2 = time.perf_counter()
                bb_ms.append((t1 - t0) * 1000.0)
                crf_ms.append((t2 - t1) * 1000.0)
                tot_ms.append((t2 - t0) * 1000.0)

            stats = LatencyStats(
                seq_len=seq_len,
                threads=threads,
                repeats=reps,
                backbone_median_ms=float(np.median(bb_ms)),
                backbone_p95_ms=float(np.percentile(bb_ms, 95)),
                crf_viterbi_median_ms=float(np.median(crf_ms)),
                crf_viterbi_p95_ms=float(np.percentile(crf_ms, 95)),
                total_median_ms=float(np.median(tot_ms)),
                total_p95_ms=float(np.percentile(tot_ms, 95)),
            )
            rows.append(stats.to_dict())
    return rows


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained PVTSHD01 topology checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--shards-dir", type=Path, help="Required unless --bench-latency-only is passed")
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--val-fold", type=int, default=0)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--no-int8", action="store_true")
    parser.add_argument("--skip-sha256", action="store_true")
    parser.add_argument("--raw-shard-folds", action="store_true")
    parser.add_argument("--bench-latency-only", action="store_true", help="Run only decomposed L=400/4000 CPU latency benchmark")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.bench_latency_only:
        model, _ = load_checkpoint(args.checkpoint)
        rows = benchmark_single_chain_latency(model)
        payload = {
            "arch": model.arch.value,
            "in_channels": model.in_channels,
            "checkpoint": str(args.checkpoint),
            "footprint": estimate_weight_footprint(model).to_dict(),
            "compute_budget": compute_model_flops_and_budget(model, seq_len=400).to_dict(),
            "latency": rows,
        }
        atomic_write_json(args.out_json, payload)
        for row in rows:
            print(
                f"[{model.arch.value}] L={row['seq_len']:4d} T={row['threads']} "
                f"backbone={row['backbone_median_ms']:.2f}ms (p95 {row['backbone_p95_ms']:.2f}ms) "
                f"crf={row['crf_viterbi_median_ms']:.2f}ms "
                f"total={row['total_median_ms']:.2f}ms",
                flush=True,
            )
        return

    if args.shards_dir is None:
        raise SystemExit("--shards-dir is required unless --bench-latency-only is set")
    report = evaluate_checkpoint_full(
        ckpt_path=args.checkpoint,
        shards_dir=args.shards_dir,
        val_fold=args.val_fold,
        threads=args.threads,
        eval_int8=not args.no_int8,
        verify_sha256=not args.skip_sha256,
        recompute_transitive_folds=not args.raw_shard_folds,
    )
    atomic_write_json(args.out_json, report)
    print(
        f"[{report['arch']}] Eval complete: mean_mcc_all={report['mean_macro_mcc_all']:.4f}, "
        f"mean_mcc_curated={report['mean_macro_mcc_curated']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
