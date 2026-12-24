# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fold-0 4-regime evaluation, adversarial N-term-3D guard, Fold-0 shallow-MSA/tag probes, int8 preview, and latency benchmarks."""

from __future__ import annotations

import argparse
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypedDict, cast

import numpy as np
import torch

from .augment import (
    HIS6_TEV_TAG_SEQ,
    RawProteinSample,
    apply_synthetic_nterm_tag,
    subsample_shallow_msa,
)
from .biophys_1d import compute_biophys_1d_features, compute_pssm_profile_features
from .constants import (
    ALL_SORTING_PRESENCE_FLAGS,
    DEFAULT_FEATURE_CONFIG,
    FEATURE_DIM,
    FEATURE_DIM_V1_BIOPHYS,
    FEATURE_DIM_V2,
    FEATURE_DIM_V2_BIOPHYS,
    FEATURE_DIM_V4,
    FEATURE_DIM_V4_NO_BIOPHYS,
    FEATURE_DIM_V5,
    FEATURE_DIM_V5_NO_BIOPHYS,
    IDX_HAS_MSA,
    LOC10_TAX_MASK,
    PVTOPO_DEFAULT_LOC_HEAD_BOTTLENECK,
    PVTOPO_NUM_LOC_CLASSES,
    PVTOPO_NUM_MEM_ASSOC,
    SLICE_MSA,
    STRUCT_3D_CHANNELS_V2,
    ArchKind,
    CoarseTaxonomy,
    ColFlags,
    CrfState,
    FeatureConfig,
    FeatureConfigDict,
    LineageTax6,
    ModalityRegime,
    TopoProteinClass,
)
from .crf import CrfGrammar
from .dataset import (
    ProteinIndexRef,
    TopoShardCorpus,
    collate_protein_batch,
    compute_length_invariant_pos_features,
    make_eval_batches,
)
from .metrics import (
    EvaluatedSample,
    Loc10MetricsDict,
    StratifiedMetricsDict,
    evaluate_loc10_memassoc,
    evaluate_predictions,
    evaluate_stratified,
    predict_primary_class,
)
from .models import ModelComputeBudgetDict, TopoCrfModel, build_model, compute_model_flops_and_budget
from .quantize import WeightFootprintDict, clone_with_int8_weight_preview, estimate_weight_footprint
from .train import atomic_write_json


class MonotonicityReportDict(TypedDict):
    """Typed 4-regime monotonicity summary."""

    macro_mcc_1d: float
    macro_mcc_1d_msa: float
    macro_mcc_1d_3d: float
    macro_mcc_1d_msa_3d: float
    delta_msa_vs_1d: float
    delta_3d_vs_1d: float
    delta_all_vs_best_single: float
    strict_monotone: bool
    within_tol_monotone: bool
    tolerance: float


class AdvGuardRegimeDict(TypedDict):
    """Typed adversarial N-term-30 3D masking guard summary."""

    globular_n: int
    fpr_unmasked_3d: float
    fpr_masked_nterm30_3d: float
    delta_fpr: float
    pass_le_0_005: bool


class ShallowMsaDepthProbeDict(TypedDict):
    """Typed Fold-0 synthetic shallow-MSA flip-rate probe for one depth N."""

    depth: int
    n_proteins: int
    n_flipped: int
    flip_rate: float
    macro_mcc: float
    cleavage_site_exact_match: float


class Fold0ShallowMsaProbeDict(TypedDict):
    """Typed Fold-0 synthetic shallow-MSA (N in {2, 3, 5}) stability probe."""

    n_msa_proteins: int
    mean_flip_rate: float
    by_depth: dict[str, ShallowMsaDepthProbeDict]


class Fold0TagFprProbeDict(TypedDict):
    """Typed Fold-0 synthetic His6-TEV N-terminal tag FPR probe."""

    tag_seq: str
    n_globular: int
    untagged_fpr: float
    his6_tev_tag_fpr: float
    delta_fpr: float


class Int8DeltaDict(TypedDict):
    """Typed per-regime int8-vs-fp32 metric delta."""

    delta_macro_mcc: float
    delta_curated_macro_mcc: float
    delta_topo_dom_acc: float
    delta_alpha_seg_f1: float
    delta_beta_seg_f1: float


class Int8PreviewDict(TypedDict):
    """Typed int8 weight preview report."""

    regimes: dict[str, StratifiedMetricsDict]
    deltas_vs_fp32: dict[str, Int8DeltaDict]
    mean_macro_mcc_int8: float


class LatencyRowDict(TypedDict):
    """Typed single-chain CPU latency row."""

    seq_len: int
    threads: int
    repeats: int
    backbone_median_ms: float
    backbone_p95_ms: float
    crf_viterbi_median_ms: float
    crf_viterbi_p95_ms: float
    total_median_ms: float
    total_p95_ms: float


class EvalCheckpointReportDict(TypedDict):
    """Typed full Fold-0 checkpoint evaluation report."""

    arch: str
    in_channels: int
    feature_config: FeatureConfigDict
    dilations: list[int] | None
    use_latent_cs_crf: bool
    use_multiscale_stem: bool
    use_state18_decode: bool
    min_tm_duration_aa: int
    checkpoint: str
    best_epoch: int
    val_fold: int
    val_proteins: int
    footprint: WeightFootprintDict
    compute_budget: ModelComputeBudgetDict
    mean_macro_mcc_all: float
    mean_macro_mcc_curated: float
    mean_macro_mcc_gold_and_non_rule: float
    monotonicity_all: MonotonicityReportDict
    monotonicity_curated: MonotonicityReportDict
    monotonicity_gold_and_non_rule: MonotonicityReportDict
    adversarial_nterm30_3d_guard: dict[str, AdvGuardRegimeDict]
    fold0_shallow_msa_probe: Fold0ShallowMsaProbeDict | None
    fold0_his6_tev_tag_fpr_probe: Fold0TagFprProbeDict | None
    fp32_regimes: dict[str, StratifiedMetricsDict]
    loc10_regimes: dict[str, Loc10MetricsDict] | None
    diagnostic_no_slab_ch: StratifiedMetricsDict | None
    int8_preview: Int8PreviewDict | None


def infer_feature_config_from_checkpoint(raw_ckpt: Mapping[str, Any]) -> FeatureConfig:
    """Extracts persisted FeatureConfig from checkpoints or infers exact layout from in_channels."""
    fc_raw = raw_ckpt.get("feature_config")
    if isinstance(fc_raw, Mapping):
        return FeatureConfig.from_dict(fc_raw)
    in_ch = int(raw_ckpt.get("in_channels", FEATURE_DIM))
    if in_ch == FEATURE_DIM:
        return FeatureConfig(use_slab_channels=False, use_biophys_1d=False, use_lineage_tax6=False, use_continuous_neff=False)
    if in_ch == FEATURE_DIM_V2:
        return FeatureConfig(use_slab_channels=True, use_biophys_1d=False, use_lineage_tax6=False, use_continuous_neff=False)
    if in_ch == FEATURE_DIM_V1_BIOPHYS:
        return FeatureConfig(use_slab_channels=False, use_biophys_1d=True, use_lineage_tax6=False, use_continuous_neff=False)
    if in_ch == FEATURE_DIM_V2_BIOPHYS:
        return FeatureConfig(use_slab_channels=True, use_biophys_1d=True, use_lineage_tax6=False, use_continuous_neff=False)
    if in_ch == FEATURE_DIM_V4_NO_BIOPHYS:
        return FeatureConfig(use_slab_channels=False, use_biophys_1d=False, use_lineage_tax6=True, use_continuous_neff=True)
    if in_ch == FEATURE_DIM_V4:
        return FeatureConfig(use_slab_channels=False, use_biophys_1d=True, use_lineage_tax6=True, use_continuous_neff=True)
    if in_ch == FEATURE_DIM_V5_NO_BIOPHYS:
        return FeatureConfig(
            use_slab_channels=False,
            use_biophys_1d=False,
            use_lineage_tax6=True,
            use_continuous_neff=True,
            use_pssm_profile_feats=True,
            use_v5_motifs=False,
        )
    if in_ch == FEATURE_DIM_V5:
        return FeatureConfig(
            use_slab_channels=False,
            use_biophys_1d=True,
            use_lineage_tax6=True,
            use_continuous_neff=True,
            use_pssm_profile_feats=True,
            use_v5_motifs=True,
        )
    return DEFAULT_FEATURE_CONFIG


def load_checkpoint(ckpt_path: Path) -> tuple[TopoCrfModel, dict[str, Any]]:
    """Loads a trained v1, v2, PVTOPO04, or PVTOPO05 TopoCrfModel checkpoint on CPU in eval mode."""
    raw = cast(dict[str, Any], torch.load(ckpt_path, map_location="cpu", weights_only=False))
    arch = ArchKind(str(raw["arch"]))
    grammar = CrfGrammar.from_manifest_dict(raw["grammar"])
    dropout = float(raw.get("dropout", 0.1))
    in_channels = int(raw.get("in_channels", FEATURE_DIM))
    raw_dilations = raw.get("dilations")
    dilations = tuple(int(d) for d in raw_dilations) if raw_dilations else None
    use_aux_head = bool(raw.get("use_aux_cleavage_head", False))
    use_lupi_heads = bool(raw.get("use_lupi_aux_heads", False))
    use_multiscale_stem = bool(raw.get("use_multiscale_stem", False))
    use_tax_crf_bias = bool(raw.get("use_tax_crf_bias", False))
    use_loc10_head = bool(raw.get("use_loc10_head", False))
    bigru_hidden = int(raw.get("bigru_hidden", 0))
    loc_head_bottleneck = int(raw.get("loc_head_bottleneck", PVTOPO_DEFAULT_LOC_HEAD_BOTTLENECK))
    if loc_head_bottleneck < 1:
        loc_head_bottleneck = PVTOPO_DEFAULT_LOC_HEAD_BOTTLENECK
    cfg_raw = raw.get("config", {})
    use_loc_global_ctx = bool(
        raw.get(
            "use_loc_global_ctx",
            cfg_raw.get("use_loc_global_ctx", False) if isinstance(cfg_raw, Mapping) else False,
        )
    )
    min_tm_val = raw.get("min_tm_duration_aa")
    if min_tm_val is None and isinstance(cfg_raw, Mapping):
        min_tm_val = cfg_raw.get("min_tm_duration_aa", 1)
    min_tm_duration_aa = int(min_tm_val if min_tm_val is not None else 1)
    model = build_model(
        arch,
        grammar,
        in_channels=in_channels,
        dropout=dropout,
        dilations=dilations,
        use_multiscale_stem=use_multiscale_stem,
        use_aux_cleavage_head=use_aux_head,
        use_lupi_aux_heads=use_lupi_heads,
        min_tm_duration_aa=min_tm_duration_aa,
        use_tax_crf_bias=use_tax_crf_bias,
        use_loc10_head=use_loc10_head,
        bigru_hidden=bigru_hidden,
        loc_head_bottleneck=loc_head_bottleneck,
        use_loc_global_ctx=use_loc_global_ctx,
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
    use_state18_decode: bool = False,
) -> list[EvaluatedSample]:
    model.eval()
    topo_refs = [r for r in refs if r.has_topology_crf]
    batches = make_eval_batches(topo_refs, max_tokens_per_batch=max_tokens_per_batch, max_batch_size=32)
    samples: list[EvaluatedSample] = []
    for batch_refs in batches:
        batch = collate_protein_batch(
            corpus,
            batch_refs,
            regime=regime,
            adversarial_mask_nterm_3d_aa=adversarial_mask_nterm_3d_aa,
            feature_cfg=feature_cfg,
            mask_slab_channels=mask_slab_channels,
            active_grammar=model.crf.grammar,
        )
        emissions = model.emit(batch.features, batch.lengths)
        if use_state18_decode and model.use_latent_cs_crf:
            paths, _, _, _ = model.crf.posterior_viterbi_decode_state18(
                emissions, batch.lengths, lineage_tax6=batch.lineage_tax6
            )
        else:
            paths = model.crf.viterbi_decode_canon13(
                emissions, batch.lengths, lineage_tax6=batch.lineage_tax6
            )
        for ref, path in zip(batch.refs, paths, strict=True):
            aa_u8, lmask, _, _, _ = corpus.slice_protein_views(ref)
            samples.append(
                EvaluatedSample(
                    ref=ref, label_masks=lmask.copy(), pred_path=path, aa_u8=aa_u8.copy()
                )
            )
    return samples


@torch.no_grad()
def _evaluate_loc10_refs(
    model: TopoCrfModel,
    corpus: TopoShardCorpus,
    refs: list[ProteinIndexRef],
    *,
    regime: ModalityRegime,
    feature_cfg: FeatureConfig = DEFAULT_FEATURE_CONFIG,
    max_tokens_per_batch: int = 16384,
) -> Loc10MetricsDict | None:
    """Evaluates decoupled LOC10 + MemAssoc4 head across all val_refs (including LOC10-only rows)."""
    if not model.use_loc10_head or not refs:
        return None
    model.eval()
    n_all = len(refs)
    loc_p = np.zeros((n_all, PVTOPO_NUM_LOC_CLASSES), dtype=np.float32)
    loc_y = np.zeros((n_all, PVTOPO_NUM_LOC_CLASSES), dtype=np.float32)
    loc_m = np.zeros((n_all,), dtype=np.bool_)
    tax6 = np.zeros((n_all,), dtype=np.int64)
    mem_p = np.zeros((n_all, PVTOPO_NUM_MEM_ASSOC), dtype=np.float32)
    mem_y = np.zeros((n_all, PVTOPO_NUM_MEM_ASSOC), dtype=np.float32)
    mem_m = np.zeros((n_all,), dtype=np.bool_)
    tax_lut = torch.tensor(LOC10_TAX_MASK, dtype=torch.float32)

    batches = make_eval_batches(refs, max_tokens_per_batch=max_tokens_per_batch, max_batch_size=32)
    cur = 0
    for batch_refs in batches:
        batch = collate_protein_batch(
            corpus,
            batch_refs,
            regime=regime,
            feature_cfg=feature_cfg,
            active_grammar=model.crf.grammar,
            min_tm_duration_aa=model.min_tm_duration_aa,
        )
        _, _, _, loc_out = model.forward_trunk_and_heads(
            batch.features, batch.lengths, batch.lineage_tax6, compute_aux=False
        )
        assert loc_out is not None
        bsz = len(batch.refs)
        valid_tax = tax_lut.index_select(0, batch.lineage_tax6)
        loc_p[cur : cur + bsz] = (torch.sigmoid(loc_out.loc10_logits) * valid_tax).cpu().numpy()
        loc_y[cur : cur + bsz] = batch.loc10_targets.cpu().numpy()
        loc_m[cur : cur + bsz] = batch.loc10_loss_mask.cpu().numpy()
        tax6[cur : cur + bsz] = batch.lineage_tax6.cpu().numpy()
        mem_p[cur : cur + bsz] = torch.sigmoid(loc_out.mem_assoc4_logits).cpu().numpy()
        mem_y[cur : cur + bsz] = batch.mem_assoc4_targets.cpu().numpy()
        mem_m[cur : cur + bsz] = batch.mem_assoc4_loss_mask.cpu().numpy()
        cur += bsz

    return evaluate_loc10_memassoc(
        loc_p[:cur],
        loc_y[:cur],
        loc_m[:cur],
        tax6[:cur],
        mem_p[:cur],
        mem_y[:cur],
        mem_m[:cur],
    )


@torch.no_grad()
def evaluate_fold0_shallow_msa_flip_probe(
    model: TopoCrfModel,
    corpus: TopoShardCorpus,
    val_refs: list[ProteinIndexRef],
    *,
    feature_cfg: FeatureConfig,
    baseline_msa_samples: list[EvaluatedSample],
    depths: tuple[int, ...] = (2, 3, 5),
    seed: int = 20261221,
    use_state18_decode: bool = False,
) -> Fold0ShallowMsaProbeDict:
    """Fold-0-only synthetic shallow-MSA (N in {2, 3, 5}) primary-class flip-rate probe."""
    model.eval()
    base_cls_by_key: dict[tuple[int, int], TopoProteinClass] = {}
    for sample in baseline_msa_samples:
        cls_pred, _ = predict_primary_class(sample.pred_path)
        base_cls_by_key[(sample.ref.shard_idx, sample.ref.rec_idx)] = cls_pred

    msa_refs: list[ProteinIndexRef] = []
    for ref in val_refs:
        if not ref.has_topology_crf:
            continue
        _, _, col_flags, _, _ = corpus.slice_protein_views(ref)
        if bool(np.any((col_flags & int(ColFlags.HAS_MSA_COL)) != 0)):
            msa_refs.append(ref)

    if not msa_refs:
        return {"n_msa_proteins": 0, "mean_flip_rate": 0.0, "by_depth": {}}

    layout = feature_cfg.resolve_layout(
        corpus.struct3d_channels, format_version=corpus.format_version
    )
    feat_dim = layout.feature_dim
    slice_pssm = layout.slice_pssm
    slice_tax = layout.slice_tax
    slice_pos = layout.slice_pos
    slice_biophys = layout.slice_biophys
    eval_grammar = CrfGrammar.canonical()
    by_depth: dict[str, ShallowMsaDepthProbeDict] = {}
    flip_rates: list[float] = []

    for depth in depths:
        rng = np.random.default_rng(seed + depth * 997)
        samples: list[EvaluatedSample] = []
        n_flipped = 0
        for ref in msa_refs:
            aa_u8, lmask, col_flags, msa_f32, _ = corpus.slice_protein_views(ref)
            seq_len = ref.seq_len
            has_msa_bool = (col_flags & int(ColFlags.HAS_MSA_COL)) != 0
            msa_sub, conf_sub = subsample_shallow_msa(aa_u8, msa_f32, has_msa_bool, depth, rng)
            if not feature_cfg.use_continuous_neff:
                conf_sub = (conf_sub > 0.0).astype(np.float32)

            feats = np.zeros((seq_len, feat_dim), dtype=np.float32)
            feats[np.arange(seq_len, dtype=np.intp), aa_u8] = 1.0
            feats[:, SLICE_MSA] = msa_sub
            feats[:, IDX_HAS_MSA] = conf_sub
            if slice_pssm is not None:
                feats[:, slice_pssm] = compute_pssm_profile_features(msa_sub, conf_sub > 0.0)
            tax_code = ref.lineage_tax6 if feature_cfg.use_lineage_tax6 else ref.coarse_tax
            feats[:, slice_tax.start + tax_code] = 1.0
            feats[:, slice_pos] = compute_length_invariant_pos_features(seq_len)
            if slice_biophys is not None:
                feats[:, slice_biophys] = compute_biophys_1d_features(
                    aa_u8, include_v5_motifs=feature_cfg.use_v5_motifs
                )

            x_t = torch.from_numpy(feats).unsqueeze(0)
            len_t = torch.tensor([seq_len], dtype=torch.int64)
            tax_t = torch.tensor([ref.lineage_tax6], dtype=torch.int64)
            em = model.emit(x_t, len_t)
            if use_state18_decode and model.use_latent_cs_crf:
                path = model.crf.posterior_viterbi_decode_state18(
                    em, len_t, lineage_tax6=tax_t
                )[0][0]
            else:
                path = model.crf.viterbi_decode_canon13(em, len_t, lineage_tax6=tax_t)[0]
            pred_cls, _ = predict_primary_class(path)
            if base_cls_by_key.get((ref.shard_idx, ref.rec_idx)) != pred_cls:
                n_flipped += 1
            samples.append(
                EvaluatedSample(ref=ref, label_masks=lmask.copy(), pred_path=path, aa_u8=aa_u8.copy())
            )
        metrics = evaluate_predictions(samples, eval_grammar)
        fr = float(n_flipped) / float(len(msa_refs))
        flip_rates.append(fr)
        by_depth[f"N={depth}"] = {
            "depth": depth,
            "n_proteins": len(msa_refs),
            "n_flipped": n_flipped,
            "flip_rate": fr,
            "macro_mcc": metrics["macro_mcc"],
            "cleavage_site_exact_match": metrics["cleavage_site_exact_match"],
        }

    return {
        "n_msa_proteins": len(msa_refs),
        "mean_flip_rate": float(np.mean(flip_rates)) if flip_rates else 0.0,
        "by_depth": by_depth,
    }


@torch.no_grad()
def evaluate_fold0_his6_tev_tag_fpr_probe(
    model: TopoCrfModel,
    corpus: TopoShardCorpus,
    glob_val_refs: list[ProteinIndexRef],
    *,
    feature_cfg: FeatureConfig,
    untagged_1d_samples: list[EvaluatedSample],
    tag_seq: str = HIS6_TEV_TAG_SEQ,
    use_state18_decode: bool = False,
) -> Fold0TagFprProbeDict:
    """Fold-0-only synthetic His6-TEV N-terminal purification tag FPR probe on mature cytosolic Globulars."""
    model.eval()
    inside_bit = 1 << int(CrfState.INSIDE)
    untagged_fp_by_key: dict[tuple[int, int], bool] = {}
    for s in untagged_1d_samples:
        if s.ref.primary_class == int(TopoProteinClass.GLOBULAR):
            cls_p, _ = predict_primary_class(s.pred_path)
            untagged_fp_by_key[(s.ref.shard_idx, s.ref.rec_idx)] = cls_p != TopoProteinClass.GLOBULAR

    eligible: list[ProteinIndexRef] = []
    for ref in glob_val_refs:
        if ref.cleavage_pos > 0 or (ref.presence_flags & int(ALL_SORTING_PRESENCE_FLAGS)) != 0:
            continue
        _, lmask, _, _, _ = corpus.slice_protein_views(ref)
        if lmask.size > 0 and (int(lmask[0]) & inside_bit) != 0:
            eligible.append(ref)

    if not eligible:
        return {
            "tag_seq": tag_seq,
            "n_globular": 0,
            "untagged_fpr": 0.0,
            "his6_tev_tag_fpr": 0.0,
            "delta_fpr": 0.0,
        }

    layout = feature_cfg.resolve_layout(
        corpus.struct3d_channels, format_version=corpus.format_version
    )
    feat_dim = layout.feature_dim
    slice_tax = layout.slice_tax
    slice_pos = layout.slice_pos
    slice_biophys = layout.slice_biophys
    rng = np.random.default_rng(0)
    untagged_fps = 0
    tagged_fps = 0

    for ref in eligible:
        if untagged_fp_by_key.get((ref.shard_idx, ref.rec_idx), False):
            untagged_fps += 1
        aa_v, mask_v, flags_v, msa_v, s3d_v = corpus.slice_protein_views(ref)
        raw = RawProteinSample(
            aa_u8=aa_v,
            label_mask_u16=mask_v,
            col_flags_u8=flags_v,
            msa_f32=msa_v,
            s3d_f32=s3d_v,
            n_eff=ref.n_eff,
            cleavage_pos=0,
            presence_flags=ref.presence_flags,
            primary_class=ref.primary_class,
        )
        tagged = apply_synthetic_nterm_tag(raw, rng, tag_seq=tag_seq)
        t_len = int(tagged.aa_u8.shape[0])
        feats = np.zeros((t_len, feat_dim), dtype=np.float32)
        feats[np.arange(t_len, dtype=np.intp), tagged.aa_u8] = 1.0
        tax_code = (
            int(LineageTax6(ref.lineage_tax6))
            if feature_cfg.use_lineage_tax6
            else int(CoarseTaxonomy(ref.coarse_tax))
        )
        feats[:, slice_tax.start + tax_code] = 1.0
        feats[:, slice_pos] = compute_length_invariant_pos_features(t_len)
        if slice_biophys is not None:
            feats[:, slice_biophys] = compute_biophys_1d_features(
                tagged.aa_u8, include_v5_motifs=feature_cfg.use_v5_motifs
            )

        x_t = torch.from_numpy(feats).unsqueeze(0)
        len_t = torch.tensor([t_len], dtype=torch.int64)
        tax_t = torch.tensor([ref.lineage_tax6], dtype=torch.int64)
        em = model.emit(x_t, len_t)
        if use_state18_decode and model.use_latent_cs_crf:
            path = model.crf.posterior_viterbi_decode_state18(
                em, len_t, lineage_tax6=tax_t
            )[0][0]
        else:
            path = model.crf.viterbi_decode_canon13(em, len_t, lineage_tax6=tax_t)[0]
        pred_cls, _ = predict_primary_class(path)
        if pred_cls != TopoProteinClass.GLOBULAR:
            tagged_fps += 1

    n_elig = float(len(eligible))
    untagged_fpr = float(untagged_fps) / n_elig
    tagged_fpr = float(tagged_fps) / n_elig
    return {
        "tag_seq": tag_seq,
        "n_globular": len(eligible),
        "untagged_fpr": untagged_fpr,
        "his6_tev_tag_fpr": tagged_fpr,
        "delta_fpr": tagged_fpr - untagged_fpr,
    }


StratumKey = Literal["all", "swissprot_curated", "gold_and_non_rule", "long_chain_ge_1500"]


def _check_monotonicity(
    regimes: Mapping[str, StratifiedMetricsDict],
    stratum: StratumKey,
    tol: float = 0.005,
) -> MonotonicityReportDict:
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
    recompute_transitive_folds: bool | None = None,
    run_fold0_probes: bool = True,
) -> EvalCheckpointReportDict:
    """Runs full Fold-0 evaluation across all 4 regimes, adversarial guard, Fold-0 stress probes, and int8."""
    torch.set_num_threads(threads)
    model, raw_ckpt = load_checkpoint(ckpt_path)
    feature_cfg = infer_feature_config_from_checkpoint(raw_ckpt)
    use_state18 = bool(
        raw_ckpt.get("use_state18_decode", model.use_loc10_head and model.use_latent_cs_crf)
    ) and model.use_latent_cs_crf
    footprint = estimate_weight_footprint(model)
    compute_budget = compute_model_flops_and_budget(model, seq_len=400)
    eval_grammar = CrfGrammar.canonical()

    with TopoShardCorpus(shards_dir, verify_sha256=verify_sha256) as corpus:
        resolved_dim, effective_s3d, *_ = feature_cfg.resolve_for_shard_channels(
            corpus.struct3d_channels, format_version=corpus.format_version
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
        glob_val_refs = [
            r
            for r in val_refs
            if r.has_topology_crf and r.primary_class == int(TopoProteinClass.GLOBULAR)
        ]

        fp32_regimes: dict[str, StratifiedMetricsDict] = {}
        loc10_regimes: dict[str, Loc10MetricsDict] | None = {} if model.use_loc10_head else None
        samples_by_regime: dict[ModalityRegime, list[EvaluatedSample]] = {}
        for regime in ModalityRegime:
            samples = _decode_refs(
                model,
                corpus,
                val_refs,
                regime=regime,
                feature_cfg=feature_cfg,
                use_state18_decode=use_state18,
            )
            samples_by_regime[regime] = samples
            fp32_regimes[regime.value] = evaluate_stratified(samples, eval_grammar)
            if loc10_regimes is not None:
                loc_m = _evaluate_loc10_refs(
                    model, corpus, val_refs, regime=regime, feature_cfg=feature_cfg
                )
                if loc_m is not None:
                    loc10_regimes[regime.value] = loc_m

        diagnostic_no_slab_ch: StratifiedMetricsDict | None = None
        if effective_s3d == STRUCT_3D_CHANNELS_V2:
            no_slab_samples = _decode_refs(
                model,
                corpus,
                val_refs,
                regime=ModalityRegime.SEQ_1D_MSA_3D,
                feature_cfg=feature_cfg,
                mask_slab_channels=True,
                use_state18_decode=use_state18,
            )
            diagnostic_no_slab_ch = evaluate_stratified(no_slab_samples, eval_grammar)

        adv_guard: dict[str, AdvGuardRegimeDict] = {}
        for regime in (ModalityRegime.SEQ_1D_3D, ModalityRegime.SEQ_1D_MSA_3D):
            unmasked_fpr = float(fp32_regimes[regime.value]["all"]["globular_fpr"])
            masked_samples = _decode_refs(
                model,
                corpus,
                glob_val_refs,
                regime=regime,
                feature_cfg=feature_cfg,
                adversarial_mask_nterm_3d_aa=30,
                use_state18_decode=use_state18,
            )
            masked_metrics = evaluate_predictions(masked_samples, eval_grammar)
            masked_fpr = float(masked_metrics["globular_fpr"])
            delta_fpr = masked_fpr - unmasked_fpr
            adv_guard[regime.value] = {
                "globular_n": len(glob_val_refs),
                "fpr_unmasked_3d": unmasked_fpr,
                "fpr_masked_nterm30_3d": masked_fpr,
                "delta_fpr": delta_fpr,
                "pass_le_0_005": delta_fpr <= 0.005,
            }

        # Fold-0-only synthetic shallow-MSA & His6-TEV tag stress probes (INV-B7).
        shallow_msa_probe: Fold0ShallowMsaProbeDict | None = None
        tag_fpr_probe: Fold0TagFprProbeDict | None = None
        if run_fold0_probes and val_fold == 0:
            shallow_msa_probe = evaluate_fold0_shallow_msa_flip_probe(
                model,
                corpus,
                val_refs,
                feature_cfg=feature_cfg,
                baseline_msa_samples=samples_by_regime[ModalityRegime.SEQ_1D_MSA],
                use_state18_decode=use_state18,
            )
            tag_fpr_probe = evaluate_fold0_his6_tev_tag_fpr_probe(
                model,
                corpus,
                glob_val_refs,
                feature_cfg=feature_cfg,
                untagged_1d_samples=samples_by_regime[ModalityRegime.SEQ_1D_ONLY],
                use_state18_decode=use_state18,
            )

        int8_out: Int8PreviewDict | None = None
        if eval_int8:
            q_model = clone_with_int8_weight_preview(model)
            q_model.eval()
            q_regimes: dict[str, StratifiedMetricsDict] = {}
            deltas: dict[str, Int8DeltaDict] = {}
            for regime in ModalityRegime:
                q_samples = _decode_refs(
                    q_model,
                    corpus,
                    val_refs,
                    regime=regime,
                    feature_cfg=feature_cfg,
                    use_state18_decode=use_state18,
                )
                q_strat = evaluate_stratified(q_samples, eval_grammar)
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
            "use_latent_cs_crf": model.use_latent_cs_crf,
            "use_multiscale_stem": model.use_multiscale_stem,
            "use_state18_decode": use_state18,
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
            "fold0_shallow_msa_probe": shallow_msa_probe,
            "fold0_his6_tev_tag_fpr_probe": tag_fpr_probe,
            "fp32_regimes": fp32_regimes,
            "loc10_regimes": loc10_regimes,
            "diagnostic_no_slab_ch": diagnostic_no_slab_ch,
            "int8_preview": int8_out,
        }


@dataclass(frozen=True, slots=True)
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

    def to_dict(self) -> LatencyRowDict:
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
) -> list[LatencyRowDict]:
    """Measures decomposed single-chain backbone_ms, crf_viterbi_ms, and total_ms in fp32."""
    model.eval()
    rng = np.random.default_rng(12345)
    rows: list[LatencyRowDict] = []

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
    parser = argparse.ArgumentParser(description="Evaluate a trained PVTSHD01/02/03 topology checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--shards-dir", type=Path, help="Required unless --bench-latency-only is passed")
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--val-fold", type=int, default=0)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--no-int8", action="store_true")
    parser.add_argument("--no-fold0-probes", action="store_true")
    parser.add_argument("--skip-sha256", action="store_true")
    parser.add_argument("--raw-shard-folds", action="store_true")
    parser.add_argument("--bench-latency-only", action="store_true")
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
        recompute_transitive_folds=False if args.raw_shard_folds else None,
        run_fold0_probes=not args.no_fold0_probes,
    )
    atomic_write_json(args.out_json, report)
    print(
        f"[{report['arch']}] Eval complete: mean_mcc_all={report['mean_macro_mcc_all']:.4f}, "
        f"mean_mcc_curated={report['mean_macro_mcc_curated']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
