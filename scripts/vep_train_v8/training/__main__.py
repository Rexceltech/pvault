# SPDX-License-Identifier: AGPL-3.0-or-later
"""CLI entrypoint for standalone `PVVEP08` training (`python3 -m vep_train_v8.training`)."""

from __future__ import annotations

import argparse
import json

import torch

from ..constants import (
    MAX_PARTNER_RESIDUES,
    PVVEP08_DEFAULT_CTMC_K,
    PVVEP08_DEFAULT_HOPFIELD_RANK,
    PVVEP08_DEFAULT_J_LOW_RANK,
    PVVEP08_DEFAULT_JS_SHRINK_K,
    PVVEP08_EVO_DEFAULT_D_MODEL,
    PVVEP08_EVO_DEFAULT_K_NEIGHBORS,
    PVVEP08_EVO_DEFAULT_NUM_LAYERS,
    VEP_DEFAULT_K_NEIGHBORS,
    VEP_DEFAULT_PARTNER_K_NEIGHBORS,
    AmpDtype,
    OptimizerKind,
    SchedulerKind,
    SelectMetric,
    TowerKind,
)
from ..data.struct3d_features import ModalityDropoutConfig
from ..models.evo import EvoV6Config
from ..models.struct3d import Struct3dV4Config
from .loop import DEFAULT_MAX_SMOKE_VRAM_GIB, TokenBatchConfig, TrainConfig, run_smoke_step, train_model
from .losses import LossWeights


def _parse_int_csv(spec: str) -> tuple[int, ...]:
    vals = [int(tok.strip()) for tok in spec.split(",") if tok.strip()]
    return tuple(sorted(set(vals)))


def _parse_tier_probs(spec: str) -> tuple[float, float, float]:
    parts = [tok.strip() for tok in spec.split(",") if tok.strip()]
    if len(parts) != 3:
        raise ValueError(f"--evo-tier-probs requires exactly 3 comma-separated floats, got {spec!r}")
    vals = tuple(float(tok) for tok in parts)
    return (vals[0], vals[1], vals[2])


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Standalone PVVEP08 unsupervised tower trainer (Struct3dTowerV4 / EvoTowerV6)")
    p.add_argument("--train-tower", required=True, choices=("struct3d_v4", "struct3d", "evo_v6"))
    p.add_argument("--shards-dir", required=True)
    p.add_argument("--gemme-ind-sidecar-dir", default=None)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--fold-override", default=None)
    p.add_argument("--fold-override-sha256", default=None)
    p.add_argument("--val-fold", type=int, default=1)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--dev-dir", default=None)
    p.add_argument("--dev-pvvshd-dir", default=None)
    p.add_argument("--dev-eval-epochs", "--diag-epochs", dest="dev_eval_epochs", default="")
    p.add_argument("--save-snapshot-epochs", default="")
    p.add_argument(
        "--select-metric",
        default=None,
        choices=(
            "struct3d_wt_nll",
            "evo_masked_composite",
            "evo_potts_nll",
            "evo_hopoff_masked_composite",
            "evo_potts_nll_hopoff",
        ),
    )
    p.add_argument("--max-tokens", type=int, default=16_384)
    p.add_argument("--max-batch-size", type=int, default=32)
    p.add_argument("--eval-max-tokens", type=int, default=16_384)
    p.add_argument("--hidden-dim", type=int, default=None)
    p.add_argument("--num-layers", type=int, default=None)
    p.add_argument("--k-neighbors", type=int, default=None)
    p.add_argument("--partner-k-neighbors", type=int, default=VEP_DEFAULT_PARTNER_K_NEIGHBORS)
    p.add_argument("--max-partner-nodes", type=int, default=MAX_PARTNER_RESIDUES)
    p.add_argument("--dropout", type=float, default=0.1)
    # Struct3dTowerV4 safe defaults (GPU noise 0.02..0.30 A)
    p.add_argument("--s3d-gpu-coord-noise-min", type=float, default=0.02)
    p.add_argument("--s3d-gpu-coord-noise-max", type=float, default=0.30)
    p.add_argument("--freeze-mj-skip", action="store_true")
    # EvoTowerV6 knobs (Arm-B GaussDCA on by default, Shell-0 dropout 0.30 by default)
    p.add_argument("--evo-j-low-rank", type=int, default=PVVEP08_DEFAULT_J_LOW_RANK)
    p.add_argument("--evo-hopfield-rank", type=int, default=PVVEP08_DEFAULT_HOPFIELD_RANK)
    p.add_argument("--evo-gauss-dca-skip", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--evo-use-blosum-pca4-edge", action="store_true")
    p.add_argument("--evo-ctmc-k", type=float, default=PVVEP08_DEFAULT_CTMC_K)
    p.add_argument("--evo-js-shrink-k", type=float, default=PVVEP08_DEFAULT_JS_SHRINK_K)
    p.add_argument("--evo-shell0-dropout-prob", type=float, default=0.30)
    p.add_argument("--evo-tier-probs", default="0.25,0.35,0.40")
    # Optimization & scheduling
    p.add_argument("--optimizer", default="muon", choices=("muon", "adamw"))
    p.add_argument("--lr", type=float, default=1.0e-3)
    p.add_argument("--lr-min", type=float, default=2.0e-5)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--muon-lr", type=float, default=0.02)
    p.add_argument("--muon-momentum", type=float, default=0.95)
    p.add_argument("--muon-ns-steps", type=int, default=5)
    p.add_argument("--scheduler", default="wsd", choices=("wsd", "cosine"))
    p.add_argument("--wsd-warmup-frac", type=float, default=0.02)
    p.add_argument("--wsd-decay-frac", type=float, default=0.20)
    p.add_argument("--wsd-decay-type", default="cosine", choices=("cosine", "1-sqrt"))
    p.add_argument("--weight-decay", type=float, default=1.0e-2)
    p.add_argument("--grad-clip-norm", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.999)
    # Packing, cropping & masking
    p.add_argument("--pack-tokens", action="store_true", default=True)
    p.add_argument("--no-pack-tokens", dest="pack_tokens", action="store_false")
    p.add_argument("--pack-pad-multiple", type=int, default=256)
    p.add_argument("--no-decoupled-masking", action="store_true")
    p.add_argument("--masked-view-prob", type=float, default=0.50)
    p.add_argument("--homolog-k-sub", type=int, default=8)
    p.add_argument("--progressive-crop-len", type=int, default=None)
    p.add_argument("--progressive-crop-until-epoch", type=int, default=0)
    # Runtime, profiling & smoke-step
    p.add_argument("--amp", default="bf16", choices=("bf16", "none"))
    p.add_argument("--compile", action="store_true")
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-nonfinite-steps", type=int, default=20)
    p.add_argument("--max-train-samples", type=int, default=None)
    p.add_argument("--max-val-samples", type=int, default=None)
    p.add_argument("--resume", default=None)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--profile-steps", type=int, default=0)
    p.add_argument("--smoke-step", action="store_true")
    p.add_argument("--max-smoke-vram-gib", type=float, default=DEFAULT_MAX_SMOKE_VRAM_GIB)
    # Augmentation & unsupervised loss overrides
    p.add_argument("--partner-dropout-prob", type=float, default=0.50)
    p.add_argument("--pocket-dropout-prob", type=float, default=0.50)
    p.add_argument("--msa-col-mask-prob", type=float, default=0.25)
    p.add_argument("--msa-span-mask-frac", type=float, default=0.0)
    p.add_argument("--shallow-shell-drop-prob", type=float, default=0.50)
    p.add_argument("--edge-3d-drop-prob", type=float, default=0.0)
    p.add_argument("--token-3di-drop-prob", type=float, default=0.0)
    p.add_argument("--msa-depth-thin-prob", type=float, default=0.0)
    p.add_argument("--w-potts-wt", type=float, default=None)
    p.add_argument("--wt-label-smoothing", type=float, default=None)
    p.add_argument("--w-homolog-nll", type=float, default=None)
    p.add_argument("--w-deep-msa-kl", type=float, default=None)
    p.add_argument("--w-indel-hmm", type=float, default=None)
    p.add_argument("--w-ins-aa", type=float, default=None)
    p.add_argument("--w-gauge-l2", type=float, default=None)
    p.add_argument("--w-h-l2", type=float, default=None)
    p.add_argument("--w-j-l2", type=float, default=None)
    p.add_argument("--w-j-coev-l2", type=float, default=None)
    p.add_argument("--w-hop-l2", type=float, default=None)
    p.add_argument("--w-homolog-hop-off-frac", type=float, default=None)
    p.add_argument("--w-h-gnn-l2", type=float, default=None)
    p.add_argument("--w-unmasked-wt-kl", type=float, default=None)
    p.add_argument("--tjet-loss-alpha", type=float, default=None)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    tk = TowerKind.STRUCT3D_V4 if args.train_tower in ("struct3d_v4", "struct3d") else TowerKind.EVO_V6
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))

    if tk is TowerKind.STRUCT3D_V4:
        model_cfg: Struct3dV4Config | EvoV6Config = Struct3dV4Config.for_hidden_dim(
            hidden_dim=(128 if args.hidden_dim is None else int(args.hidden_dim)),
            num_layers=(4 if args.num_layers is None else int(args.num_layers)),
            k_neighbors=(VEP_DEFAULT_K_NEIGHBORS if args.k_neighbors is None else int(args.k_neighbors)),
            partner_k_neighbors=int(args.partner_k_neighbors),
            max_partner_nodes=int(args.max_partner_nodes),
            dropout=float(args.dropout),
            gpu_coord_noise_min=float(args.s3d_gpu_coord_noise_min),
            gpu_coord_noise_max=float(args.s3d_gpu_coord_noise_max),
            freeze_mj_skip=bool(args.freeze_mj_skip),
        )
    else:
        model_cfg = EvoV6Config.for_hidden_dim(
            hidden_dim=(PVVEP08_EVO_DEFAULT_D_MODEL if args.hidden_dim is None else int(args.hidden_dim)),
            num_layers=(PVVEP08_EVO_DEFAULT_NUM_LAYERS if args.num_layers is None else int(args.num_layers)),
            k_neighbors=(PVVEP08_EVO_DEFAULT_K_NEIGHBORS if args.k_neighbors is None else int(args.k_neighbors)),
            dropout=float(args.dropout),
            j_low_rank=int(args.evo_j_low_rank),
            hopfield_rank=int(args.evo_hopfield_rank),
            use_gauss_dca_skip=bool(args.evo_gauss_dca_skip),
            use_blosum_pca4_edge=bool(args.evo_use_blosum_pca4_edge),
            ctmc_k=float(args.evo_ctmc_k),
            js_shrink_k=float(args.evo_js_shrink_k),
        )

    base_lw = LossWeights.for_tower(tk)
    lw = LossWeights(
        w_potts_wt=(base_lw.w_potts_wt if args.w_potts_wt is None else float(args.w_potts_wt)),
        wt_label_smoothing=(base_lw.wt_label_smoothing if args.wt_label_smoothing is None else float(args.wt_label_smoothing)),
        w_homolog_nll=(base_lw.w_homolog_nll if args.w_homolog_nll is None else float(args.w_homolog_nll)),
        w_deep_msa_kl=(base_lw.w_deep_msa_kl if args.w_deep_msa_kl is None else float(args.w_deep_msa_kl)),
        w_indel_hmm=(base_lw.w_indel_hmm if args.w_indel_hmm is None else float(args.w_indel_hmm)),
        w_ins_aa=(base_lw.w_ins_aa if args.w_ins_aa is None else float(args.w_ins_aa)),
        w_gauge_l2=(base_lw.w_gauge_l2 if args.w_gauge_l2 is None else float(args.w_gauge_l2)),
        w_h_l2=(base_lw.w_h_l2 if args.w_h_l2 is None else float(args.w_h_l2)),
        w_j_l2=(base_lw.w_j_l2 if args.w_j_l2 is None else float(args.w_j_l2)),
        w_j_coev_l2=(base_lw.w_j_coev_l2 if args.w_j_coev_l2 is None else float(args.w_j_coev_l2)),
        w_hop_l2=(base_lw.w_hop_l2 if args.w_hop_l2 is None else float(args.w_hop_l2)),
        w_homolog_hop_off_frac=(
            base_lw.w_homolog_hop_off_frac
            if args.w_homolog_hop_off_frac is None
            else float(args.w_homolog_hop_off_frac)
        ),
        w_h_gnn_l2=(base_lw.w_h_gnn_l2 if args.w_h_gnn_l2 is None else float(args.w_h_gnn_l2)),
        w_unmasked_wt_kl=(base_lw.w_unmasked_wt_kl if args.w_unmasked_wt_kl is None else float(args.w_unmasked_wt_kl)),
        tjet_loss_alpha=(base_lw.tjet_loss_alpha if args.tjet_loss_alpha is None else float(args.tjet_loss_alpha)),
        msa_supervision_policy=base_lw.msa_supervision_policy,
    )
    train_cfg = TrainConfig(
        tower_kind=tk,
        val_fold=int(args.val_fold),
        epochs=int(args.epochs),
        lr=float(args.lr),
        lr_min=float(args.lr_min),
        warmup_steps=int(args.warmup_steps),
        weight_decay=float(args.weight_decay),
        grad_clip_norm=float(args.grad_clip_norm),
        ema_decay=float(args.ema_decay),
        amp=AmpDtype(args.amp),
        compile_model=bool(args.compile),
        seed=int(args.seed),
        num_workers=int(args.num_workers),
        max_nonfinite_steps=int(args.max_nonfinite_steps),
        eval_every=int(args.eval_every),
        dev_eval_epochs=_parse_int_csv(args.dev_eval_epochs),
        save_snapshot_epochs=_parse_int_csv(args.save_snapshot_epochs),
        select_metric=(SelectMetric(args.select_metric) if args.select_metric is not None else None),
        partner_dropout_prob=float(args.partner_dropout_prob),
        pocket_dropout_prob=float(args.pocket_dropout_prob),
        max_smoke_vram_gib=float(args.max_smoke_vram_gib),
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        batch=TokenBatchConfig(max_tokens=int(args.max_tokens), max_batch_size=int(args.max_batch_size), eval_max_tokens=int(args.eval_max_tokens)),
        dropout_cfg=ModalityDropoutConfig(
            msa_col_mask_prob=float(args.msa_col_mask_prob), msa_span_mask_frac=float(args.msa_span_mask_frac),
            shallow_shell_drop_prob=float(args.shallow_shell_drop_prob), edge_3d_drop_prob=float(args.edge_3d_drop_prob),
            token_3di_drop_prob=float(args.token_3di_drop_prob), msa_depth_thin_prob=float(args.msa_depth_thin_prob),
            tier_probs=_parse_tier_probs(args.evo_tier_probs),
        ),
        loss_weights=lw,
        optimizer_kind=OptimizerKind(args.optimizer),
        muon_lr=float(args.muon_lr),
        muon_momentum=float(args.muon_momentum),
        muon_ns_steps=int(args.muon_ns_steps),
        scheduler_kind=SchedulerKind(args.scheduler),
        wsd_warmup_frac=float(args.wsd_warmup_frac),
        wsd_decay_frac=float(args.wsd_decay_frac),
        wsd_decay_type=str(args.wsd_decay_type),
        pack_tokens=(bool(args.pack_tokens) if tk is TowerKind.EVO_V6 else False),
        pack_pad_multiple=int(args.pack_pad_multiple),
        decoupled_masking=(not bool(args.no_decoupled_masking)),
        masked_view_prob=float(args.masked_view_prob),
        homolog_k_sub=int(args.homolog_k_sub),
        progressive_crop_len=args.progressive_crop_len,
        progressive_crop_until_epoch=int(args.progressive_crop_until_epoch),
        fold_override=args.fold_override,
        fold_override_sha256=args.fold_override_sha256,
        evo_shell0_dropout_prob=float(args.evo_shell0_dropout_prob),
        gemme_ind_sidecar_dir=args.gemme_ind_sidecar_dir,
        profile_steps=(max(int(args.profile_steps), 10) if args.profile else int(args.profile_steps)),
    )

    if args.smoke_step:
        summary = run_smoke_step(shards_dir=args.shards_dir, model_cfg=model_cfg, train_cfg=train_cfg, device=device)
    else:
        summary = train_model(
            shards_dir=args.shards_dir, out_dir=args.out_dir, model_cfg=model_cfg, train_cfg=train_cfg,
            device=device, dev_dir=args.dev_dir, dev_pvvshd_dir=args.dev_pvvshd_dir, resume_path=args.resume,
        )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
