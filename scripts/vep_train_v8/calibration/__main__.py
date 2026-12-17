# SPDX-License-Identifier: AGPL-3.0-or-later
"""CLI entrypoint for Option-A 48-cell Potts temperature calibration (`python3 -m vep_train_v8.calibration`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..constants import CalibCondContext, CalibTargetMode
from ..training.optim import atomic_write_bytes
from .solver import calibrate_pvvep08_temperature


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Option-A 48-cell importance-weighted unsupervised Potts T* calibration (PVVEP08)")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--shards-dir", required=True)
    ap.add_argument("--gemme-ind-sidecar-dir", default=None)
    ap.add_argument("--fold-override", required=True)
    ap.add_argument("--val-fold", type=int, default=1)
    ap.add_argument("--target", choices=("homolog", "wt"), default="homolog")
    ap.add_argument("--cond-context", choices=("wt", "homolog"), default="wt")
    ap.add_argument("--drop-hopfield", action="store_true")
    ap.add_argument("--use-raw-weights", action="store_true")
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--amp", default="bf16", choices=("bf16", "none"))
    ap.add_argument("--max-val-samples", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=16_384)
    ap.add_argument("--max-batch-size", type=int, default=32)
    ap.add_argument("--homolog-k-sub", type=int, default=8)
    ap.add_argument("--in-ram-max-sites", type=int, default=None)
    ap.add_argument("--out-json", required=True)
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    receipt = calibrate_pvvep08_temperature(
        checkpoint_path=args.checkpoint,
        shards_dir=args.shards_dir,
        fold_override_path=args.fold_override,
        val_fold=int(args.val_fold),
        target_mode=CalibTargetMode(args.target),
        cond_context=CalibCondContext(args.cond_context),
        drop_hopfield=bool(args.drop_hopfield),
        use_raw_weights=bool(args.use_raw_weights),
        device_str=str(args.device),
        amp_mode=str(args.amp),
        max_val_samples=args.max_val_samples,
        max_tokens=int(args.max_tokens),
        max_batch_size=int(args.max_batch_size),
        homolog_k_sub=int(args.homolog_k_sub),
        in_ram_max_sites=args.in_ram_max_sites,
        gemme_ind_sidecar_dir=args.gemme_ind_sidecar_dir,
    )
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(out_p, (json.dumps(receipt, indent=2) + "\n").encode("utf-8"))
    summary = {k: v for k, v in receipt.items() if k != "cell_diagnostics"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
