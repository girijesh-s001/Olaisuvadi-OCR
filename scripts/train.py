#!/usr/bin/env python3
"""
Train one glyph-detector architecture (single or multi-seed).

USAGE
  python scripts/train.py --arch proposed --data dataset.zip --split data/splits/split.json --seeds 0 1 2
  python scripts/train.py --arch proposed_no_se --data dataset.zip --split data/splits/split.json --seeds 0 1 2
  python scripts/train.py --arch convnext_unet --data dataset.zip --split data/splits/split.json --lr 1e-3 --seeds 0 1 2

Outputs go to runs/<arch>/ (single seed) or runs/<arch>/seed_<s>/ (multiple seeds):
  best.pt, last.pt, vocab.json, history.jsonl.
"""
import argparse
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from palmocr.models import MODELS, TRAIN_DEFAULTS  # noqa: E402
from palmocr.trainer import train  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=sorted(MODELS))
    ap.add_argument("--data", "--zip", dest="data", required=True, help="dataset .zip or folder")
    ap.add_argument("--split", default="", help="train/val/test split.json from make_split.py")
    ap.add_argument("--vocab", default="", help="optional fixed vocab.json shared across runs")
    ap.add_argument("--out", default=None, help="default: runs/<arch>")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=None, help="default unified across all architectures")
    ap.add_argument("--repeats", type=int, default=8)
    ap.add_argument("--crop_h", type=int, default=320)
    ap.add_argument("--crop_w", type=int, default=896)
    ap.add_argument("--val_frac", type=float, default=0.1, help="only used without --split")
    ap.add_argument("--eval_every", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0, help="single seed (ignored when --seeds is given)")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="run multiple seeds e.g. --seeds 0 1 2")
    ap.add_argument("--patience", type=int, default=None,
                    help="early stop after N evals without val-F1 gain (0 = off; equal default across models)")
    ap.add_argument("--min_epochs", type=int, default=40, help="never early-stop before this epoch")
    ap.add_argument("--agnostic_nms", action="store_true", help="use legacy class-agnostic NMS during val eval")
    a = ap.parse_args()

    for k, v in TRAIN_DEFAULTS[a.arch].items():
        if getattr(a, k) is None:
            setattr(a, k, v)

    base_out = Path(a.out or f"runs/{a.arch}")
    seeds = a.seeds if a.seeds is not None else [a.seed]
    for s in seeds:
        run_args = copy.copy(a)
        run_args.seed = s
        run_args.out = str(base_out / f"seed_{s}") if len(seeds) > 1 else str(base_out)
        print(f"\n=== Training {a.arch} | seed={s} | lr={run_args.lr} | patience={run_args.patience} -> {run_args.out} ===")
        train(run_args)


if __name__ == "__main__":
    main()
