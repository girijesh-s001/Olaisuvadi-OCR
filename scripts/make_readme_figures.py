#!/usr/bin/env python3
"""
Regenerate the figures used in README.md (written to docs/images/).

USAGE
  python scripts/make_readme_figures.py --data <DATASET_DIR> --ckpt runs/proposed/best.pt --split <SPLIT_JSON> --results results/results.csv
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from palmocr.config import BASE_SCALE  # noqa: E402
from palmocr.data import normalize  # noqa: E402
from palmocr.inference import decode, load_checkpoint  # noqa: E402
from palmocr.metrics import load_ground_truth, match_boxes  # noqa: E402
from palmocr.text import line_ids  # noqa: E402

OUT = Path("docs/images")
INK, MUTED, GRID, SURFACE = "#1f1f1e", "#6b6a64", "#e4e3de", "#ffffff"
BLUE, GRAY = "#2a78d6", "#a3a29b"
LINE_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6", "#008300", "#e34948"]
EVAL = {"correct": "#2e9e44", "wrong glyph": "#f08c00", "missed": "#e03131", "false detection": "#7048e8"}
SOURCE = {"manual": "#2e9e44", "edited": "#f08c00", "model": "#e03131"}
DEFAULT_CKPT = "runs/proposed/best.pt"

plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": INK, "axes.edgecolor": GRID, "figure.facecolor": SURFACE,
                     "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE})


def hex2bgr(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (4, 2, 0))


def rect(img, b, color, t=2):
    cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), hex2bgr(color), t)


def legend_strip(ax, items):
    for name, c in items:
        ax.scatter([], [], marker="s", s=60, color=c, label=name)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=len(items), frameon=False,
              handletextpad=0.4, columnspacing=1.4, bbox_transform=ax.figure.transFigure)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print("wrote", OUT / name)


def fig_pipeline(model, vocab, img, crop):
    """Four real inference stages on one held-out leaf."""
    x0, x1 = crop
    im = cv2.resize(img, None, fx=BASE_SCALE, fy=BASE_SCALE, interpolation=cv2.INTER_AREA)
    h, w = im.shape[:2]
    im = cv2.copyMakeBorder(im, 0, (32 - h % 32) % 32, 0, (32 - w % 32) % 32, cv2.BORDER_REPLICATE)
    with torch.no_grad():
        hm_logit, reg = model(normalize(im)[None])
    det = decode(hm_logit, reg, 0.3)[0]
    det[:, :4] /= BASE_SCALE

    hm = hm_logit[0].sigmoid().max(0).values.numpy()
    hm = cv2.resize(hm, (int(hm.shape[1] / BASE_SCALE * 2), int(hm.shape[0] / BASE_SCALE * 2)))[:img.shape[0], :img.shape[1]]
    heat = cv2.applyColorMap((hm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    heat = cv2.addWeighted(cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR), 0.35, heat, 0.65, 0)

    boxes = img.copy()
    for d in det:
        rect(boxes, d, BLUE)
    lines = img.copy()
    for d, li in zip(det, line_ids(det, vocab)):
        rect(lines, d, LINE_COLORS[li % len(LINE_COLORS)])

    panels = [("1  Input leaf (no binarisation, no segmentation)", img),
              (f"2  Glyph-centre heatmap (max over {len(vocab)} classes)", heat),
              ("3  Glyph boxes after peak extraction + class-aware NMS", boxes),
              ("4  Glyphs grouped into text lines (one colour per line)", lines)]
    fig, axes = plt.subplots(4, 1, figsize=(11, 7.2))
    for ax, (title, p) in zip(axes, panels):
        ax.imshow(cv2.cvtColor(p[:, x0:x1], cv2.COLOR_BGR2RGB))
        ax.set_title(title, loc="left", fontsize=10.5, color=INK, pad=4)
        ax.axis("off")
    fig.tight_layout(h_pad=0.6)
    save(fig, "pipeline.png")
    return det


def fig_eval(img, det, vocab, gt_path, crop):
    gb, gc, _ = load_ground_truth(gt_path, vocab)
    gt_of, used = match_boxes(det, gb, gc, 0.5)
    vis, counts = img.copy(), dict.fromkeys(EVAL, 0)
    for i, j in enumerate(gt_of):
        k = "false detection" if j < 0 else ("correct" if int(gc[j]) == int(det[i, 5]) else "wrong glyph")
        counts[k] += 1
        rect(vis, det[i], EVAL[k], 2 if k == "correct" else 3)
    for j in np.where(~used)[0]:
        counts["missed"] += 1
        rect(vis, gb[j], EVAL["missed"], 3)
    x0, x1 = crop
    fig, ax = plt.subplots(figsize=(11, 2.3))
    ax.imshow(cv2.cvtColor(vis[:, x0:x1], cv2.COLOR_BGR2RGB))
    ax.axis("off")
    ax.set_title("Prediction checked against the annotation (whole leaf: "
                 + ", ".join(f"{k}: {v}" for k, v in counts.items()) + ")", loc="left", fontsize=10.5, pad=4)
    legend_strip(ax, list(EVAL.items()))
    save(fig, "evaluation.png")


def fig_provenance(img, ann_path, crop):
    d = json.load(open(ann_path, encoding="utf-8"))
    vis, counts = img.copy(), dict.fromkeys(SOURCE, 0)
    for a in d["annotations"]:
        s = a.get("source", "manual")
        s = s if s in SOURCE else "manual"
        counts[s] += 1
        x, y, w, h = a["bbox"]
        rect(vis, (x, y, x + w, y + h), SOURCE[s])
    x0, x1 = crop
    fig, ax = plt.subplots(figsize=(11, 2.3))
    ax.imshow(cv2.cvtColor(vis[:, x0:x1], cv2.COLOR_BGR2RGB))
    ax.axis("off")
    ax.set_title(f"Every box stores where its label came from ({d.get('image', '')}: "
                 + ", ".join(f"{k}: {v}" for k, v in counts.items()) + ")", loc="left", fontsize=10.5, pad=4)
    legend_strip(ax, [("manual", SOURCE["manual"]), ("edited", SOURCE["edited"]), ("model", SOURCE["model"])])
    save(fig, "provenance.png")


def fig_results(results_csv, n_test_leaves=None):
    rows = list(csv.DictReader(open(results_csv, encoding="utf-8")))
    names = [r["model"] for r in rows][::-1]

    def ci(r, k):
        lo, hi = r[k].strip("[]").split(",")
        return float(lo), float(hi)

    panels = [("F1@0.5  (higher is better)", "f1_50", "f1_50_ci", 1),
              ("F1@0.75  (higher is better)", "f1_75", None, 1),
              ("Macro-F1@0.5  (higher is better)", "macro_f1_50", None, 1),
              ("Glyph CER %  (lower is better)", "cer", "cer_ci", 100)]
    fig, axes = plt.subplots(1, 4, figsize=(12, 2.6), sharey=True)
    for ax, (title, k, kci, scale) in zip(axes, panels):
        for y, r in enumerate(rows[::-1]):
            c = BLUE if y == len(rows) - 1 else GRAY
            v = float(r[k]) * scale
            if kci:
                lo, hi = (s * scale for s in ci(r, kci))
                ax.plot([lo, hi], [y, y], color=c, lw=2, solid_capstyle="round")
            ax.scatter([v], [y], s=64, color=c, zorder=3, edgecolor=SURFACE, linewidth=2)
            ax.annotate(f"{v:.2f}" if scale == 100 else f"{v:.4f}", (v, y), xytext=(0, 8),
                        textcoords="offset points", ha="center", fontsize=8.5, color=INK)
        ax.set_title(title, fontsize=9.5, loc="left")
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.margins(x=0.25, y=0.25)
    axes[0].set_yticks(range(len(names)), names)
    leaf_desc = f"{n_test_leaves} held-out leaves" if n_test_leaves else "held-out test leaves"
    fig.text(0.01, -0.06, f"Dots = mean on {leaf_desc}. Lines = 95% bootstrap interval over leaves. Blue = proposed model.",
             fontsize=8.5, color=MUTED)
    fig.tight_layout(w_pad=1.2)
    save(fig, "results.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="./dataset")
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--arch", default=None)
    ap.add_argument("--split", default="")
    ap.add_argument("--results", default="results/results.csv")
    ap.add_argument("--leaf", default="sample_test_leaf", help="held-out leaf used for the pipeline / evaluation figures")
    ap.add_argument("--train_leaf", default="sample_train_leaf", help="training leaf used for the provenance figure")
    ap.add_argument("--crop", type=int, nargs=2, default=[0, 1500], help="x-range of the leaf to show")
    a = ap.parse_args()

    data = Path(a.data)
    model, vocab, _ = load_checkpoint(a.ckpt, torch.device("cpu"), a.arch)
    img = cv2.imread(str(data / "images" / f"{a.leaf}.jpg"))
    det = fig_pipeline(model, vocab, img, a.crop)
    fig_eval(img, det, vocab, data / "annotations" / f"{a.leaf}.json", a.crop)
    fig_provenance(cv2.imread(str(data / "images" / f"{a.train_leaf}.jpg")),
                   data / "annotations" / f"{a.train_leaf}.json", a.crop)
    n_test = len(json.load(open(a.split, encoding="utf-8"))["test"]) if a.split and Path(a.split).exists() else None
    if Path(a.results).exists():
        fig_results(a.results, n_test)
    else:
        print("skipped results.png - run scripts/compare_models.py first")


if __name__ == "__main__":
    main()
