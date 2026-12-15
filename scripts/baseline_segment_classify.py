#!/usr/bin/env python3
"""
Segment-then-classify baseline (projection-profile line/glyph cutting + CNN patch classifier).

Tests the paper's motivating claim ("segment-then-classify propagates early errors") on the
exact same train / val / test split and evaluation metrics as the single-stage detectors.

USAGE
  python scripts/baseline_segment_classify.py --data dataset_folder --split data/splits/split.json --out runs/seg_cls
"""
import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from palmocr.data import collect_samples, resolve_data, split_samples  # noqa: E402
from palmocr.metrics import class_support_report, f1, match, score_image, xywh_to_xyxy  # noqa: E402


class PatchClassifier(nn.Module):
    """Compact 4-block CNN classifier for 48x48 segmented glyph patches."""
    def __init__(self, nc):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(256, nc),
        )

    def forward(self, x):
        return self.net(x)


class GlyphPatchDataset(Dataset):
    """Crops ground-truth glyph boxes for training/validating the classifier stage."""
    def __init__(self, samples, c2i, size=48, train=True):
        self.items = []
        self.size = size
        self.train = train
        for path, anns in samples:
            for bbox, lbl in anns:
                if lbl in c2i:
                    self.items.append((path, bbox, c2i[lbl]))
        self._cache = {}

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, (x, y, w, h), cls_id = self.items[i]
        if path not in self._cache:
            self._cache[path] = cv2.imread(path, cv2.IMREAD_COLOR)
        img = self._cache[path]
        H, W = img.shape[:2]
        pad = 2
        x1 = max(0, int(x) - pad); y1 = max(0, int(y) - pad)
        x2 = min(W, int(x + w) + pad); y2 = min(H, int(y + h) + pad)
        crop = img[y1:max(y2, y1 + 1), x1:max(x2, x1 + 1)]
        patch = cv2.resize(crop, (self.size, self.size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        if self.train:
            patch = np.clip(patch * random.uniform(0.8, 1.2) + random.uniform(-0.1, 0.1), 0.0, 1.0)
        t = torch.from_numpy(((patch - 0.5) / 0.5).transpose(2, 0, 1).copy())
        return t, cls_id


def _find_runs_1d(mask_1d, min_len=4):
    """Return [(start, end), ...] of contiguous True spans."""
    spans, start = [], None
    for i, v in enumerate(mask_1d):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= min_len:
                spans.append((start, i))
            start = None
    if start is not None and len(mask_1d) - start >= min_len:
        spans.append((start, len(mask_1d)))
    return spans


def segment_leaf(img_bgr):
    """Classical histogram projection + connected-component glyph segmentation -> N x 4 [x1,y1,x2,y2]."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 12)
    bw = cv2.medianBlur(bw, 3)

    # 1. Horizontal projection -> text lines
    hproj = bw.sum(axis=1) / 255.0
    line_thr = max(3.0, 0.12 * float(hproj.max()))
    line_spans = _find_runs_1d(hproj > line_thr, min_len=10)
    if not line_spans:
        line_spans = [(0, bw.shape[0])]

    boxes = []
    for ly1, ly2 in line_spans:
        strip = bw[ly1:ly2]
        vproj = strip.sum(axis=0) / 255.0
        col_spans = _find_runs_1d(vproj > 1.0, min_len=3)
        for lx1, lx2 in col_spans:
            sub = strip[:, lx1:lx2]
            ys = np.where(sub.sum(axis=1) > 0)[0]
            if not len(ys):
                continue
            y1, y2 = ly1 + int(ys[0]), ly1 + int(ys[-1]) + 1
            if (lx2 - lx1) >= 4 and (y2 - y1) >= 4:
                boxes.append([float(lx1), float(y1), float(lx2), float(y2)])
    return np.array(boxes, np.float32).reshape(-1, 4)


@torch.no_grad()
def predict_seg_cls(clf, img_bgr, device, size=48):
    boxes = segment_leaf(img_bgr)
    if len(boxes) == 0:
        return np.zeros((0, 6), np.float32)
    patches = []
    for x1, y1, x2, y2 in boxes.astype(int):
        crop = img_bgr[y1:y2, x1:x2]
        p = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        patches.append(((p - 0.5) / 0.5).transpose(2, 0, 1))
    x = torch.from_numpy(np.stack(patches)).to(device)
    probs = torch.softmax(clf(x), dim=1)
    scores, cls = probs.max(dim=1)
    return np.concatenate([boxes, scores.cpu().numpy()[:, None], cls.cpu().numpy()[:, None].astype(np.float32)], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", default="runs/seg_cls")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="run multiple seeds e.g. --seeds 0 1 2")
    a = ap.parse_args()

    seeds = a.seeds if a.seeds is not None else [a.seed]
    base_out = Path(a.out)
    for seed in seeds:
        _run_one_seed(a, seed, base_out / f"seed_{seed}" if len(seeds) > 1 else base_out)


def _run_one_seed(a, seed, out):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    out.mkdir(parents=True, exist_ok=True)
    root = resolve_data(a.data, out / "data")
    samples = collect_samples(root)
    tr = split_samples(samples, a.split, "train")
    val = split_samples(samples, a.split, "val")
    test = split_samples(samples, a.split, "test")
    assert tr and val and test, "split must contain non-empty train, val, and test sets"

    vocab = sorted({l for _, an in tr for _, l in an})
    c2i = {c: i for i, c in enumerate(vocab)}
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr_ds = GlyphPatchDataset(tr, c2i, train=True)
    val_ds = GlyphPatchDataset(val, c2i, train=False)
    tr_dl = DataLoader(tr_ds, a.bs, shuffle=True)
    val_dl = DataLoader(val_ds, a.bs, shuffle=False)

    clf = PatchClassifier(len(vocab)).to(dev)
    opt = torch.optim.AdamW(clf.parameters(), lr=a.lr, weight_decay=1e-2)
    loss_fn = nn.CrossEntropyLoss()

    best_acc = -1.0
    for ep in range(a.epochs):
        clf.train()
        for x, y in tr_dl:
            x, y = x.to(dev), y.to(dev)
            loss = loss_fn(clf(x), y)
            opt.zero_grad(); loss.backward(); opt.step()
        clf.eval()
        ok = tot = 0
        with torch.no_grad():
            for x, y in val_dl:
                ok += int((clf(x.to(dev)).argmax(1).cpu() == y).sum())
                tot += len(y)
        acc = ok / max(tot, 1)
        if acc > best_acc:
            best_acc = acc
            torch.save({"model": clf.state_dict(), "arch": "seg_cls", "vocab": vocab,
                        "val_acc": acc, "seed": seed}, out / "best.pt")
        print(f"ep {ep + 1:2d}/{a.epochs} | val patch acc {acc:.4f}")

    ck = torch.load(out / "best.pt", map_location=dev, weights_only=False)
    clf.load_state_dict(ck["model"]); clf.eval()

    agg_tp, agg_fp, agg_fn = defaultdict(int), defaultdict(int), defaultdict(int)
    rows = []
    tp50 = det50 = tp75 = npred = ngt = 0
    for path, anns in test:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        pred = predict_seg_cls(clf, img, dev)
        known = [ann for ann in anns if ann[1] in c2i]
        gb = xywh_to_xyxy(known)
        gc = np.array([c2i[ann[1]] for ann in known], dtype=int)
        t5, d5, ctp, cfp, cfn = match(pred, gb, gc, 0.5)
        t7, *_ = match(pred, gb, gc, 0.75)
        tp50 += t5; det50 += d5; tp75 += t7; npred += len(pred); ngt += len(gb)
        for k, v in ctp.items(): agg_tp[k] += v
        for k, v in cfp.items(): agg_fp[k] += v
        for k, v in cfn.items(): agg_fn[k] += v
        rows.append(score_image(pred, gb, gc, vocab))

    cls_sum, _ = class_support_report(agg_tp, agg_fp, agg_fn, vocab)
    summary = dict(
        model="Segment-then-Classify (Proj+CNN)",
        det_f1_50=round(f1(det50, npred, ngt), 4),
        f1_50=round(f1(tp50, npred, ngt), 4),
        f1_75=round(f1(tp75, npred, ngt), 4),
        macro_f1_50=round(cls_sum["macro_f1"], 4),
        rare_recall=round(cls_sum["rare_recall"], 4),
        glyph_cer=round(float(np.mean([r["glyph_cer"] for r in rows])), 4),
        unicode_cer=round(float(np.mean([r["unicode_cer"] for r in rows])), 4),
        word_acc=round(float(np.mean([r["word_acc"] for r in rows])), 4),
        line_err=round(float(np.mean([r["line_err"] for r in rows])), 4),
    )
    with open(out / "test_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(summary)); w.writeheader(); w.writerow(summary)
    print("\nTest summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
