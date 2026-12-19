#!/usr/bin/env python3
"""
Standard two-stage detector baseline: Faster R-CNN (ResNet-50 FPN, COCO-pretrained by default).

Uses the exact same train / val split, saves checkpoints with `arch="faster_rcnn"` so
scripts/compare_models.py, scripts/infer.py, and app.py can evaluate it directly.

USAGE
  python scripts/train_faster_rcnn.py --data dataset_folder --split data/splits/split.json --out runs/faster_rcnn/seed_0 --seed 0
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn  # noqa: E402
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor  # noqa: E402

from palmocr.config import BASE_SCALE  # noqa: E402
from palmocr.data import collect_samples, resolve_data, split_samples  # noqa: E402
from palmocr.inference import load_faster_rcnn_checkpoint  # noqa: E402
from palmocr.metrics import evaluate  # noqa: E402


class CropDetDataset(Dataset):
    """Generates random leaf crops formatted as Faster R-CNN targets (1-indexed labels)."""
    def __init__(self, samples, c2i, crop=(320, 896), repeats=8):
        self.samples, self.c2i = samples, c2i
        self.ch, self.cw = crop
        self.repeats = repeats

    def __len__(self):
        return len(self.samples) * self.repeats

    def __getitem__(self, i):
        path, anns = self.samples[i % len(self.samples)]
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        known = [a for a in anns if a[1] in self.c2i]
        b = np.array([a[0] for a in known], np.float32).reshape(-1, 4)
        cls = np.array([self.c2i[a[1]] + 1 for a in known], dtype=np.int64)  # 0 = background
        cx, cy = b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2
        s = BASE_SCALE * random.uniform(0.85, 1.15)
        k = random.randrange(len(cx))
        sx, sy = cx[k], cy[k]
        M = cv2.getRotationMatrix2D((float(sx), float(sy)), 0.0, s)
        M[:, 2] += [self.cw / 2 - sx, self.ch / 2 - sy]
        crop_bgr = cv2.warpAffine(img, M, (self.cw, self.ch), borderMode=cv2.BORDER_REPLICATE)
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        pts = (M @ np.stack([cx, cy, np.ones_like(cx)])).T
        wh = b[:, 2:4] * s
        x1 = np.clip(pts[:, 0] - wh[:, 0] / 2, 0, self.cw - 1)
        y1 = np.clip(pts[:, 1] - wh[:, 1] / 2, 0, self.ch - 1)
        x2 = np.clip(pts[:, 0] + wh[:, 0] / 2, 0, self.cw)
        y2 = np.clip(pts[:, 1] + wh[:, 1] / 2, 0, self.ch)
        keep = (x2 - x1 >= 2) & (y2 - y1 >= 2)
        boxes = torch.from_numpy(np.stack([x1[keep], y1[keep], x2[keep], y2[keep]], 1).astype(np.float32))
        labels = torch.from_numpy(cls[keep])
        return torch.from_numpy(rgb.transpose(2, 0, 1).copy()), {"boxes": boxes, "labels": labels}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", default="runs/faster_rcnn")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--eval_every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="run multiple seeds e.g. --seeds 0 1 2")
    ap.add_argument("--no_pretrained", action="store_true", help="train from scratch instead of COCO-pretrained weights")
    a = ap.parse_args()

    seeds = a.seeds if a.seeds is not None else [a.seed]
    base_out = Path(a.out)
    for seed in seeds:
        _train_one_seed(a, seed, base_out / f"seed_{seed}" if len(seeds) > 1 else base_out)


def _train_one_seed(a, seed, out):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    out.mkdir(parents=True, exist_ok=True)
    root = resolve_data(a.data, out / "data")
    samples = collect_samples(root)
    tr = split_samples(samples, a.split, "train")
    val = split_samples(samples, a.split, "val")
    assert tr and val, "split must contain non-empty train and val sets"

    vocab = sorted({l for _, an in tr for _, l in an})
    c2i = {c: i for i, c in enumerate(vocab)}
    json.dump(vocab, open(out / "vocab.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = CropDetDataset(tr, c2i)
    dl = DataLoader(ds, a.bs, shuffle=True, collate_fn=lambda batch: tuple(zip(*batch)))
    if a.no_pretrained:
        model = fasterrcnn_resnet50_fpn(
            weights=None, weights_backbone=None, num_classes=len(vocab) + 1,
            min_size=400, max_size=3200, box_detections_per_img=1000,
        ).to(dev)
    else:
        model = fasterrcnn_resnet50_fpn(
            weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT,
            min_size=400, max_size=3200, box_detections_per_img=1000,
        )
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, len(vocab) + 1)
        model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)

    best = -1.0
    for ep in range(a.epochs):
        model.train()
        tot_loss = 0.0
        for imgs, targets in dl:
            imgs = [im.to(dev) for im in imgs]
            targets = [{k: v.to(dev) for k, v in t.items()} for t in targets]
            if any(len(t["boxes"]) == 0 for t in targets):
                continue
            loss_dict = model(imgs, targets)
            loss = sum(loss_dict.values())
            opt.zero_grad(); loss.backward(); opt.step()
            tot_loss += float(loss.item())
        print(f"ep {ep + 1:3d}/{a.epochs} loss {tot_loss / max(len(dl), 1):.3f}")
        if (ep + 1) % a.eval_every == 0 or ep + 1 == a.epochs:
            ck = {"model": model.state_dict(), "arch": "faster_rcnn", "vocab": vocab, "epoch": ep + 1, "seed": seed}
            wrapper, _, _ = load_faster_rcnn_checkpoint(ck, dev)
            m = evaluate(wrapper, val, vocab, c2i, dev)
            print("  val:", m)
            torch.save(ck, out / "last.pt")
            if m["f1"] > best:
                best = m["f1"]
                torch.save(ck, out / "best.pt")


if __name__ == "__main__":
    main()
