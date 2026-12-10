"""Dataset loading, metadata, splits, target generation and augmentation."""
import csv
import json
import random
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .config import BASE_SCALE, IMG_EXT, STRIDE


def extract(zip_path, out):
    """Unzip once into `out` (skipped if it already exists)."""
    out = Path(out)
    if not out.exists():
        out.mkdir(parents=True)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(out)
    return out


def _iter_annotation_jsons(root):
    """Yield (image_path, parsed_json_dict) for every valid annotation json under `root`."""
    root = Path(root)
    imgs = {
        p.stem: p for p in root.rglob("*")
        if p.suffix.lower() in IMG_EXT and "__MACOSX" not in p.parts
    }
    for j in sorted(root.rglob("*.json")):
        if "__MACOSX" in j.parts:
            continue
        try:
            with open(j, encoding="utf-8") as f:
                d = json.load(f)
        except Exception:
            continue
        if not isinstance(d, dict) or "annotations" not in d:
            continue
        ip = imgs.get(Path(d.get("image", j.name)).stem) or imgs.get(j.stem)
        if ip is not None and d["annotations"]:
            yield ip, d


def collect_samples(root):
    """Finds every annotation json under `root` and pairs it with its image by file stem.
    Returns [(image_path, [(bbox_xywh, label), ...]), ...]."""
    samples = []
    for ip, d in _iter_annotation_jsons(root):
        anns = [(a["bbox"], str(a["label"])) for a in d["annotations"]]
        if anns:
            samples.append((str(ip), anns))
    return samples


def load_metadata(path):
    """Load optional leaf metadata CSV or JSON keyed by image stem."""
    if not path:
        return {}
    p = Path(path)
    if p.suffix.lower() == ".json":
        raw = json.load(open(p, encoding="utf-8"))
        if isinstance(raw, list):
            return {Path(str(r.get("stem") or r.get("image"))).stem: r for r in raw if r.get("stem") or r.get("image")}
        return {Path(str(k)).stem: v for k, v in raw.items()}
    meta = {}
    with open(p, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            stem = Path(str(row.get("stem") or row.get("image") or "")).stem
            if stem:
                meta[stem] = dict(row)
    return meta


def _parse_couplets(val):
    if not val:
        return set()
    if isinstance(val, (list, set, tuple)):
        return {str(v).strip() for v in val if str(v).strip()}
    return {s.strip() for s in str(val).replace(";", ",").split(",") if s.strip()}


def collect_records(root, metadata_path=None):
    """Rich sample records preserving annotation source provenance, transcripts, and leaf metadata."""
    meta_by_stem = load_metadata(metadata_path)
    records = []
    for ip, d in _iter_annotation_jsons(root):
        stem = ip.stem
        m = meta_by_stem.get(stem, {})
        raw_anns = d["annotations"]
        anns = [(a["bbox"], str(a["label"])) for a in raw_anns]
        sources = [a.get("source", "manual") for a in raw_anns]
        frac_model = sum(s == "model" for s in sources) / max(len(sources), 1)
        margin_raw = m.get("margin_annotated", d.get("margin_annotated", False))
        margin_ok = str(margin_raw).lower() in {"1", "true", "yes"} if isinstance(margin_raw, str) else bool(margin_raw)
        records.append(dict(
            stem=stem,
            image_path=str(ip),
            width=int(d.get("width", 0) or 0),
            height=int(d.get("height", 0) or 0),
            anns=anns,
            sources=sources,
            frac_model=frac_model,
            gt_text=d.get("gt_text") or m.get("gt_text"),
            manuscript_id=str(m.get("manuscript_id") or d.get("manuscript_id") or stem),
            scribe_id=str(m.get("scribe_id") or d.get("scribe_id") or ""),
            couplets=_parse_couplets(m.get("couplets") or d.get("couplets")),
            damage_grade=str(m.get("damage_grade") or d.get("damage_grade") or "unspecified"),
            margin_annotated=margin_ok,
        ))
    return records


def resolve_data(data, cache_dir):
    """`data` may be a folder or a .zip (extracted into cache_dir)."""
    p = Path(data)
    return extract(p, cache_dir) if p.suffix.lower() == ".zip" else p


def split_samples(samples, split_path, which):
    """Select samples whose image stem is listed under split[which] ('train'/'val'/'test')."""
    want = json.load(open(split_path, encoding="utf-8"))[which]
    by = {Path(p).stem: (p, an) for p, an in samples}
    return [by[s] for s in want if s in by]


def normalize(img):
    """uint8 HWC BGR -> float CHW in [-1, 1]."""
    x = img.astype(np.float32) / 255.0
    return torch.from_numpy(((x - 0.5) / 0.5).transpose(2, 0, 1).copy())


def make_targets(centers, whs, cls, nc, ch, cw, stride=STRIDE):
    """Gaussian centre heatmaps + (w, h, dx, dy) regression targets at output stride."""
    oh, ow = ch // stride, cw // stride
    hm = np.zeros((nc, oh, ow), np.float32)
    reg = np.zeros((4, oh, ow), np.float32)
    mask = np.zeros((oh, ow), np.float32)
    ys, xs = np.arange(oh)[:, None], np.arange(ow)[None]
    for (cx, cy), (w, h), c in zip(centers, whs, cls):
        fx, fy = cx / stride, cy / stride
        ix, iy = int(fx), int(fy)
        if not (0 <= ix < ow and 0 <= iy < oh):
            continue
        sx, sy = max(w / stride / 6, 0.8), max(h / stride / 6, 0.8)
        g = np.exp(-((xs - ix) ** 2 / (2 * sx ** 2) + (ys - iy) ** 2 / (2 * sy ** 2)))
        hm[c] = np.maximum(hm[c], g)
        hm[c, iy, ix] = 1.0
        reg[:, iy, ix] = [w / stride, h / stride, fx - ix, fy - iy]
        mask[iy, ix] = 1.0
    return torch.from_numpy(hm), torch.from_numpy(reg), torch.from_numpy(mask)


class GlyphDataset(Dataset):
    """Random affine crops + photometric aug when train=True; deterministic center crop when train=False."""

    def __init__(self, samples, c2i, train=True, crop=(320, 896), repeats=8, stride=STRIDE):
        self.samples, self.c2i, self.train = samples, c2i, train
        self.ch, self.cw = crop
        self.repeats = repeats if train else 1
        self.stride = stride

    def __len__(self):
        return len(self.samples) * self.repeats

    def __getitem__(self, i):
        path, anns = self.samples[i % len(self.samples)]
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        H, W = img.shape[:2]
        known = [a for a in anns if a[1] in self.c2i]
        b = np.array([a[0] for a in known], np.float32).reshape(-1, 4)
        cls = np.array([self.c2i[a[1]] for a in known], np.int64)
        cx, cy = b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2

        if self.train and len(cx) > 0:
            s = BASE_SCALE * random.uniform(0.8, 1.25)
            ang = random.uniform(-2.5, 2.5)
            if random.random() < 0.85:
                k = random.randrange(len(cx))
                sx = cx[k] + random.uniform(-0.3, 0.3) * self.cw / s
                sy = cy[k] + random.uniform(-0.3, 0.3) * self.ch / s
            else:
                sx, sy = random.uniform(0, W), random.uniform(0, H)
        else:
            s, ang = BASE_SCALE, 0.0
            sx, sy = W / 2.0, H / 2.0

        M = cv2.getRotationMatrix2D((float(sx), float(sy)), ang, s)
        M[:, 2] += [self.cw / 2 - sx, self.ch / 2 - sy]
        out = cv2.warpAffine(img, M, (self.cw, self.ch), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
        if len(cx) > 0:
            pts = (M @ np.stack([cx, cy, np.ones_like(cx)])).T
            wh = b[:, 2:4] * s
            keep = (pts[:, 0] >= 0) & (pts[:, 0] < self.cw) & (pts[:, 1] >= 0) & (pts[:, 1] < self.ch)
            pts_k, wh_k, cls_k = pts[keep], wh[keep], cls[keep]
        else:
            pts_k = np.zeros((0, 2), np.float32)
            wh_k = np.zeros((0, 2), np.float32)
            cls_k = np.zeros((0,), np.int64)

        if self.train:
            out = self.photometric(out)
        hm, reg, mask = make_targets(pts_k, wh_k, cls_k, len(self.c2i), self.ch, self.cw, stride=self.stride)
        return normalize(out), hm, reg, mask

    @staticmethod
    def photometric(img):
        x = img.astype(np.float32)
        x = x * random.uniform(0.7, 1.3) + random.uniform(-30, 30)           # contrast / brightness
        x = x * np.random.uniform(0.92, 1.08, size=(1, 1, 3))                # colour cast
        x = 255 * (np.clip(x, 0, 255) / 255) ** random.uniform(0.7, 1.4)     # gamma
        if random.random() < 0.3:
            k = random.choice([3, 5])
            x = cv2.GaussianBlur(x, (k, k), 0)
        if random.random() < 0.5:
            x = x + np.random.normal(0, random.uniform(2, 10), x.shape)
        return np.clip(x, 0, 255).astype(np.uint8)
