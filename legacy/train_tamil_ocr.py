#!/usr/bin/env python3
"""
Tamil palm-leaf OCR  -  trained fully from scratch.

Your annotations are GLYPH-level boxes ([x, y, w, h] + label), not line transcripts,
so the pipeline is:

  image --> U-Net glyph detector (ResNet-34-style SE encoder + ASPP + skip-connected decoder, CenterNet heads)
        --> class-agnostic NMS
        --> line grouping (cluster by y, sort by x)
        --> glyph sequence --> Tamil Unicode (prefix-vowel reordering)

Modern bits: AMP, AdamW + warmup/cosine, EMA weights, focal loss on gaussian heatmaps,
affine augmentation (scale/rotate/crop in one warp), photometric aug, full-image
inference (fully convolutional), val metrics = precision / recall / F1 @IoU0.5 + glyph CER.

USAGE
  pip install torch torchvision opencv-python numpy tqdm
  python train_tamil_ocr.py train --zip dataset.zip --out runs/exp1 --epochs 150
  python train_tamil_ocr.py infer --ckpt runs/exp1/best.pt --image image035.jpg
"""
import argparse, copy, json, math, random, zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.ops import nms

STRIDE = 2          # output stride of the U-Net (decoder returns to /2)
BASE_SCALE = 0.75   # global image rescale (glyphs ~40px -> ~30px)
LINE_GAP = 0.6      # new text line if cy differs from line mean by > LINE_GAP * median glyph height
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


# ----------------------------------------------------------------------------- data
def extract(zip_path, out):
    out = Path(out)
    if not out.exists():
        out.mkdir(parents=True)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(out)
    return out


def collect_samples(root):
    """Finds every json (anywhere in the zip) and pairs it with its image by file stem."""
    root = Path(root)
    imgs = {p.stem: p for p in root.rglob("*")
            if p.suffix.lower() in IMG_EXT and "__MACOSX" not in p.parts}
    samples = []
    for j in sorted(root.rglob("*.json")):
        if "__MACOSX" in j.parts:
            continue
        try:
            d = json.load(open(j, encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(d, dict) or "annotations" not in d:
            continue
        ip = imgs.get(Path(d.get("image", j.name)).stem) or imgs.get(j.stem)
        if ip is None:
            continue
        anns = [(a["bbox"], str(a["label"])) for a in d["annotations"]]
        if anns:
            samples.append((str(ip), anns))
    return samples


def normalize(img):  # uint8 HWC BGR -> float CHW in [-1,1]
    x = img.astype(np.float32) / 255.0
    return torch.from_numpy(((x - 0.5) / 0.5).transpose(2, 0, 1).copy())


def make_targets(centers, whs, cls, nc, ch, cw):
    oh, ow = ch // STRIDE, cw // STRIDE
    hm = np.zeros((nc, oh, ow), np.float32)
    reg = np.zeros((4, oh, ow), np.float32)
    mask = np.zeros((oh, ow), np.float32)
    ys, xs = np.arange(oh)[:, None], np.arange(ow)[None]
    for (cx, cy), (w, h), c in zip(centers, whs, cls):
        fx, fy = cx / STRIDE, cy / STRIDE
        ix, iy = int(fx), int(fy)
        if not (0 <= ix < ow and 0 <= iy < oh):
            continue
        sx, sy = max(w / STRIDE / 6, 0.8), max(h / STRIDE / 6, 0.8)
        g = np.exp(-((xs - ix) ** 2 / (2 * sx ** 2) + (ys - iy) ** 2 / (2 * sy ** 2)))
        hm[c] = np.maximum(hm[c], g)
        hm[c, iy, ix] = 1.0
        reg[:, iy, ix] = [w / STRIDE, h / STRIDE, fx - ix, fy - iy]
        mask[iy, ix] = 1.0
    return torch.from_numpy(hm), torch.from_numpy(reg), torch.from_numpy(mask)


class GlyphDataset(Dataset):
    def __init__(self, samples, c2i, train=True, crop=(320, 896), repeats=8):
        self.samples, self.c2i, self.train = samples, c2i, train
        self.ch, self.cw = crop
        self.repeats = repeats if train else 1

    def __len__(self):
        return len(self.samples) * self.repeats

    def __getitem__(self, i):
        path, anns = self.samples[i % len(self.samples)]
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        H, W = img.shape[:2]
        b = np.array([a[0] for a in anns], np.float32)
        cls = np.array([self.c2i[a[1]] for a in anns])
        cx, cy = b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2

        s = BASE_SCALE * random.uniform(0.8, 1.25)
        ang = random.uniform(-2.5, 2.5)
        if random.random() < 0.85:
            k = random.randrange(len(cx))
            sx = cx[k] + random.uniform(-0.3, 0.3) * self.cw / s
            sy = cy[k] + random.uniform(-0.3, 0.3) * self.ch / s
        else:
            sx, sy = random.uniform(0, W), random.uniform(0, H)
        M = cv2.getRotationMatrix2D((float(sx), float(sy)), ang, s)
        M[:, 2] += [self.cw / 2 - sx, self.ch / 2 - sy]
        out = cv2.warpAffine(img, M, (self.cw, self.ch), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
        pts = (M @ np.stack([cx, cy, np.ones_like(cx)])).T
        wh = b[:, 2:4] * s
        keep = (pts[:, 0] >= 0) & (pts[:, 0] < self.cw) & (pts[:, 1] >= 0) & (pts[:, 1] < self.ch)
        out = self.photometric(out)
        hm, reg, mask = make_targets(pts[keep], wh[keep], cls[keep], len(self.c2i), self.ch, self.cw)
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


# ----------------------------------------------------------------------------- model
class SE(nn.Module):
    def __init__(self, c, r=8):
        super().__init__()
        self.f = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, c // r, 1), nn.SiLU(),
                               nn.Conv2d(c // r, c, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.f(x)


def cba(cin, cout, k=3, s=1, d=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, (k // 2) * d, dilation=d, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class ResBlock(nn.Module):
    """ResNet-D basic block (avg-pool downsample shortcut) + squeeze-excitation."""
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = cba(cin, cout, 3, stride)
        self.c2 = nn.Sequential(nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout))
        self.se = SE(cout)
        if stride == 1 and cin == cout:
            self.sc = nn.Identity()
        else:
            self.sc = nn.Sequential(nn.AvgPool2d(stride, stride, ceil_mode=True) if stride > 1 else nn.Identity(),
                                    nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        return F.relu(self.se(self.c2(self.c1(x))) + self.sc(x), inplace=True)


def res_layer(cin, cout, n, stride):
    return nn.Sequential(ResBlock(cin, cout, stride), *[ResBlock(cout, cout, 1) for _ in range(n - 1)])


class ASPP(nn.Module):
    """Dilated context module at the bottleneck (reads whole-line context, helps vowel signs)."""
    def __init__(self, c, rates=(1, 2, 4, 8)):
        super().__init__()
        self.br = nn.ModuleList([cba(c, c // 4, 3, 1, r) for r in rates])
        self.proj = nn.Sequential(nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True))

    def forward(self, x):
        return x + self.proj(torch.cat([b(x) for b in self.br], 1))


class UpBlock(nn.Module):
    """U-Net decoder stage: upsample -> concat encoder skip -> 2x conv -> SE."""
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.conv = nn.Sequential(cba(cin + cskip, cout), cba(cout, cout))
        self.se = SE(cout)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.se(self.conv(torch.cat([x, skip], 1)))


class GlyphNet(nn.Module):
    """U-Net with a ResNet-34-style encoder (trained from scratch).
       encoder: /2 stem, /4, /8, /16, /32   decoder: back up to /2 with skip connections."""
    def __init__(self, nc, depth=(3, 4, 6, 3)):
        super().__init__()
        self.stem = nn.Sequential(cba(3, 32, 3, 2), cba(32, 32), cba(32, 64))      # /2  (64)
        self.pool = nn.MaxPool2d(3, 2, 1)
        self.l1 = res_layer(64, 64, depth[0], 1)       # /4   64
        self.l2 = res_layer(64, 128, depth[1], 2)      # /8   128
        self.l3 = res_layer(128, 256, depth[2], 2)     # /16  256
        self.l4 = res_layer(256, 512, depth[3], 2)     # /32  512
        self.ctx = ASPP(512)
        self.d3 = UpBlock(512, 256, 256)               # /16
        self.d2 = UpBlock(256, 128, 128)               # /8
        self.d1 = UpBlock(128, 64, 96)                 # /4
        self.d0 = UpBlock(96, 64, 64)                  # /2  (= STRIDE)

        def head(o, bias=0.0):
            h = nn.Sequential(cba(64, 64), nn.Conv2d(64, o, 1))
            nn.init.constant_(h[-1].bias, bias)
            return h
        self.hm, self.reg = head(nc, -2.19), head(4)

    def forward(self, x):
        s0 = self.stem(x)
        s1 = self.l1(self.pool(s0)); s2 = self.l2(s1); s3 = self.l3(s2)
        b = self.ctx(self.l4(s3))
        p = self.d0(self.d1(self.d2(self.d3(b, s3), s2), s1), s0)
        return self.hm(p), self.reg(p)


# ----------------------------------------------------------------------------- loss / decode
def focal_loss(logits, gt):
    p = logits.float().sigmoid().clamp(1e-4, 1 - 1e-4)
    pos = gt.eq(1).float()
    pl = torch.log(p) * (1 - p) ** 2 * pos
    nl = torch.log(1 - p) * p ** 2 * (1 - gt) ** 4 * (1 - pos)
    return -(pl.sum() + nl.sum()) / pos.sum().clamp(min=1)


def total_loss(out, hm, reg, mask):
    lh = focal_loss(out[0], hm)
    m = mask.unsqueeze(1)
    n = m.sum().clamp(min=1)
    p = out[1].float()
    lwh = (torch.abs(p[:, :2] - reg[:, :2]) * m).sum() / n
    lof = (torch.abs(p[:, 2:] - reg[:, 2:]) * m).sum() / n
    return lh + 0.1 * lwh + lof, (lh.item(), lwh.item(), lof.item())


@torch.no_grad()
def decode(hm_logits, reg, thr=0.3, K=1000, nms_iou=0.7):
    hm = hm_logits.float().sigmoid()
    hm = hm * (F.max_pool2d(hm, 3, 1, 1) == hm).float()
    B, C, H, W = hm.shape
    sc, idx = hm.view(B, -1).topk(min(K, C * H * W))
    cls, pix = idx // (H * W), idx % (H * W)
    ys, xs = (pix // W).float(), (pix % W).float()
    r = reg.float().view(B, 4, -1).gather(2, pix[:, None].expand(-1, 4, -1))
    cx, cy = (xs + r[:, 2]) * STRIDE, (ys + r[:, 3]) * STRIDE
    w, h = r[:, 0].clamp(min=1) * STRIDE, r[:, 1].clamp(min=1) * STRIDE
    boxes = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)
    res = []
    for b in range(B):
        k = sc[b] > thr
        bx, s, c = boxes[b][k], sc[b][k], cls[b][k]
        keep = nms(bx, s, nms_iou)           # class-agnostic NMS
        res.append(torch.cat([bx[keep], s[keep, None], c[keep, None].float()], 1).cpu().numpy())
    return res


@torch.no_grad()
def predict(model, img_bgr, device, thr=0.3):
    """Full-image inference. Returns N x 6 [x1,y1,x2,y2,score,cls] in ORIGINAL pixel coords."""
    im = cv2.resize(img_bgr, None, fx=BASE_SCALE, fy=BASE_SCALE, interpolation=cv2.INTER_AREA)
    h, w = im.shape[:2]
    ph, pw = (32 - h % 32) % 32, (32 - w % 32) % 32
    im = cv2.copyMakeBorder(im, 0, ph, 0, pw, cv2.BORDER_REPLICATE)
    x = normalize(im)[None].to(device)
    with torch.autocast(device.type, enabled=device.type == "cuda"):
        out = model(x)
    d = decode(out[0], out[1], thr)[0]
    d[:, :4] /= BASE_SCALE
    return d


# ----------------------------------------------------------------------------- text assembly
PREFIX = {"ெ", "ே", "ை"}


def group_lines(dets, vocab):
    """dets: N x 6. Returns list of lines, each a list of glyph tokens in reading order."""
    if len(dets) == 0:
        return []
    items = [((d[0] + d[2]) / 2, (d[1] + d[3]) / 2, d[3] - d[1], vocab[int(d[5])]) for d in dets]
    items.sort(key=lambda t: t[1])
    mh = float(np.median([t[2] for t in items]))
    lines = [[items[0]]]
    for it in items[1:]:
        if it[1] - np.mean([t[1] for t in lines[-1]]) > LINE_GAP * mh:
            lines.append([it])
        else:
            lines[-1].append(it)
    return [[t[3] for t in sorted(l, key=lambda t: t[0])] for l in lines]


def to_unicode(tokens):
    """Visual glyph order -> Unicode (prefix vowel signs go after the consonant)."""
    t, res, i = list(tokens), [], 0
    while i < len(t):
        if t[i] in PREFIX and i + 1 < len(t) and t[i + 1] not in PREFIX and not t[i + 1].isdigit():
            res += [t[i + 1], t[i]]
            i += 2
        else:
            res.append(t[i])
            i += 1
    s = "".join(f"<{r}>" if r.isdigit() else r for r in res)
    return s.replace("ொ", "ொ").replace("ோ", "ோ")


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


# ----------------------------------------------------------------------------- evaluation
def iou_one(a, B):
    x1, y1 = np.maximum(a[0], B[:, 0]), np.maximum(a[1], B[:, 1])
    x2, y2 = np.minimum(a[2], B[:, 2]), np.minimum(a[3], B[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) - inter + 1e-9)


@torch.no_grad()
def evaluate(model, samples, vocab, c2i, device):
    model.eval()
    tp = npred = ngt = 0
    errs = toks = 0
    for path, anns in samples:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        pred = predict(model, img, device)
        g = np.array([a[0] for a in anns], np.float32)
        gb = np.stack([g[:, 0], g[:, 1], g[:, 0] + g[:, 2], g[:, 1] + g[:, 3]], 1)
        gc = np.array([c2i[a[1]] for a in anns])
        used = np.zeros(len(gb), bool)
        for p in pred[np.argsort(-pred[:, 4])] if len(pred) else []:
            ious = iou_one(p[:4], gb)
            ious[used] = 0
            j = int(ious.argmax())
            if ious[j] >= 0.5:
                used[j] = True
                tp += int(gc[j] == int(p[5]))
        npred += len(pred); ngt += len(gb)
        gdet = np.concatenate([gb, np.ones((len(gb), 1)), gc[:, None]], 1)
        ref = [t for l in group_lines(gdet, vocab) for t in l]
        hyp = [t for l in group_lines(pred, vocab) for t in l]
        errs += edit_distance(ref, hyp); toks += len(ref)
    prec, rec = tp / max(npred, 1), tp / max(ngt, 1)
    return dict(precision=prec, recall=rec, f1=2 * prec * rec / max(prec + rec, 1e-9), glyph_cer=errs / max(toks, 1))


# ----------------------------------------------------------------------------- training
class EMA:
    def __init__(self, model, decay=0.999):
        self.m, self.d = copy.deepcopy(model).eval(), decay
        for p in self.m.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model, step):
        d = min(self.d, (1 + step) / (10 + step))
        for e, p in zip(self.m.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(d).add_(p.detach(), alpha=1 - d)
            else:
                e.copy_(p)


def train(a):
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    root = extract(a.zip, out / "data")
    samples = collect_samples(root)
    assert samples, "No (image, json) pairs found inside the zip."
    vocab = sorted({l for _, an in samples for _, l in an})
    c2i = {c: i for i, c in enumerate(vocab)}
    json.dump(vocab, open(out / "vocab.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    if a.split:   # fixed split shared by all models; test images are never loaded here
        sp = json.load(open(a.split))
        by = {Path(p).stem: (p, an) for p, an in samples}
        tr = [by[s] for s in sp["train"] if s in by]
        val = [by[s] for s in sp["val"] if s in by]
    else:
        random.Random(a.seed).shuffle(samples)
        nval = max(1, int(len(samples) * a.val_frac))
        val, tr = samples[:nval], samples[nval:]
    print(f"{len(tr)} train imgs | {len(val)} val imgs | {len(vocab)} glyph classes")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = GlyphDataset(tr, c2i, True, (a.crop_h, a.crop_w), a.repeats)
    dl = DataLoader(ds, a.bs, shuffle=True, num_workers=a.workers, drop_last=True,
                    pin_memory=dev.type == "cuda", persistent_workers=a.workers > 0)
    model = GlyphNet(len(vocab)).to(dev)
    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    ema = EMA(model)
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if p.ndim <= 1 else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.05}, {"params": no_decay, "weight_decay": 0}],
                            lr=a.lr, betas=(0.9, 0.999))
    total, warm = a.epochs * len(dl), len(dl) * 2
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")

    best, step = -1, 0
    for ep in range(a.epochs):
        model.train()
        run = np.zeros(4); n = 0
        for x, hm, reg, mask in dl:
            x, hm, reg, mask = x.to(dev, non_blocking=True), hm.to(dev), reg.to(dev), mask.to(dev)
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                o = model(x)
            loss, parts = total_loss(o, hm, reg, mask)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(opt); scaler.update(); sched.step()
            ema.update(model, step); step += 1
            run += [loss.item(), *parts]; n += 1
        l = run / max(n, 1)
        msg = f"ep {ep + 1:3d}/{a.epochs} loss {l[0]:.3f} (hm {l[1]:.3f} wh {l[2]:.3f} off {l[3]:.3f})"
        if (ep + 1) % a.eval_every == 0 or ep + 1 == a.epochs:
            m = evaluate(ema.m, val, vocab, c2i, dev)
            msg += " | val " + " ".join(f"{k} {v:.4f}" for k, v in m.items())
            ckpt = {"model": ema.m.state_dict(), "vocab": vocab, "metrics": m, "epoch": ep + 1}
            torch.save(ckpt, out / "last.pt")
            if m["f1"] > best:
                best = m["f1"]; torch.save(ckpt, out / "best.pt"); msg += "  <- best"
        print(msg, flush=True)
    print("done. best val F1:", best)


# ----------------------------------------------------------------------------- inference
def infer(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location=dev)
    vocab = ck["vocab"]
    model = GlyphNet(len(vocab)).to(dev); model.load_state_dict(ck["model"]); model.eval()
    img = cv2.imread(a.image, cv2.IMREAD_COLOR)
    det = predict(model, img, dev, a.thr)
    lines = group_lines(det, vocab)
    print(f"{len(det)} glyphs, {len(lines)} lines\n")
    for i, l in enumerate(lines, 1):
        print(f"[{i}] {to_unicode(l)}")
    vis = img.copy()
    for d in det:
        cv2.rectangle(vis, (int(d[0]), int(d[1])), (int(d[2]), int(d[3])), (0, 0, 255), 1)
    out = Path(a.image).with_suffix(".pred.jpg")
    cv2.imwrite(str(out), vis)
    json.dump([{"bbox": [float(v) for v in d[:4]], "score": float(d[4]), "label": vocab[int(d[5])]} for d in det],
              open(Path(a.image).with_suffix(".pred.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\nsaved", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("train")
    t.add_argument("--zip", required=True); t.add_argument("--out", default="runs/exp1")
    t.add_argument("--epochs", type=int, default=150); t.add_argument("--bs", type=int, default=8)
    t.add_argument("--lr", type=float, default=2e-3); t.add_argument("--repeats", type=int, default=8)
    t.add_argument("--crop_h", type=int, default=320); t.add_argument("--crop_w", type=int, default=896)
    t.add_argument("--val_frac", type=float, default=0.1); t.add_argument("--eval_every", type=int, default=5)
    t.add_argument("--split", default="", help="split.json from make_split.py")
    t.add_argument("--workers", type=int, default=4); t.add_argument("--seed", type=int, default=0)
    i = sp.add_parser("infer")
    i.add_argument("--ckpt", required=True); i.add_argument("--image", required=True)
    i.add_argument("--thr", type=float, default=0.3)
    args = ap.parse_args()
    train(args) if args.cmd == "train" else infer(args)