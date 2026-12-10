"""Training loop shared by every architecture: AMP, AdamW + warmup/cosine, EMA, deterministic seeding."""
import copy
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import STRIDE
from .data import GlyphDataset, collect_samples, resolve_data, split_samples
from .losses import total_loss
from .metrics import evaluate
from .models import build_model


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


def _seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _worker_init(worker_id):
    s = torch.initial_seed() % (2 ** 32)
    random.seed(s)
    np.random.seed(s)


def train(a):
    _seed_everything(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    root = resolve_data(a.data, out / "data")
    samples = collect_samples(root)
    assert samples, f"No (image, json) pairs found in {a.data}"

    if a.split:
        tr = split_samples(samples, a.split, "train")
        val = split_samples(samples, a.split, "val")
        if not val:
            raise ValueError(
                f"Split {a.split} has an empty 'val' set. Generate a train/val/test split with "
                "scripts/make_split.py so checkpoints are never selected on the test set."
            )
    else:
        random.Random(a.seed).shuffle(samples)
        nval = max(1, int(len(samples) * a.val_frac))
        val, tr = samples[:nval], samples[nval:]

    # Build vocab from training split only (unless an explicit vocab file is given) to prevent test label leakage
    if getattr(a, "vocab", None):
        vocab = json.load(open(a.vocab, encoding="utf-8"))
    else:
        vocab = sorted({l for _, an in tr for _, l in an})
    c2i = {c: i for i, c in enumerate(vocab)}
    json.dump(vocab, open(out / "vocab.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{len(tr)} train imgs | {len(val)} val imgs | {len(vocab)} glyph classes | seed {a.seed}")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(a.arch, len(vocab)).to(dev)
    stride = getattr(model, "out_stride", STRIDE)
    ds = GlyphDataset(tr, c2i, True, (a.crop_h, a.crop_w), a.repeats, stride=stride)
    g = torch.Generator().manual_seed(a.seed)
    dl = DataLoader(
        ds, a.bs, shuffle=True, num_workers=a.workers, drop_last=True,
        pin_memory=dev.type == "cuda", persistent_workers=a.workers > 0,
        worker_init_fn=_worker_init if a.workers > 0 else None, generator=g,
    )
    print(f"[{a.arch}] params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M (stride {stride})")
    ema = EMA(model)
    decay, no_decay = [], []
    for _, p in model.named_parameters():
        (no_decay if p.ndim <= 1 else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.05}, {"params": no_decay, "weight_decay": 0}],
                            lr=a.lr, betas=(0.9, 0.999))
    total, warm = a.epochs * len(dl), len(dl) * 2
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm
        else 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")

    best, step, bad = -1.0, 0, 0
    history_path = out / "history.jsonl"
    history_path.write_text("", encoding="utf-8")
    class_aware = not getattr(a, "agnostic_nms", False)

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
            m = evaluate(ema.m, val, vocab, c2i, dev, class_aware=class_aware)
            msg += " | val " + " ".join(f"{k} {v:.4f}" for k, v in m.items())
            ckpt = {
                "model": ema.m.state_dict(), "arch": a.arch, "vocab": vocab,
                "metrics": m, "epoch": ep + 1, "seed": a.seed, "lr": a.lr,
                "patience": a.patience, "split": str(a.split),
            }
            torch.save(ckpt, out / "last.pt")
            with open(history_path, "a", encoding="utf-8") as hf:
                hf.write(json.dumps({"epoch": ep + 1, "loss": float(l[0]), **m}) + "\n")
            if m["f1"] > best:
                best = m["f1"]; bad = 0
                torch.save(ckpt, out / "best.pt"); msg += "  <- best"
            else:
                bad += 1
                msg += f"  (no gain {bad}/{a.patience})" if a.patience else ""
        print(msg, flush=True)
        if a.patience and bad >= a.patience and ep + 1 >= a.min_epochs:
            print(f"early stop at epoch {ep + 1}: no val F1 gain for {bad} evaluations")
            break
    print("done. best val F1:", best)
