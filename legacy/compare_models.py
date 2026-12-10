#!/usr/bin/env python3
"""
Evaluate several trained models on the SAME held-out test set and print a paper-ready table.

For every model it reports
  F1@0.5, F1@0.75 (class-aware, same matching as the training scripts)
  Det-F1@0.5     (class-agnostic: "did it find the glyph at all")
  Macro-F1@0.5   (average over glyph classes -> exposes rare-character performance)
  Glyph CER      (edit distance on the line-ordered glyph sequence)
  95 % bootstrap CI (resampling test IMAGES) for F1@0.5 and CER
  paired-bootstrap p-value of each model vs the reference model (default: first one)
  #params and mean inference time per image

USAGE
  python compare_models.py --data dataset_folder --split split.json \
      --model "Proposed (ResNet-SE+ASPP)=train_tamil_ocr.py:runs/proposed/best.pt" \
      --model "Plain CNN=train_plain_cnn.py:runs/plain_cnn/best.pt" \
      --model "ConvNeXt U-Net=train_convnext_unet.py:runs/convnext_unet/best.pt" \
      --model "ResNet+Transformer=train_hybrid_transformer.py:runs/hybrid_transformer/best.pt" \
      --out results.csv
"""
import argparse, csv, importlib.util, json, time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch


def load_module(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def load_test(data, split):
    want = set(json.load(open(split))["test"])
    imgs = {p.stem: p for p in Path(data).rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}}
    out = []
    for j in sorted(Path(data).rglob("*.json")):
        try:
            d = json.load(open(j, encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(d, dict) or "annotations" not in d:
            continue
        stem = Path(d.get("image", j.name)).stem
        if stem in want and stem in imgs:
            out.append((str(imgs[stem]), [(a["bbox"], str(a["label"])) for a in d["annotations"]]))
    assert out, "no test images found - check --data and --split"
    return out


def match(pred, gb, gc, iou_fn, thr):
    """Greedy matching identical to the training scripts. Returns per-image counts."""
    used = np.zeros(len(gb), bool)
    tp_cls = tp_det = 0
    cls_tp, cls_fp, cls_fn = defaultdict(int), defaultdict(int), defaultdict(int)
    for p in (pred[np.argsort(-pred[:, 4])] if len(pred) else []):
        pc = int(p[5])
        ious = iou_fn(p[:4], gb) if len(gb) else np.zeros(0)
        if len(ious):
            ious[used] = 0
        j = int(ious.argmax()) if len(ious) else -1
        if j >= 0 and ious[j] >= thr:
            used[j] = True
            tp_det += 1
            if gc[j] == pc:
                tp_cls += 1; cls_tp[pc] += 1
            else:
                cls_fp[pc] += 1; cls_fn[int(gc[j])] += 1
        else:
            cls_fp[pc] += 1
    for j in np.where(~used)[0]:
        cls_fn[int(gc[j])] += 1
    return tp_cls, tp_det, cls_tp, cls_fp, cls_fn


def f1(tp, npred, ngt):
    p, r = tp / max(npred, 1), tp / max(ngt, 1)
    return 2 * p * r / max(p + r, 1e-9)


def run_model(mod, ckpt, test, device):
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    vocab = ck["vocab"]
    c2i = {c: i for i, c in enumerate(vocab)}
    model = mod.GlyphNet(len(vocab)).to(device).eval()
    model.load_state_dict(ck["model"])
    nparam = sum(p.numel() for p in model.parameters()) / 1e6

    rows, times = [], []
    agg_tp, agg_fp, agg_fn = defaultdict(int), defaultdict(int), defaultdict(int)
    for path, anns in test:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        pred = mod.predict(model, img, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)

        anns = [a for a in anns if a[1] in c2i]          # glyphs never seen in training are skipped
        g = np.array([a[0] for a in anns], np.float32).reshape(-1, 4)
        gb = np.stack([g[:, 0], g[:, 1], g[:, 0] + g[:, 2], g[:, 1] + g[:, 3]], 1)
        gc = np.array([c2i[a[1]] for a in anns])
        r = dict(npred=len(pred), ngt=len(gb))
        r["tp50"], r["det50"], ctp, cfp, cfn = match(pred, gb, gc, mod.iou_one, 0.5)
        r["tp75"], r["det75"], *_ = match(pred, gb, gc, mod.iou_one, 0.75)
        for k, v in ctp.items(): agg_tp[k] += v
        for k, v in cfp.items(): agg_fp[k] += v
        for k, v in cfn.items(): agg_fn[k] += v
        gdet = np.concatenate([gb, np.ones((len(gb), 1)), gc[:, None]], 1)
        ref = [t for l in mod.group_lines(gdet, vocab) for t in l]
        hyp = [t for l in mod.group_lines(pred, vocab) for t in l]
        r["err"], r["tok"] = mod.edit_distance(ref, hyp), len(ref)
        rows.append(r)

    gt_classes = [c for c in set(agg_tp) | set(agg_fn) if agg_tp[c] + agg_fn[c] > 0]
    macro = np.mean([f1(agg_tp[c], agg_tp[c] + agg_fp[c], agg_tp[c] + agg_fn[c]) for c in gt_classes])
    ms = 1000 * float(np.mean(times[1:] if len(times) > 1 else times))   # drop warm-up
    return rows, macro, nparam, ms


def summarise(rows, idx=None):
    rs = rows if idx is None else [rows[i] for i in idx]
    s = {k: sum(r[k] for r in rs) for k in rows[0]}
    return dict(f1_50=f1(s["tp50"], s["npred"], s["ngt"]),
                f1_75=f1(s["tp75"], s["npred"], s["ngt"]),
                det_50=f1(s["det50"], s["npred"], s["ngt"]),
                cer=s["err"] / max(s["tok"], 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--model", action="append", required=True, help='"Name=script.py:ckpt.pt"')
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", default="results.csv")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test = load_test(a.data, a.split)
    print(f"{len(test)} test images, {sum(len(x[1]) for x in test)} glyphs, device {dev}\n")

    results = {}
    for spec in a.model:
        name, rest = spec.split("=", 1)
        script, ckpt = rest.rsplit(":", 1)
        print("evaluating", name, "...", flush=True)
        results[name] = run_model(load_module(script), ckpt, test, dev)

    rng = np.random.default_rng(0)
    n = len(test)
    boots = [rng.integers(0, n, n) for _ in range(a.boot)]
    ref = list(results)[0]
    ref_bs = [summarise(results[ref][0], b) for b in boots]

    table = []
    for name, (rows, macro, nparam, ms) in results.items():
        s = summarise(rows)
        bs = [summarise(rows, b) for b in boots]
        f1_ci = np.percentile([b["f1_50"] for b in bs], [2.5, 97.5])
        cer_ci = np.percentile([b["cer"] for b in bs], [2.5, 97.5])
        if name == ref:
            p_f1 = p_cer = float("nan")
        else:   # two-sided paired bootstrap: how often does the sign of the difference flip?
            dF = np.array([b["f1_50"] - r["f1_50"] for b, r in zip(bs, ref_bs)])
            dC = np.array([b["cer"] - r["cer"] for b, r in zip(bs, ref_bs)])
            p_f1 = min(1.0, 2 * min((dF <= 0).mean(), (dF >= 0).mean()))
            p_cer = min(1.0, 2 * min((dC <= 0).mean(), (dC >= 0).mean()))
        table.append(dict(model=name, params_M=round(nparam, 2), ms_per_img=round(ms, 1),
                          det_f1_50=round(s["det_50"], 4), f1_50=round(s["f1_50"], 4),
                          f1_50_ci=f"[{f1_ci[0]:.4f}, {f1_ci[1]:.4f}]",
                          f1_75=round(s["f1_75"], 4), macro_f1_50=round(macro, 4),
                          cer=round(s["cer"], 4), cer_ci=f"[{cer_ci[0]:.4f}, {cer_ci[1]:.4f}]",
                          p_f1_vs_ref=round(p_f1, 3), p_cer_vs_ref=round(p_cer, 3)))

    cols = list(table[0])
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(table)
    print("\n| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
    for r in table:
        print("| " + " | ".join(str(r[c]) for c in cols) + " |")
    print(f"\nreference model for p-values: {ref}   (p < 0.05 = difference is real, not noise)")
    print("saved", a.out)


if __name__ == "__main__":
    main()
