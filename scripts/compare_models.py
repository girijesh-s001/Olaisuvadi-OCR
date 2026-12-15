#!/usr/bin/env python3
"""
Evaluate trained models (single or multi-seed) on the held-out test set.

Reports:
  * Seed mean +/- SD (when multiple checkpoints per model are given)
  * Det-F1@0.5, F1@0.5 (with 95% leaf-bootstrap CI), F1@0.75, Macro-F1@0.5
  * Rare-class Recall & F1 (classes with < RARE_THRESHOLD test glyphs) + zero-support count
  * Glyph CER, Unicode CER, pulli/e-o normalized Unicode CER, Word Accuracy, Line-Grouping Error
  * Paired-bootstrap p-values vs reference model AND Holm-Bonferroni corrected p-values
  * Optional human-only subset check, per-damage-grade breakdown, class support CSV, and top confusions CSV

USAGE
  python scripts/compare_models.py --data dataset_folder --split data/splits/split.json \
      --model "Proposed=proposed:runs/proposed/seed_0/best.pt,runs/proposed/seed_1/best.pt,runs/proposed/seed_2/best.pt" \
      --model "No SE=proposed_no_se:runs/proposed_no_se/seed_0/best.pt,runs/proposed_no_se/seed_1/best.pt,runs/proposed_no_se/seed_2/best.pt" \
      --out results/results.csv
"""
import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from palmocr.config import CONF_THR, RARE_THRESHOLD  # noqa: E402
from palmocr.data import collect_records, resolve_data  # noqa: E402
from palmocr.inference import load_checkpoint, predict  # noqa: E402
from palmocr.metrics import (  # noqa: E402
    class_support_report,
    collect_confusions,
    confusion_summary,
    f1,
    line_grouping_error,
    match,
    xywh_to_xyxy,
)
from palmocr.text import (  # noqa: E402
    couplet_accuracy,
    edit_distance,
    group_lines,
    normalize_orthography,
    to_unicode,
    word_accuracy,
)


def load_test(data, split, metadata="", human_only=False):
    want = set(json.load(open(split, encoding="utf-8"))["test"])
    root = resolve_data(data, Path("runs") / "_eval_data")
    recs = [r for r in collect_records(root, metadata or None) if r["stem"] in want]
    if human_only:
        recs = [r for r in recs if r["frac_model"] == 0.0]
    assert recs, "no test images found - check --data, --split, and --human_only"
    return recs


def holm_bonferroni(pvals):
    """Step-down Holm-Bonferroni adjustment preserving NaNs."""
    indexed = [(i, p) for i, p in enumerate(pvals) if not np.isnan(p)]
    indexed.sort(key=lambda t: t[1])
    m = len(indexed)
    adj = [float("nan")] * len(pvals)
    running_max = 0.0
    for rank, (orig_i, p) in enumerate(indexed):
        running_max = max(running_max, min(1.0, (m - rank) * p))
        adj[orig_i] = running_max
    return adj


def eval_checkpoint(arch, ckpt, test_recs, device, thr=CONF_THR, class_aware=True):
    model, vocab, _ = load_checkpoint(ckpt, device, arch)
    c2i = {c: i for i, c in enumerate(vocab)}
    nparam = sum(p.numel() for p in model.parameters()) / 1e6

    rows, times = [], []
    agg_tp, agg_fp, agg_fn = defaultdict(int), defaultdict(int), defaultdict(int)
    confs = defaultdict(int)

    for rec in test_recs:
        img = cv2.imread(rec["image_path"], cv2.IMREAD_COLOR)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        pred = predict(model, img, device, thr=thr, class_aware=class_aware)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)

        anns = [a for a in rec["anns"] if a[1] in c2i]
        gb = xywh_to_xyxy(anns)
        gc = np.array([c2i[a[1]] for a in anns], dtype=int)
        r = dict(stem=rec["stem"], damage=rec["damage_grade"], npred=len(pred), ngt=len(gb))
        r["tp50"], r["det50"], ctp, cfp, cfn = match(pred, gb, gc, 0.5)
        r["tp75"], r["det75"], *_ = match(pred, gb, gc, 0.75)
        for k, v in ctp.items(): agg_tp[k] += v
        for k, v in cfp.items(): agg_fp[k] += v
        for k, v in cfn.items(): agg_fn[k] += v
        collect_confusions(pred, gb, gc, vocab, confs)

        gdet = np.concatenate([gb, np.ones((len(gb), 1)), gc[:, None]], 1)
        ref_lines = group_lines(gdet, vocab)
        hyp_lines = group_lines(pred, vocab)
        ref = [t for l in ref_lines for t in l]
        hyp = [t for l in hyp_lines for t in l]
        ref_u = rec["gt_text"] if rec["gt_text"] else "\n".join(to_unicode(l) for l in ref_lines)
        hyp_u = "\n".join(to_unicode(l) for l in hyp_lines)
        ref_n, hyp_n = normalize_orthography(ref_u), normalize_orthography(hyp_u)

        r["err"], r["tok"] = edit_distance(ref, hyp), len(ref)
        r["uerr"], r["utok"] = edit_distance(list(ref_u), list(hyp_u)), len(ref_u)
        r["nerr"], r["ntok"] = edit_distance(list(ref_n), list(hyp_n)), len(ref_n)
        r["word_acc"] = word_accuracy(ref_u, hyp_u)
        r["couplet_acc"] = couplet_accuracy(ref_u.splitlines(), hyp_u.splitlines())
        r["line_err"] = line_grouping_error(pred, gb, gc, vocab)
        rows.append(r)

    cls_summary, cls_rows = class_support_report(agg_tp, agg_fp, agg_fn, vocab, rare_thr=RARE_THRESHOLD)
    ms = 1000.0 * float(np.mean(times[1:] if len(times) > 1 else times))
    return dict(rows=rows, cls_summary=cls_summary, cls_rows=cls_rows, confs=confs,
                vocab=vocab, nparam=nparam, ms=ms)


def summarise(rows, idx=None):
    rs = rows if idx is None else [rows[i] for i in idx]
    keys = ("npred", "ngt", "tp50", "det50", "tp75", "err", "tok", "uerr", "utok", "nerr", "ntok")
    s = {k: sum(r[k] for r in rs) for k in keys}
    return dict(
        f1_50=f1(s["tp50"], s["npred"], s["ngt"]),
        f1_75=f1(s["tp75"], s["npred"], s["ngt"]),
        det_50=f1(s["det50"], s["npred"], s["ngt"]),
        cer=s["err"] / max(s["tok"], 1),
        ucer=s["uerr"] / max(s["utok"], 1),
        ncer=s["nerr"] / max(s["ntok"], 1),
        word_acc=float(np.mean([r["word_acc"] for r in rs])),
        couplet_acc=float(np.mean([r["couplet_acc"] for r in rs])),
        line_err=float(np.mean([r["line_err"] for r in rs])),
    )


def pool_seed_rows(seed_runs):
    """Average per-leaf counts across seeds so leaf-bootstrap tests model-level variance."""
    n = len(seed_runs[0]["rows"])
    pooled = []
    for i in range(n):
        rs = [sr["rows"][i] for sr in seed_runs]
        row = {k: float(np.mean([r[k] for r in rs])) for k in rs[0] if k not in ("stem", "damage")}
        row["stem"] = rs[0]["stem"]
        row["damage"] = rs[0]["damage"]
        pooled.append(row)
    return pooled


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--model", action="append", required=True, help='"Name=arch:ckpt1.pt[,ckpt2.pt,...]"')
    ap.add_argument("--metadata", default="", help="optional metadata CSV/JSON for damage-grade breakdown")
    ap.add_argument("--human_only", action="store_true", help="evaluate only 100%% human-annotated test leaves")
    ap.add_argument("--thr", type=float, default=CONF_THR)
    ap.add_argument("--agnostic_nms", action="store_true", help="ablate decoder with legacy class-agnostic NMS")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", default="results/results.csv")
    ap.add_argument("--class_report", default="", help="optional CSV path for per-class test support & recall")
    ap.add_argument("--confusions", default="", help="optional CSV path for top-20 glyph confusions")
    ap.add_argument("--damage_report", default="", help="optional CSV path for per-damage-grade metrics")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test = load_test(a.data, a.split, metadata=a.metadata, human_only=a.human_only)
    print(f"{len(test)} test images, {sum(len(r['anns']) for r in test)} glyphs, "
          f"class_aware_nms={not a.agnostic_nms}, device={dev}\n")

    all_runs = {}
    for spec in a.model:
        name, rest = spec.split("=", 1)
        arch, ckpts_str = rest.split(":", 1)
        ckpts = [c.strip() for c in ckpts_str.split(",") if c.strip()]
        print(f"evaluating {name} ({len(ckpts)} seed(s)) ...", flush=True)
        all_runs[name] = [
            eval_checkpoint(arch, ck, test, dev, thr=a.thr, class_aware=not a.agnostic_nms)
            for ck in ckpts
        ]

    rng = np.random.default_rng(0)
    n = len(test)
    boots = [rng.integers(0, n, n) for _ in range(a.boot)]
    ref_name = list(all_runs)[0]
    ref_pooled = pool_seed_rows(all_runs[ref_name])
    ref_bs = [summarise(ref_pooled, b) for b in boots]

    table = []
    p_f1_raw, p_cer_raw = [], []
    for name, seed_runs in all_runs.items():
        seed_summaries = [summarise(sr["rows"]) for sr in seed_runs]
        pooled = pool_seed_rows(seed_runs)
        bs = [summarise(pooled, b) for b in boots]
        f1_ci = np.percentile([b["f1_50"] for b in bs], [2.5, 97.5])
        cer_ci = np.percentile([b["cer"] for b in bs], [2.5, 97.5])

        if name == ref_name:
            pf = pc = float("nan")
        else:
            dF = np.array([b["f1_50"] - r["f1_50"] for b, r in zip(bs, ref_bs)])
            dC = np.array([b["cer"] - r["cer"] for b, r in zip(bs, ref_bs)])
            pf = min(1.0, float(2 * min((dF <= 0).mean(), (dF >= 0).mean())))
            pc = min(1.0, float(2 * min((dC <= 0).mean(), (dC >= 0).mean())))
        p_f1_raw.append(pf)
        p_cer_raw.append(pc)

        def mean_sd(vals):
            arr = np.array(vals, float)
            return float(np.nanmean(arr)), float(np.nanstd(arr))

        f1_50_m, f1_50_sd = mean_sd([s["f1_50"] for s in seed_summaries])
        f1_75_m, _ = mean_sd([s["f1_75"] for s in seed_summaries])
        det_m, _ = mean_sd([s["det_50"] for s in seed_summaries])
        cer_m, cer_sd = mean_sd([s["cer"] for s in seed_summaries])
        ucer_m, _ = mean_sd([s["ucer"] for s in seed_summaries])
        ncer_m, _ = mean_sd([s["ncer"] for s in seed_summaries])
        wacc_m, _ = mean_sd([s["word_acc"] for s in seed_summaries])
        cacc_m, _ = mean_sd([s["couplet_acc"] for s in seed_summaries])
        lerr_m, _ = mean_sd([s["line_err"] for s in seed_summaries])
        macro_m, _ = mean_sd([sr["cls_summary"]["macro_f1"] for sr in seed_runs])
        rare_rec_m, _ = mean_sd([sr["cls_summary"]["rare_recall"] for sr in seed_runs])
        rare_f1_m, _ = mean_sd([sr["cls_summary"]["rare_f1"] for sr in seed_runs])

        table.append(dict(
            model=name,
            seeds=len(seed_runs),
            params_M=round(seed_runs[0]["nparam"], 2),
            ms_per_img=round(float(np.mean([sr["ms"] for sr in seed_runs])), 1),
            det_f1_50=round(det_m, 4),
            f1_50=round(f1_50_m, 4),
            f1_50_sd=round(f1_50_sd, 4),
            f1_50_ci=f"[{f1_ci[0]:.4f}, {f1_ci[1]:.4f}]",
            f1_75=round(f1_75_m, 4),
            macro_f1_50=round(macro_m, 4),
            rare_recall=round(rare_rec_m, 4),
            rare_f1=round(rare_f1_m, 4),
            n_zero_test=seed_runs[0]["cls_summary"]["n_zero_test_classes"],
            cer=round(cer_m, 4),
            cer_sd=round(cer_sd, 4),
            cer_ci=f"[{cer_ci[0]:.4f}, {cer_ci[1]:.4f}]",
            unicode_cer=round(ucer_m, 4),
            unicode_cer_norm=round(ncer_m, 4),
            word_acc=round(wacc_m, 4),
            couplet_acc=round(cacc_m, 4),
            line_err=round(lerr_m, 4),
            p_f1_vs_ref=round(pf, 4),
            p_cer_vs_ref=round(pc, 4),
        ))

    # Apply Holm-Bonferroni correction across the full family of pairwise p-values in the table
    all_raw = p_f1_raw + p_cer_raw
    all_holm = holm_bonferroni(all_raw)
    k = len(table)
    for i, row in enumerate(table):
        row["p_f1_holm"] = round(all_holm[i], 4)
        row["p_cer_holm"] = round(all_holm[k + i], 4)

    cols = list(table[0])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(table)
    print("\n| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
    for r in table:
        print("| " + " | ".join(str(r[c]) for c in cols) + " |")
    print(f"\nreference model: {ref_name} | p_holm adjusted across {sum(not np.isnan(x) for x in all_raw)} tests")
    print("saved", a.out)

    # Optional diagnostics for reference model (seed 0)
    ref0 = all_runs[ref_name][0]
    if a.class_report:
        Path(a.class_report).parent.mkdir(parents=True, exist_ok=True)
        with open(a.class_report, "w", newline="", encoding="utf-8") as f:
            c_cols = list(ref0["cls_rows"][0])
            w = csv.DictWriter(f, c_cols); w.writeheader(); w.writerows(ref0["cls_rows"])
        print("saved class support report ->", a.class_report)
    if a.confusions:
        confs = confusion_summary(ref0["confs"], top_k=20)
        Path(a.confusions).parent.mkdir(parents=True, exist_ok=True)
        if confs:
            with open(a.confusions, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, list(confs[0])); w.writeheader(); w.writerows(confs)
        print("saved top confusions ->", a.confusions)
    if a.damage_report:
        dmg_rows = []
        for name, seed_runs in all_runs.items():
            pooled = pool_seed_rows(seed_runs)
            by_d = defaultdict(list)
            for row in pooled:
                by_d[row["damage"]].append(row)
            for dmg, rs in sorted(by_d.items()):
                s = summarise(rs)
                dmg_rows.append(dict(model=name, damage_grade=dmg, n_leaves=len(rs),
                                     f1_50=round(s["f1_50"], 4), unicode_cer=round(s["ucer"], 4),
                                     word_acc=round(s["word_acc"], 4)))
        Path(a.damage_report).parent.mkdir(parents=True, exist_ok=True)
        if dmg_rows:
            with open(a.damage_report, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, list(dmg_rows[0])); w.writeheader(); w.writerows(dmg_rows)
        print("saved damage-grade report ->", a.damage_report)


if __name__ == "__main__":
    main()
