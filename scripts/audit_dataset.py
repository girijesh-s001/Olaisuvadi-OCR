#!/usr/bin/env python3
"""
Audit dataset provenance, class distribution, damage balance, and inter-annotator agreement (IAA).

USAGE
  python scripts/audit_dataset.py --data dataset_folder --split data/splits/split.json --metadata data/metadata.csv
  python scripts/audit_dataset.py --data reader_a_folder --reader_b reader_b_folder
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from palmocr.config import RARE_THRESHOLD  # noqa: E402
from palmocr.data import collect_records, resolve_data  # noqa: E402
from palmocr.metrics import f1, match_boxes, xywh_to_xyxy  # noqa: E402
from palmocr.text import edit_distance, group_lines, to_unicode  # noqa: E402


def cohens_kappa(y1, y2, n_cls):
    if len(y1) == 0:
        return float("nan")
    cm = np.zeros((n_cls, n_cls), dtype=np.float64)
    for a, b in zip(y1, y2):
        cm[a, b] += 1
    n = cm.sum()
    po = np.trace(cm) / n
    pe = np.sum(cm.sum(0) * cm.sum(1)) / (n * n)
    return float((po - pe) / max(1.0 - pe, 1e-12))


def compute_iaa(recs_a, recs_b):
    by_b = {r["stem"]: r for r in recs_b}
    shared = [r for r in recs_a if r["stem"] in by_b]
    vocab = sorted({lbl for r in shared for _, lbl in r["anns"] + by_b[r["stem"]]["anns"]})
    c2i = {c: i for i, c in enumerate(vocab)}

    tp_box = npred = ngt = 0
    matched_a, matched_b = [], []
    uerr = utok = 0
    for ra in shared:
        rb = by_b[ra["stem"]]
        ga = xywh_to_xyxy(ra["anns"]); ca = np.array([c2i[a[1]] for a in ra["anns"]], dtype=int)
        gb = xywh_to_xyxy(rb["anns"]); cb = np.array([c2i[b[1]] for b in rb["anns"]], dtype=int)
        pred_b = np.concatenate([gb, np.ones((len(gb), 1)), cb[:, None]], 1)
        gt_of, _ = match_boxes(pred_b, ga, ca, 0.5)
        for i, j in enumerate(gt_of):
            if j >= 0:
                tp_box += 1
                matched_a.append(int(ca[j])); matched_b.append(int(cb[i]))
        npred += len(gb); ngt += len(ga)

        det_a = np.concatenate([ga, np.ones((len(ga), 1)), ca[:, None]], 1)
        ua = "\n".join(to_unicode(l) for l in group_lines(det_a, vocab))
        ub = "\n".join(to_unicode(l) for l in group_lines(pred_b, vocab))
        uerr += edit_distance(list(ua), list(ub)); utok += len(ua)

    return dict(
        shared_leaves=len(shared),
        box_f1_50=round(f1(tp_box, npred, ngt), 4),
        label_kappa=round(cohens_kappa(matched_a, matched_b, len(vocab)), 4),
        unicode_cer=round(uerr / max(utok, 1), 4),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--metadata", default="")
    ap.add_argument("--split", default="")
    ap.add_argument("--reader_b", default="", help="optional second-annotator folder for IAA")
    a = ap.parse_args()

    recs = collect_records(resolve_data(a.data, Path("runs") / "_audit_cache"), a.metadata or None)
    src_counts = Counter(s for r in recs for s in r["sources"])
    dmg_counts = Counter(r["damage_grade"] for r in recs)
    cls_counts = Counter(lbl for r in recs for _, lbl in r["anns"])
    print(f"Leaves: {len(recs)} | Total boxes: {sum(cls_counts.values())} | Classes: {len(cls_counts)}")
    print("Sources:", dict(src_counts))
    print("Damage grades:", dict(dmg_counts))

    if a.split:
        sp = json.load(open(a.split, encoding="utf-8"))
        for part in ("train", "val", "test"):
            want = set(sp.get(part, []))
            sub = [r for r in recs if r["stem"] in want]
            p_src = Counter(s for r in sub for s in r["sources"])
            p_cls = Counter(lbl for r in sub for _, lbl in r["anns"])
            rare = sum(1 for c in cls_counts if 0 < p_cls[c] < RARE_THRESHOLD)
            zero = sum(1 for c in cls_counts if p_cls[c] == 0)
            print(f"  [{part}] {len(sub)} leaves | {sum(p_cls.values())} boxes | "
                  f"rare(<{RARE_THRESHOLD})={rare} | zero_support={zero} | sources={dict(p_src)}")

    if a.reader_b:
        recs_b = collect_records(resolve_data(a.reader_b, Path("runs") / "_audit_cache_b"))
        print("\nInter-Annotator Agreement:", json.dumps(compute_iaa(recs, recs_b), indent=2))


if __name__ == "__main__":
    main()
