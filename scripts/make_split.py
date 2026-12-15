#!/usr/bin/env python3
"""
Build ONE fixed train / val / test split shared by every model.

Rules (leakage-free, human-verified evaluation):
  * Groups leaves by scribe/manuscript so leaves from one hand or bundle stay together.
  * Checks Thirukkural couplets across splits to prevent text-context leakage.
  * test = 100% human-verified leaves (frac_model <= max_model_frac, default 0.0) with >= min_boxes.
  * val  = held out strictly for checkpoint selection and LR tuning (never touched during training).
  * train = remaining leaves (including partially annotated or model-assisted leaves).

USAGE
  python scripts/make_split.py --data dataset_folder --metadata data/metadata.csv --out data/splits/split.json --test 25 --val 12
"""
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from palmocr.data import collect_records, resolve_data  # noqa: E402


def _group_key(rec):
    return rec["scribe_id"] or rec["manuscript_id"] or rec["stem"]


def _couplet_overlap(group_ids, by_group, other_couplets):
    cset = {c for g in group_ids for r in by_group[g] for c in r["couplets"]}
    return cset & other_couplets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dataset folder or .zip")
    ap.add_argument("--metadata", default="", help="optional metadata CSV/JSON with manuscript_id, scribe_id, couplets, damage_grade, margin_annotated")
    ap.add_argument("--out", default="data/splits/split.json")
    ap.add_argument("--test", type=int, default=25, help="target test leaf count (ignored if --test_frac is set)")
    ap.add_argument("--val", type=int, default=12, help="target val leaf count (ignored if --val_frac is set)")
    ap.add_argument("--test_frac", type=float, default=None, help="fraction of leaves for test (e.g. 0.30, 0.20, 0.10)")
    ap.add_argument("--val_frac", type=float, default=None, help="fraction of leaves for val (e.g. 0.10)")
    ap.add_argument("--min_boxes", type=int, default=100)
    ap.add_argument("--max_model_frac", type=float, default=0.0, help="0.0 enforces 100%% human-verified test leaves")
    ap.add_argument("--require_margin", action="store_true", help="require margin_annotated=True for test leaves")
    ap.add_argument("--strict_leakage", action="store_true", help="raise error if couplet overlap is detected")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    root = resolve_data(a.data, Path(a.out).parent / "_split_cache")
    records = collect_records(root, a.metadata or None)
    assert records, f"No valid annotation JSONs found in {a.data}"

    target_test = max(1, int(round(len(records) * a.test_frac))) if a.test_frac is not None else a.test
    target_val = max(1, int(round(len(records) * a.val_frac))) if a.val_frac is not None else a.val

    by_group = defaultdict(list)
    for r in records:
        by_group[_group_key(r)].append(r)

    def eligible_test(r):
        ok = r["frac_model"] <= a.max_model_frac and len(r["anns"]) >= a.min_boxes
        if a.require_margin:
            ok = ok and r["margin_annotated"]
        return ok

    # Order candidate groups by damage diversity (round-robin across dominant damage grades)
    rng = random.Random(a.seed)
    human_groups = [g for g, rs in by_group.items() if all(eligible_test(r) for r in rs)]
    by_dmg = defaultdict(list)
    for g in human_groups:
        by_dmg[by_group[g][0]["damage_grade"]].append(g)
    for gs in by_dmg.values():
        rng.shuffle(gs)
    ordered_human = []
    while any(by_dmg.values()):
        for dmg in sorted(by_dmg):
            if by_dmg[dmg]:
                ordered_human.append(by_dmg[dmg].pop())

    test_groups, val_groups = set(), set()
    n_test = n_val = 0
    for g in ordered_human:
        if n_test < target_test:
            test_groups.add(g); n_test += len(by_group[g])
        elif n_val < target_val:
            val_groups.add(g); n_val += len(by_group[g])

    rest_groups = [
        g for g, rs in by_group.items()
        if g not in test_groups | val_groups and all(len(r["anns"]) >= a.min_boxes for r in rs)
    ]
    rng.shuffle(rest_groups)
    for g in rest_groups:
        if n_val < target_val:
            val_groups.add(g); n_val += len(by_group[g])

    train_groups = set(by_group) - test_groups - val_groups
    train_couplets = {c for g in train_groups for r in by_group[g] for c in r["couplets"]}
    test_leak = _couplet_overlap(test_groups, by_group, train_couplets)
    val_leak = _couplet_overlap(val_groups, by_group, train_couplets)
    if test_leak or val_leak:
        msg = (f"Couplet overlap with train detected (test={sorted(test_leak)}, val={sorted(val_leak)}). "
               "Group leaves sharing couplets under the same manuscript_id/scribe_id in metadata.")
        if a.strict_leakage:
            raise ValueError(msg)
        print("WARNING:", msg)

    split = {
        "train": sorted(r["stem"] for g in train_groups for r in by_group[g]),
        "val": sorted(r["stem"] for g in val_groups for r in by_group[g]),
        "test": sorted(r["stem"] for g in test_groups for r in by_group[g]),
        "meta": {
            "seed": a.seed,
            "max_model_frac": a.max_model_frac,
            "target_test": target_test,
            "target_val": target_val,
            "grouped_by": "scribe_or_manuscript" if a.metadata else "leaf_stem_fallback",
            "n_groups": {"train": len(train_groups), "val": len(val_groups), "test": len(test_groups)},
        },
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(split, f, indent=1)
    print(f"train {len(split['train'])} | val {len(split['val'])} | test {len(split['test'])} "
          f"(max_model_frac={a.max_model_frac}) -> {a.out}")


if __name__ == "__main__":
    main()
