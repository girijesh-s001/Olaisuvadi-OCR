#!/usr/bin/env python3
"""
Build ONE fixed train / val / test split shared by every model.

Rules (so the comparison is fair and the test score means something):
  * test  = only images whose labels are mostly human (< 20 % "source": "model")
            and fully annotated (>= 100 boxes). Never used for training or model selection.
  * val   = used for early stopping / picking best.pt.
  * train = everything else (partially annotated images stay in train only).

USAGE
  python make_split.py --data dataset_folder --out split.json --test 25 --val 12 --seed 0
"""
import argparse, json, random
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder containing annotations/*.json")
    ap.add_argument("--out", default="split.json")
    ap.add_argument("--test", type=int, default=25)
    ap.add_argument("--val", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    info = []
    for j in sorted(Path(a.data).rglob("*.json")):
        try:
            d = json.load(open(j, encoding="utf-8"))
        except Exception:
            continue
        anns = d.get("annotations") if isinstance(d, dict) else None
        if not anns:
            continue
        stem = Path(d.get("image", j.name)).stem
        frac_model = sum(x.get("source") == "model" for x in anns) / len(anns)
        info.append((stem, len(anns), frac_model))

    rng = random.Random(a.seed)
    human = [s for s, n, f in info if f < 0.2 and n >= 100]
    rng.shuffle(human)
    test = sorted(human[:a.test])
    rest = [s for s, n, f in info if s not in set(test) and n >= 100]
    rng.shuffle(rest)
    val = sorted(rest[:a.val])
    train = sorted(s for s, _, _ in info if s not in set(test) | set(val))

    json.dump({"train": train, "val": val, "test": test}, open(a.out, "w"), indent=1)
    print(f"train {len(train)} | val {len(val)} | test {len(test)} (human-labelled) -> {a.out}")


if __name__ == "__main__":
    main()
