#!/usr/bin/env python3
"""
Collate OCR output (or leaf transcript) against a critical-edition Thirukkural reference text.

Addresses historical textual-criticism evaluation (R2.3 / R3.4) by reporting exact variant
readings (replace / delete / insert), raw CER, and pulli/e-o normalized CER.

USAGE
  python scripts/collate_variants.py --hyp leaf.pred.txt --ref reference_leaf.txt --out variants.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from palmocr.text import collate_variants, edit_distance, normalize_orthography, word_accuracy  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hyp", required=True, help="OCR output .txt (one line per leaf line)")
    ap.add_argument("--ref", required=True, help="critical-edition reference .txt")
    ap.add_argument("--out", default="", help="optional JSON output path")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    hyp_lines = Path(a.hyp).read_text(encoding="utf-8").splitlines()
    ref_lines = Path(a.ref).read_text(encoding="utf-8").splitlines()
    hyp_s, ref_s = "\n".join(hyp_lines), "\n".join(ref_lines)
    hyp_n, ref_n = normalize_orthography(hyp_s), normalize_orthography(ref_s)

    variants = collate_variants(ref_lines, hyp_lines)
    report = dict(
        unicode_cer=round(edit_distance(list(ref_s), list(hyp_s)) / max(len(ref_s), 1), 4),
        unicode_cer_norm=round(edit_distance(list(ref_n), list(hyp_n)) / max(len(ref_n), 1), 4),
        word_acc=round(word_accuracy(ref_s, hyp_s), 4),
        n_variants=len(variants),
        variants=variants,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
