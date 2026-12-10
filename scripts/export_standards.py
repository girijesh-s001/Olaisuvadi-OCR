#!/usr/bin/env python3
"""
Batch-export custom dataset annotation JSONs to PAGE-XML and TEI-XML standards.

USAGE
  python scripts/export_standards.py --data dataset_folder --metadata data/metadata.csv --out exports/
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from palmocr.data import collect_records, resolve_data  # noqa: E402
from palmocr.export import to_pagexml, to_tei  # noqa: E402
from palmocr.text import group_lines, to_unicode  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--metadata", default="")
    ap.add_argument("--out", default="exports")
    a = ap.parse_args()

    recs = collect_records(resolve_data(a.data, Path("runs") / "_export_cache"), a.metadata or None)
    vocab = sorted({lbl for r in recs for _, lbl in r["anns"]})
    c2i = {c: i for i, c in enumerate(vocab)}

    page_dir = Path(a.out) / "pagexml"
    tei_dir = Path(a.out) / "tei"
    page_dir.mkdir(parents=True, exist_ok=True)
    tei_dir.mkdir(parents=True, exist_ok=True)

    for r in recs:
        w, h = r["width"], r["height"]
        if not w or not h:
            im = cv2.imread(r["image_path"], cv2.IMREAD_COLOR)
            h, w = im.shape[:2]
        dets = np.array([[x, y, x + bw, y + bh, 1.0, c2i[lbl]] for (x, y, bw, bh), lbl in r["anns"]], np.float32)
        (page_dir / f"{r['stem']}.xml").write_text(
            to_pagexml(r["image_path"], w, h, dets, vocab), encoding="utf-8"
        )
        lines = [to_unicode(l) for l in group_lines(dets, vocab)]
        (tei_dir / f"{r['stem']}.xml").write_text(
            to_tei(r["stem"], lines, {"shelfmark": r["manuscript_id"]}), encoding="utf-8"
        )
    print(f"exported {len(recs)} leaves to {page_dir} and {tei_dir}")


if __name__ == "__main__":
    main()
