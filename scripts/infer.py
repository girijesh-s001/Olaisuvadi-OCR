#!/usr/bin/env python3
"""
Run a trained model on one image: prints Tamil Unicode per line and writes
<image>.pred.jpg (boxes) and <image>.pred.json (plus optional PAGE-XML / TEI-XML).

USAGE
  python scripts/infer.py --ckpt runs/proposed/best.pt --image sample_leaf.jpg
  python scripts/infer.py --ckpt runs/proposed/best.pt --image sample_leaf.jpg --pagexml --tei
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import torch  # noqa: E402

from palmocr.export import to_pagexml, to_tei  # noqa: E402
from palmocr.inference import load_checkpoint, predict  # noqa: E402
from palmocr.models import MODELS  # noqa: E402
from palmocr.text import group_lines, to_unicode  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--arch", choices=sorted(MODELS) + ["faster_rcnn"],
                    help="needed only for checkpoints without an 'arch' key")
    ap.add_argument("--thr", type=float, default=0.3)
    ap.add_argument("--agnostic_nms", action="store_true", help="use legacy class-agnostic NMS")
    ap.add_argument("--pagexml", action="store_true", help="also write <image>.pagexml.xml")
    ap.add_argument("--tei", action="store_true", help="also write <image>.tei.xml")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, vocab, _ = load_checkpoint(a.ckpt, dev, a.arch)
    img = cv2.imread(a.image, cv2.IMREAD_COLOR)
    det = predict(model, img, dev, thr=a.thr, class_aware=not a.agnostic_nms)
    lines = group_lines(det, vocab)
    uni_lines = [to_unicode(l) for l in lines]
    print(f"{len(det)} glyphs, {len(lines)} lines\n")
    for i, u in enumerate(uni_lines, 1):
        print(f"[{i}] {u}")

    vis = img.copy()
    for d in det:
        cv2.rectangle(vis, (int(d[0]), int(d[1])), (int(d[2]), int(d[3])), (0, 0, 255), 1)
    out = Path(a.image).with_suffix(".pred.jpg")
    cv2.imwrite(str(out), vis)
    json.dump([{"bbox": [float(v) for v in d[:4]], "score": float(d[4]), "label": vocab[int(d[5])]} for d in det],
              open(Path(a.image).with_suffix(".pred.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    if a.pagexml:
        H, W = img.shape[:2]
        Path(a.image).with_suffix(".pagexml.xml").write_text(to_pagexml(a.image, W, H, det, vocab), encoding="utf-8")
    if a.tei:
        Path(a.image).with_suffix(".tei.xml").write_text(to_tei(Path(a.image).stem, uni_lines), encoding="utf-8")
    print("\nsaved", out)


if __name__ == "__main__":
    main()
