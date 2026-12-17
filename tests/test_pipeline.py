"""End-to-end unit and smoke tests for the revised IJDAR pipeline."""
import json
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from palmocr.data import GlyphDataset, collect_records, make_targets  # noqa: E402
from palmocr.export import to_pagexml, to_tei  # noqa: E402
from palmocr.inference import decode, load_faster_rcnn_checkpoint  # noqa: E402
from palmocr.metrics import class_support_report, confusion_summary, score_image  # noqa: E402
from palmocr.models import MODELS, TRAIN_DEFAULTS, build_model  # noqa: E402
from palmocr.text import collate_variants, couplet_accuracy, group_lines, normalize_orthography, to_unicode  # noqa: E402


class TestModelsAndParity(unittest.TestCase):
    def test_all_architectures_forward_and_fair_defaults(self):
        lrs = {cfg["lr"] for cfg in TRAIN_DEFAULTS.values()}
        pats = {cfg["patience"] for cfg in TRAIN_DEFAULTS.values()}
        self.assertEqual(len(lrs), 1, "All architectures must share the same default LR")
        self.assertEqual(len(pats), 1, "All architectures must share the same patience policy")

        x = torch.randn(1, 3, 128, 256)
        for name in MODELS:
            m = build_model(name, nc=10).eval()
            stride = getattr(m, "out_stride", 2)
            hm, reg = m(x)
            self.assertEqual(hm.shape, (1, 10, 128 // stride, 256 // stride), msg=name)
            self.assertEqual(reg.shape, (1, 4, 128 // stride, 256 // stride), msg=name)

    def test_proposed_default_preserves_state_dict_keys(self):
        m = build_model("proposed", nc=122)
        keys = set(m.state_dict())
        self.assertTrue(any(".se." in k for k in keys))
        self.assertTrue(any("ctx.br." in k for k in keys))

    def test_faster_rcnn_wrapper_interface(self):
        from torchvision.models.detection import fasterrcnn_resnet50_fpn
        net = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None, num_classes=5)
        ck = {"model": net.state_dict(), "arch": "faster_rcnn", "vocab": ["க", "ா", "ம", "௬"]}
        w, vocab, _ = load_faster_rcnn_checkpoint(ck, torch.device("cpu"))
        self.assertEqual(len(vocab), 4)
        self.assertGreater(sum(p.numel() for p in w.parameters()), 0)
        self.assertIs(w.eval(), w)


class TestDecoderTextMetricsExport(unittest.TestCase):
    def test_class_aware_nms_preserves_overlapping_glyphs(self):
        # Place two distinct classes at nearly identical overlapping boxes (IoU ~ 0.8)
        hm = torch.full((1, 4, 32, 32), -10.0)
        reg = torch.zeros((1, 4, 32, 32))
        hm[0, 0, 10, 10] = 5.0
        hm[0, 1, 10, 11] = 4.5
        reg[0, 0, 10, 10] = 10.0; reg[0, 1, 10, 10] = 10.0
        reg[0, 0, 10, 11] = 10.0; reg[0, 1, 10, 11] = 10.0

        det_aware = decode(hm, reg, thr=0.3, nms_iou=0.7, class_aware=True, cross_class_iou=0.9, stride=2)[0]
        det_ag = decode(hm, reg, thr=0.3, nms_iou=0.7, class_aware=False, stride=2)[0]
        self.assertEqual(len(det_aware), 2)
        self.assertEqual(len(det_ag), 1)

    def test_unicode_numerals_and_pulli_normalization(self):
        self.assertEqual(to_unicode(["ெ", "க", "ா", "௬", "001"]), "கொ௬")
        self.assertEqual(normalize_orthography("க்ஷே"), normalize_orthography("கஷெ"))
        self.assertAlmostEqual(couplet_accuracy(["அகர முதல", "ஆதி பகவன்"], ["அகர முதல", "ஆதி பகவன்"]), 1.0)
        vars_out = collate_variants(["அகர முதல"], ["அகர முத்ல"])
        self.assertEqual(len(vars_out), 1)
        self.assertEqual(vars_out[0]["type"], "replace")

    def test_skew_line_grouping_and_metrics(self):
        vocab = ["க", "ா", "ம"]
        # Two tilted lines
        dets = np.array([
            [10, 20, 30, 40, 0.9, 0],
            [60, 25, 80, 45, 0.9, 1],
            [110, 30, 130, 50, 0.9, 2],
            [10, 70, 30, 90, 0.9, 2],
            [60, 75, 80, 95, 0.9, 0],
        ], dtype=np.float32)
        lines = group_lines(dets, vocab, deskew=True)
        self.assertEqual(lines, [["க", "ா", "ம"], ["ம", "க"]])

        gb = dets[:, :4]
        gc = dets[:, 5].astype(int)
        m = score_image(dets, gb, gc, vocab)
        self.assertAlmostEqual(m["f1_50"], 1.0, places=4)
        self.assertAlmostEqual(m["unicode_cer"], 0.0, places=4)
        self.assertAlmostEqual(m["word_acc"], 1.0, places=4)
        self.assertAlmostEqual(m["line_err"], 0.0, places=4)

    def test_rare_class_report_and_confusions(self):
        summary, rows = class_support_report({0: 15, 1: 2}, {0: 1, 1: 0}, {0: 0, 1: 1, 2: 0}, ["க", "ங", "ச"], rare_thr=10)
        self.assertEqual(summary["n_rare_classes"], 1)
        self.assertEqual(summary["n_zero_test_classes"], 1)
        self.assertEqual(len(rows), 3)
        csum = confusion_summary({("க்", "க"): 5, ("க", "ப"): 2})
        self.assertTrue(csum[0]["pulli_or_eo_only"])
        self.assertFalse(csum[1]["pulli_or_eo_only"])

    def test_xml_exports(self):
        dets = np.array([[10, 20, 30, 40, 0.95, 0], [35, 20, 55, 40, 0.9, 1]], np.float32)
        px = to_pagexml("leaf1.jpg", 200, 100, dets, ["க", "ா"])
        tx = to_tei("leaf1", ["கா"], {"institution": "Test", "shelfmark": "MS-1"})
        ET.fromstring(px)
        ET.fromstring(tx)


class TestEndToEndScripts(unittest.TestCase):
    def test_dataset_deterministic_eval_mode_and_scripts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            (root / "images").mkdir(parents=True)
            (root / "annotations").mkdir(parents=True)

            # Build 6 synthetic leaves across 3 manuscripts (2 leaves each)
            meta_rows = ["stem,manuscript_id,scribe_id,couplets,damage_grade,margin_annotated"]
            vocab = ["க", "ா", "ம", "௬"]
            for idx in range(6):
                stem = f"leaf_{idx:02d}"
                img = np.full((160, 480, 3), 210, dtype=np.uint8)
                anns = []
                for li, y in enumerate([25, 85]):
                    for gi in range(6):
                        x = 30 + gi * 65
                        cv2.rectangle(img, (x, y), (x + 28, y + 30), (30, 30, 30), -1)
                        lbl = vocab[(idx + li + gi) % len(vocab)]
                        src = "model" if idx < 2 else "manual"
                        anns.append({"id": len(anns) + 1, "bbox": [x, y, 28, 30], "label": lbl, "source": src})
                cv2.imwrite(str(root / "images" / f"{stem}.jpg"), img)
                with open(root / "annotations" / f"{stem}.json", "w", encoding="utf-8") as jf:
                    json.dump({"image": f"{stem}.jpg", "width": 480, "height": 160, "annotations": anns},
                              jf, ensure_ascii=False)
                ms = f"MS_{idx // 2}"
                meta_rows.append(f"{stem},{ms},S_{idx // 2},C{idx // 2},mild,true")

            meta_path = Path(tmp) / "metadata.csv"
            meta_path.write_text("\n".join(meta_rows), encoding="utf-8")

            split_path = Path(tmp) / "split.json"
            subprocess.check_call([
                sys.executable, str(ROOT / "scripts" / "make_split.py"),
                "--data", str(root), "--metadata", str(meta_path),
                "--out", str(split_path), "--test", "2", "--val", "2",
                "--min_boxes", "10", "--max_model_frac", "0.0", "--require_margin",
            ])
            sp = json.loads(split_path.read_text(encoding="utf-8"))
            self.assertEqual(len(sp["test"]), 2)
            self.assertEqual(len(sp["val"]), 2)
            self.assertEqual(len(sp["train"]), 2)
            # Ensure model-labelled leaves stayed in train only
            self.assertTrue(set(["leaf_00", "leaf_01"]).issubset(set(sp["train"])))

            # Verify deterministic GlyphDataset when train=False
            recs = collect_records(root, meta_path)
            samples = [(r["image_path"], r["anns"]) for r in recs]
            ds = GlyphDataset(samples[:1], {c: i for i, c in enumerate(vocab)}, train=False, crop=(128, 256))
            x1, *_ = ds[0]
            x2, *_ = ds[0]
            self.assertTrue(torch.allclose(x1, x2))

            # Run audit_dataset.py (including IAA against itself -> 1.0)
            subprocess.check_call([
                sys.executable, str(ROOT / "scripts" / "audit_dataset.py"),
                "--data", str(root), "--split", str(split_path),
                "--metadata", str(meta_path), "--reader_b", str(root),
            ])

            # Run export_standards.py
            exp_dir = Path(tmp) / "exports"
            subprocess.check_call([
                sys.executable, str(ROOT / "scripts" / "export_standards.py"),
                "--data", str(root), "--metadata", str(meta_path), "--out", str(exp_dir),
            ])
            self.assertEqual(len(list((exp_dir / "pagexml").glob("*.xml"))), 6)
            self.assertEqual(len(list((exp_dir / "tei").glob("*.xml"))), 6)

            # Run 1-epoch train.py (multi-seed) + compare_models.py + baseline_segment_classify.py
            run_dir = Path(tmp) / "runs" / "proposed_no_se"
            subprocess.check_call([
                sys.executable, str(ROOT / "scripts" / "train.py"),
                "--arch", "proposed_no_se", "--data", str(root), "--split", str(split_path),
                "--out", str(run_dir), "--epochs", "1", "--bs", "2", "--repeats", "1",
                "--crop_h", "128", "--crop_w", "256", "--workers", "0", "--seeds", "0", "1",
            ])
            res_csv = Path(tmp) / "results.csv"
            subprocess.check_call([
                sys.executable, str(ROOT / "scripts" / "compare_models.py"),
                "--data", str(root), "--split", str(split_path), "--metadata", str(meta_path),
                "--model", f"NoSE=proposed_no_se:{run_dir / 'seed_0' / 'best.pt'},{run_dir / 'seed_1' / 'best.pt'}",
                "--model", f"NoSE_s0=proposed_no_se:{run_dir / 'seed_0' / 'best.pt'}",
                "--boot", "50", "--out", str(res_csv),
                "--class_report", str(Path(tmp) / "classes.csv"),
                "--confusions", str(Path(tmp) / "confs.csv"),
                "--damage_report", str(Path(tmp) / "damage.csv"),
            ])
            self.assertTrue(res_csv.exists())

            subprocess.check_call([
                sys.executable, str(ROOT / "scripts" / "baseline_segment_classify.py"),
                "--data", str(root), "--split", str(split_path),
                "--out", str(Path(tmp) / "seg_cls"), "--epochs", "1", "--bs", "8",
            ])
            self.assertTrue((Path(tmp) / "seg_cls" / "test_results.csv").exists())

            # Verify seg_cls integrates into compare_models.py and --test_frac works in make_split.py
            frac_split = Path(tmp) / "split_frac.json"
            subprocess.check_call([
                sys.executable, str(ROOT / "scripts" / "make_split.py"),
                "--data", str(root), "--metadata", str(meta_path),
                "--out", str(frac_split), "--test_frac", "0.3", "--val_frac", "0.2",
                "--min_boxes", "10", "--max_model_frac", "0.0",
            ])
            sp_frac = json.loads(frac_split.read_text(encoding="utf-8"))
            self.assertEqual(len(sp_frac["test"]), 2)
            self.assertEqual(len(sp_frac["val"]), 2)

            subprocess.check_call([
                sys.executable, str(ROOT / "scripts" / "compare_models.py"),
                "--data", str(root), "--split", str(split_path),
                "--model", f"NoSE=proposed_no_se:{run_dir / 'seed_0' / 'best.pt'}",
                "--model", f"SegCls=seg_cls:{Path(tmp) / 'seg_cls' / 'best.pt'}",
                "--boot", "20", "--out", str(Path(tmp) / "results_with_segcls.csv"),
            ])
            self.assertTrue((Path(tmp) / "results_with_segcls.csv").exists())


if __name__ == "__main__":
    unittest.main()
