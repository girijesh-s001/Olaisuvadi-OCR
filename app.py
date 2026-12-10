#!/usr/bin/env python3
"""
Local web UI for testing the OCR models on your own images.

    python app.py            -> opens http://127.0.0.1:7860 in your browser

Optionally upload the image's ground-truth annotation JSON to score the prediction.
"""
import os

# Anaconda on Windows ships two OpenMP runtimes (torch + numpy/MKL); without this torch aborts on import.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
import tempfile
import time
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch

from palmocr.export import to_pagexml
from palmocr.inference import load_checkpoint, predict
from palmocr.metrics import load_ground_truth, match_boxes, score_image
from palmocr.text import group_lines, to_unicode

ROOT = Path(__file__).resolve().parent
MODEL_CANDIDATES = {   # display name -> (arch, [preferred_val_selected_ckpt, legacy_ckpt])
    "Proposed (ResNet-SE + ASPP)": ("proposed", ["runs/proposed/best.pt", "checkpoints/GlyphNet_SE-ResNet34_ASPP_proposed_epoch70.pt"]),
    "Plain CNN U-Net": ("plain_cnn", ["runs/plain_cnn/best.pt", "checkpoints/PlainCNN_UNet_epoch45.pt"]),
    "ConvNeXt U-Net": ("convnext_unet", ["runs/convnext_unet/best.pt", "checkpoints/ConvNeXt_UNet_epoch90.pt"]),
    "ResNet + Transformer U-Net": ("hybrid_transformer", ["runs/hybrid_transformer/best.pt", "checkpoints/ResNet_Transformer_UNet_epoch30.pt"]),
}
MODELS = {
    name: (arch, next((c for c in paths if (ROOT / c).exists()), paths[0]))
    for name, (arch, paths) in MODEL_CANDIDATES.items()
}
NAMES = list(MODELS)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EVAL_COLORS = {"correct": "#2e9e44", "wrong glyph": "#f08c00", "missed": "#e03131", "false detection": "#7048e8"}
_cache = {}


def get_model(name):
    if name not in _cache:
        arch, ckpt = MODELS[name]
        model, vocab, _ = load_checkpoint(ROOT / ckpt, DEVICE, arch)
        _cache[name] = (model, vocab)
    return _cache[name]


def run_one(name, img_rgb, thr, class_aware=True):
    """Returns detections, vocab, reading-order lines, elapsed ms."""
    model, vocab = get_model(name)
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    det = predict(model, bgr, DEVICE, thr=thr, class_aware=class_aware)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    ms = 1000 * (time.perf_counter() - t0)
    return det, vocab, group_lines(det, vocab), ms


def box(b):
    return tuple(int(v) for v in b[:4])


def text_of(lines):
    return "\n".join(to_unicode(l) for l in lines)


def read_gt(gt_file, vocab, img):
    """Loads the ground truth and sanity-checks it against the uploaded image."""
    try:
        gb, gc, skipped = load_ground_truth(gt_file, vocab)
    except Exception as e:
        raise gr.Error(f"Could not read the ground-truth JSON: {e}")
    if len(gb) == 0:
        raise gr.Error("The ground-truth JSON has no usable annotations.")
    H, W = img.shape[:2]
    if gb[:, 2].max() > W * 1.05 or gb[:, 3].max() > H * 1.05:
        gr.Warning("Ground-truth boxes fall outside the image - is this the JSON for this image?")
    if skipped:
        gr.Warning(f"{skipped} ground-truth glyph(s) use labels the model was never trained on; they are not scored.")
    return gb, gc, skipped


def metrics_md(m, ngt, npred, skipped):
    s = (f"| Precision | Recall | **F1@0.5** | F1@0.75 | Det-F1@0.5 | **Glyph CER** | **Unicode CER** | Word Acc |\n"
         f"|---|---|---|---|---|---|---|---|\n"
         f"| {m['precision']:.3f} | {m['recall']:.3f} | **{m['f1_50']:.3f}** | {m['f1_75']:.3f} "
         f"| {m['det_f1_50']:.3f} | **{m['glyph_cer']:.3f}** | **{m['unicode_cer']:.3f}** | {m['word_acc']:.3f} |\n\n"
         f"{ngt} ground-truth glyphs · {npred} predicted. "
         "F1 needs the right box (IoU ≥ 0.5) *and* the right glyph; Detection F1 only needs the box.")
    return s + (f" {skipped} unseen-label glyphs skipped." if skipped else "")


def eval_view(img, det, vocab, gb, gc):
    """Colour-coded boxes + a list of every error."""
    gt_of, used = match_boxes(det, gb, gc, 0.5)
    anns, errors = [], []
    for i, j in enumerate(gt_of):
        p = vocab[int(det[i, 5])]
        if j < 0:
            anns.append((box(det[i]), "false detection"))
            errors.append(["false detection", p, "", round(float(det[i, 4]), 3), *box(det[i])])
        elif int(gc[j]) == int(det[i, 5]):
            anns.append((box(det[i]), "correct"))
        else:
            anns.append((box(det[i]), "wrong glyph"))
            errors.append(["wrong glyph", p, vocab[int(gc[j])], round(float(det[i, 4]), 3), *box(det[i])])
    for j in np.where(~used)[0]:
        anns.append((box(gb[j]), "missed"))
        errors.append(["missed", "", vocab[int(gc[j])], None, *box(gb[j])])
    counts = {k: sum(a[1] == k for a in anns) for k in EVAL_COLORS}
    legend = " · ".join(f"<span style='color:{c}'>■</span> {k}: **{counts[k]}**" for k, c in EVAL_COLORS.items())
    return (img, anns), legend, errors


def gt_text(gb, gc, vocab):
    gdet = np.concatenate([gb, np.ones((len(gb), 1)), gc[:, None]], 1)
    return text_of(group_lines(gdet, vocab))


# ----------------------------------------------------------------------------- tab 1: single model
def recognise(img, name, thr, class_aware, gt_file):
    if img is None:
        raise gr.Error("Upload an image first.")
    det, vocab, lines, ms = run_one(name, img, thr, class_aware=class_aware)

    scores = det[:, 4] if len(det) else np.zeros(0)
    stats = (f"**{len(det)}** glyphs · **{len(lines)}** lines · {ms:.0f} ms on {DEVICE.type.upper()}"
             + (f" · mean confidence {scores.mean():.2f}" if len(det) else ""))
    rows = [[i + 1, vocab[int(d[5])], round(float(d[4]), 3), *box(d)]
            for i, d in enumerate(det[np.argsort(-det[:, 4])] if len(det) else [])]

    out = Path(tempfile.mkdtemp(prefix="palmocr_"))
    H, W = img.shape[:2]
    (out / "prediction.txt").write_text(text_of(lines), encoding="utf-8")
    (out / "prediction.pagexml.xml").write_text(to_pagexml("leaf.jpg", W, H, det, vocab), encoding="utf-8")
    json.dump([{"bbox": [float(v) for v in d[:4]], "score": float(d[4]), "label": vocab[int(d[5])]} for d in det],
              open(out / "prediction.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    vis = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    for d in det:
        cv2.rectangle(vis, box(d)[:2], box(d)[2:], (0, 0, 255), 1)
    cv2.imwrite(str(out / "prediction_boxes.jpg"), vis)
    files = [str(out / f) for f in ("prediction.txt", "prediction.json", "prediction.pagexml.xml", "prediction_boxes.jpg")]

    base = [(img, [(box(d), vocab[int(d[5])]) for d in det]), text_of(lines), stats, rows]
    if not gt_file:
        return [*base, files, gr.Column(visible=False), None, "", "", None, ""]

    gb, gc, skipped = read_gt(gt_file, vocab, img)
    m = score_image(det, gb, gc, vocab)
    ev_img, legend, errors = eval_view(img, det, vocab, gb, gc)
    json.dump({"model": name, "threshold": thr, "class_aware_nms": class_aware, **m}, open(out / "scores.json", "w"), indent=1)
    files.append(str(out / "scores.json"))
    return [*base, files, gr.Column(visible=True), ev_img, legend, metrics_md(m, len(gb), len(det), skipped),
            errors, gt_text(gb, gc, vocab)]


# ----------------------------------------------------------------------------- tab 2: compare all
def compare(img, thr, class_aware, gt_file):
    if img is None:
        raise gr.Error("Upload an image first.")
    outs, table, gt = [], [], None
    for name in NAMES:
        det, vocab, lines, ms = run_one(name, img, thr, class_aware=class_aware)
        row = [name, len(det), len(lines), round(float(det[:, 4].mean()), 3) if len(det) else 0.0, round(ms)]
        if gt_file:
            gt = gt or read_gt(gt_file, vocab, img)
            m = score_image(det, gt[0], gt[1], vocab)
            row += [round(m["f1_50"], 4), round(m["det_f1_50"], 4), round(m["glyph_cer"], 4), round(m["unicode_cer"], 4)]
            outs += [eval_view(img, det, vocab, gt[0], gt[1])[0], text_of(lines)]
        else:
            row += [None, None, None, None]
            outs += [(img, [(box(d), vocab[int(d[5])]) for d in det]), text_of(lines)]
        table.append(row)
    return [*outs, table]


# ----------------------------------------------------------------------------- layout
THR_INFO = "Lower = finds more glyphs (and more false ones). Higher = only confident glyphs."
GT_INFO = "Optional: the annotation .json for this image, to score the prediction."

with gr.Blocks(title="Thirukkural Palm-Leaf OCR") as demo:
    gr.Markdown("# Thirukkural Tamil Palm-Leaf OCR\nUpload a palm-leaf image, pick a model, and press **Recognise**. "
                "Hover a box to see which glyph it was read as. "
                "Add the image's ground-truth JSON to see how accurate the prediction is.")

    with gr.Tab("Recognise"):
        with gr.Row():
            with gr.Column(scale=1):
                img_in = gr.Image(label="Palm-leaf image", type="numpy", sources=["upload", "clipboard"])
                gt_in = gr.File(label="Ground-truth JSON (optional)", file_types=[".json"], type="filepath")
                gr.Markdown(f"<small>{GT_INFO}</small>")
                model_dd = gr.Dropdown(NAMES, value=NAMES[0], label="Model")
                thr = gr.Slider(0.05, 0.9, value=0.3, step=0.05, label="Confidence threshold", info=THR_INFO)
                ca_nms = gr.Checkbox(value=True, label="Class-aware NMS (preserve overlapping vowel+consonant)")
                run_btn = gr.Button("Recognise", variant="primary")
                stats = gr.Markdown()
            with gr.Column(scale=2):
                ann = gr.AnnotatedImage(label="Detected glyphs", height=420)
                txt = gr.Textbox(label="Recognised text (one line per leaf line)", lines=8, buttons=["copy"])

        with gr.Column(visible=False) as eval_col:
            gr.Markdown("## Accuracy against ground truth")
            eval_md = gr.Markdown()
            with gr.Row():
                with gr.Column(scale=2):
                    eval_img = gr.AnnotatedImage(label="Correct / wrong / missed / false", height=420,
                                                 color_map=EVAL_COLORS)
                    eval_legend = gr.Markdown()
                with gr.Column(scale=1):
                    gt_txt = gr.Textbox(label="Ground-truth text", lines=8, buttons=["copy"])
            with gr.Accordion("All errors", open=False):
                err_table = gr.Dataframe(headers=["type", "predicted", "true", "score", "x1", "y1", "x2", "y2"],
                                         interactive=False, max_height=360)

        with gr.Accordion("All detections", open=False):
            table = gr.Dataframe(headers=["#", "glyph", "score", "x1", "y1", "x2", "y2"],
                                 interactive=False, max_height=360)
        files = gr.File(label="Download results (TXT, JSON, PAGE-XML, image)", file_count="multiple")

        run_btn.click(recognise, [img_in, model_dd, thr, ca_nms, gt_in],
                      [ann, txt, stats, table, files, eval_col, eval_img, eval_legend, eval_md, err_table, gt_txt])

    with gr.Tab("Compare models"):
        with gr.Row():
            cmp_img = gr.Image(label="Palm-leaf image", type="numpy", sources=["upload", "clipboard"], scale=2)
            with gr.Column(scale=1):
                cmp_gt = gr.File(label="Ground-truth JSON (optional)", file_types=[".json"], type="filepath")
                cmp_thr = gr.Slider(0.05, 0.9, value=0.3, step=0.05, label="Confidence threshold", info=THR_INFO)
                cmp_ca = gr.Checkbox(value=True, label="Class-aware NMS")
                cmp_btn = gr.Button("Run all 4 models", variant="primary")
        cmp_table = gr.Dataframe(headers=["model", "glyphs", "lines", "mean score", "ms",
                                          "F1@0.5", "Det-F1@0.5", "glyph CER", "Unicode CER"], interactive=False)
        gr.Markdown("<small>With ground truth, boxes are coloured: "
                    + " · ".join(f"<span style='color:{c}'>■</span> {k}" for k, c in EVAL_COLORS.items())
                    + "</small>")
        cmp_outputs = []
        for row in (NAMES[:2], NAMES[2:]):
            with gr.Row():
                for name in row:
                    with gr.Column():
                        cmp_outputs.append(gr.AnnotatedImage(label=name, height=300, color_map=EVAL_COLORS))
                        cmp_outputs.append(gr.Textbox(label=f"{name} - text", lines=5))
        cmp_btn.click(compare, [cmp_img, cmp_thr, cmp_ca, cmp_gt], [*cmp_outputs, cmp_table])

    gr.Markdown(f"Running on **{DEVICE.type.upper()}**"
                + (f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else ""))


if __name__ == "__main__":
    demo.launch(inbrowser=True)
