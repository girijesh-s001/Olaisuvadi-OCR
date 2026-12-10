"""Matching, detection/OCR metrics, rare-class support, and scribal confusion analysis."""
import json
from collections import defaultdict

import cv2
import numpy as np
import torch

from .config import CONF_THR, RARE_THRESHOLD
from .inference import predict
from .text import edit_distance, group_lines, line_ids, normalize_orthography, to_unicode, word_accuracy


def iou_one(a, B):
    x1, y1 = np.maximum(a[0], B[:, 0]), np.maximum(a[1], B[:, 1])
    x2, y2 = np.minimum(a[2], B[:, 2]), np.minimum(a[3], B[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) - inter + 1e-9)


def xywh_to_xyxy(anns):
    g = np.array([a[0] for a in anns], np.float32).reshape(-1, 4)
    return np.stack([g[:, 0], g[:, 1], g[:, 0] + g[:, 2], g[:, 1] + g[:, 3]], 1)


def f1(tp, npred, ngt):
    p, r = tp / max(npred, 1), tp / max(ngt, 1)
    return 2 * p * r / max(p + r, 1e-9)


def match_boxes(pred, gb, gc, thr):
    """Greedy highest-score-first matching of predictions (N x 6) to ground truth boxes gb / classes gc.
    Returns (gt_index_per_pred, gt_used): gt_index is -1 for a false detection."""
    gt_of = np.full(len(pred), -1)
    used = np.zeros(len(gb), bool)
    for i in (np.argsort(-pred[:, 4]) if len(pred) else []):
        ious = iou_one(pred[i, :4], gb) if len(gb) else np.zeros(0)
        if len(ious):
            ious[used] = 0
        j = int(ious.argmax()) if len(ious) else -1
        if j >= 0 and ious[j] >= thr:
            used[j] = True
            gt_of[i] = j
    return gt_of, used


def match(pred, gb, gc, thr):
    """Per-image counts: (class-aware TP, class-agnostic TP, per-class TP / FP / FN dicts)."""
    gt_of, used = match_boxes(pred, gb, gc, thr)
    tp_cls = tp_det = 0
    cls_tp, cls_fp, cls_fn = defaultdict(int), defaultdict(int), defaultdict(int)
    for i, j in enumerate(gt_of):
        pc = int(pred[i, 5])
        if j >= 0:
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


def load_ground_truth(json_path, vocab):
    """Reads an annotation json. Returns (gt_boxes_xyxy, gt_classes, n_skipped)."""
    d = json.load(open(json_path, encoding="utf-8"))
    if not isinstance(d, dict) or "annotations" not in d:
        raise ValueError("not an annotation file: expected {\"annotations\": [{\"bbox\": [x, y, w, h], \"label\": ...}]}")
    c2i = {c: i for i, c in enumerate(vocab)}
    anns = [(a["bbox"], str(a["label"])) for a in d["annotations"]]
    known = [a for a in anns if a[1] in c2i]
    return xywh_to_xyxy(known), np.array([c2i[a[1]] for a in known], int), len(anns) - len(known)


def line_grouping_error(pred, gb, gc, vocab):
    """Measure line-grouping mismatch rate between matched predictions and ground-truth boxes."""
    if len(pred) == 0 or len(gb) == 0:
        return 1.0 if len(gb) > 0 else 0.0
    gdet = np.concatenate([gb, np.ones((len(gb), 1)), gc[:, None]], 1)
    gt_lids = line_ids(gdet, vocab)
    pr_lids = line_ids(pred, vocab)
    gt_of, _ = match_boxes(pred, gb, gc, 0.5)
    matched = [(i, j) for i, j in enumerate(gt_of) if j >= 0]
    if len(matched) < 2:
        return 0.0
    # Pairwise same-line agreement over adjacent GT glyphs
    matched.sort(key=lambda pair: (gt_lids[pair[1]], gb[pair[1], 0]))
    disagree = sum(
        (gt_lids[j1] == gt_lids[j2]) != (pr_lids[i1] == pr_lids[i2])
        for (i1, j1), (i2, j2) in zip(matched[:-1], matched[1:])
    )
    return disagree / max(len(matched) - 1, 1)


def score_image(pred, gb, gc, vocab, gt_text=None):
    """Single-image detection, glyph-sequence, Unicode, word, and line-grouping metrics."""
    tp50, det50, *_ = match(pred, gb, gc, 0.5)
    tp75, *_ = match(pred, gb, gc, 0.75)
    gdet = np.concatenate([gb, np.ones((len(gb), 1)), gc[:, None]], 1)
    ref_lines = group_lines(gdet, vocab)
    hyp_lines = group_lines(pred, vocab)
    ref_tok = [t for l in ref_lines for t in l]
    hyp_tok = [t for l in hyp_lines for t in l]
    ref_uni = gt_text if gt_text is not None else "\n".join(to_unicode(l) for l in ref_lines)
    hyp_uni = "\n".join(to_unicode(l) for l in hyp_lines)
    ref_norm = normalize_orthography(ref_uni)
    hyp_norm = normalize_orthography(hyp_uni)
    npred, ngt = len(pred), len(gb)
    return dict(
        precision=tp50 / max(npred, 1),
        recall=tp50 / max(ngt, 1),
        f1_50=f1(tp50, npred, ngt),
        f1_75=f1(tp75, npred, ngt),
        det_f1_50=f1(det50, npred, ngt),
        glyph_cer=edit_distance(ref_tok, hyp_tok) / max(len(ref_tok), 1),
        unicode_cer=edit_distance(list(ref_uni), list(hyp_uni)) / max(len(ref_uni), 1),
        unicode_cer_norm=edit_distance(list(ref_norm), list(hyp_norm)) / max(len(ref_norm), 1),
        word_acc=word_accuracy(ref_uni, hyp_uni),
        line_err=line_grouping_error(pred, gb, gc, vocab),
    )


def class_support_report(agg_tp, agg_fp, agg_fn, vocab, rare_thr=RARE_THRESHOLD):
    """Compute per-class counts and separate frequent vs rare (< rare_thr GT glyphs) vs zero-support classes."""
    rows = []
    for c, label in enumerate(vocab):
        tp, fp, fn = agg_tp.get(c, 0), agg_fp.get(c, 0), agg_fn.get(c, 0)
        gt = tp + fn
        pr = tp + fp
        rec = tp / gt if gt > 0 else float("nan")
        cf1 = f1(tp, pr, gt) if gt > 0 else float("nan")
        rows.append(dict(class_id=c, label=label, gt_count=gt, pred_count=pr,
                         tp=tp, fp=fp, fn=fn, recall=rec, f1=cf1))
    present = [r for r in rows if r["gt_count"] > 0]
    rare = [r for r in present if r["gt_count"] < rare_thr]
    freq = [r for r in present if r["gt_count"] >= rare_thr]
    zero = [r for r in rows if r["gt_count"] == 0]
    summary = dict(
        macro_f1=float(np.mean([r["f1"] for r in present])) if present else 0.0,
        rare_f1=float(np.mean([r["f1"] for r in rare])) if rare else float("nan"),
        rare_recall=float(np.mean([r["recall"] for r in rare])) if rare else float("nan"),
        freq_f1=float(np.mean([r["f1"] for r in freq])) if freq else float("nan"),
        freq_recall=float(np.mean([r["recall"] for r in freq])) if freq else float("nan"),
        n_present_classes=len(present),
        n_rare_classes=len(rare),
        n_zero_test_classes=len(zero),
    )
    return summary, rows


def collect_confusions(pred, gb, gc, vocab, counts):
    """Update {(gt_label, pred_label): count} for IoU >= 0.5 misclassifications."""
    gt_of, _ = match_boxes(pred, gb, gc, 0.5)
    for i, j in enumerate(gt_of):
        if j >= 0 and int(gc[j]) != int(pred[i, 5]):
            counts[(vocab[int(gc[j])], vocab[int(pred[i, 5])])] += 1


def confusion_summary(counts, top_k=20):
    """Return top confused glyph pairs annotated with whether they collapse under pulli/e-o normalization."""
    rows = []
    for (gt_l, pr_l), cnt in sorted(counts.items(), key=lambda kv: -kv[1])[:top_k]:
        is_scribal = normalize_orthography(gt_l) == normalize_orthography(pr_l)
        rows.append(dict(gt_label=gt_l, pred_label=pr_l, count=cnt, pulli_or_eo_only=is_scribal))
    return rows


@torch.no_grad()
def evaluate(model, samples, vocab, c2i, device, thr=CONF_THR, class_aware=True):
    model.eval()
    tp = npred = ngt = 0
    errs = toks = uerrs = utoks = 0
    for path, anns in samples:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        pred = predict(model, img, device, thr=thr, class_aware=class_aware)
        known = [a for a in anns if a[1] in c2i]
        if not known:
            npred += len(pred)
            continue
        gb = xywh_to_xyxy(known)
        gc = np.array([c2i[a[1]] for a in known])
        tp_cls, *_ = match(pred, gb, gc, 0.5)
        tp += tp_cls
        npred += len(pred); ngt += len(gb)
        gdet = np.concatenate([gb, np.ones((len(gb), 1)), gc[:, None]], 1)
        ref_lines = group_lines(gdet, vocab)
        hyp_lines = group_lines(pred, vocab)
        ref = [t for l in ref_lines for t in l]
        hyp = [t for l in hyp_lines for t in l]
        errs += edit_distance(ref, hyp); toks += len(ref)
        ref_u = "\n".join(to_unicode(l) for l in ref_lines)
        hyp_u = "\n".join(to_unicode(l) for l in hyp_lines)
        uerrs += edit_distance(list(ref_u), list(hyp_u)); utoks += len(ref_u)
    prec, rec = tp / max(npred, 1), tp / max(ngt, 1)
    return dict(
        precision=prec,
        recall=rec,
        f1=2 * prec * rec / max(prec + rec, 1e-9),
        glyph_cer=errs / max(toks, 1),
        unicode_cer=uerrs / max(utoks, 1),
    )
