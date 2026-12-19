"""Heatmap decoding, full-image prediction and checkpoint loading."""
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.ops import batched_nms, nms

from .config import BASE_SCALE, CONF_THR, CROSS_CLASS_NMS_IOU, NMS_IOU, STRIDE, TOP_K
from .data import normalize
from .models import build_model


@torch.no_grad()
def decode(hm_logits, reg, thr=CONF_THR, K=TOP_K, nms_iou=NMS_IOU,
           class_aware=True, cross_class_iou=CROSS_CLASS_NMS_IOU, stride=STRIDE):
    """Decode heatmap peaks + regression maps into [x1, y1, x2, y2, score, cls] arrays.

    Uses class-aware NMS by default so distinct overlapping glyphs (e.g. a vowel sign
    touching or overlapping a consonant) are preserved; optional `cross_class_iou` only
    removes near-identical duplicate predictions.
    """
    hm = hm_logits.float().sigmoid()
    hm = hm * (F.max_pool2d(hm, 3, 1, 1) == hm).float()
    B, C, H, W = hm.shape
    sc, idx = hm.view(B, -1).topk(min(K, C * H * W))
    cls, pix = idx // (H * W), idx % (H * W)
    ys, xs = (pix // W).float(), (pix % W).float()
    r = reg.float().view(B, 4, -1).gather(2, pix[:, None].expand(-1, 4, -1))
    cx, cy = (xs + r[:, 2]) * stride, (ys + r[:, 3]) * stride
    w, h = r[:, 0].clamp(min=1) * stride, r[:, 1].clamp(min=1) * stride
    boxes = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)
    res = []
    for b in range(B):
        k = sc[b] > thr
        bx, s, c = boxes[b][k], sc[b][k], cls[b][k]
        if len(bx):
            if class_aware:
                keep = batched_nms(bx, s, c, nms_iou)
                bx, s, c = bx[keep], s[keep], c[keep]
                if cross_class_iou is not None and len(bx) > 1:
                    keep2 = nms(bx, s, cross_class_iou)
                    bx, s, c = bx[keep2], s[keep2], c[keep2]
            else:
                keep = nms(bx, s, nms_iou)
                bx, s, c = bx[keep], s[keep], c[keep]
        res.append(torch.cat([bx, s[:, None], c[:, None].float()], 1).cpu().numpy())
    return res


@torch.no_grad()
def predict(model, img_bgr, device, thr=CONF_THR, class_aware=True, nms_iou=NMS_IOU,
            cross_class_iou=CROSS_CLASS_NMS_IOU, scale=BASE_SCALE):
    """Full-image inference. Returns N x 6 [x1, y1, x2, y2, score, cls] in ORIGINAL pixel coords."""
    if getattr(model, "is_detector", False):
        return model.predict_bgr(img_bgr, device, thr=thr, class_aware=class_aware, nms_iou=nms_iou)

    im = cv2.resize(img_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = im.shape[:2]
    ph, pw = (32 - h % 32) % 32, (32 - w % 32) % 32
    im = cv2.copyMakeBorder(im, 0, ph, 0, pw, cv2.BORDER_REPLICATE)
    x = normalize(im)[None].to(device)
    with torch.autocast(device.type, enabled=device.type == "cuda"):
        out = model(x)
    stride = getattr(model, "out_stride", STRIDE)
    d = decode(out[0], out[1], thr=thr, nms_iou=nms_iou,
               class_aware=class_aware, cross_class_iou=cross_class_iou, stride=stride)[0]
    if len(d):
        d[:, :4] /= scale
    return d


def load_faster_rcnn_checkpoint(ck, device):
    """Load a torchvision Faster R-CNN checkpoint saved by scripts/train_faster_rcnn.py."""
    from torchvision.models.detection import fasterrcnn_resnet50_fpn

    vocab = ck["vocab"]
    net = fasterrcnn_resnet50_fpn(
        weights=None, weights_backbone=None, num_classes=len(vocab) + 1,
        min_size=400, max_size=3200, box_detections_per_img=1000,
    )
    net.load_state_dict(ck["model"])
    net.to(device).eval()

    class _Wrapper:
        is_detector = True

        def parameters(self):
            return net.parameters()

        def eval(self):
            net.eval()
            return self

        @torch.no_grad()
        def predict_bgr(self, img_bgr, dev, thr=CONF_THR, class_aware=True, nms_iou=NMS_IOU):
            rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            t = torch.from_numpy(rgb.transpose(2, 0, 1)).to(dev)
            out = net([t])[0]
            keep = out["scores"] > thr
            bx = out["boxes"][keep]
            sc = out["scores"][keep]
            lb = out["labels"][keep] - 1  # undo background offset
            if len(bx) and not class_aware:
                k2 = nms(bx, sc, nms_iou)
                bx, sc, lb = bx[k2], sc[k2], lb[k2]
            if not len(bx):
                return np.zeros((0, 6), np.float32)
            return torch.cat([bx, sc[:, None], lb[:, None].float()], 1).cpu().numpy()

    return _Wrapper(), vocab, ck


def load_seg_cls_checkpoint(ck, device):
    """Load a segment-then-classify checkpoint saved by scripts/baseline_segment_classify.py."""
    from scripts.baseline_segment_classify import PatchClassifier, predict_seg_cls

    vocab = ck["vocab"]
    clf = PatchClassifier(len(vocab)).to(device).eval()
    clf.load_state_dict(ck["model"])

    class _Wrapper:
        is_detector = True

        def parameters(self):
            return clf.parameters()

        def eval(self):
            clf.eval()
            return self

        @torch.no_grad()
        def predict_bgr(self, img_bgr, dev, thr=CONF_THR, class_aware=True, nms_iou=NMS_IOU):
            det = predict_seg_cls(clf, img_bgr, dev)
            return det[det[:, 4] > thr] if len(det) else det

    return _Wrapper(), vocab, ck


def load_checkpoint(path, device, arch=None):
    """Returns (model, vocab, ckpt). `arch` is required for older checkpoints that don't store it."""
    ck = torch.load(path, map_location=device, weights_only=False)
    arch = arch or ck.get("arch")
    if arch is None:
        raise ValueError(f"{path} has no 'arch' key - pass the architecture name explicitly")
    if arch == "faster_rcnn":
        return load_faster_rcnn_checkpoint(ck, device)
    if arch == "seg_cls":
        return load_seg_cls_checkpoint(ck, device)
    vocab = ck["vocab"]
    model = build_model(arch, len(vocab)).to(device).eval()
    model.load_state_dict(ck["model"])
    return model, vocab, ck
