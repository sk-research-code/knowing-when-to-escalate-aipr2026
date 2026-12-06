"""Per-image escalation utility (spec 8.1-8.3) from cached Grounding DINO output."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

IOU_THR = 0.5
TP, FP, IGNORED = 1, 0, -1


@dataclass
class ImageGT:
    """Novel-class ground truth for one image. Boxes are xyxy pixels."""

    boxes: np.ndarray  # (G, 4)
    classes: np.ndarray  # (G,) eval-space class index
    crowd: np.ndarray  # (G,) bool

    @property
    def n_novel(self) -> int:
        return int((~self.crowd).sum())


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(A, 4) x (B, 4) xyxy -> (A, B) IoU."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return inter / (area_a[:, None] + area_b[None, :] - inter)


def crowd_overlap(dets: np.ndarray, crowd: np.ndarray) -> np.ndarray:
    """COCO's iscrowd IoU: intersection / detection area. (D, 4) x (C, 4) -> (D, C)."""
    if len(dets) == 0 or len(crowd) == 0:
        return np.zeros((len(dets), len(crowd)))
    lt = np.maximum(dets[:, None, :2], crowd[None, :, :2])
    rb = np.minimum(dets[:, None, 2:], crowd[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    return inter / np.prod(dets[:, 2:] - dets[:, :2], axis=1)[:, None]


def match_image(det_boxes, det_classes, det_scores, gt: ImageGT) -> np.ndarray:
    """Outcome per detection (TP / FP / IGNORED), in the input order."""
    out = np.full(len(det_scores), FP, dtype=np.int8)
    for c in np.unique(det_classes):
        d_idx = np.flatnonzero(det_classes == c)
        d_idx = d_idx[np.argsort(-det_scores[d_idx], kind="stable")]
        g_cls = gt.classes == c
        real = gt.boxes[g_cls & ~gt.crowd]
        crowd = gt.boxes[g_cls & gt.crowd]
        ious = iou_matrix(det_boxes[d_idx], real)
        c_ov = crowd_overlap(det_boxes[d_idx], crowd)
        taken = np.zeros(len(real), bool)
        for row, d in enumerate(d_idx):
            cand = np.where(taken, -1.0, ious[row]) if len(real) else np.array([])
            if len(cand) and cand.max() >= IOU_THR:
                taken[int(cand.argmax())] = True
                out[d] = TP
            elif len(crowd) and c_ov[row].max() >= IOU_THR:
                out[d] = IGNORED
    return out


def novel_detections(boxes, scores, novel_idx, tau_min):
    """Flatten cached (Q, 65) scores to (query, novel class) pairs with score >= tau_min.

    Returns (boxes (D, 4), classes (D,) eval index, scores (D,))."""
    s = scores[:, novel_idx]  # (Q, 17)
    q, j = np.nonzero(s >= tau_min)
    return boxes[q], np.asarray(novel_idx)[j], s[q, j]


def delta(tp, fp, n_novel, lam_fp: float = 1.0, lam_fn: float = 1.0):
    """Spec 8.2: Delta = (TP (1 + lam_fn) - lam_fp FP) / max(1, N). Vectorised."""
    return (np.asarray(tp) * (1 + lam_fn) - lam_fp * np.asarray(fp)) / np.maximum(1, n_novel)
