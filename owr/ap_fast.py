"""Fast, weighted AP50 for novel classes, for bootstrapping (statistics protocol 2, 8)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from owr.gd_cache import official_top_pairs
from owr.utility import IGNORED, TP, ImageGT, match_image

MAX_DETS = 100
REC_THRS = np.linspace(0.0, 1.0, 101)


@dataclass
class ClassDets:
    """All detections of one class over a partition, sorted by descending score."""

    image_row: np.ndarray  # (D,) row index of the image
    tp: np.ndarray  # (D,) bool
    counted: np.ndarray  # (D,) bool, False for crowd-ignored detections
    n_gt: np.ndarray  # (n_images,) non-crowd GT instances of this class per image


def prepare(cache: dict, gts: dict[int, ImageGT], class_idx, k: int = 300) -> list[ClassDets]:
    """Per-detection outcomes for each class in ``class_idx`` (eval-space indices).

    Detections: the official top-``k`` (query, class) pairs per image over all classes
    (GroundingDINO COCO eval), keeping those in ``class_idx``."""
    class_idx = list(class_idx)
    cls_set = set(class_idx)
    n_img = len(cache["image_id"])
    per = {c: ([], [], [], [], np.zeros(n_img, np.int32)) for c in class_idx}  # rows, scores, tp, counted, n_gt
    for r, img in enumerate(cache["image_id"]):
        g = gts[int(img)]
        for c in class_idx:
            per[c][4][r] = int(((g.classes == c) & ~g.crowd).sum())
        s, lab, b = official_top_pairs(cache["scores"][r], cache["boxes"][r], k)
        keep = np.isin(lab, list(cls_set))
        s, lab, b = s[keep], lab[keep], b[keep]
        for c in np.unique(lab):
            m = np.flatnonzero(lab == c)
            m = m[np.argsort(-s[m], kind="mergesort")][:MAX_DETS]
            out = match_image(b[m], lab[m], s[m], g)
            rows, sc, tp, cnt, _ = per[int(c)]
            rows.append(np.full(len(m), r, np.int32))
            sc.append(s[m])
            tp.append(out == TP)
            cnt.append(out != IGNORED)
    result = []
    for c in class_idx:
        rows, sc, tp, cnt, n_gt = per[c]
        if rows:
            rows, sc, tp, cnt = map(np.concatenate, (rows, sc, tp, cnt))
            o = np.argsort(-sc, kind="mergesort")
            rows, tp, cnt = rows[o], tp[o], cnt[o]
        else:
            rows, tp, cnt = np.zeros(0, np.int32), np.zeros(0, bool), np.zeros(0, bool)
        result.append(ClassDets(rows, tp, cnt, n_gt))
    return result


def class_ap50(cd: ClassDets, weight: np.ndarray, escalated: np.ndarray) -> float:
    """AP50 of one class. ``weight``: (n_images,) bootstrap multiplicity (1 = full sample).
    ``escalated``: (n_images,) bool. Returns nan if the class has no GT in the sample."""
    npos = float((weight * cd.n_gt).sum())
    if npos == 0:
        return float("nan")
    w = (weight * escalated)[cd.image_row] * cd.counted
    tps = np.cumsum(w * cd.tp)
    fps = np.cumsum(w * ~cd.tp)
    live = w > 0
    if not live.any():
        return 0.0
    tps, fps = tps[live], fps[live]
    rc = tps / npos
    pr = tps / np.maximum(tps + fps, np.finfo(float).eps)
    pr = np.maximum.accumulate(pr[::-1])[::-1]
    idx = np.searchsorted(rc, REC_THRS, side="left")
    q = np.where(idx < len(pr), pr[np.minimum(idx, len(pr) - 1)], 0.0)
    return float(q.mean())


def ap50(dets: list[ClassDets], weight: np.ndarray, escalated: np.ndarray) -> float:
    """Mean AP50 over classes with GT in the (re)sample."""
    v = np.array([class_ap50(cd, weight, escalated) for cd in dets])
    return float(np.nanmean(v))
