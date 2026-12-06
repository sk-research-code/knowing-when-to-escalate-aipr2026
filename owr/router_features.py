"""Image-level router features from the cached specialist output (spec 10.2, 10.3, 11-A)."""

from __future__ import annotations

import numpy as np

from owr import specialist_cache as S

DET_THRESHOLDS = (0.3, 0.5)
UNEXPLAINED_THRESHOLDS = (0.3, 0.5)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x.astype(np.float64)))


def confidence_features(scores: np.ndarray) -> dict[str, np.ndarray]:
    """10.2 candidates. ``scores``: (N, Q, C) sigmoid scores."""
    n = len(scores)
    flat = scores.reshape(n, -1)
    qmax = scores.max(2)  # (N, Q) per-query best class score
    srt = np.sort(scores, 2)
    gap = srt[:, :, -1] - srt[:, :, -2]  # per-query top-1 minus top-2 class
    top = np.sort(flat, 1)[:, ::-1]
    f = {
        "max_conf": top[:, 0],
        "mean_top5": top[:, :5].mean(1),
        "mean_top10": top[:, :10].mean(1),
        "mean_top30": top[:, :30].mean(1),
        "min_conf_det": np.where((qmax >= 0.5).any(1), np.where(qmax >= 0.5, qmax, np.inf).min(1), 0.0),
        "mean_conf_det": np.where((qmax >= 0.5).any(1), (qmax * (qmax >= 0.5)).sum(1) / np.maximum(1, (qmax >= 0.5).sum(1)), 0.0),
    }
    live = qmax >= 0.3
    f["margin_mean"] = np.where(live.any(1), (gap * live).sum(1) / np.maximum(1, live.sum(1)), 1.0)
    f["margin_min"] = np.where(live.any(1), np.where(live, gap, np.inf).min(1), 1.0)
    return f


def count_features(scores: np.ndarray) -> dict[str, np.ndarray]:
    """10.3 fewest-detections-first."""
    qmax = scores.max(2)
    return {f"n_det_{t}": (qmax >= t).sum(1).astype(float) for t in DET_THRESHOLDS}


def unexplained_area(boxes_xyxy: np.ndarray, scores: np.ndarray, size_hw: np.ndarray, thr: float,
                     grid: int = 64) -> np.ndarray:
    """10.3: fraction of image area NOT covered by any specialist detection with max score >= thr.
    Rasterised on a grid x grid mask in normalised coordinates (exact to 1/grid)."""
    qmax = scores.max(2)
    out = np.empty(len(scores))
    centres = (np.arange(grid) + 0.5) / grid
    for i in range(len(scores)):
        h, w = size_hw[i]
        keep = qmax[i] >= thr
        if not keep.any():
            out[i] = 1.0
            continue
        b = boxes_xyxy[i][keep] / np.array([w, h, w, h])
        inx = (centres[None, :] >= b[:, 0:1]) & (centres[None, :] <= b[:, 2:3])  # (K, grid) x-cover
        iny = (centres[None, :] >= b[:, 1:2]) & (centres[None, :] <= b[:, 3:4])  # (K, grid) y-cover
        covered = (iny[:, :, None] & inx[:, None, :]).any(0)
        out[i] = 1.0 - covered.mean()
    return out


def final_output_features(partition: str, *, unseal: bool = False) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """All Phase 6 specialist-side features for one partition. Returns (image_id, features)."""
    d = S.load_partition(partition, unseal=unseal, keys=("image_id", "size_hw", "final_logits", "final_boxes"))
    scores = _sigmoid(d["final_logits"])
    f = {**confidence_features(scores), **count_features(scores)}
    for t in UNEXPLAINED_THRESHOLDS:
        f[f"unexplained_{t}"] = unexplained_area(d["final_boxes"], scores, d["size_hw"], t)
    return d["image_id"], f


def matrix(features: dict[str, np.ndarray], names) -> np.ndarray:
    return np.column_stack([features[k] for k in names]).astype(np.float64)
