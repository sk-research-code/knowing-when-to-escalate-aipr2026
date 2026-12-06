"""Tests for owr/router_features.py on hand-built inputs."""

from __future__ import annotations

import numpy as np

from owr import router_features as F


def _scores(rows):
    """rows: per image, list of per-query class-score lists. Pads queries/classes with 0."""
    q = max(len(r) for r in rows)
    c = max(len(x) for r in rows for x in r)
    s = np.zeros((len(rows), q, c))
    for i, r in enumerate(rows):
        for j, x in enumerate(r):
            s[i, j, :len(x)] = x
    return s


def test_confidence_and_counts():
    s = _scores([[[0.9, 0.1], [0.6, 0.55], [0.2, 0.1]],   # two detections >= 0.5
                 [[0.4, 0.3], [0.1, 0.0], [0.0, 0.0]]])   # none >= 0.5, one >= 0.3
    f = F.confidence_features(s)
    np.testing.assert_allclose(f["max_conf"], [0.9, 0.4])
    np.testing.assert_allclose(f["min_conf_det"], [0.6, 0.0])
    np.testing.assert_allclose(f["mean_conf_det"], [0.75, 0.0])
    np.testing.assert_allclose(f["margin_mean"], [(0.8 + 0.05) / 2, 0.1])
    c = F.count_features(s)
    np.testing.assert_allclose(c["n_det_0.5"], [2, 0])
    np.testing.assert_allclose(c["n_det_0.3"], [2, 1])


def test_unexplained_area():
    size = np.array([[100, 200]])  # h, w
    s = _scores([[[0.9], [0.1]]])
    left_half = np.array([[[0, 0, 100, 100], [100, 0, 200, 100]]], float)  # det covers x in [0, 0.5]
    a = F.unexplained_area(left_half, s, size, thr=0.5)
    assert abs(a[0] - 0.5) < 1 / 64 + 1e-9
    none = F.unexplained_area(left_half, s * 0, size, thr=0.5)
    assert none[0] == 1.0
    overlap = np.array([[[0, 0, 200, 100], [0, 0, 200, 100]]], float)
    s2 = _scores([[[0.9], [0.9]]])
    assert F.unexplained_area(overlap, s2, size, thr=0.5)[0] == 0.0  # union, not sum
