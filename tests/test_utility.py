"""Tests for owr/utility.py: matching, crowd handling, the prefix property, Delta."""

from __future__ import annotations

import numpy as np
import pytest

from owr.utility import FP, IGNORED, TP, ImageGT, delta, match_image


def gt(boxes, classes, crowd=None):
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    return ImageGT(boxes, np.asarray(classes), np.zeros(len(boxes), bool) if crowd is None else np.asarray(crowd))


def run(dets, g):
    d = np.asarray([x[0] for x in dets], float).reshape(-1, 4)
    return match_image(d, np.array([x[1] for x in dets]), np.array([x[2] for x in dets], float), g).tolist()


def test_tp_fp_and_class_awareness():
    g = gt([[0, 0, 10, 10]], [5])
    assert run([([0, 0, 10, 10], 5, 0.9)], g) == [TP]
    assert run([([0, 0, 10, 10], 6, 0.9)], g) == [FP]  # right box, wrong class
    assert run([([20, 20, 30, 30], 5, 0.9)], g) == [FP]  # right class, wrong place


def test_iou_threshold_is_inclusive_at_half():
    g = gt([[0, 0, 10, 10]], [5])
    # [0,0,10,5] vs [0,0,10,10]: inter 50, union 100 -> IoU exactly 0.5
    assert run([([0, 0, 10, 5], 5, 0.9)], g) == [TP]
    assert run([([0, 0, 10, 4.9], 5, 0.9)], g) == [FP]


def test_duplicates_greedy_by_score():
    g = gt([[0, 0, 10, 10]], [5])
    out = run([([0, 0, 10, 10], 5, 0.5), ([0, 0, 10, 9], 5, 0.8)], g)
    assert out == [FP, TP]  # the higher-scored one takes the GT, whatever the input order


def test_each_gt_matched_once_and_best_iou_wins():
    g = gt([[0, 0, 10, 10], [1, 0, 11, 10]], [5, 5])
    out = run([([1, 0, 11, 10], 5, 0.9), ([0, 0, 10, 10], 5, 0.8)], g)
    assert out == [TP, TP]


def test_crowd_region_is_ignored_not_fp():
    g = gt([[0, 0, 100, 100]], [5], crowd=[True])
    assert run([([10, 10, 30, 30], 5, 0.9)], g) == [IGNORED]  # inside the crowd box
    assert g.n_novel == 0
    assert run([([10, 10, 30, 30], 6, 0.9)], g) == [FP]  # crowd of another class doesn't help


def test_empty_image():
    assert run([([0, 0, 10, 10], 5, 0.9)], gt([], [])) == [FP]


def test_prefix_property():
    """A detection's outcome is the same whether matched with all detections or only
    with those above any higher threshold: the basis of the one-pass tau sweep."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        n_gt = rng.integers(0, 6)
        gb = rng.uniform(0, 80, (n_gt, 2))
        g = gt(np.hstack([gb, gb + rng.uniform(10, 40, (n_gt, 2))]), rng.integers(0, 3, n_gt),
               rng.random(n_gt) < 0.15)
        n = rng.integers(1, 25)
        db = rng.uniform(0, 80, (n, 2))
        boxes = np.hstack([db, db + rng.uniform(10, 40, (n, 2))])
        cls, sc = rng.integers(0, 3, n), rng.random(n)
        full = match_image(boxes, cls, sc, g)
        for tau in (0.2, 0.5, 0.8):
            keep = sc >= tau
            np.testing.assert_array_equal(match_image(boxes[keep], cls[keep], sc[keep], g), full[keep])


@pytest.mark.parametrize("n,tp,fp", [(0, 0, 0), (0, 0, 3), (1, 1, 0), (3, 2, 1), (2, 0, 5)])
def test_delta_matches_spec_formula(n, tp, fp):
    """Delta = U(escalated) - U(specialist only), spec 8.2, primary weights."""
    fn = n - tp
    u_esc = (tp - fp - fn) / max(1, n)
    u_spec = -n / max(1, n)
    assert delta(tp, fp, n) == pytest.approx(u_esc - u_spec)
    assert delta(tp, fp, n) == pytest.approx((2 * tp - fp) / max(1, n))
