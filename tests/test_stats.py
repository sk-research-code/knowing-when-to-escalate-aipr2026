"""Tests for owr/stats.py against hand-computed and reference values."""

from __future__ import annotations

import numpy as np

from owr import stats as S


def test_auroc():
    assert S.auroc(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1])) == 1.0
    assert S.auroc(np.array([0.9, 0.8, 0.2, 0.1]), np.array([0, 0, 1, 1])) == 0.0
    assert S.auroc(np.ones(4), np.array([0, 1, 0, 1])) == 0.5  # all tied
    # against the pairwise definition
    rng = np.random.default_rng(0)
    s, y = rng.integers(0, 5, 60).astype(float), rng.integers(0, 2, 60)
    pos, neg = s[y == 1], s[y == 0]
    ref = ((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg))
    assert abs(S.auroc(s, y) - ref) < 1e-12


def test_bh_textbook():
    # m = 5, thresholds .01 .02 .03 .04 .05
    assert S.bh([0.001, 0.025, 0.012, 0.6, 0.041]).tolist() == [True, True, True, False, False]
    assert S.bh([0.04, 0.045]).tolist() == [True, True]  # step-up: the larger p rescues the smaller
    assert not S.bh([0.9, 0.8]).any()


def test_bootstrap_p():
    assert S.bootstrap_p(np.full(1000, 0.3)) == 1 / 1000  # all positive -> floored at 1/B
    assert S.bootstrap_p(np.r_[np.full(500, 1.0), np.full(500, -1.0)]) == 1.0


def test_paired_family_matches_manual():
    rng = np.random.default_rng(1)
    boot = {("a", 0.3): rng.normal(0.5, 0.01, 500), ("b", 0.3): rng.normal(0.4, 0.01, 500),
            ("a", 0.5): rng.normal(0.6, 0.01, 500), ("b", 0.5): rng.normal(0.6, 0.01, 500)}
    point = {k: float(v.mean()) for k, v in boot.items()}
    t = S.paired_family(point, boot, [("a", "b")], (0.3, 0.5))
    assert [x["r"] for x in t] == [0.3, 0.5]
    assert t[0]["bh_significant"] and t[0]["p"] == 1 / 500 and t[0]["diff"] > 0.09
    assert not t[1]["bh_significant"]
