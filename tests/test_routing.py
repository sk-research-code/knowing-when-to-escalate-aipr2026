"""Tests for owr/routing.py: protocol rules, not model quality."""

from __future__ import annotations

import numpy as np
import pytest

from owr import routing as R
from owr.ap_fast import ClassDets


def test_top_r_counts_and_ties():
    s = np.array([5.0, 1.0, 5.0, 3.0, 5.0, 0.0])
    esc = R.top_r(s, 0.5)
    assert esc.sum() == 3
    assert esc[[0, 2, 4]].all()  # all the 5s
    # ties at the cut are broken by seed, reproducibly
    tie = np.zeros(10)
    assert (R.top_r(tie, 0.3, 1) == R.top_r(tie, 0.3, 1)).all()
    assert R.top_r(tie, 0.3, np.random.default_rng(1)).sum() == 3


def test_standardiser_reuses_dev_statistics():
    dev = np.array([[0.0, 5.0], [2.0, 5.0]])
    st = R.Standardiser().fit(dev)
    np.testing.assert_allclose(st(np.array([[1.0, 5.0]])), [[0.0, 0.0]])  # constant column -> sd 1
    np.testing.assert_allclose(st(np.array([[3.0, 5.0]])), [[2.0, 0.0]])  # not refit on new data


def test_router_development_refuses_test_partition():
    with pytest.raises(AssertionError, match="sealed"):
        R.load_routing_data("test")


def _toy(n, rng, signal):
    """Synthetic partition: one novel class, one detection per image, TP iff the image has GT.
    Feature 0 carries the signal, feature 1 is noise."""
    has = rng.random(n) < 0.4
    dets = [ClassDets(image_row=np.arange(n, dtype=np.int32)[np.argsort(-rng.random(n))],
                      tp=np.zeros(n, bool), counted=np.ones(n, bool), n_gt=has.astype(np.int32))]
    dets[0].tp = has[dets[0].image_row]
    d = np.where(has, 2.0, 0.0)
    X = np.c_[has + signal * rng.standard_normal(n), rng.standard_normal(n)]
    return X, R.RoutingData("toy", np.arange(n), d, d.copy(), has.astype(int), dets)


@pytest.mark.parametrize("kind", ["primary", "ablation"])
def test_fit_router_learns_signal_and_picks_hyper_on_calibration(kind):
    rng = np.random.default_rng(0)
    Xd, dev = _toy(600, rng, 0.3)
    Xc, cal = _toy(300, rng, 0.3)
    fr = R.fit_router("toy", Xd, Xc, dev, cal, kind=kind)
    grid = R.C_GRID if kind == "primary" else R.ALPHA_GRID
    assert (fr.hyper["C"] if kind == "primary" else fr.hyper["alpha"]) in grid
    s = fr.score(Xc)
    assert np.corrcoef(s, cal.y)[0, 1] > 0.5  # it found feature 0
    assert fr.calibration_ap30 > cal.ap(R.top_r(rng.random(len(s)), 0.30))  # beats random


def test_oof_scores_are_out_of_sample():
    """Pure-noise features: in-sample fit can look informative, out-of-fold must not."""
    rng = np.random.default_rng(3)
    Xd, dev = _toy(400, rng, 0.3)
    Xc, cal = _toy(200, rng, 0.3)
    noise_d = rng.standard_normal((400, 60))
    noise_c = rng.standard_normal((200, 60))
    fr = R.fit_router("noise", noise_d, noise_c, dev, cal)
    fr.model.set_params(C=100.0)  # weak penalty to expose overfitting
    fr.model.fit(fr.scaler(noise_d), dev.y)
    ins = np.corrcoef(fr.score(noise_d), dev.y)[0, 1]
    oof = np.corrcoef(R.oof_scores(fr, noise_d, dev), dev.y)[0, 1]
    assert ins > 0.2 and abs(oof) < 0.15, (ins, oof)
    # and real signal survives out-of-fold
    fr2 = R.fit_router("toy", Xd, Xc, dev, cal)
    assert np.corrcoef(R.oof_scores(fr2, Xd, dev), dev.y)[0, 1] > 0.5
