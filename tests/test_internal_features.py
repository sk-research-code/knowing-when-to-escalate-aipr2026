"""Tests for owr/internal_features.py on hand-built tensors."""

from __future__ import annotations

import numpy as np

from owr import internal_features as F


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def test_query_features_ambiguous_count():
    s = np.full((300, 48), 1e-4)
    s[0, 0] = 0.95  # confident
    s[1, 1] = 0.3   # ambiguous: object-like, no base class claims it
    s[2, 2] = 0.2   # ambiguous
    f = F.query_features(_logit(s))
    assert f["q_n_ambiguous"] == 2
    assert abs(f["q_frac_ambiguous_of_objlike"] - 2 / 3) < 1e-9


def test_dynamics_stable_vs_unstable():
    L, Q = 6, 300
    boxes = np.tile(np.array([0.5, 0.5, 0.2, 0.2]), (L, Q, 1))
    emb = np.tile(np.random.default_rng(0).normal(size=256), (L, Q, 1))
    logits = np.full((L, Q, 48), -8.0)
    logits[:, :, 0] = 3.0
    stable = F.dynamics_features(logits, boxes, emb)
    assert stable["d_label_flips"] == 0 and stable["d_conf_change"] < 1e-9
    assert abs(stable["d_box_iou_mean"] - 1) < 1e-9 and abs(stable["d_embed_cos_mean"] - 1) < 1e-5
    flip = logits.copy()
    flip[1::2, :, 0], flip[1::2, :, 1] = -8.0, 3.0  # label alternates 0,1,0,1,0,1
    moved = boxes.copy()
    moved[:, :, 0] += np.arange(L)[:, None] * 0.1
    unstable = F.dynamics_features(flip, moved, emb)
    assert unstable["d_label_flips"] == 5 and unstable["d_label_unstable_frac"] == 1.0
    assert unstable["d_box_iou_mean"] < 0.5


def test_logit_novelty_direction():
    known = np.full((300, 48), -8.0)
    known[:5, 0] = 6.0
    unknown = np.full((300, 48), -8.0)
    unknown[:5, 0] = -1.0
    a, b = F.logit_novelty(known), F.logit_novelty(unknown)
    assert b["n_neg_maxlogit_top"] > a["n_neg_maxlogit_top"]
    assert b["n_energy_top"] > a["n_energy_top"]


def test_novelty_model_scores_outliers_higher():
    rng = np.random.default_rng(0)
    n = 3000
    bank = {"enc_pooled": rng.normal(size=(n, 3, 2, 256)).astype(np.float16),
            "top_embeds": rng.normal(size=(n, 10, 256)).astype(np.float16)}
    m = F.NoveltyModel(n_pca=16, knn_bank=1000, k=5).fit(bank)
    inl_p, inl_q = rng.normal(size=(50, 1536)), rng.normal(size=(50, 10, 256))
    out_p, out_q = inl_p + 4.0, inl_q + 4.0
    a, b = m.score(inl_p, inl_q), m.score(out_p, out_q)
    for k in ("n_maha_pooled", "n_maha_query_mean"):
        assert b[k].mean() > 2 * a[k].mean(), k
    assert m.budget["pooled_bank"] == 1000
