"""Tests for owr/external_scores.py (spec 10.5.1)."""

from __future__ import annotations

import numpy as np

from owr import external_scores as E
from owr.ovcoco_split import N_BASE, N_EVAL


def test_e1_ignores_novel_columns():
    rng = np.random.default_rng(0)
    sim = rng.standard_normal((5, N_EVAL))
    s1 = E.e1_base_mismatch(sim)
    sim[:, N_BASE:] += 100.0  # novel-name logits must have no effect at all
    np.testing.assert_array_equal(E.e1_base_mismatch(sim), s1)
    np.testing.assert_allclose(s1, -sim[:, :N_BASE].max(1))


def test_e2_distance_and_leave_one_out():
    rng = np.random.default_rng(1)
    ref = rng.standard_normal((50, 8))
    # a copy of a reference row is at distance ~0 from it, unless that row is left out
    d_in = E.e2_embedding_distance(ref[:3], ref, k=1)
    np.testing.assert_allclose(d_in, 0.0, atol=1e-6)
    d_loo = E.e2_embedding_distance(ref[:3], ref, k=1, self_index=np.arange(3))
    assert (d_loo > 1e-3).all()
    # chunking does not change the answer
    q = rng.standard_normal((37, 8))
    np.testing.assert_allclose(E.e2_embedding_distance(q, ref, chunk=5), E.e2_embedding_distance(q, ref), atol=1e-6)


def test_name_free_scores_reference_is_novel_free_and_loo_on_router_dev():
    rng = np.random.default_rng(2)
    dev = rng.standard_normal((40, 6))
    has_novel = np.arange(40) % 3 == 0
    sim = rng.standard_normal((40, N_EVAL))
    out = E.name_free_scores(sim, dev, dev, has_novel, target_is_router_dev=True)
    ref = dev[~has_novel]
    # novel-free images are scored without themselves; novel images (not in the reference) are scored normally
    i_free, i_nov = np.flatnonzero(~has_novel)[0], np.flatnonzero(has_novel)[0]
    others = np.delete(ref, 0, axis=0)
    np.testing.assert_allclose(out["e2_embed_distance"][i_free], E.e2_embedding_distance(dev[[i_free]], others)[0], atol=1e-6)
    np.testing.assert_allclose(out["e2_embed_distance"][i_nov], E.e2_embedding_distance(dev[[i_nov]], ref)[0], atol=1e-6)
