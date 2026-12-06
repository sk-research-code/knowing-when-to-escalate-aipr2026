"""Tests for the Grounding DINO cache (owr/gd_cache.py). CPU-only, no model needed."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from owr import gd_cache as C


@pytest.mark.parametrize("seed", range(20))
def test_cache_reproduces_official_top300_pairs(seed):
    """The official COCO-eval selection (top-300 (query, class) pairs over all 900
    queries) is recovered exactly from the 300 cached queries."""
    rng = np.random.default_rng(seed)
    # realistic shape: most queries low, a few confident, some multi-class
    scores = (rng.beta(0.5, 8, size=(900, 65)) * rng.uniform(0.2, 1.0, size=(900, 1))).astype(np.float32)
    boxes = rng.uniform(0, 640, size=(900, 4)).astype(np.float32)

    full_s, full_c, full_b = C.official_top_pairs(scores, boxes)

    q = C.select_queries(torch.from_numpy(scores)).numpy()
    cache_s, cache_c, cache_b = C.official_top_pairs(scores[q], boxes[q])

    np.testing.assert_array_equal(cache_s, full_s)
    np.testing.assert_array_equal(cache_c, full_c)
    np.testing.assert_array_equal(cache_b, full_b)


def test_select_queries_best_first():
    s = torch.tensor([[0.1, 0.2], [0.9, 0.0], [0.3, 0.5]])
    assert C.select_queries(s, keep=2).tolist() == [1, 2]


def test_shard_roundtrip_and_atomic(tmp_path):
    outs = [C.ImageOut(i, (480, 640), np.arange(C.KEEP, dtype=np.int16),
                       np.full((C.KEEP, 4), i, np.float32), np.full((C.KEEP, 65), 0.5, np.float32))
            for i in (3, 7)]
    p = tmp_path / "shard_0000.npz"
    C.write_shard(p, outs)
    assert not p.with_name(p.name + ".tmp").exists()
    with np.load(p) as z:
        assert z["image_id"].tolist() == [3, 7]
        assert z["scores"].dtype == np.float32 and z["boxes"].shape == (2, C.KEEP, 4)


def test_shards_cover_ids_once():
    ids = list(range(1234, 0, -1))
    chunks = C.shard_ids(ids)
    assert [len(c) for c in chunks] == [500, 500, 234]
    assert sum(chunks, []) == sorted(ids)


def test_test_partition_is_sealed():
    with pytest.raises(PermissionError, match="sealed"):
        C.load_partition("test")
