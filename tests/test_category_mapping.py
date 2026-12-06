"""Phase 1 blocking gate -- spec section 3.2.

No specialist training begins until this passes.

COCO category IDs are non-contiguous (1..90 with gaps). Three index spaces
must not be conflated:
  1. original COCO category IDs
  2. contiguous specialist-head indices (0..47, base only)
  3. evaluation-category indices (0..64)

Run:  .venv/bin/python -m pytest tests/test_category_mapping.py -v
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from owr.coco_data import load_coco_split
from owr.ovcoco_split import (
    BASE_CLASSES,
    EVAL_CLASSES,
    N_BASE,
    N_EVAL,
    N_NOVEL,
    NOVEL_CLASSES,
    build_category_maps,
)

ANN_DIR = Path(__file__).resolve().parents[1] / "data" / "annotations"
VAL_ANN = ANN_DIR / "instances_val2017.json"


@pytest.fixture(scope="module")
def categories() -> list[dict]:
    if not VAL_ANN.exists():
        pytest.skip(f"annotations not present at {VAL_ANN}")
    with VAL_ANN.open() as fh:
        return json.load(fh)["categories"]


@pytest.fixture(scope="module")
def maps(categories):
    return build_category_maps(categories)


# --- split definition itself ------------------------------------------------


def test_split_sizes():
    assert N_BASE == 48
    assert N_NOVEL == 17
    assert N_EVAL == 65


def test_split_has_no_duplicates():
    assert len(set(BASE_CLASSES)) == N_BASE
    assert len(set(NOVEL_CLASSES)) == N_NOVEL
    assert len(set(EVAL_CLASSES)) == N_EVAL


def test_base_and_novel_are_disjoint():
    assert not (set(BASE_CLASSES) & set(NOVEL_CLASSES))


# --- requirement 1: all 65 round-trip across mappings -----------------------


def test_all_65_roundtrip_name_to_id_to_name(maps):
    for name in EVAL_CLASSES:
        cid = maps.name_to_coco_id[name]
        assert maps.coco_id_to_name[cid] == name


def test_all_65_roundtrip_eval_index(maps):
    for idx in range(N_EVAL):
        cid = maps.eval_idx_to_coco_id[idx]
        assert maps.coco_id_to_eval_idx[cid] == idx
    assert len(maps.coco_id_to_eval_idx) == N_EVAL


def test_coco_ids_are_actually_non_contiguous(maps):
    """Guards the premise. If IDs were contiguous the whole gate is moot."""
    ids = sorted(maps.eval_coco_ids)
    assert ids != list(range(ids[0], ids[0] + len(ids)))


# --- requirement 2: 48 base map to expected specialist indices --------------


def test_base_head_indices_are_contiguous_0_to_47(maps):
    assert sorted(maps.head_idx_to_coco_id) == list(range(N_BASE))


def test_head_index_matches_base_class_order(maps):
    for i, name in enumerate(BASE_CLASSES):
        assert maps.head_idx_to_coco_id[i] == maps.name_to_coco_id[name]


def test_no_novel_class_has_a_head_index(maps):
    for name in NOVEL_CLASSES:
        cid = maps.name_to_coco_id[name]
        assert cid not in maps.coco_id_to_head_idx


def test_head_and_eval_indices_differ_for_some_class(maps):
    """The two contiguous spaces are genuinely distinct objects.

    They coincide for base classes by construction (base occupies eval 0..47),
    so the meaningful assertion is that novel classes exist in the eval space
    and not in the head space.
    """
    novel_eval_idx = [maps.coco_id_to_eval_idx[c] for c in maps.novel_coco_ids]
    assert min(novel_eval_idx) == N_BASE
    assert max(novel_eval_idx) == N_EVAL - 1


# --- requirement 3: no novel ID in specialist training annotations ----------


def test_novel_ids_absent_after_base_filter(maps):
    """Simulates the specialist-training filter and asserts it is airtight."""
    fake_annotations = [{"category_id": cid} for cid in maps.eval_coco_ids]
    kept = [a for a in fake_annotations if maps.is_base(a["category_id"])]
    assert len(kept) == N_BASE
    for a in kept:
        assert not maps.is_novel(a["category_id"])


def test_novel_set_membership_is_exact(maps):
    assert set(maps.novel_coco_ids) == {maps.name_to_coco_id[n] for n in NOVEL_CLASSES}
    assert len(maps.novel_coco_ids) == N_NOVEL


# --- requirement 4: evaluator IDs match the intended base/novel split -------


def test_eval_set_is_exactly_base_plus_novel(maps):
    assert set(maps.eval_coco_ids) == set(maps.base_coco_ids) | set(maps.novel_coco_ids)
    assert len(maps.eval_coco_ids) == N_EVAL


def test_eval_index_ordering_base_first_then_novel(maps):
    for i, cid in enumerate(maps.eval_coco_ids):
        if i < N_BASE:
            assert maps.is_base(cid), f"eval idx {i} should be base"
        else:
            assert maps.is_novel(cid), f"eval idx {i} should be novel"


def test_classification_predicates_are_mutually_exclusive(maps):
    for cid in maps.eval_coco_ids:
        assert maps.is_base(cid) != maps.is_novel(cid)
        assert maps.is_evaluated(cid)


def test_non_ovcoco_categories_are_not_evaluated(maps, categories):
    """The 15 COCO categories outside the benchmark must be excluded."""
    all_ids = {int(c["id"]) for c in categories}
    outside = all_ids - set(maps.eval_coco_ids)
    assert len(outside) == len(all_ids) - N_EVAL
    for cid in outside:
        assert not maps.is_evaluated(cid)
        assert not maps.is_base(cid)
        assert not maps.is_novel(cid)


# --- integration against the real annotation file ---------------------------


@pytest.mark.skipif(not VAL_ANN.exists(), reason="COCO annotations not installed")
def test_val2017_loads_and_benchmark_size_is_explained():
    """val2017 has 5000 images; OV-COCO reports 4836.

    The difference is images with no instance in any of the 65 evaluated
    categories. Asserting this pins down what the benchmark number means.
    """
    split = load_coco_split(VAL_ANN, "val2017")
    assert split.n_images_total == 5000
    with_eval_gt = [i for i in split.image_ids if split.composition(i) != "empty"]
    assert len(with_eval_gt) == 4836


@pytest.mark.skipif(not VAL_ANN.exists(), reason="COCO annotations not installed")
def test_crowd_annotations_are_excluded_by_default():
    split = load_coco_split(VAL_ANN, "val2017")
    assert split.n_annotations_ignored_crowd > 0
