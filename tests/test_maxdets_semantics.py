"""Spec 6.4.1: the evaluator's max-detection cap is per (image, category).

The base-AP invariance of spec 14.3 depends on it: if the cap were global per image,
adding many novel detections could push base detections past the cap and change
base AP, so escalation would change base AP and the 17/65 relation would break.

Checked against both evaluators installed in the project environment, since either could end
up in the pipeline:
  * pycocotools COCOeval (reference implementation);
  * faster_coco_eval COCOeval_faster (what upstream RT-DETR uses).

Strongest form of the check: flood every image with 250 novel detections whose
scores are **higher** than every base detection. A global top-100 cap would then
keep only novel boxes and base AP would collapse to 0. Two controls show that
the test has teeth: flooding the base category itself does change base AP, and an
explicit global top-100 truncation does change base AP.

Also records open item 11 (AP-all averaging convention): AP-all is the plain mean
of per-category AP over categories that have ground truth.
"""

from __future__ import annotations

import contextlib
import copy
import io
import random

import numpy as np
import pytest

BASE = (1, 2)  # category ids
NOVEL = 3
N_IMAGES = 6
IMG_W = IMG_H = 640
FLOOD = 250  # > 100, the largest default maxDets
SEED = 20260930


def _gt():
    rng = random.Random(SEED)
    images, anns = [], []
    for i in range(1, N_IMAGES + 1):
        images.append({"id": i, "width": IMG_W, "height": IMG_H})
        for cat in (*BASE, NOVEL):
            for _ in range(3):
                x, y = rng.uniform(0, 500), rng.uniform(0, 500)
                w, h = rng.uniform(40, 120), rng.uniform(40, 120)
                anns.append({"id": len(anns) + 1, "image_id": i, "category_id": cat,
                             "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0})
    cats = [{"id": c, "name": f"c{c}"} for c in (*BASE, NOVEL)]
    return {"images": images, "annotations": anns, "categories": cats}


def _base_dets(gt):
    """Imperfect base detections: jittered true positives plus false positives, all
    with scores in (0.05, 0.9), so base AP is strictly between 0 and 1."""
    rng = random.Random(SEED + 1)
    dets = []
    for a in gt["annotations"]:
        if a["category_id"] in BASE and rng.random() < 0.8:
            x, y, w, h = a["bbox"]
            j = lambda: rng.uniform(-0.15, 0.15)  # noqa: E731
            dets.append({"image_id": a["image_id"], "category_id": a["category_id"],
                         "bbox": [x + j() * w, y + j() * h, w * (1 + j()), h * (1 + j())],
                         "score": rng.uniform(0.05, 0.9)})
    for i in range(1, N_IMAGES + 1):
        for cat in BASE:
            for _ in range(2):
                dets.append({"image_id": i, "category_id": cat,
                             "bbox": [rng.uniform(0, 560), rng.uniform(0, 560), 60, 60],
                             "score": rng.uniform(0.05, 0.9)})
    return dets


def _flood(category, score=(0.95, 0.999)):
    rng = random.Random(SEED + 2)
    return [{"image_id": i, "category_id": category,
             "bbox": [rng.uniform(0, 560), rng.uniform(0, 560), rng.uniform(20, 80), rng.uniform(20, 80)],
             "score": rng.uniform(*score)}
            for i in range(1, N_IMAGES + 1) for _ in range(FLOOD)]


def _global_cap(dets, k=100):
    """What a per-image (not per-category) cap would do."""
    keep = []
    for i in {d["image_id"] for d in dets}:
        mine = sorted((d for d in dets if d["image_id"] == i), key=lambda d: -d["score"])
        keep += mine[:k]
    return keep


def _run(evaluator, gt, dets):
    """Returns (COCOeval object after accumulate+summarize, per-category AP50 dict)."""
    with contextlib.redirect_stdout(io.StringIO()):
        if evaluator == "pycocotools":
            from pycocotools.coco import COCO
            from pycocotools.cocoeval import COCOeval as Eval
        else:
            from faster_coco_eval import COCO
            from faster_coco_eval import COCOeval_faster as Eval
        coco = COCO()
        coco.dataset = copy.deepcopy(gt)
        coco.createIndex()
        ev = Eval(coco, coco.loadRes(copy.deepcopy(dets)), "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    prec = ev.eval["precision"]  # [T, R, K, A, M]; A=0 all areas, M=-1 maxDets=100
    ap50 = {}
    for k, cat in enumerate(ev.params.catIds):
        p = prec[0, :, k, 0, -1]
        p = p[p > -1]
        ap50[cat] = float(p.mean()) if p.size else float("nan")
    return ev, ap50


EVALUATORS = ["pycocotools", "faster_coco_eval"]


@pytest.fixture(scope="module")
def gt():
    return _gt()


@pytest.fixture(scope="module")
def base_dets(gt):
    return _base_dets(gt)


@pytest.mark.parametrize("evaluator", EVALUATORS)
def test_cap_value_and_scope_recorded(evaluator, gt, base_dets):
    ev, _ = _run(evaluator, gt, base_dets)
    assert list(ev.params.maxDets) == [1, 10, 100]
    assert ev.params.useCats == 1  # per-category evaluation; the cap applies per (image, category)


@pytest.mark.parametrize("evaluator", EVALUATORS)
def test_novel_flood_leaves_base_ap_unchanged(evaluator, gt, base_dets):
    """250 novel boxes per image, all scored above every base box."""
    _, before = _run(evaluator, gt, base_dets)
    _, after = _run(evaluator, gt, base_dets + _flood(NOVEL))
    for cat in BASE:
        assert 0.1 < before[cat] < 0.99, f"degenerate base AP {before[cat]}: test would be weak"
        assert after[cat] == pytest.approx(before[cat], abs=1e-12), cat


@pytest.mark.parametrize("evaluator", EVALUATORS)
def test_novel_flood_leaves_every_base_stat_unchanged(evaluator, gt, base_dets):
    """Stronger: every precision/recall entry for base categories is identical,
    at every IoU threshold, area range and maxDets setting, not just AP50."""
    ev0, _ = _run(evaluator, gt, base_dets)
    ev1, _ = _run(evaluator, gt, base_dets + _flood(NOVEL))
    k = [ev0.params.catIds.index(c) for c in BASE]
    np.testing.assert_array_equal(ev0.eval["precision"][:, :, k], ev1.eval["precision"][:, :, k])
    np.testing.assert_array_equal(ev0.eval["recall"][:, k], ev1.eval["recall"][:, k])


@pytest.mark.parametrize("evaluator", EVALUATORS)
def test_control_same_category_flood_does_change_base_ap(evaluator, gt, base_dets):
    """Control: the evaluator is sensitive to high-scoring false positives in the
    category itself, so an unchanged base AP above is not a vacuous pass."""
    _, before = _run(evaluator, gt, base_dets)
    _, after = _run(evaluator, gt, base_dets + _flood(BASE[0]))
    assert after[BASE[0]] < before[BASE[0]] - 0.05
    assert after[BASE[1]] == pytest.approx(before[BASE[1]], abs=1e-12)


@pytest.mark.parametrize("evaluator", EVALUATORS)
def test_control_a_global_cap_would_be_caught(evaluator, gt, base_dets):
    """Control: if the cap were global per image, the novel flood would evict every
    base box and base AP would collapse. The main test would therefore fail."""
    _, after = _run(evaluator, gt, _global_cap(base_dets + _flood(NOVEL)))
    for cat in BASE:
        assert np.isnan(after[cat]) or after[cat] == 0.0


@pytest.mark.parametrize("evaluator", EVALUATORS)
def test_ap_all_is_plain_mean_over_categories_with_gt(evaluator, gt, base_dets):
    """Open item 11: stats[1] (AP50, all areas, maxDets 100) is the unweighted mean of
    per-category AP50 over categories with ground truth. This is the convention the
    17/65 relation in spec 14.1 assumes."""
    dets = base_dets + _flood(NOVEL, score=(0.01, 0.3))
    ev, ap50 = _run(evaluator, gt, dets)
    assert ev.stats[1] == pytest.approx(np.mean(list(ap50.values())), abs=1e-12)
    # a category with no GT gets -1 and is excluded, not counted as 0
    gt2 = copy.deepcopy(gt)
    gt2["categories"].append({"id": 99, "name": "no_gt"})
    ev2, ap50_2 = _run(evaluator, gt2, dets)
    assert np.isnan(ap50_2[99])
    assert ev2.stats[1] == pytest.approx(ev.stats[1], abs=1e-12)


def test_evaluators_agree(gt, base_dets):
    """The two implementations give the same numbers, so the choice between them
    cannot move a result."""
    dets = base_dets + _flood(NOVEL, score=(0.01, 0.99))
    ev_a, _ = _run("pycocotools", gt, dets)
    ev_b, _ = _run("faster_coco_eval", gt, dets)
    np.testing.assert_allclose(ev_a.stats, ev_b.stats, atol=1e-6)
