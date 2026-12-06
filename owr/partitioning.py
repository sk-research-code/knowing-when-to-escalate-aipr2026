"""Deterministic train-side partitioning and category-disjoint splits."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from .coco_data import CocoSplit
from .ovcoco_split import NOVEL_CLASSES

# Spec 4.2 nominal sizes. The OV-COCO training pool is the 107,761 train2017
# images carrying at least one BASE-class instance -- verified empirically in
# Phase 1, see outputs/phase1/. Note this is a DIFFERENT rule from the one that
# yields the 4,836-image val benchmark (>=1 instance in any of the 65 evaluated
# categories). Images with only novel objects are absent from OV-COCO training
# because, with novel annotations stripped, they carry no supervision at all.
ROUTER_DEV_TARGET = 8_000
CALIBRATION_TARGET = 2_000

OVCOCO_TRAIN_POOL_EXPECTED = 107_761

# Frozen seeds. Recorded here so the partition is reproducible (spec 4.3).
IMAGE_PARTITION_SEED = 20260923
CATEGORY_PARTITION_SEED = 20260923

N_CATEGORY_SPLITS = 5
DEV_NOVEL_SIZE = 9  # test-novel gets the remaining 8


@dataclass(frozen=True)
class ImagePartition:
    specialist_train: tuple[int, ...]
    router_dev: tuple[int, ...]
    calibration: tuple[int, ...]
    seed: int

    def summary(self) -> dict[str, int]:
        return {
            "specialist_train": len(self.specialist_train),
            "router_dev": len(self.router_dev),
            "calibration": len(self.calibration),
            "total": len(self.specialist_train)
            + len(self.router_dev)
            + len(self.calibration),
        }


@dataclass(frozen=True)
class CategorySplit:
    index: int
    dev_novel: tuple[str, ...]
    test_novel: tuple[str, ...]

    def fingerprint(self) -> str:
        """Stable short hash, so a split can be cited unambiguously."""
        payload = "|".join(sorted(self.dev_novel)) + "//" + "|".join(sorted(self.test_novel))
        return hashlib.sha256(payload.encode()).hexdigest()[:12]


def build_category_splits(
    n_splits: int = N_CATEGORY_SPLITS,
    dev_size: int = DEV_NOVEL_SIZE,
    seed: int = CATEGORY_PARTITION_SEED,
) -> list[CategorySplit]:
    """Five preregistered deterministic 9/8 partitions of the novel classes.

    Spec 4.4: a single partition is too sensitive to category composition.
    Distinct partitions are enforced, so the five are genuinely different.
    """
    rng = np.random.default_rng(seed)
    novel = np.array(NOVEL_CLASSES)
    seen: set[frozenset[str]] = set()
    splits: list[CategorySplit] = []

    attempts = 0
    while len(splits) < n_splits:
        attempts += 1
        if attempts > 1000:
            raise RuntimeError("could not draw distinct category partitions")
        perm = rng.permutation(len(novel))
        dev = frozenset(novel[perm[:dev_size]].tolist())
        if dev in seen:
            continue
        seen.add(dev)
        test = tuple(sorted(set(NOVEL_CLASSES) - dev))
        splits.append(
            CategorySplit(
                index=len(splits),
                dev_novel=tuple(sorted(dev)),
                test_novel=test,
            )
        )
    return splits


def ovcoco_train_pool(train: CocoSplit) -> list[int]:
    """The OV-COCO training pool: train2017 images with >=1 base instance.

    Empirically exactly 107,761 images, matching the figure quoted in the
    literature and in spec 3.1. Images whose only evaluated content is novel
    are excluded: once novel annotations are stripped for specialist training
    they would be unlabelled-but-nonempty, contributing no positive supervision
    while still presenting novel objects the loss pushes toward no-object.
    """
    return sorted(i for i in train.image_ids if train.base_instances(i) > 0)


def partition_train_images(
    train: CocoSplit,
    *,
    router_dev_size: int = ROUTER_DEV_TARGET,
    calibration_size: int = CALIBRATION_TARGET,
    seed: int = IMAGE_PARTITION_SEED,
) -> ImagePartition:
    """Stratified carve-out of Router-dev and Calibration from OV-COCO train.

    Stratification is by composition (base-only / novel-only / mixed / empty)
    computed **within the training pool**, per spec 4.3. The proportions of the
    training pool are preserved; val2017's composition is deliberately not
    consulted.
    """
    rng = np.random.default_rng(seed)

    pool = ovcoco_train_pool(train)

    strata: dict[str, list[int]] = {}
    for img in pool:
        strata.setdefault(train.composition(img), []).append(img)
    for key in strata:
        strata[key] = sorted(strata[key])

    total = sum(len(v) for v in strata.values())
    want = router_dev_size + calibration_size
    if want > total:
        raise ValueError(f"requested {want} held-out images but pool has {total}")

    # Proportional allocation with largest-remainder, so the totals land exactly.
    exact = {k: len(v) * want / total for k, v in strata.items()}
    alloc = {k: int(np.floor(v)) for k, v in exact.items()}
    remainder = want - sum(alloc.values())
    for key in sorted(strata, key=lambda k: (-(exact[k] - alloc[k]), k))[:remainder]:
        alloc[key] += 1

    held_out: list[int] = []
    for key in sorted(strata):
        stratum = np.array(strata[key])
        take = min(alloc[key], len(stratum))
        chosen = rng.choice(stratum, size=take, replace=False)
        held_out.extend(int(x) for x in chosen)

    held_out = sorted(held_out)
    rng.shuffle(held_out)

    router_dev = tuple(sorted(held_out[:router_dev_size]))
    calibration = tuple(sorted(held_out[router_dev_size : router_dev_size + calibration_size]))
    held_set = set(router_dev) | set(calibration)
    specialist_train = tuple(sorted(i for i in pool if i not in held_set))

    # The partition must be exact and exhaustive over the pool. A silent
    # shortfall here would quietly shrink specialist training.
    assert len(held_set) == router_dev_size + calibration_size
    assert not (set(specialist_train) & held_set)
    assert len(specialist_train) + len(held_set) == len(pool)

    return ImagePartition(
        specialist_train=specialist_train,
        router_dev=router_dev,
        calibration=calibration,
        seed=seed,
    )
