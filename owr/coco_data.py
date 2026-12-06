"""Loading and indexing of COCO instance annotations."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .ovcoco_split import CategoryMaps, build_category_maps


@dataclass
class CocoSplit:
    """An indexed COCO annotation file, restricted to what the audits need."""

    name: str
    maps: CategoryMaps
    image_ids: list[int]
    # image_id -> {coco_cat_id: instance_count}, evaluated categories only
    per_image_counts: dict[int, dict[int, int]]
    n_images_total: int
    n_annotations_total: int
    n_annotations_evaluated: int
    n_annotations_ignored_crowd: int

    def novel_instances(self, image_id: int) -> int:
        counts = self.per_image_counts.get(image_id, {})
        return sum(n for cid, n in counts.items() if self.maps.is_novel(cid))

    def base_instances(self, image_id: int) -> int:
        counts = self.per_image_counts.get(image_id, {})
        return sum(n for cid, n in counts.items() if self.maps.is_base(cid))

    def novel_categories_present(self, image_id: int) -> set[int]:
        counts = self.per_image_counts.get(image_id, {})
        return {cid for cid in counts if self.maps.is_novel(cid)}

    def composition(self, image_id: int) -> str:
        """base-only / novel-only / mixed / empty, over evaluated categories."""
        b = self.base_instances(image_id) > 0
        n = self.novel_instances(image_id) > 0
        if b and n:
            return "mixed"
        if b:
            return "base-only"
        if n:
            return "novel-only"
        return "empty"


def load_coco_split(
    path: str | Path,
    name: str,
    *,
    include_crowd: bool = False,
) -> CocoSplit:
    """Load a COCO instances file and index per-image evaluated-category counts.

    ``iscrowd`` annotations are excluded by default: COCOeval treats them as
    ignore regions rather than positives, so counting them as ground-truth
    instances would inflate novel-support numbers.
    """
    path = Path(path)
    with path.open("r") as fh:
        raw = json.load(fh)

    maps = build_category_maps(raw["categories"])

    image_ids = [int(im["id"]) for im in raw["images"]]
    per_image: dict[int, dict[int, int]] = defaultdict(dict)

    n_total = 0
    n_eval = 0
    n_crowd = 0

    for ann in raw["annotations"]:
        n_total += 1
        if ann.get("iscrowd", 0) and not include_crowd:
            n_crowd += 1
            continue
        cid = int(ann["category_id"])
        if not maps.is_evaluated(cid):
            continue
        n_eval += 1
        img = int(ann["image_id"])
        per_image[img][cid] = per_image[img].get(cid, 0) + 1

    return CocoSplit(
        name=name,
        maps=maps,
        image_ids=image_ids,
        per_image_counts=dict(per_image),
        n_images_total=len(image_ids),
        n_annotations_total=n_total,
        n_annotations_evaluated=n_eval,
        n_annotations_ignored_crowd=n_crowd,
    )
