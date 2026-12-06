"""OV-COCO (OVR-CNN) 48 base / 17 novel split definition."""

from __future__ import annotations

from dataclasses import dataclass

# ---------------------------------------------------------------------------
# The split, by canonical COCO category name.
# ---------------------------------------------------------------------------

# 17 novel classes, spec section 3.1. Order is the spec's stated order and is
# preserved so that any seeded partition over novel classes is reproducible.
NOVEL_CLASSES: tuple[str, ...] = (
    "umbrella",
    "cow",
    "cup",
    "bus",
    "keyboard",
    "skateboard",
    "dog",
    "couch",
    "tie",
    "snowboard",
    "sink",
    "elephant",
    "cake",
    "scissors",
    "airplane",
    "cat",
    "knife",
)

# 48 base classes, OVR-CNN split.
BASE_CLASSES: tuple[str, ...] = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "train",
    "truck",
    "boat",
    "bench",
    "bird",
    "horse",
    "sheep",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "handbag",
    "suitcase",
    "frisbee",
    "skis",
    "kite",
    "surfboard",
    "bottle",
    "fork",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "pizza",
    "donut",
    "chair",
    "bed",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "microwave",
    "oven",
    "toaster",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "toothbrush",
)

EVAL_CLASSES: tuple[str, ...] = BASE_CLASSES + NOVEL_CLASSES

N_BASE = len(BASE_CLASSES)
# eval-space indices of the 17 novel classes (= 48..64, since EVAL = BASE + NOVEL)
NOVEL_EVAL_IDX: tuple[int, ...] = tuple(EVAL_CLASSES.index(n) for n in NOVEL_CLASSES)
N_NOVEL = len(NOVEL_CLASSES)
N_EVAL = len(EVAL_CLASSES)


@dataclass(frozen=True)
class CategoryMaps:
    """Resolved mappings between the three index spaces.

    Built from a COCO ``categories`` list so that names are validated against
    the actual annotation file rather than trusted.
    """

    name_to_coco_id: dict[str, int]
    coco_id_to_name: dict[int, str]

    base_coco_ids: tuple[int, ...]
    novel_coco_ids: tuple[int, ...]
    eval_coco_ids: tuple[int, ...]

    # space 2: contiguous specialist head, base only
    coco_id_to_head_idx: dict[int, int]
    head_idx_to_coco_id: dict[int, int]

    # space 3: evaluation index over the 65 evaluated classes
    coco_id_to_eval_idx: dict[int, int]
    eval_idx_to_coco_id: dict[int, int]

    def is_base(self, coco_id: int) -> bool:
        return coco_id in self.coco_id_to_head_idx

    def is_novel(self, coco_id: int) -> bool:
        return coco_id in self.novel_coco_ids

    def is_evaluated(self, coco_id: int) -> bool:
        return coco_id in self.coco_id_to_eval_idx


def build_category_maps(coco_categories: list[dict]) -> CategoryMaps:
    """Resolve the split against a COCO ``categories`` list.

    Raises loudly on any name that does not appear, rather than silently
    dropping it -- a dropped class would quietly shrink the benchmark.
    """
    name_to_id = {c["name"]: int(c["id"]) for c in coco_categories}
    id_to_name = {int(c["id"]): c["name"] for c in coco_categories}

    missing = [n for n in EVAL_CLASSES if n not in name_to_id]
    if missing:
        raise ValueError(
            f"{len(missing)} OV-COCO class names absent from the annotation "
            f"file: {missing}. The split definition and the annotations "
            f"disagree; do not proceed."
        )

    dupes = [n for n in EVAL_CLASSES if list(EVAL_CLASSES).count(n) > 1]
    if dupes:
        raise ValueError(f"duplicate class names in split definition: {set(dupes)}")

    base_ids = tuple(name_to_id[n] for n in BASE_CLASSES)
    novel_ids = tuple(name_to_id[n] for n in NOVEL_CLASSES)
    eval_ids = base_ids + novel_ids

    if set(base_ids) & set(novel_ids):
        overlap = {id_to_name[i] for i in set(base_ids) & set(novel_ids)}
        raise ValueError(f"base and novel sets overlap: {overlap}")

    return CategoryMaps(
        name_to_coco_id=name_to_id,
        coco_id_to_name=id_to_name,
        base_coco_ids=base_ids,
        novel_coco_ids=novel_ids,
        eval_coco_ids=eval_ids,
        coco_id_to_head_idx={cid: i for i, cid in enumerate(base_ids)},
        head_idx_to_coco_id={i: cid for i, cid in enumerate(base_ids)},
        coco_id_to_eval_idx={cid: i for i, cid in enumerate(eval_ids)},
        eval_idx_to_coco_id={i: cid for i, cid in enumerate(eval_ids)},
    )
