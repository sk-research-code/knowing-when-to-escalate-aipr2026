"""Novel-class ground truth from a COCO annotation file (spec 8.1)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from owr.ovcoco_split import EVAL_CLASSES, NOVEL_CLASSES
from owr.utility import ImageGT


def novel_gt(ann_file: str | Path, image_ids) -> dict[int, ImageGT]:
    raw = json.load(open(ann_file))
    name = {c["id"]: c["name"] for c in raw["categories"]}
    ev = {n: i for i, n in enumerate(EVAL_CLASSES)}
    novel = set(NOVEL_CLASSES)
    rows: dict[int, list] = {int(i): [] for i in image_ids}
    for a in raw["annotations"]:
        img, n = a["image_id"], name[a["category_id"]]
        if img in rows and n in novel:
            x, y, w, h = a["bbox"]
            rows[img].append([x, y, x + w, y + h, ev[n], a.get("iscrowd", 0)])
    out = {}
    for img, r in rows.items():
        arr = np.asarray(r, float).reshape(-1, 6)
        out[img] = ImageGT(arr[:, :4], arr[:, 4].astype(int), arr[:, 5].astype(bool))
    return out
