"""Build the specialist's training and holdout annotation files."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from owr.ovcoco_split import build_category_maps

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/annotations/instances_train2017.json"
SPLIT = ROOT / "outputs/phase1/split_specialist_train.json"
OUT = ROOT / "data/specialist"

HOLDOUT_SIZE = 2_000
HOLDOUT_SEED = 20260925


def _subset(raw: dict, image_ids: set[int], maps) -> dict:
    images = [im for im in raw["images"] if im["id"] in image_ids]
    anns = []
    for a in raw["annotations"]:
        if a["image_id"] not in image_ids:
            continue
        if not maps.is_base(a["category_id"]):
            continue  # novel + non-evaluated classes are withheld
        b = dict(a)
        b["category_id"] = maps.coco_id_to_head_idx[a["category_id"]]
        anns.append(b)
    cats = [
        {"id": head, "name": maps.coco_id_to_name[cid], "coco_id": cid}
        for head, cid in sorted(maps.head_idx_to_coco_id.items())
    ]
    return {"images": images, "annotations": anns, "categories": cats}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    raw = json.loads(SRC.read_text())
    maps = build_category_maps(raw["categories"])
    train_ids = json.loads(SPLIT.read_text())
    assert len(train_ids) == 97_761, len(train_ids)

    rng = np.random.default_rng(HOLDOUT_SEED)
    holdout = set(int(i) for i in rng.choice(sorted(train_ids), HOLDOUT_SIZE, replace=False))
    train = set(train_ids) - holdout
    assert len(train) + len(holdout) == 97_761 and not (train & holdout)

    OUT.mkdir(parents=True, exist_ok=True)
    report = {"holdout_seed": HOLDOUT_SEED}
    for name, ids in (("specialist_train", train), ("specialist_holdout", holdout)):
        data = _subset(raw, ids, maps)
        cats_used = {a["category_id"] for a in data["annotations"]}
        assert cats_used <= set(range(48)), "non-base label leaked into specialist data"
        # every image must carry at least one base instance (spec 3.1.1 pool rule);
        # crowd-only images are the one legitimate exception
        with_base = {a["image_id"] for a in data["annotations"]}
        path = OUT / f"{name}.json"
        path.write_text(json.dumps(data))
        report[name] = {
            "images": len(data["images"]),
            "annotations": len(data["annotations"]),
            "images_without_any_base_annotation": len(ids - with_base),
            "classes_present": len(cats_used),
            "sha256": _sha(path),
        }
        print(name, report[name])

    (OUT / "build_report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
