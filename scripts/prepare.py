"""Prepare portable paths and development ground truth; never fit on the test set."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from owr.gt import novel_gt

ROOT = Path(__file__).resolve().parents[1]


def configure():
    template = (ROOT / "configs/specialist.yml.in").read_text()
    # JSON strings are valid YAML scalars and safely quote spaces in local paths.
    import yaml
    config = yaml.safe_load(template)

    def resolve(value):
        if isinstance(value, str):
            return value.replace("${ROOT}", str(ROOT))
        if isinstance(value, list):
            return [resolve(item) for item in value]
        if isinstance(value, dict):
            return {key: resolve(item) for key, item in value.items()}
        return value

    target = ROOT / "configs/specialist_rtdetrv2_r50_ovcoco48.yml"
    target.write_text(yaml.safe_dump(resolve(config), sort_keys=False))
    for name in ["docs/figures", "outputs/phase3", "outputs/phase6", "outputs/reproduction"]:
        (ROOT / name).mkdir(parents=True, exist_ok=True)
    print(f"Configured local paths in {target.relative_to(ROOT)}")


def development_gt():
    annotation = ROOT / "data/annotations/instances_train2017.json"
    if not annotation.exists():
        raise FileNotFoundError("Install COCO train2017 annotations first; see REPRODUCE.md")
    for partition in ["router_dev", "calibration"]:
        ids = json.loads((ROOT / f"outputs/phase1/split_{partition}.json").read_text())
        ground_truth = novel_gt(annotation, ids)
        images = {}
        for image_id, gt in ground_truth.items():
            images[str(image_id)] = [
                [*map(float, box), int(label), int(crowd)]
                for box, label, crowd in zip(gt.boxes, gt.classes, gt.crowd)
            ]
        target = ROOT / f"outputs/phase3/novel_gt_{partition}.json"
        target.write_text(json.dumps({"images": images}))
        print(f"Prepared {partition}: {len(images)} images (including empty novel GT)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-only", action="store_true", help="no data required")
    args = parser.parse_args()
    configure()
    if not args.config_only:
        development_gt()


if __name__ == "__main__":
    main()
