"""Torchrun entrypoint for specialist training (one process per GPU)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

UPSTREAM = Path(__file__).resolve().parents[1] / "third_party/rtdetr_upstream/rtdetrv2_pytorch"
sys.path.insert(0, str(UPSTREAM))
os.chdir(UPSTREAM)

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

_orig_init_pg = dist.init_process_group


def _init_pg_nccl(*args, **kwargs):
    if not args and "backend" not in kwargs and torch.cuda.is_available():
        kwargs["backend"] = "nccl"
    return _orig_init_pg(*args, **kwargs)


dist.init_process_group = _init_pg_nccl  # must precede the upstream imports below

from src.misc import dist_utils  # noqa: E402
from src.solver import det_solver  # noqa: E402

_state = {"last_ap": None, "last_epoch": None}


def _atomic_torch_save(obj, path) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _atomic_json(obj, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


_orig_evaluate = det_solver.evaluate


def _evaluate_and_remember(*args, **kwargs):
    test_stats, coco_evaluator = _orig_evaluate(*args, **kwargs)
    if "coco_eval_bbox" in test_stats:
        _state["last_ap"] = float(test_stats["coco_eval_bbox"][0])
    return test_stats, coco_evaluator


def _save_on_master(obj, path, *args, **kwargs) -> None:
    if not dist_utils.is_main_process():
        return
    path = Path(path)
    if path.name == "best.pth":
        record_path = path.with_name("best_record.json")
        record = json.loads(record_path.read_text()) if record_path.exists() else None
        ap = _state["last_ap"]
        epoch = int(obj.get("last_epoch", -1)) if isinstance(obj, dict) else -1
        if ap is None or (record is not None and ap <= record["holdout_ap"]):
            return  # upstream's in-memory "best" was reset by a resume; not a real best
        _atomic_torch_save(obj, path)
        _atomic_json({"epoch": epoch, "holdout_ap": ap, "metric": "AP@[.50:.95]"}, record_path)
        return
    _atomic_torch_save(obj, path)


det_solver.evaluate = _evaluate_and_remember
dist_utils.save_on_master = _save_on_master

if __name__ == "__main__":
    sys.argv[0] = str(UPSTREAM / "tools/train.py")
    import runpy

    runpy.run_path(str(UPSTREAM / "tools/train.py"), run_name="__main__")
