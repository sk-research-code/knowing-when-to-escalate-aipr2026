"""Checkpoint-selection patches work without downloading upstream or loading a GPU."""
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def entry(tmp_path, monkeypatch):
    # Substitute only the upstream import surface; exercise the real save functions.
    upstream = tmp_path / "third_party/rtdetr_upstream/rtdetrv2_pytorch"
    upstream.mkdir(parents=True)
    source = (ROOT / "jobs/_train_entry.py").read_text().replace(
        'Path(__file__).resolve().parents[1] / "third_party/rtdetr_upstream/rtdetrv2_pytorch"',
        repr(str(upstream)))
    target = tmp_path / "entry.py"
    target.write_text(source)
    dist_utils = types.SimpleNamespace(is_main_process=lambda: True)
    solver = types.SimpleNamespace(evaluate=lambda *args: ({}, None))
    for name, module in {
        "src": types.ModuleType("src"),
        "src.misc": types.SimpleNamespace(dist_utils=dist_utils),
        "src.solver": types.SimpleNamespace(det_solver=solver),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.chdir(tmp_path)
    original_init = torch.distributed.init_process_group
    old_path = sys.path[:]
    try:
        spec = importlib.util.spec_from_file_location("release_train_entry", target)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        yield module
    finally:
        torch.distributed.init_process_group = original_init
        sys.path[:] = old_path


def test_resumed_worse_or_tied_epoch_cannot_replace_best(entry, tmp_path):
    best = tmp_path / "best.pth"
    for epoch, ap in [(0, .1), (1, .2), (2, .15), (3, .2)]:
        entry._state["last_ap"] = ap
        entry._save_on_master({"last_epoch": epoch}, best)
    assert json.loads((tmp_path / "best_record.json").read_text())["epoch"] == 1
    assert torch.load(best, weights_only=True)["last_epoch"] == 1
    assert not list(tmp_path.glob("*.tmp"))


def test_non_main_rank_never_writes(entry, tmp_path):
    entry.dist_utils.is_main_process = lambda: False
    entry._save_on_master({}, tmp_path / "last.pth")
    assert not (tmp_path / "last.pth").exists()
