"""scripts/final_eval.py run discipline (spec 4.5). Never opens the test set: every path
tested here must stop before any data is loaded, and writes only to a temporary directory."""

from __future__ import annotations

import json

import pytest

import scripts.final_eval as FE


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(FE, "OUT", tmp_path)
    monkeypatch.setattr(FE, "LOG", tmp_path / "run_log.jsonl")
    monkeypatch.setattr(FE, "DONE", tmp_path / "RUN_COMPLETE")
    monkeypatch.setattr(FE, "evaluate", lambda *a, **k: pytest.fail("evaluate() must not be reached"))
    return tmp_path


def _log(tmp):
    return [json.loads(line) for line in (tmp / "run_log.jsonl").read_text().splitlines()]


def test_refuses_without_sign_off_and_logs_it(sandbox):
    with pytest.raises(SystemExit, match="sign-off"):
        FE.preflight(signed_off=False)
    rec = _log(sandbox)[-1]
    assert rec["outcome"].startswith("refused") and {"timestamp", "git_sha", "config_sha256", "output_dir"} <= rec.keys()


def test_refuses_a_second_run(sandbox, monkeypatch):
    (sandbox / "RUN_COMPLETE").write_text("{}")
    with pytest.raises(SystemExit, match="prohibited"):
        FE.preflight(signed_off=True)
    assert "already exists" in _log(sandbox)[-1]["outcome"]


def test_refuses_dirty_tree(sandbox, monkeypatch):
    real = FE.git
    monkeypatch.setattr(FE, "git", lambda *a: " M something.py" if a[0] == "status" else real(*a))
    with pytest.raises(SystemExit, match="commit"):
        FE.preflight(signed_off=True)


def test_test_partition_stays_sealed_by_default():
    from owr import gd_cache as G

    with pytest.raises(PermissionError):
        G.load_partition("test")
