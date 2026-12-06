"""Portable release preparation, frozen artifacts, and lightweight result checks."""
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from owr.utility import ImageGT
from scripts import prepare, results

ROOT = Path(__file__).resolve().parents[1]


def test_frozen_reference_hashes():
    manifest = json.loads((ROOT / "artifacts/source_manifest.json").read_text())
    for name, expected in manifest["sha256"].items():
        if name.startswith("artifacts/") or name.startswith("outputs/"):
            assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected


def test_table_primary_values(tmp_path, monkeypatch):
    monkeypatch.setattr(results, "ROOT", tmp_path)
    report = Path("artifacts/final_report.json")
    (tmp_path / report.parent).mkdir()
    (tmp_path / report).write_bytes((ROOT / report).read_bytes())

    results.main()

    text = (tmp_path / "outputs/displays/results.md").read_text(encoding="utf-8")
    assert "+3.24 AP points" in text and "0.011" in text
    assert "0.50221" in text and "0.65535" in text


def test_local_import_dependencies_are_present():
    for folder in ["owr", "scripts"]:
        for path in (ROOT / folder).glob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom) and node.module:
                    parts = node.module.split(".")
                    if parts[0] not in {"owr", "scripts"}:
                        continue
                    if len(parts) > 1:
                        assert (ROOT.joinpath(*parts).with_suffix(".py")).exists(), (path, parts)
                    else:
                        for alias in node.names:
                            assert (ROOT / parts[0] / f"{alias.name}.py").exists()


def test_prepare_preserves_empty_images_and_crowd(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare, "ROOT", tmp_path)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/specialist.yml.in").write_text(
        "output_dir: ${ROOT}/runs/specialist/main\n")
    (tmp_path / "data/annotations").mkdir(parents=True)
    (tmp_path / "data/annotations/instances_train2017.json").write_text("{}")
    (tmp_path / "outputs/phase1").mkdir(parents=True)
    for partition in ["router_dev", "calibration"]:
        (tmp_path / f"outputs/phase1/split_{partition}.json").write_text("[1, 2]")
    monkeypatch.setattr(prepare, "novel_gt", lambda *args: {
        1: ImageGT(np.array([[1, 2, 3, 4]]), np.array([48]), np.array([True])),
        2: ImageGT(np.empty((0, 4)), np.array([], int), np.array([], bool)),
    })
    prepare.configure()
    prepare.development_gt()
    result = json.loads((tmp_path / "outputs/phase3/novel_gt_calibration.json").read_text())
    assert result["images"] == {"1": [[1., 2., 3., 4., 48, 1]], "2": []}


def test_reference_output_is_rejected(monkeypatch):
    from scripts import final_eval
    monkeypatch.setattr("sys.argv", ["final_eval", "--output-dir", str(ROOT / "artifacts")])
    with pytest.raises(SystemExit) as error:
        final_eval.main()
    assert error.value.code == 2
