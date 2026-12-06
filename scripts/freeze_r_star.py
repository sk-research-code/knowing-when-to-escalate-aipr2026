"""Freeze r* (statistics protocol 4, open item 10) on Calibration. CPU only."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from owr import routing as R

ROOT = Path(__file__).resolve().parents[1]
GRID = (0.05, 0.10, 0.20, 0.30, 0.50, 0.75)
R_TARGET = 0.90


def main():
    cal = R.load_routing_data("calibration")
    always = cal.ap(np.ones(len(cal.d), bool))
    retention = {f"{r:.2f}": cal.ap(R.top_r(cal.d, r)) / always for r in GRID}  # AP_S = 0 for novel
    r_star = next(r for r in GRID if retention[f"{r:.2f}"] >= R_TARGET)
    out = {"rule": f"smallest r in {list(GRID)} with O-Delta R(r) >= {R_TARGET} on Calibration",
           "partition": "calibration", "ap50_novel_always": always, "o_delta_retention": retention, "r_star": r_star}
    (ROOT / "outputs/phase8").mkdir(parents=True, exist_ok=True)
    (ROOT / "outputs/phase8/r_star.json").write_text(json.dumps(out, indent=1))
    print(f"always-escalate AP50-novel on Calibration: {always:.4f}")
    for k, v in retention.items():
        print(f"  r={float(k):.0%}: O-Delta R = {v:.3f}")
    print(f"r* = {r_star:.0%}")


if __name__ == "__main__":
    main()
