"""Regenerate compact result tables from supplied reports (no AP recomputation)."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    "confidence": "Confidence", "query": "Query uncertainty", "dynamics": "Decoder dynamics",
    "novelty": "Atypicality", "+novelty": "Full internal",
    "e1_base_mismatch": "Base-name SigLIP (E1)",
    "e2_embed_distance": "Embedding-distance SigLIP (E2)",
    "external": "Named SigLIP", "combined": "Internal + named SigLIP",
    "random": "Random (20-seed mean)", "o_delta": "Outcome-informed utility",
    "count_fewest_first": "Fewest detections", "unexplained": "Uncovered area",
    "o_presence": "Ground-truth novel presence",
}
BUDGETS = ["0.05", "0.10", "0.20", "0.30", "0.50", "0.75"]


def table(headers, rows):
    return "\n".join(["| " + " | ".join(map(str, row)) + " |"
                      for row in [headers, ["---"] * len(headers), *rows]])


def render(report):
    primary = report["PRIMARY"]
    low, high = primary["ci95"]
    parts = ["# Reference results", "Generated from the supplied final report; no metrics are recomputed.",
             f"Primary full-internal minus confidence: **{100*primary['diff']:+.2f} AP points** "
             f"(95% CI [{100*low:.2f}, {100*high:.2f}], p = {primary['p']:.3f}).",
             f"Always-escalate novel AP50: **{report['always_escalate_ap50_novel']:.5f}**.",
             "## AP50 across call budgets", "AP levels use the 0–1 scale.",
             table(["Router", "5%", "10%", "20%", "30%", "50%", "75%"],
                   [[label] + [f"{report['curves'][key][b]:.5f}" for b in BUDGETS]
                    for key, label in LABELS.items() if key in report["curves"]]),
             "Utility and novel-presence rankings use outcomes unavailable at deployment; neither is an AP ceiling.",
             "## Random-ranking variability",
             table(["Statistic", *BUDGETS], [["20-seed SD"] +
                   [f"{report['random_seed_sd'][b]:.5f}" for b in BUDGETS]]),
             "This is variation across random rankings, not an image-bootstrap confidence interval.",
             "## Category-restricted fitting at 50% calls",
             "Partitions share utility calibration and overlap; they are not independent replications.",
             table(["Partition", "Confidence", "Atypicality", "Full internal", "E1"],
                   [[key] + [f"{value['curves'][router]['0.50']:.5f}" for router in
                             ["confidence", "novelty", "+novelty", "e1_base_mismatch"]]
                    for key, value in report["disjoint"].items()]),
             "## Secondary paired comparisons at 50% calls",
             "Differences and marginal intervals are AP points; BH flags retain the paper's family definitions."]
    rows = []
    for family, tests in report["families"].items():
        for test in tests:
            if test["r"] != .5:
                continue
            low, high = test["ci95"]
            rows.append([family, test["a"] + " − " + test["b"],
                         f"{100*test['diff']:+.2f}", f"[{100*low:+.2f}, {100*high:+.2f}]",
                         "Yes" if test["bh_significant"] else "No"])
    parts.append(table(["Family", "Contrast (report keys)", "Difference", "95% CI", "BH significant"], rows))
    return "\n\n".join(parts) + "\n"


def main():
    report = json.loads((ROOT / "artifacts/final_report.json").read_text(encoding="utf-8"))
    output = ROOT / "outputs/displays/results.md"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render(report), encoding="utf-8")
    print(f"Created {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
