"""Render paper displays from frozen reports only; no inference or AP recomputation."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/displays"
BUDGETS = (.05, .10, .20, .30, .50, .75)
STYLES = {
    "confidence": ("Confidence", "#555555", "o", "--"),
    "novelty": ("Representation atypicality only", "#0072B2", "s", "-"),
    "+novelty": ("Full internal", "#D55E00", "^", "-"),
    "e1_base_mismatch": ("Base-name SigLIP (E1)", "#009E73", "D", "-."),
    "e2_embed_distance": ("Embedding-distance SigLIP (E2)", "#CC79A7", "v", ":"),
    "external": ("Named SigLIP", "#0072B2", "s", "-"),
    "combined": ("Internal + named SigLIP", "#D55E00", "^", "-"),
}


def contrast(report, a, b, budget, family):
    return next(t for t in report["families"][family]
                if (t["a"], t["b"], t["r"]) == (a, b, budget))


def category_rows(report):
    rows = []
    for split, data in report["disjoint"].items():
        for label, a, b, sign in [
            ("Full internal minus confidence", "+novelty", "confidence", 1),
            ("E1 minus full internal", "+novelty", "e1_base_mismatch", -1),
        ]:
            test = next(t for t in data["family"]
                        if (t["a"], t["b"], t["r"]) == (a, b, .5))
            low, high = test["ci95"]
            if sign < 0:
                low, high = -high, -low
            rows.append({"split": split, "comparison": label,
                         "difference_points": 100 * sign * test["diff"],
                         "low_points": 100 * low, "high_points": 100 * high,
                         "bh_significant": test["bh_significant"]})
    return rows


def save(fig, name):
    for suffix in ("svg", "pdf"):
        path = OUTPUT / f"{name}.{suffix}"
        fig.savefig(path, bbox_inches="tight")
        if suffix == "svg":
            lines = path.read_text(encoding="utf-8").splitlines()
            path.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")
    plt.close(fig)


def budget_plot(report, compact=False):
    fig, axes = plt.subplots(2 if compact else 1, 1 if compact else 2,
                             figsize=(5, 6.0) if compact else (11, 5.5),
                             sharex=True, sharey=True)
    panels = [
        ("(a) No novel names supplied to router",
         ["confidence", "novelty", "+novelty", "e1_base_mismatch", "e2_embed_distance"]),
        ("(b) Novel names supplied to router", ["confidence", "external", "combined"]),
    ]
    for axis, (title, routers) in zip(axes, panels):
        axis.axhline(report["always_escalate_ap50_novel"], color="#777777", lw=1, ls=":")
        axis.axvline(50, color="#bbbbbb", lw=1, ls="--", zorder=0)
        for key in routers:
            label, color, marker, linestyle = STYLES[key]
            if key == "confidence" and axis is axes[1]:
                label += " (reference; no novel names)"
            values = [report["curves"][key][f"{budget:.2f}"] for budget in BUDGETS]
            axis.plot([100*b for b in BUDGETS], values, label=label,
                      color=color, marker=marker, ls=linestyle, lw=1.7, ms=5)
        axis.set(title=title, xlabel="Images escalated (%)", xticks=[5, 10, 20, 30, 50, 75],
                 ylim=(0, .78), xlim=(2, 78))
        axis.grid(axis="y", alpha=.2)
        axis.legend(loc="upper left", bbox_to_anchor=(0, -.18), frameon=False, fontsize=8)
    axes[0].set_ylabel("Novel-class AP50")
    axes[0].text(4, .742, "Always escalate (100% calls)", fontsize=8, color="#555555")
    fig.subplots_adjust(bottom=.18 if compact else .32, wspace=.08,
                        hspace=1.0 if compact else .2)
    save(fig, "fig2_budget_lncs" if compact else "fig2_budget")


def category_plot(rows, compact=False):
    fig, axes = plt.subplots(2 if compact else 1, 1 if compact else 2,
                             figsize=(5, 5.4) if compact else (10.5, 3.8), sharey=True)
    for axis, label, color in zip(axes, sorted({r["comparison"] for r in rows}, reverse=True),
                                  ["#D55E00", "#009E73"]):
        selected = [r for r in rows if r["comparison"] == label]
        for index, row in enumerate(selected):
            value = row["difference_points"]
            axis.errorbar(value, index,
                          xerr=[[value-row["low_points"]], [row["high_points"]-value]],
                          fmt="o", color=color, capsize=4, ms=7,
                          markerfacecolor=color if row["bh_significant"] else "white")
        axis.axvline(0, color="#777777", lw=1)
        axis.set(title=label, xlabel="AP50 difference (AP points)", yticks=range(5),
                 yticklabels=[f"Partition {r['split']}" for r in selected], ylim=(4.5, -.5))
        axis.grid(axis="x", alpha=.2)
    fig.tight_layout()
    save(fig, "fig3_categories_lncs" if compact else "fig3_categories")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report = json.loads((ROOT / "artifacts/final_report.json").read_text(encoding="utf-8"))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "svg.fonttype": "none", "pdf.fonttype": 42})
    budget_plot(report, compact=True)
    category_plot(category_rows(report), compact=True)
    print(f"Recreated budget and category plots in {OUTPUT}")


if __name__ == "__main__":
    main()
