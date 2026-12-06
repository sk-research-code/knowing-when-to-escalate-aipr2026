"""Phase 7: internal routers, combined router, Checkpoint D (spec 11-13, 13.1, 12.1, 22.D)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from owr import internal_features as IF
from owr import router_features as RF
from owr import routing as R
from owr import specialist_cache as S
from owr.stats import auroc, paired_family
from owr.router_defs import FEAT_CACHE, all_features as load_features, internal_names, learned_routers

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/phase7"
BUDGETS = (0.05, 0.10, 0.20, 0.30, 0.50, 0.75)
B, N_TEST, SEED = 2000, 4836, 20261008


def family_correlations(fd: dict, rungs: dict) -> dict:
    """13: correlation between families, via each family's first principal component."""
    pcs = {}
    for fam in ("confidence", "query", "dynamics", "novelty"):
        X = RF.matrix(fd, rungs[fam])
        Z = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
        pcs[fam] = Z @ np.linalg.svd(Z, full_matrices=False)[2][0]
    fams = list(pcs)
    return {f"{a}~{b}": float(abs(np.corrcoef(pcs[a], pcs[b])[0, 1])) for i, a in enumerate(fams) for b in fams[i + 1:]}


def single_feature_auroc(fd: dict, names: list[str], dev: R.RoutingData) -> dict:
    """Descriptive (22.1): each internal feature alone, direction-free AUROC = max(a, 1-a)."""
    y_u, y_p = dev.y, (dev.n_novel > 0).astype(int)
    out = {}
    for n in names:
        a_u, a_p = auroc(fd[n], y_u), auroc(fd[n], y_p)
        out[n] = {"utility": max(a_u, 1 - a_u), "presence": max(a_p, 1 - a_p), "sign": "+" if a_u >= 0.5 else "-"}
    return dict(sorted(out.items(), key=lambda kv: -kv[1]["utility"]))


def main():
    dev, cal = R.load_routing_data("router_dev"), R.load_routing_data("calibration")
    novelty = None
    if not all((FEAT_CACHE / f"{p}.npz").exists() for p in ("router_dev", "calibration")):
        print("fitting novelty model on the Specialist-train bank ...", flush=True)
        novelty = IF.NoveltyModel().fit(S.load_bank())
    ids_d, fd = load_features("router_dev", novelty)
    ids_c, fc = load_features("calibration", novelty)
    assert (ids_d == dev.image_id).all() and (ids_c == cal.image_id).all()
    internal = internal_names(fd)
    rungs = learned_routers(fd)

    scores, insample, chosen = {"external": fd["siglip_max"], "o_delta": dev.d.copy()}, {}, {}
    for name, cols in rungs.items():
        Xd, Xc = RF.matrix(fd, cols), RF.matrix(fc, cols)
        for kind in ("primary", "ablation"):
            fr = R.fit_router(name, Xd, Xc, dev, cal, kind=kind)
            key = name if kind == "primary" else f"{name}__ablation"
            scores[key] = R.oof_scores(fr, Xd, dev)
            insample[key] = fr.score(Xd)
            chosen[key] = {"hyper": fr.hyper, "calibration_ap30": fr.calibration_ap30, "n_features": len(cols)}
        print(f"  fit {name:12} ({len(cols)} features): Calibration AP@30 {chosen[name]['calibration_ap30']:.3f}", flush=True)

    # --- point metrics (OOF) -----------------------------------------------------------
    y_u, y_p = dev.y, (dev.n_novel > 0).astype(int)
    point, rows = {}, {}
    for k, s in scores.items():
        c = R.curve(dev, s, BUDGETS)
        point.update({(k, r): c[f"{r:.2f}"] for r in BUDGETS})
        esc = R.top_r(s, 0.30)
        rows[k] = {"curve": c, "auroc_utility": auroc(s, y_u), "auroc_presence": auroc(s, y_p),
                   "frac_harmful30": float((dev.d[esc] < 0).mean())}
        if k in insample:
            rows[k]["insample_ap30"] = dev.ap(R.top_r(insample[k], 0.30))

    # --- paired bootstrap, one shared set of resamples ---------------------------------
    rng = np.random.default_rng(SEED)
    W = [np.bincount(rng.integers(0, len(dev.d), N_TEST), minlength=len(dev.d)).astype(float) for _ in range(B)]
    systems = [k for k in scores if k != "o_delta"]
    boot = {}
    for i, k in enumerate(systems):
        for r in BUDGETS:
            esc = R.top_r(scores[k], r)
            boot[(k, r)] = np.array([dev.ap(esc, w) for w in W])
        print(f"  bootstrap {i + 1}/{len(systems)} {k}", flush=True)
    esc = R.top_r(scores["o_delta"], 0.30)
    boot[("o_delta", 0.30)] = np.array([dev.ap(esc, w) for w in W])

    learned = [n for n in rungs]
    fam_ladder = paired_family(point, boot, [(n, "confidence") for n in learned if n not in ("confidence", "combined")]
                               + [("external", "confidence")], BUDGETS)
    fam_131 = paired_family(point, boot, [("combined", "external"), ("combined", "+novelty")], BUDGETS)
    fam_121 = paired_family(point, boot, [(f"{n}__ablation", n) for n in learned], BUDGETS)
    gap = boot[("o_delta", 0.30)] - boot[("+novelty", 0.30)]

    report = {"partition": "router_dev", "scoring": "5-fold out-of-fold; hyperparameters on Calibration",
              "budgets": list(BUDGETS), "B": B, "chosen_on_calibration": chosen, "routers": rows,
              "novelty_bank_budget": novelty.budget if novelty else "features loaded from cache",
              "families": {"ladder_vs_confidence": fam_ladder, "combined_13_1": fam_131, "ablation_12_1": fam_121},
              "proposed_gap_to_o_delta_r30": {"diff": point[("o_delta", 0.30)] - point[("+novelty", 0.30)],
                                              "ci95": [float(np.quantile(gap, 0.025)), float(np.quantile(gap, 0.975))]},
              "family_correlations": family_correlations(fd, rungs),
              "single_feature_auroc": single_feature_auroc(fd, internal, dev)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(report, indent=1))
    figure(rows)
    summarise(report)


def summarise(rep: dict) -> None:
    rows = rep["routers"]
    print(f"\n{'router':22} " + " ".join(f"{100 * r:5.0f}%" for r in BUDGETS) + "  AUROC-u AUROC-p harm30  in-sample@30")
    for k, v in rows.items():
        if k.endswith("__ablation"):
            continue
        c = v["curve"]
        ins = f"{v['insample_ap30']:.3f}" if "insample_ap30" in v else "  -  "
        print(f"{k:22} " + " ".join(f"{c[f'{r:.2f}']:6.3f}" for r in BUDGETS) +
              f"  {v['auroc_utility']:.3f}   {v['auroc_presence']:.3f}  {v['frac_harmful30']:.3f}   {ins}")
    for fam, tests in rep["families"].items():
        print(f"\n{fam} (BH-FDR q=0.05)")
        for t in tests:
            if t["r"] in (0.10, 0.30, 0.50) or t["bh_significant"]:
                print(f"  {t['a']:22} - {t['b']:12} r={100 * t['r']:3.0f}%  {t['diff']:+.3f} "
                      f"[{t['ci95'][0]:+.3f},{t['ci95'][1]:+.3f}]  p={t['p']:.4f}  {'*' if t['bh_significant'] else ''}")
    g = rep["proposed_gap_to_o_delta_r30"]
    print(f"\nO-Delta - Proposed @30%: {g['diff']:+.3f} [{g['ci95'][0]:+.3f},{g['ci95'][1]:+.3f}]")
    print(f"family correlations: {rep['family_correlations']}")
    top = list(rep["single_feature_auroc"].items())[:8]
    print("top single internal features (utility AUROC): " + ", ".join(f"{n} {v['utility']:.3f}{v['sign']}" for n, v in top))


def figure(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    rs = [100 * r for r in BUDGETS]
    a = ax[0]
    for k, lab, col, ls in (("o_delta", "O-Δ (oracle)", "k", "-"), ("combined", "combined (internal + SigLIP)", "C3", "-"),
                            ("external", "SigLIP max (novel names)", "C0", "-"), ("+novelty", "full internal (Proposed)", "C1", "-"),
                            ("confidence", "confidence", "C2", "-")):
        a.plot(rs, [rows[k]["curve"][f"{r:.2f}"] for r in BUDGETS], ls, color=col, marker="o", ms=3, label=lab)
    a.plot(rs, [0.71 * r for r in BUDGETS], "--", color="gray", lw=0.8, label="random (expected)")
    a.set_title("Headline routers (Router-dev, out-of-fold)", fontsize=10)
    b = ax[1]
    for k, col in (("confidence", "C2"), ("query", "C4"), ("dynamics", "C5"), ("novelty", "C6"),
                   ("conf+query", "C7"), ("+dynamics", "C8"), ("+novelty", "C1")):
        b.plot(rs, [rows[k]["curve"][f"{r:.2f}"] for r in BUDGETS], "-", color=col, marker="o", ms=3, label=k)
    b.plot(rs, [0.71 * r for r in BUDGETS], "--", color="gray", lw=0.8, label="random (expected)")
    b.set_title("13 ablation ladder (each family alone, then cumulative)", fontsize=10)
    for x in ax:
        x.set_xlabel("invocation rate r (% of images escalated)")
        x.set_ylabel("AP50-novel")
        x.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(ROOT / "docs/figures/phase7_internal.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
