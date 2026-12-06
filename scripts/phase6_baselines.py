"""Phase 6: simple baselines and Checkpoint C (spec 10, 12, 12.1, 15, 22.C). CPU only."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from owr import router_features as RF
from owr import routing as R
from owr import siglip_cache as SG
from owr.router_defs import CONF_COLS, CONF_STATS, final_output_and_siglip as features
from owr.ovcoco_split import NOVEL_EVAL_IDX
from owr.stats import auroc, ci95, paired_family

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/phase6"
BUDGETS = (0.05, 0.10, 0.20, 0.30, 0.50, 0.75)
B, N_TEST, SEED = 2000, 4836, 20261005  # B per statistics protocol 2


def pick_single(cands: list[str], fc: dict, cal: R.RoutingData) -> tuple[str, int, dict]:
    """Best statistic and direction on Calibration by AP50-novel at r = 30%."""
    res = {f"{c}:{'high' if s > 0 else 'low'}": cal.ap(R.top_r(s * fc[c], R.R_SELECT)) for c in cands for s in (1, -1)}
    best = max(res, key=res.get)
    name, d = best.split(":")
    return name, (1 if d == "high" else -1), res


def main():
    dev, cal = R.load_routing_data("router_dev"), R.load_routing_data("calibration")
    ids_d, fd = features("router_dev")
    ids_c, fc = features("calibration")
    assert (ids_d == dev.image_id).all() and (ids_c == cal.image_id).all()
    siglip_cols = [f"siglip_nov{k:02d}" for k in range(len(NOVEL_EVAL_IDX))]

    scores, chosen = {}, {}
    # single-statistic routers, chosen on Calibration
    for label, cands in (("confidence_single", CONF_STATS), ("count", ("n_det_0.3", "n_det_0.5")),
                         ("unexplained", ("unexplained_0.3", "unexplained_0.5")),
                         ("external_single", ("siglip_max", "siglip_top3"))):
        name, sign, res = pick_single(list(cands), fc, cal)
        scores[label] = sign * fd[name]
        chosen[label] = {"statistic": name, "direction": "high" if sign > 0 else "low", "calibration_ap30": res}
    # spec 10.3 fixes the direction for count (fewest first) and unexplained (largest first): record agreement
    chosen["count"]["spec_direction_ok"] = chosen["count"]["direction"] == "low"
    chosen["unexplained"]["spec_direction_ok"] = chosen["unexplained"]["direction"] == "high"
    # the spec-defined baseline of record, whatever Calibration preferred
    scores["count_fewest_first_spec"] = -fd[chosen["count"]["statistic"]]
    # logistic routers (primary) + Huber-ridge ablation (12.1)
    for label, cols in (("confidence_logistic", CONF_COLS),
                        ("external_logistic", siglip_cols)):
        for kind in ("primary", "ablation"):
            fr = R.fit_router(label, RF.matrix(fd, cols), RF.matrix(fc, cols), dev, cal, kind=kind)
            key = label if kind == "primary" else f"{label}__ablation"
            scores[key] = fr.score(RF.matrix(fd, cols))
            chosen[key] = {"hyper": fr.hyper, "calibration_ap30": fr.calibration_ap30, "n_features": len(cols)}
    scores["o_delta"] = dev.d.copy()

    # --- metrics on Router-dev ---------------------------------------------------------
    y_util, y_pres = dev.y, (dev.n_novel > 0).astype(int)
    rows = {}
    for k, s in scores.items():
        esc30 = R.top_r(s, 0.30)
        rows[k] = {"curve": R.curve(dev, s, BUDGETS), "auroc_utility": auroc(s, y_util),
                   "auroc_presence": auroc(s, y_pres),
                   "precision30_utility": float(y_util[esc30].mean()), "recall30_utility": float(y_util[esc30].sum() / y_util.sum()),
                   "frac_harmful30": float((dev.d[esc30] < 0).mean())}
    # paired bootstrap (protocol 2-3): one shared set of index resamples for every system
    rng = np.random.default_rng(SEED)
    W = [np.bincount(rng.integers(0, len(dev.d), N_TEST), minlength=len(dev.d)).astype(float) for _ in range(B)]
    ablation_pairs = [(k.removesuffix("__ablation"), k) for k in scores if k.endswith("__ablation")]
    need = {(k, 0.30) for k in scores} | {(k, r) for pair in ablation_pairs for k in pair for r in BUDGETS}
    boot = {(k, r): np.array([dev.ap(R.top_r(scores[k], r), w) for w in W]) for k, r in sorted(need)}
    ref = "confidence_logistic" if rows["confidence_logistic"]["curve"]["0.30"] >= rows["confidence_single"]["curve"]["0.30"] else "confidence_single"
    for k in scores:
        for other in (ref, "o_delta"):
            dlt = boot[(k, 0.30)] - boot[(other, 0.30)]
            rows[k][f"vs_{other}_r30"] = {"diff": rows[k]["curve"]["0.30"] - rows[other]["curve"]["0.30"],
                                          "ci95": ci95(dlt)}
    ablation = ablation_family(rows, boot, ablation_pairs)
    lat = json.loads((SG.CACHE_DIR / "latency.json").read_text())
    report = {"partition": "router_dev", "budgets": list(BUDGETS), "B": B, "chosen_on_calibration": chosen,
              "confidence_reference": ref, "prevalence_utility": float(y_util.mean()),
              "prevalence_presence": float(y_pres.mean()), "routers": rows, "siglip_latency": lat,
              "ablation_12_1": ablation, "diagnostics": siglip_diagnostics(fd, dev)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(report, indent=1))
    figure(rows)

    print(f"Router-dev; prevalence utility {y_util.mean():.3f}, presence {y_pres.mean():.3f}; confidence reference = {ref}")
    for k, v in chosen.items():
        print(f"  chosen {k}: { {kk: vv for kk, vv in v.items() if kk != 'calibration_ap30'} }")
    print(f"\n{'router':30} " + " ".join(f"{100 * r:5.0f}%" for r in BUDGETS) + "  AUROC-u AUROC-p  prec30 harm30   vs conf @30 [CI]        vs O-Δ @30 [CI]")
    for k, v in rows.items():
        c = v["curve"]
        vc, vo = v[f"vs_{ref}_r30"], v["vs_o_delta_r30"]
        print(f"{k:30} " + " ".join(f"{c[f'{r:.2f}']:6.3f}" for r in BUDGETS) +
              f"  {v['auroc_utility']:.3f}   {v['auroc_presence']:.3f}   {v['precision30_utility']:.3f}  {v['frac_harmful30']:.3f}"
              f"   {vc['diff']:+.3f} [{vc['ci95'][0]:+.3f},{vc['ci95'][1]:+.3f}]   {vo['diff']:+.3f} [{vo['ci95'][0]:+.3f},{vo['ci95'][1]:+.3f}]")
    print(f"\nSigLIP latency (V100, batch 1): {lat['model_ms_median']:.1f} ms median")
    print("\n12.1 ablation minus primary (secondary family, BH-FDR q=0.05):")
    for t in ablation:
        print(f"  {t['router']:22} r={100 * t['r']:3.0f}%  {t['diff']:+.3f} [{t['ci95'][0]:+.3f},{t['ci95'][1]:+.3f}]  "
              f"p={t['p']:.3f}  BH-significant: {t['bh_significant']}")


def ablation_family(rows, boot, pairs) -> list[dict]:
    """12.1: ablation minus primary, every logistic router x every budget, one BH family."""
    point = {(k, r): rows[k]["curve"][f"{r:.2f}"] for pair in pairs for k in pair for r in BUDGETS}
    tests = paired_family(point, boot, [(abl, prim) for prim, abl in pairs], BUDGETS)
    for t in tests:
        t["router"] = t["b"]
    return tests


def siglip_diagnostics(fd: dict, dev: R.RoutingData) -> dict:
    """Descriptive only (NOT used to choose any router). (a) Column alignment: each class's
    own SigLIP logit vs presence of that class. (b) Why a linear model on raw logits is weak:
    absent-class logits vary a lot, so a sum is noise-dominated while a max is not."""
    from owr.ovcoco_split import NOVEL_CLASSES
    from scripts.tau_sweep import load_gt

    gts = load_gt("router_dev")
    nov = np.column_stack([fd[f"siglip_nov{k:02d}"] for k in range(len(NOVEL_EVAL_IDX))])
    per_class = {}
    for k, c in enumerate(NOVEL_EVAL_IDX):
        y = np.array([int(((gts[int(i)].classes == c) & ~gts[int(i)].crowd).any()) for i in dev.image_id])
        per_class[NOVEL_CLASSES[k]] = auroc(nov[:, k], y)
    y = (dev.n_novel > 0).astype(int)
    return {"per_class_auroc_own_logit": per_class,
            "presence_auroc": {"max_logit": auroc(nov.max(1), y), "sum_logit": auroc(nov.sum(1), y),
                               "sum_sigmoid": auroc((1 / (1 + np.exp(-nov))).sum(1), y)},
            "median_sd_of_logit_on_images_without_novel": float(np.median([nov[y == 0, k].std() for k in range(nov.shape[1])]))}


def figure(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    rs = [100 * r for r in BUDGETS]
    style = {"o_delta": ("O-Δ (utility oracle)", "k", "-"), "confidence_logistic": ("confidence (logistic)", "C2", "-"),
             "confidence_single": ("confidence (best single)", "C2", ":"), "count": ("most detections", "C4", "-"),
             "unexplained": ("unexplained area", "C5", "-"), "count_fewest_first_spec": ("fewest detections (spec 10.3)", "C4", ":"),
             "external_logistic": ("SigLIP (logistic, novel names)", "C0", "--"),
             "external_single": ("SigLIP max (novel names)", "C0", "-")}
    for k, (lab, col, ls) in style.items():
        ax.plot(rs, [rows[k]["curve"][f"{r:.2f}"] for r in BUDGETS], ls, color=col, marker="o", ms=3, label=lab)
    ax.plot(rs, [0.71 * r for r in BUDGETS], "--", color="gray", lw=0.8, label="random (expected)")
    ax.set_xlabel("invocation rate r (% of images escalated)")
    ax.set_ylabel("AP50-novel (Router-dev)")
    ax.set_title("Phase 6 baselines", fontsize=10)
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(ROOT / "docs/figures/phase6_baselines.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
