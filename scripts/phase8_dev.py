"""Phase 8, development side: freeze every router; name-free scores and category-disjoint"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from owr import evaluation as EV
from owr import external_scores as E
from owr import frozen as FZ
from owr import gd_cache as G
from owr import internal_features as IF
from owr import router_features as RF
from owr import routing as R
from owr import siglip_cache as SG
from owr import specialist_cache as S
from owr.ovcoco_split import EVAL_CLASSES
from owr.partitioning import build_category_splits
from owr.router_defs import DISJOINT_LEARNED, PROPOSED, all_features, learned_routers
from scripts.tau_sweep import load_gt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/phase8"
N_TEST = 4836
SEED = 20261011
EV_IDX = {n: i for i, n in enumerate(EVAL_CLASSES)}
FROZEN_SINGLES = {  # spec 10.3 / 10.4 parameter-free baselines; statistic + direction from Phase 6 (Calibration)
    "external": ("siglip_max", 1), "count_fewest_first": ("n_det_0.5", -1), "unexplained": ("unexplained_0.5", 1)}


def has_novel_gt(gts: dict, ids) -> np.ndarray:
    """Any novel annotation at all, crowd included: the E2 reference must contain no novel object."""
    return np.array([len(gts[int(i)].classes) > 0 for i in ids])


def siglip(partition: str):
    sg = SG.load_partition(partition, keys=("image_id", "sim_eval", "image_embed"))
    return sg["image_id"], sg["sim_eval"], sg["image_embed"]


def ids_hash(ids) -> str:
    return hashlib.sha256(np.asarray(ids, np.int64).tobytes()).hexdigest()[:16]


def contains(gts: dict, ids, classes) -> np.ndarray:
    return np.array([np.isin(gts[int(i)].classes, classes).any() for i in ids])


def main(jobs: int = 2):
    OUT.mkdir(parents=True, exist_ok=True)
    gts = {p: load_gt(p) for p in ("router_dev", "calibration")}
    caches = {p: G.load_partition(p) for p in ("router_dev", "calibration")}
    dev, cal = (R.build_routing_data(p, cache=caches[p], gts=gts[p]) for p in ("router_dev", "calibration"))
    ids_d, fd = all_features("router_dev", None)
    ids_c, fc = all_features("calibration", None)
    assert (ids_d == dev.image_id).all() and (ids_c == cal.image_id).all()
    novelty, worst = novelty_determinism(fd, fc, dev, cal)

    # --- 2. name-free scores -------------------------------------------------------------
    sid_d, sim_d, emb_d = siglip("router_dev")
    sid_c, sim_c, emb_c = siglip("calibration")
    assert (sid_d == ids_d).all() and (sid_c == ids_c).all()
    hn_d = has_novel_gt(gts["router_dev"], ids_d)
    for f, sim, emb, is_dev in ((fd, sim_d, emb_d, True), (fc, sim_c, emb_c, False)):
        f.update(E.name_free_scores(sim, emb, emb_d, hn_d, target_is_router_dev=is_dev))
    e2_ref = ids_d[E.e2_reference(emb_d, hn_d)]
    print(f"E2 reference: {len(e2_ref)} Router-dev images with no novel GT ({len(e2_ref) / len(ids_d):.1%})", flush=True)

    # --- 1. freeze main-comparison routers --------------------------------------------------
    p7 = json.loads((ROOT / "outputs/phase7/report.json").read_text())["chosen_on_calibration"]
    rungs = learned_routers(fd)
    frozen_main, oof = {}, {}
    for name, cols in rungs.items():
        Xd, Xc = RF.matrix(fd, cols), RF.matrix(fc, cols)
        for kind in ("primary", "ablation"):
            key = name if kind == "primary" else f"{name}__ablation"
            fr = R.fit_router(key, Xd, Xc, dev, cal, kind=kind)
            assert fr.hyper == p7[key]["hyper"], (key, fr.hyper, p7[key]["hyper"])
            frozen_main[key] = FZ.freeze_linear(fr, cols, fit_on="router_dev (all 8,000)")
            if key in (PROPOSED, "confidence", "novelty"):
                oof[key] = R.oof_scores(fr, Xd, dev)
    for name, (feat, sign) in FROZEN_SINGLES.items():
        frozen_main[name] = FZ.freeze_single(feat, sign)
    for name in ("e1_base_mismatch", "e2_embed_distance"):
        frozen_main[name] = FZ.freeze_single(name, 1, spec="10.5.1")
    print(f"froze {len(frozen_main)} main-comparison routers; hyperparameters match Phase 7", flush=True)

    # dev readout for E1 / E2 (learned routers out-of-fold, as in Phase 7)
    sc = {k: oof[k] for k in ("confidence", "novelty", PROPOSED)}
    sc.update({k: FZ.score(frozen_main[k], fd) for k in ("external", "e1_base_mismatch", "e2_embed_distance")})
    sc["o_delta"] = dev.d
    fams = {"name_free_vs_routers": [("e1_base_mismatch", "confidence"), ("e2_embed_distance", "confidence"),
                                     (PROPOSED, "e1_base_mismatch"), (PROPOSED, "e2_embed_distance")],
            "cost_of_names": [("external", "e1_base_mismatch")]}
    point, boot, fam = EV.run_comparisons(dev, sc, fams, N_TEST, SEED, n_jobs=jobs)
    main_dev = {"curves": EV.curves(point, sc), "families": fam,
                "metrics": {k: EV.routing_metrics(dev, sc[k]) for k in ("e1_base_mismatch", "e2_embed_distance")}}
    print_curves("main comparison, Router-dev (learned routers out-of-fold)", main_dev["curves"])

    # --- 3. category-disjoint ---------------------------------------------------------------
    disjoint_frozen, disjoint_dev = {}, {}
    for sp in build_category_splits():
        dn = [EV_IDX[c] for c in sp.dev_novel]
        tn = [EV_IDX[c] for c in sp.test_novel]
        keep_d = ~contains(gts["router_dev"], ids_d, tn)
        keep_c = ~contains(gts["calibration"], ids_c, tn)
        dev_dn = R.build_routing_data("router_dev", dn, cache=caches["router_dev"], gts=gts["router_dev"])
        cal_dn = R.build_routing_data("calibration", dn, cache=caches["calibration"], gts=gts["calibration"])
        dev_tn = R.build_routing_data("router_dev", tn, cache=caches["router_dev"], gts=gts["router_dev"])
        dev_s, cal_s = dev_dn.subset(keep_d), cal_dn.subset(keep_c)
        routers, scores = {}, {}
        for name in DISJOINT_LEARNED:
            cols = rungs[name]
            Xd, Xc = RF.matrix(fd, cols), RF.matrix(fc, cols)
            fr = R.fit_router(name, Xd[keep_d], Xc[keep_c], dev_s, cal_s)
            routers[name] = FZ.freeze_linear(fr, cols, fit_on=f"router_dev surviving ({int(keep_d.sum())})")
            scores[name] = R.oof_scores(fr, Xd, dev_dn, train_mask=keep_d)
        for k in ("e1_base_mismatch", "e2_embed_distance"):
            scores[k] = fd[k]
        scores["random"] = EV.random_scores(len(ids_d))
        scores["o_delta"] = dev_tn.d
        point, boot, fam = EV.run_comparisons(dev_tn, scores, {"split": disjoint_pairs()}, N_TEST, SEED + sp.index,
                                              n_jobs=jobs)
        disjoint_frozen[str(sp.index)] = {"fingerprint": sp.fingerprint(), "dev_novel": list(sp.dev_novel),
                                          "test_novel": list(sp.test_novel), "routers": routers,
                                          "router_dev_kept": int(keep_d.sum()), "calibration_kept": int(keep_c.sum()),
                                          "dev_novel_positive": int(dev_s.y.sum())}
        disjoint_dev[str(sp.index)] = {"curves": EV.curves(point, scores), "family": fam["split"],
                                       "test_novel_images_router_dev": int((dev_tn.n_novel > 0).sum()),
                                       "hyper": {k: v["hyper"] for k, v in routers.items()}}
        print_curves(f"split {sp.index} ({sp.fingerprint()}): Router-dev vs Test-novel, kept {int(keep_d.sum())}",
                     disjoint_dev[str(sp.index)]["curves"])
    all_tests = [t for v in disjoint_dev.values() for t in v["family"]]
    votes = [EV.vote_count(all_tests, a, b, r) for a, b in disjoint_pairs() for r in (0.30, 0.50)]

    frozen = {"spec": "v0.2.20", "r_star": json.loads((OUT / "r_star.json").read_text())["r_star"],
              "tau": R.TAU, "proposed": PROPOSED, "main": frozen_main, "disjoint": disjoint_frozen,
              "novelty_model": {"bank": "cache/specialist_bank", "budget": novelty.budget, "seed": novelty.seed},
              "e2_reference": {"partition": "router_dev", "rule": "no novel GT (crowd included)", "k": E.K_E2,
                               "n": int(len(e2_ref)), "ids_sha256_16": ids_hash(e2_ref)}}
    (OUT / "frozen_routers.json").write_text(json.dumps(frozen, indent=1))
    report = {"main_dev": main_dev, "disjoint_dev": disjoint_dev, "disjoint_votes_dev": votes,
              "novelty_determinism_max_rel_diff": worst,
              "note": "development data only; learned routers scored out-of-fold"}
    (OUT / "dev_report.json").write_text(json.dumps(report, indent=1))
    print("\nvote counts on Router-dev (splits whose paired 95% CI excludes zero):")
    for v in votes:
        print(f"  {v['pair']:38} r={v['r']:.0%}: above 0 in {v['ci_above_zero']}/5, below 0 in {v['ci_below_zero']}/5")


def novelty_determinism(fd: dict, fc: dict, dev: R.RoutingData, cal: R.RoutingData):
    """4. final_eval refits the novelty model from the bank: it must reproduce the cached
    Calibration features up to float32 rounding (relative 1e-4) and give the Proposed router
    exactly the same escalation sets. Run first, so a failure costs a minute, not the run."""
    novelty = IF.NoveltyModel().fit(S.load_bank())
    _, f_chk = IF.extract_partition("calibration", novelty)
    rel = {k: float(np.max(np.abs(f_chk[k] - fc[k])) / (np.abs(fc[k]).mean() + 1e-12)) for k in f_chk}
    worst = max(rel.values())
    assert worst < 1e-4, f"novelty features not reproducible: max relative diff {worst:.2e}"
    cols = learned_routers(fd)[PROPOSED]
    fr = R.fit_router(PROPOSED, RF.matrix(fd, cols), RF.matrix(fc, cols), dev, cal)
    s_cached, s_refit = fr.score(RF.matrix(fc, cols)), fr.score(RF.matrix({**fc, **f_chk}, cols))
    for r in EV.BUDGETS:
        assert (R.top_r(s_cached, r) == R.top_r(s_refit, r)).all(), f"Proposed escalations change at r={r}"
    print(f"novelty refit: max relative feature diff {worst:.1e}; Proposed escalations identical at every budget",
          flush=True)
    return novelty, worst


def disjoint_pairs():
    """Category-disjoint comparisons (one BH family per split): Proposed and novelty-only vs
    confidence, and Proposed vs each name-free external score (10.5.1, 13.3)."""
    return [(PROPOSED, "confidence"), ("novelty", "confidence"), (PROPOSED, "e1_base_mismatch"),
            (PROPOSED, "e2_embed_distance")]


def print_curves(title: str, curves: dict) -> None:
    print(f"\n{title}\n{'system':22} " + " ".join(f"{100 * r:5.0f}%" for r in EV.BUDGETS))
    for k, c in curves.items():
        print(f"{k:22} " + " ".join(f"{c.get(f'{r:.2f}', float('nan')):6.3f}" for r in EV.BUDGETS))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    main(ap.parse_args().jobs)
