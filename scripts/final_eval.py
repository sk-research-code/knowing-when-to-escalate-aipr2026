"""THE final evaluation on val2017 (spec 4.5). Run once, after explicit sign-off."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import traceback
from pathlib import Path

import numpy as np

from owr import evaluation as EV
from owr import external_scores as E
from owr import frozen as FZ
from owr import gd_cache as G
from owr import internal_features as IF
from owr import routing as R
from owr import siglip_cache as SG
from owr import specialist_cache as S
from owr.cache_io import partition_ids
from owr.coco_data import load_coco_split
from owr.gt import novel_gt
from owr.ovcoco_split import EVAL_CLASSES
from owr.router_defs import all_features
from scripts.tau_sweep import load_gt

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "artifacts/frozen_routers.json"
OUT = ROOT / "outputs/reproduction"
LATENCY = ROOT / "artifacts/latency.json"
LOG = OUT / "run_log.jsonl"
DONE = OUT / "RUN_COMPLETE"
VAL_ANN = ROOT / "data/annotations/instances_val2017.json"
TRAIN_ANN = ROOT / "data/annotations/instances_train2017.json"
ANN = {"test": VAL_ANN, "router_dev": TRAIN_ANN, "calibration": TRAIN_ANN}
SEED = 20261012
EV_IDX = {n: i for i, n in enumerate(EVAL_CLASSES)}


# --- run discipline ------------------------------------------------------------------------


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_record(outcome: str, **extra) -> dict:
    rec = {"timestamp": dt.datetime.now(dt.timezone.utc).isoformat(), "git_sha": git("rev-parse", "HEAD"),
           "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
           "config_sha256": sha256(FROZEN) if FROZEN.exists() else None, "output_dir": str(OUT), "outcome": outcome,
           **extra}
    OUT.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as fh:
        fh.write(json.dumps(rec) + "\n")
    return rec


def preflight(signed_off: bool) -> None:
    if not signed_off:
        run_record("refused: no --i-have-sign-off")
        raise SystemExit("final_eval opens the sealed test set. Re-run with --i-have-sign-off after sign-off.")
    if DONE.exists():
        run_record("refused: a completed final run already exists")
        raise SystemExit(f"{DONE} exists: the test set has been evaluated. Repeated evaluation is prohibited (spec 4.5).")
    if git("status", "--porcelain", "--untracked-files=no"):
        run_record("refused: dirty git tree")
        raise SystemExit("commit everything first: the run log must point at the exact code that ran.")
    if not FROZEN.exists():
        run_record("refused: no frozen routers")
        raise SystemExit("run scripts/phase8_dev.py first.")


# --- data -----------------------------------------------------------------------------------


def test_features(frozen: dict, partition: str = "test", out: Path = OUT) -> tuple[np.ndarray, dict]:
    """Features with the frozen novelty bank, plus E1 / E2 against the frozen reference."""
    unseal = partition == "test"
    novelty = IF.NoveltyModel(seed=frozen["novelty_model"]["seed"]).fit(S.load_bank())
    assert novelty.budget == frozen["novelty_model"]["budget"], "novelty bank differs from development"
    ids, f = all_features(partition, novelty, unseal=unseal, cache_dir=out / "features")
    sg = SG.load_partition(partition, unseal=unseal, keys=("image_id", "sim_eval", "image_embed"))
    dev_sg = SG.load_partition("router_dev", keys=("image_id", "image_embed"))
    dev_gt = load_gt("router_dev")
    hn = np.array([len(dev_gt[int(i)].classes) > 0 for i in dev_sg["image_id"]])
    ref = dev_sg["image_id"][E.e2_reference(dev_sg["image_embed"], hn)]
    ref_hash = hashlib.sha256(np.asarray(ref, np.int64).tobytes()).hexdigest()[:16]
    assert ref_hash == frozen["e2_reference"]["ids_sha256_16"], "E2 reference set differs from the frozen one"
    assert (sg["image_id"] == ids).all()
    f.update(E.name_free_scores(sg["sim_eval"], sg["image_embed"], dev_sg["image_embed"], hn, target_is_router_dev=False))
    return ids, f


def composition(ids, ann: Path = VAL_ANN) -> dict[str, np.ndarray]:
    """Spec 4.2.1 subsets of the test set (by evaluated GT, crowd excluded)."""
    val = load_coco_split(ann, ann.stem)
    comp = np.array([val.composition(int(i)) for i in ids])
    return {c: comp == c for c in ("base-only", "mixed", "novel-only", "empty")}


# --- evaluation -----------------------------------------------------------------------------


def evaluate(frozen: dict, n_jobs: int, partition: str = "test", out_dir: Path = OUT, B: int = EV.B) -> dict:
    """``partition`` is "test" for the real run; a development partition only for rehearsal."""
    ids, f = test_features(frozen, partition, out_dir)
    assert list(ids) == partition_ids()[partition], "image set differs from the frozen partition"
    cache = G.load_partition(partition, unseal=partition == "test")
    gts = novel_gt(ANN[partition], ids)
    test = R.build_routing_data(partition, cache=cache, gts=gts, tau=frozen["tau"])
    n, r_star, P = len(ids), frozen["r_star"], frozen["proposed"]
    main = frozen["main"]

    scores = {k: FZ.score(e, f) for k, e in main.items()}
    scores["random"] = EV.random_scores(n)
    scores["o_delta"] = test.d
    scores["o_presence"] = (test.n_novel > 0).astype(float)
    ladder = [k for k in main if main[k]["type"] == "linear" and not k.endswith("__ablation")]
    fams = {"ladder_vs_confidence": [(k, "confidence") for k in ladder if k not in ("confidence", "combined")]
            + [("external", "confidence")],
            "combined_13_1": [("combined", "external"), ("combined", P)],
            "ablation_12_1": [(f"{k}__ablation", k) for k in ladder],
            "external_and_name_free": [("e1_base_mismatch", "confidence"), ("e2_embed_distance", "confidence"),
                                       (P, "e1_base_mismatch"), (P, "e2_embed_distance"), ("external", "e1_base_mismatch")],
            "baselines_vs_random": [(k, "random") for k in ("confidence", "count_fewest_first", "unexplained", "external", P)]}
    extra = {(k, r) for k in ("o_delta", "o_presence") for r in EV.BUDGETS}
    point, boot, families = EV.run_comparisons(test, scores, fams, n, SEED, extra=extra, n_jobs=n_jobs, B_=B)
    primary = EV.comparison(point, boot, P, "confidence", r_star)
    esc_r = EV.escalations({"random": scores["random"]})
    out = {"partition": partition, "B": B, "n_images": n, "r_star": r_star, "PRIMARY": primary,
           "always_escalate_ap50_novel": point[("always", 1.0)],
           "curves": EV.curves(point, [k for k in scores]), "random_seed_sd": EV.random_sd(test, esc_r),
           "families": families,
           "retention": EV.retention(point, boot, ["confidence", P, "external", "o_delta", "o_presence"]),
           "decomposition": EV.decomposition(test),
           "metrics": {k: EV.routing_metrics(test, scores[k]) for k in ("confidence", P, "novelty", "external",
                                                                        "combined", "e1_base_mismatch", "e2_embed_distance")}}

    # spec 4.2.1: composition subsets (descriptive), the router held fixed, its ranking restricted
    comps = composition(ids, ANN[partition])
    out["composition"] = {}
    for c, m in comps.items():
        sub = test.subset(m)
        out["composition"][c] = {"n_images": int(m.sum()), "n_with_novel": int((sub.n_novel > 0).sum()),
                                 "curves": {k: R.curve(sub, scores[k][m], EV.BUDGETS)
                                            for k in ("confidence", P, "external", "e1_base_mismatch")}
                                 if (sub.n_novel > 0).any() else "no novel GT: AP undefined"}

    # spec 4.4: category-disjoint, each split with its own frozen routers, evaluated on Test-novel
    out["disjoint"] = {}
    all_tests = []
    for s, spec in frozen["disjoint"].items():
        tn = [EV_IDX[c] for c in spec["test_novel"]]
        data = R.build_routing_data(partition, tn, cache=cache, gts=gts, tau=frozen["tau"])
        sc = {k: FZ.score(e, f) for k, e in spec["routers"].items()}
        sc.update({k: scores[k] for k in ("e1_base_mismatch", "e2_embed_distance")})
        sc["random"] = scores["random"]
        sc["o_delta"] = data.d
        pairs = [(P, "confidence"), ("novelty", "confidence"), (P, "e1_base_mismatch"), (P, "e2_embed_distance")]
        pt, bt, fam = EV.run_comparisons(data, sc, {"split": pairs}, n, SEED + 1 + int(s), n_jobs=n_jobs, B_=B)
        all_tests += fam["split"]
        out["disjoint"][s] = {"fingerprint": spec["fingerprint"], "test_novel": spec["test_novel"],
                              "router_dev_kept": spec["router_dev_kept"], "calibration_kept": spec["calibration_kept"],
                              "test_novel_images": int((data.n_novel > 0).sum()),
                              "test_novel_instances": int(data.n_novel.sum()),
                              "curves": EV.curves(pt, sc), "family": fam["split"]}
    out["disjoint_votes"] = [EV.vote_count(all_tests, a, b, r) for a, b in
                             [(P, "confidence"), ("novelty", "confidence"), (P, "e1_base_mismatch"),
                              (P, "e2_embed_distance")] for r in (0.30, r_star)]

    # spec 16 / Plot 2: cost at each budget from the frozen latency measurements
    lat = json.loads(LATENCY.read_text())
    cs, cg = lat["specialist_stock_forward"]["median_ms"], lat["grounding_dino_t"]["median_ms"]
    out["cost_ms"] = {f"{r:.2f}": cs + r * cg for r in EV.BUDGETS}
    return out


def main():
    global FROZEN, OUT, LOG, DONE, LATENCY
    ap = argparse.ArgumentParser()
    ap.add_argument("--i-have-sign-off", action="store_true")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--frozen", type=Path, default=FROZEN)
    ap.add_argument("--latency", type=Path, default=LATENCY)
    ap.add_argument("--output-dir", type=Path, default=OUT)
    ap.add_argument("--rehearse", choices=("calibration",),
                    help="dry run of the full pipeline on a development partition (B = 50); never opens test")
    args = ap.parse_args()
    FROZEN = args.frozen.resolve()
    LATENCY = args.latency.resolve()
    OUT = args.output_dir.resolve()
    if OUT == (ROOT / "artifacts").resolve() or (ROOT / "artifacts").resolve() in OUT.parents:
        ap.error("reference artifacts are read-only; choose an outputs/ directory")
    LOG, DONE = OUT / "run_log.jsonl", OUT / "RUN_COMPLETE"
    if args.rehearse:
        out = ROOT / "outputs/final_rehearsal"
        res = evaluate(json.loads(FROZEN.read_text()), args.jobs, args.rehearse, out, B=50)
        (out / "rehearsal_report.json").write_text(json.dumps(res, indent=1))
        p = res["PRIMARY"]
        print(f"REHEARSAL on {args.rehearse} (not a result): {p['a']} - {p['b']} at r={p['r']:.0%}: {p['diff']:+.4f}")
        return
    preflight(args.i_have_sign_off)
    run_record("started")
    try:
        frozen = json.loads(FROZEN.read_text())
        res = evaluate(frozen, args.jobs, out_dir=OUT)
    except Exception:
        run_record("failed", error=traceback.format_exc()[-2000:])
        raise
    (OUT / "final_report.json").write_text(json.dumps(res, indent=1))
    rec = run_record("completed", primary=res["PRIMARY"])
    DONE.write_text(json.dumps(rec, indent=1))
    p = res["PRIMARY"]
    print(f"PRIMARY: {p['a']} - {p['b']} at r* = {p['r']:.0%}: {p['diff']:+.4f} "
          f"[{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}], p = {p['p']:.4f}")


if __name__ == "__main__":
    main()
