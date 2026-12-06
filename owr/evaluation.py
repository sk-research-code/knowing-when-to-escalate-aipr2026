"""Evaluation shared by the Phase 8 development run and the final test run."""

from __future__ import annotations

import numpy as np

from owr import routing as R
from owr.stats import auroc, ci95, paired_family

BUDGETS = (0.05, 0.10, 0.20, 0.30, 0.50, 0.75)
B = 2000  # statistics protocol 2
N_RANDOM_SEEDS = 20  # protocol 5
RANDOM_SEED0 = 20261010


def random_scores(n: int, seeds: int = N_RANDOM_SEEDS, seed0: int = RANDOM_SEED0) -> list[np.ndarray]:
    return [np.random.default_rng(seed0 + k).random(n) for k in range(seeds)]


def escalations(scores: dict, budgets=BUDGETS) -> dict:
    """{(system, r): mask}; a system given as a list of scores (random seeds) maps to a list."""
    out = {}
    for k, s in scores.items():
        for r in budgets:
            out[(k, r)] = [R.top_r(x, r) for x in s] if isinstance(s, list) else R.top_r(s, r)
    return out


def point_ap(data: R.RoutingData, esc: dict) -> dict:
    """Full-sample AP for each key; lists (random seeds) give the across-seed mean."""
    return {k: float(np.mean([data.ap(m) for m in v])) if isinstance(v, list) else data.ap(v) for k, v in esc.items()}


def random_sd(data: R.RoutingData, esc: dict, name: str = "random") -> dict:
    """Protocol 5: SD across routing seeds at each budget (the shaded band)."""
    return {f"{r:.2f}": float(np.std([data.ap(m) for m in v], ddof=1)) for (k, r), v in esc.items() if k == name}


def harm(data: R.RoutingData, esc: np.ndarray) -> dict:
    """Spec 15.3 at one budget: robust summary of harmful escalations (never the mean)."""
    d = data.d[esc]
    bad = d[d < 0]
    out = {"frac_harmful": float((d < 0).mean()) if len(d) else 0.0, "n_harmful": int(len(bad))}
    if data.fp is not None:
        out["novel_fp_introduced"] = int(data.fp[esc].sum())
    if len(bad):
        q25, q50, q75, q05 = np.quantile(bad, [0.25, 0.5, 0.75, 0.05])
        out.update(median=float(q50), iqr=[float(q25), float(q75)], p05=float(q05), min=float(bad.min()))
    return out


def routing_metrics(data: R.RoutingData, score: np.ndarray, budgets=BUDGETS) -> dict:
    """Spec 15.1-15.3 for one router: classification metrics with prevalences, then per budget
    precision / recall for utility, and the harm summary."""
    from sklearn.metrics import average_precision_score

    y_u, y_p = data.y, (data.n_novel > 0).astype(int)
    out = {"auroc_utility": auroc(score, y_u), "auroc_presence": auroc(score, y_p),
           "auprc_utility": float(average_precision_score(y_u, score)), "prevalence_utility": float(y_u.mean()),
           "prevalence_presence": float(y_p.mean()), "per_budget": {}}
    for r in budgets:
        esc = R.top_r(score, r)
        out["per_budget"][f"{r:.2f}"] = {"precision_utility": float(y_u[esc].mean()),
                                         "recall_utility": float(y_u[esc].sum() / max(1, y_u.sum())),
                                         "harm": harm(data, esc)}
    return out


def decomposition(data: R.RoutingData) -> dict:
    """Spec 15.2 items 3-4: helps / hurts / no-op among images that contain novel GT."""
    has = data.n_novel > 0
    d = data.d[has]
    return {"n_with_novel": int(has.sum()), "p_helps_given_novel": float((d > 0).mean()),
            "p_hurts_given_novel": float((d < 0).mean()), "p_noop_given_novel": float((d == 0).mean()),
            "frac_helps_all": float((data.d > 0).mean()), "frac_hurts_all": float((data.d < 0).mean())}


def bootstrap_all(data: R.RoutingData, esc: dict, n_draw: int, seed: int, n_jobs: int = 2, B_: int = B) -> dict:
    """Per-resample AP for every key, all on one shared set of resamples (protocol 3)."""
    W = R.resample_weights(len(data.d), n_draw, B_, seed)
    return R.bootstrap(data, esc, W, n_jobs=n_jobs)


def comparison(point: dict, boot: dict, a: str, b: str, r: float) -> dict:
    """One paired comparison, a - b at budget r (the primary test uses this, uncorrected)."""
    from owr.stats import bootstrap_p

    d = boot[(a, r)] - boot[(b, r)]
    return {"a": a, "b": b, "r": r, "diff": point[(a, r)] - point[(b, r)], "ci95": ci95(d), "p": bootstrap_p(d)}


def family(point: dict, boot: dict, pairs, budgets=BUDGETS) -> list[dict]:
    return paired_family(point, boot, pairs, budgets)


def retention(point: dict, boot: dict, systems, budgets=BUDGETS, always=("always", 1.0)) -> dict:
    """Protocol 7 / spec 18: R(r) = AP(r) / AP_always (AP_S = 0 for novel classes), with the
    CI computed on the ratio inside each resample."""
    out = {}
    for k in systems:
        out[k] = {}
        for r in budgets:
            if (k, r) not in boot:
                continue
            ratio = boot[(k, r)] / boot[always]
            out[k][f"{r:.2f}"] = {"R": point[(k, r)] / point[always], "ci95": ci95(ratio)}
    return out


def vote_count(tests: list[dict], a: str, b: str, r: float) -> dict:
    """Protocol 6b(4): in how many splits the paired 95% CI for a - b at r excludes zero.
    A vote count, not a p-value."""
    rows = [t for t in tests if t["a"] == a and t["b"] == b and t["r"] == r]
    return {"pair": f"{a} - {b}", "r": r, "n_splits": len(rows),
            "ci_above_zero": sum(t["ci95"][0] > 0 for t in rows), "ci_below_zero": sum(t["ci95"][1] < 0 for t in rows)}


def curves(point: dict, systems, budgets=BUDGETS) -> dict:
    return {k: {f"{r:.2f}": point[(k, r)] for r in budgets if (k, r) in point} for k in systems}


def run_comparisons(data: R.RoutingData, scores: dict, families: dict, n_draw: int, seed: int,
                    budgets=BUDGETS, extra=(), n_jobs: int = 2, B_: int = B) -> tuple[dict, dict, dict]:
    """Point AP for every system at every budget, plus one shared paired bootstrap for the
    systems the comparison families need (and ``extra`` keys). Returns (point, boot, families).

    ``scores``: {system: score array, or a list of arrays for random}. ``families``:
    {name: [(a, b), ...]}, each tested a - b at every budget as one BH family."""
    esc = escalations(scores, budgets)
    esc[("always", 1.0)] = np.ones(len(data.d), bool)
    point = point_ap(data, esc)
    need = {(s, r) for pairs in families.values() for p in pairs for s in p for r in budgets}
    need |= set(extra) | {("always", 1.0)}
    boot = bootstrap_all(data, {k: esc[k] for k in sorted(need)}, n_draw, seed, n_jobs, B_)
    return point, boot, {name: family(point, boot, pairs, budgets) for name, pairs in families.items()}
