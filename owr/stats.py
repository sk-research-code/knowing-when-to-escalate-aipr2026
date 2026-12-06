"""Statistics shared by every phase (docs/statistics_protocol.md)."""

from __future__ import annotations

import numpy as np


def auroc(score: np.ndarray, y: np.ndarray) -> float:
    """Mann-Whitney AUROC with average ranks for ties (0.5 = no information)."""
    from scipy.stats import rankdata

    r = rankdata(score)
    pos = np.asarray(y).astype(bool)
    n1, n0 = pos.sum(), (~pos).sum()
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def bootstrap_p(d: np.ndarray) -> float:
    """Two-sided bootstrap p for H0: difference = 0. 2 * min tail mass, floored at 1/B."""
    return float(min(1.0, max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / len(d))))


def bh(p: np.ndarray, q: float = 0.05) -> np.ndarray:
    """Benjamini-Hochberg step-up (protocol 4): boolean rejections at FDR q."""
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    passed = p[order] <= q * np.arange(1, m + 1) / m
    k = np.max(np.nonzero(passed)[0]) + 1 if passed.any() else 0
    rej = np.zeros(m, bool)
    rej[order[:k]] = True
    return rej


def ci95(d: np.ndarray) -> list[float]:
    """Percentile interval (protocol 2 default)."""
    return [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]


def paired_family(point: dict, boot: dict, pairs, budgets, q: float = 0.05) -> list[dict]:
    """One BH-FDR family of paired comparisons (protocol 3-4).

    point[(system, r)]: AP on the full sample; boot[(system, r)]: per-resample AP, all
    systems on the SAME index resamples. Each (a, b) in ``pairs`` is tested as a - b at
    every budget; the family is all pairs x budgets."""
    tests = []
    for a, b in pairs:
        for r in budgets:
            d = boot[(a, r)] - boot[(b, r)]
            tests.append({"a": a, "b": b, "r": r, "diff": point[(a, r)] - point[(b, r)],
                          "ci95": ci95(d), "p": bootstrap_p(d)})
    for t, rej in zip(tests, bh([t["p"] for t in tests], q)):
        t["bh_significant"] = bool(rej)
    return tests
