"""Router fitting and evaluation, shared by Phase 6 baselines and Phase 7 internal routers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from owr import gd_cache as G
from owr.ap_fast import ClassDets, ap50, prepare
from owr.ovcoco_split import NOVEL_EVAL_IDX
from owr.utility import IGNORED, TP, ImageGT, delta, match_image, novel_detections

R_SELECT = 0.30
C_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)  # logistic: inverse L2 strength
ALPHA_GRID = C_GRID  # Huber-ridge: L2 strength (12.1)
EPS_GRID = (1.35, 2.0, 3.0)  # Huber epsilon (12.1)
TAU = 0.42


@dataclass
class RoutingData:
    partition: str
    image_id: np.ndarray
    d: np.ndarray  # Delta per image
    g: np.ndarray  # 2TP - FP per image
    n_novel: np.ndarray
    dets: list[ClassDets]
    tp: np.ndarray | None = None  # per-image novel TP / FP at tau (harm analysis, spec 15.3)
    fp: np.ndarray | None = None

    @property
    def y(self) -> np.ndarray:
        return (self.d > 0).astype(int)

    def ap(self, escalated: np.ndarray, weight: np.ndarray | None = None) -> float:
        return ap50(self.dets, np.ones(len(self.d)) if weight is None else weight, escalated)

    def subset(self, keep: np.ndarray) -> "RoutingData":
        """The same data restricted to the images where ``keep`` is True."""
        keep = np.asarray(keep, bool)
        new_row = np.cumsum(keep) - 1
        dets = []
        for cd in self.dets:
            m = keep[cd.image_row]
            dets.append(ClassDets(new_row[cd.image_row[m]].astype(np.int32), cd.tp[m], cd.counted[m], cd.n_gt[keep]))
        opt = {k: getattr(self, k)[keep] for k in ("tp", "fp") if getattr(self, k) is not None}
        return RoutingData(self.partition, self.image_id[keep], self.d[keep], self.g[keep], self.n_novel[keep], dets, **opt)


def build_routing_data(partition: str, classes=NOVEL_EVAL_IDX, *, cache: dict, gts: dict[int, ImageGT],
                       tau: float = TAU) -> RoutingData:
    """Utility (spec 8) and AP inputs for one partition, counting only ``classes``.

    Detections and GT of other novel classes are ignored entirely: not TPs, not FPs and not
    in N. For a category-disjoint split this means Test-novel classes are never treated as
    negatives while a router learns from Dev-novel ones (spec 4.4). The caller passes the
    Grounding DINO ``cache`` and ``gts``, so only a deliberate unsealed load reaches test."""
    classes = list(classes)
    n_img = len(cache["image_id"])
    tp, fp, n = np.zeros(n_img, int), np.zeros(n_img, int), np.zeros(n_img, int)
    for r, img in enumerate(cache["image_id"]):
        g = gts[int(img)]
        n[r] = int((np.isin(g.classes, classes) & ~g.crowd).sum())
        boxes, cls, sc = novel_detections(cache["boxes"][r], cache["scores"][r], classes, tau)
        if len(sc):
            out = match_image(boxes, cls, sc, g)
            tp[r], fp[r] = (out == TP).sum(), ((out != TP) & (out != IGNORED)).sum()
    return RoutingData(partition, cache["image_id"], delta(tp, fp, n), (2 * tp - fp).astype(float), n,
                       prepare(cache, gts, classes), tp, fp)


def load_routing_data(partition: str, classes=NOVEL_EVAL_IDX) -> RoutingData:
    """Development partitions only: router development never reads the sealed test set."""
    assert partition != "test", "router development never reads the sealed test partition"
    from scripts.tau_sweep import load_gt

    return build_routing_data(partition, classes, cache=G.load_partition(partition), gts=load_gt(partition))


def top_r(score: np.ndarray, r: float, rng: np.random.Generator | int = 20261004) -> np.ndarray:
    """Escalate the top r fraction by score; ties broken at random (seeded)."""
    rng = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    k = int(round(r * len(score)))
    order = np.lexsort((rng.random(len(score)), -score))
    esc = np.zeros(len(score), bool)
    esc[order[:k]] = True
    return esc


class Standardiser:
    """Fit on Router-dev, reuse unchanged elsewhere (spec 12)."""

    def fit(self, X: np.ndarray) -> "Standardiser":
        self.mu = X.mean(0)
        self.sd = X.std(0)
        self.sd[self.sd == 0] = 1.0
        return self

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mu) / self.sd


@dataclass
class FittedRouter:
    name: str
    kind: str  # "primary" | "ablation"
    model: object
    scaler: Standardiser
    hyper: dict
    calibration_ap30: float

    def score(self, X: np.ndarray) -> np.ndarray:
        Z = self.scaler(X)
        if self.kind == "primary":
            return self.model.predict_proba(Z)[:, 1]
        return self.model.predict(Z)


def fit_router(name: str, X_dev: np.ndarray, X_cal: np.ndarray, dev: RoutingData, cal: RoutingData,
               kind: str = "primary") -> FittedRouter:
    """Fit on Router-dev; pick hyperparameters on Calibration by AP50-novel at r = 30%."""
    from sklearn.linear_model import HuberRegressor, LogisticRegression

    scaler = Standardiser().fit(X_dev)
    Zd, Zc = scaler(X_dev), scaler(X_cal)
    if kind == "primary":
        grid = [{"C": c} for c in C_GRID]
        make = lambda h: LogisticRegression(C=h["C"], max_iter=5000).fit(Zd, dev.y)  # noqa: E731
        score = lambda m: m.predict_proba(Zc)[:, 1]  # noqa: E731
    else:
        grid = [{"alpha": a, "epsilon": e} for a in ALPHA_GRID for e in EPS_GRID]
        make = lambda h: HuberRegressor(alpha=h["alpha"], epsilon=h["epsilon"], max_iter=2000).fit(Zd, dev.g)  # noqa: E731
        score = lambda m: m.predict(Zc)  # noqa: E731
    best = None
    for h in grid:
        m = make(h)
        ap = cal.ap(top_r(score(m), R_SELECT))
        if best is None or ap > best[2] + 1e-12:  # first (most regularised) wins ties
            best = (h, m, ap)
    return FittedRouter(name, kind, best[1], scaler, best[0], best[2])


def curve(data: RoutingData, score: np.ndarray, budgets) -> dict[str, float]:
    return {f"{r:.2f}": data.ap(top_r(score, r)) for r in budgets}


N_FOLDS = 5


def oof_scores(fr: FittedRouter, X_dev: np.ndarray, dev: RoutingData, n_folds: int = N_FOLDS,
               seed: int = 20261007, train_mask: np.ndarray | None = None) -> np.ndarray:
    """Out-of-fold Router-dev scores for a router whose hyperparameters were already chosen
    on Calibration (``fit_router``). Each fold's model (and its standardiser) is fit on the
    other folds only, so no image is scored by a model that saw it.

    Why: scoring Router-dev with a model fit on Router-dev is in-sample and flatters routers
    with more features. Development comparisons between feature sets must use these.
    (The router used at test time is still the one fit on all of Router-dev, spec 12.)

    Scores are the linear part ``Z @ coef`` WITHOUT the intercept. Within one model the
    intercept doesn't change the ranking, but across folds it differs, and under strong
    regularisation (Calibration picks C = 1e-4 for confidence) it is larger than the
    spread of the scores, so pooling raw probabilities would rank images by which fold they
    fell in. Caught by tests/test_routing.py::test_oof_scores_are_out_of_sample.

    ``train_mask``: fit only on these rows (still scoring every row). Category-disjoint
    development uses it: train on the surviving pool, score all of Router-dev."""
    from sklearn.base import clone

    fold = np.random.default_rng(seed).permutation(len(X_dev)) % n_folds
    allowed = np.ones(len(X_dev), bool) if train_mask is None else np.asarray(train_mask, bool)
    out = np.empty(len(X_dev))
    target = dev.y if fr.kind == "primary" else dev.g
    for k in range(n_folds):
        tr, te = (fold != k) & allowed, fold == k
        sc = Standardiser().fit(X_dev[tr])
        m = clone(fr.model).fit(sc(X_dev[tr]), target[tr])
        out[te] = sc(X_dev[te]) @ np.ravel(m.coef_)
    return out


# --- paired bootstrap (statistics protocol 2-3) ----------------------------------------


def resample_weights(n_pool: int, n_draw: int, B: int, seed: int) -> list[np.ndarray]:
    """B image resamples as multiplicity weights; ``n_draw`` = the test size. Every system
    is evaluated on the SAME resamples, which is what makes comparisons paired."""
    rng = np.random.default_rng(seed)
    return [np.bincount(rng.integers(0, n_pool, n_draw), minlength=n_pool).astype(float) for _ in range(B)]


_BOOT: dict = {}


def _boot_one(key):
    data, esc, W = _BOOT["data"], _BOOT["esc"], _BOOT["W"]
    masks = esc[key] if isinstance(esc[key], list) else [esc[key]]
    return key, np.array([np.mean([data.ap(m, w) for m in masks]) for w in W])


def bootstrap(data: RoutingData, esc: dict, W: list[np.ndarray], n_jobs: int = 1) -> dict:
    """Per-resample AP for each key of ``esc`` (an escalation mask, or a list of masks whose
    APs are averaged: the random baseline's seeds, protocol 5). Parallel over keys."""
    _BOOT.update(data=data, esc=esc, W=W)
    if n_jobs == 1:
        return dict(map(_boot_one, esc))
    import multiprocessing as mp

    with mp.get_context("fork").Pool(n_jobs) as pool:
        return dict(pool.imap_unordered(_boot_one, list(esc), chunksize=1))
