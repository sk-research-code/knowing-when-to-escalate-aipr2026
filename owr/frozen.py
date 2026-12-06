"""Frozen routers: everything needed to score a new partition, as plain JSON."""

from __future__ import annotations

import numpy as np

from owr import router_features as RF
from owr.routing import FittedRouter


def freeze_linear(fr: FittedRouter, cols: list[str], **meta) -> dict:
    return {"type": "linear", "kind": fr.kind, "cols": list(cols), "hyper": fr.hyper,
            "calibration_ap30": fr.calibration_ap30, "mu": fr.scaler.mu.tolist(), "sd": fr.scaler.sd.tolist(),
            "coef": np.ravel(fr.model.coef_).tolist(), "intercept": float(np.ravel(fr.model.intercept_)[0]), **meta}


def freeze_single(feature: str, sign: int, **meta) -> dict:
    assert sign in (1, -1)
    return {"type": "single", "feature": feature, "sign": sign, **meta}


def score(entry: dict, features: dict[str, np.ndarray]) -> np.ndarray:
    """Apply a frozen router to a feature dict (one partition)."""
    if entry["type"] == "single":
        return entry["sign"] * np.asarray(features[entry["feature"]], float)
    Z = (RF.matrix(features, entry["cols"]) - np.array(entry["mu"])) / np.array(entry["sd"])
    lin = Z @ np.array(entry["coef"]) + entry["intercept"]
    return 1.0 / (1.0 + np.exp(-lin)) if entry["kind"] == "primary" else lin
