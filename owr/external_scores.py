"""Name-free external scores for category-disjoint evaluation (spec 10.5.1, frozen v0.2.19)."""

from __future__ import annotations

import numpy as np

from owr.ovcoco_split import N_BASE

K_E2 = 10


def e1_base_mismatch(sim_eval: np.ndarray) -> np.ndarray:
    """sim_eval: (N, 65) SigLIP logits in EVAL_CLASSES order; columns 0-47 are the base classes."""
    return -sim_eval[:, :N_BASE].max(1)


def _unit(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def e2_embedding_distance(embed: np.ndarray, reference: np.ndarray, *, self_index: np.ndarray | None = None,
                          k: int = K_E2, chunk: int = 2048) -> np.ndarray:
    """1 - mean cosine similarity to the k nearest rows of ``reference``.

    ``self_index[i]`` = row of ``reference`` that IS image i (or -1): that row is excluded
    from image i's neighbours (leave-one-out, for scoring the reference partition itself)."""
    Q, R = _unit(embed), _unit(reference)
    out = np.empty(len(Q))
    for s in range(0, len(Q), chunk):
        sim = Q[s:s + chunk] @ R.T
        if self_index is not None:
            rows = np.arange(len(sim))
            own = self_index[s:s + chunk]
            sim[rows[own >= 0], own[own >= 0]] = -np.inf
        out[s:s + chunk] = 1.0 - np.partition(sim, -k, axis=1)[:, -k:].mean(1)
    return out


def e2_reference(dev_embed: np.ndarray, dev_has_novel_gt: np.ndarray) -> np.ndarray:
    """Row indices (into Router-dev) of the E2 reference set: images with no novel GT."""
    return np.flatnonzero(~np.asarray(dev_has_novel_gt, bool))


def name_free_scores(target_sim: np.ndarray, target_embed: np.ndarray, dev_embed: np.ndarray,
                     dev_has_novel_gt: np.ndarray, *, target_is_router_dev: bool) -> dict[str, np.ndarray]:
    """E1 and E2 for one target partition. If the target IS Router-dev, E2 is leave-one-out."""
    ref = e2_reference(dev_embed, dev_has_novel_gt)
    self_index = None
    if target_is_router_dev:
        self_index = np.full(len(dev_embed), -1)
        self_index[ref] = np.arange(len(ref))
    return {"e1_base_mismatch": e1_base_mismatch(target_sim),
            "e2_embed_distance": e2_embedding_distance(target_embed, dev_embed[ref], self_index=self_index)}
