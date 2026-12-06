"""Phase 7 internal router features (spec 11-B, 11-C, 11-D), streamed shard by shard."""

from __future__ import annotations

import numpy as np

OBJ_LO, CONF_HI = 0.1, 0.5
TRACK_TOP = 30  # dynamics are measured on the final layer's top queries (the ones that matter)
QUANTILES = (0.5, 0.9, 0.99)


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x.astype(np.float64)))


def _entropy(p):
    """Mean per-class binary entropy (sigmoid outputs are independent per class)."""
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p)).mean(-1)


# --- B: query uncertainty ---------------------------------------------------------------

def query_features(final_logits: np.ndarray) -> dict[str, float]:
    s = _sig(final_logits)  # (300, 48)
    qmax = s.max(1)
    srt = np.sort(s, 1)
    margin = srt[:, -1] - srt[:, -2]
    ent = _entropy(s)
    amb = (qmax >= OBJ_LO) & (qmax < CONF_HI)
    top = np.argsort(-qmax)[:TRACK_TOP]
    f = {
        "q_n_ambiguous": float(amb.sum()),
        "q_frac_ambiguous_of_objlike": float(amb.sum() / max(1, (qmax >= OBJ_LO).sum())),
        "q_entropy_top": float(ent[top].mean()),
        "q_margin_top": float(margin[top].mean()),
        "q_margin_ambiguous": float(margin[amb].mean()) if amb.any() else 1.0,
        "q_entropy_all": float(ent.mean()),
    }
    for q in QUANTILES:
        f[f"q_score_q{int(q * 100)}"] = float(np.quantile(qmax, q))
    return f


# --- C: decoder dynamics ----------------------------------------------------------------

def _iou_cxcywh(a, b):
    ax0, ay0, ax1, ay1 = a[..., 0] - a[..., 2] / 2, a[..., 1] - a[..., 3] / 2, a[..., 0] + a[..., 2] / 2, a[..., 1] + a[..., 3] / 2
    bx0, by0, bx1, by1 = b[..., 0] - b[..., 2] / 2, b[..., 1] - b[..., 3] / 2, b[..., 0] + b[..., 2] / 2, b[..., 1] + b[..., 3] / 2
    iw = np.clip(np.minimum(ax1, bx1) - np.maximum(ax0, bx0), 0, None)
    ih = np.clip(np.minimum(ay1, by1) - np.maximum(ay0, by0), 0, None)
    inter = iw * ih
    return inter / np.maximum(a[..., 2] * a[..., 3] + b[..., 2] * b[..., 3] - inter, 1e-9)


def dynamics_features(layer_logits: np.ndarray, layer_boxes: np.ndarray, layer_embeds: np.ndarray) -> dict[str, float]:
    """layer_*: (6, 300, ...). Query i is the same query at every layer (DETR decoders refine
    in place), so trajectories are read straight down axis 0."""
    s = _sig(layer_logits)  # (6, 300, 48)
    qmax, lab = s.max(2), s.argmax(2)  # (6, 300)
    top = np.argsort(-qmax[-1])[:TRACK_TOP]
    b = layer_boxes.astype(np.float64)[:, top]  # (6, K, 4)
    e = layer_embeds.astype(np.float32)[:, top]
    e = e / np.maximum(np.linalg.norm(e, axis=-1, keepdims=True), 1e-6)
    dconf = np.abs(np.diff(qmax[:, top], axis=0))  # (5, K)
    flips = (np.diff(lab[:, top], axis=0) != 0)  # (5, K)
    iou = _iou_cxcywh(b[:-1], b[1:])  # (5, K)
    cos = (e[:-1] * e[1:]).sum(-1)  # (5, K)
    return {
        "d_conf_change": float(dconf.mean()),
        "d_conf_change_late": float(dconf[-2:].mean()),
        "d_conf_gain_total": float((qmax[-1, top] - qmax[0, top]).mean()),
        "d_label_flips": float(flips.sum(0).mean()),
        "d_label_unstable_frac": float((flips.sum(0) > 0).mean()),
        "d_box_iou_mean": float(iou.mean()),
        "d_box_iou_min": float(iou.min(0).mean()),
        "d_box_move_late": float(np.abs(b[-1] - b[-2]).sum(-1).mean()),
        "d_embed_cos_mean": float(cos.mean()),
        "d_embed_cos_late": float(cos[-2:].mean()),
    }


# --- D: representation novelty ----------------------------------------------------------

def logit_novelty(final_logits: np.ndarray) -> dict[str, float]:
    """Canonical OOD baselines over base-class logits (11-D table): max-logit and energy,
    taken over the TRACK_TOP queries, reported as novelty (higher = more novel)."""
    lg = final_logits.astype(np.float64)
    mx = lg.max(1)
    top = np.argsort(-mx)[:TRACK_TOP]
    energy = -np.logaddexp.reduce(lg[top], axis=1)  # -logsumexp: higher = less base-like
    return {"n_neg_maxlogit_top": float(-mx[top].mean()), "n_energy_top": float(energy.mean()),
            "n_neg_maxlogit_1": float(-mx.max())}


def image_vectors(enc_pooled: np.ndarray, layer_embeds: np.ndarray, final_logits: np.ndarray, k: int = 10):
    """The two representations the bank stores, computed the same way for a routing image:
    pooled encoder features (flattened 3 x 2 x 256) and the final-layer top-k query embeddings."""
    qmax = _sig(final_logits).max(1)
    top = np.argsort(-qmax, kind="stable")[:k]
    return enc_pooled.reshape(-1).astype(np.float32), layer_embeds[-1][top].astype(np.float32)


class NoveltyModel:
    """Fit on the Specialist-train bank only (11-D). Mahalanobis with shrinkage covariance
    (regularised, as the spec asks) on PCA-whitened features, and cosine kNN to a random
    subset of the bank (the 'bank budget', recorded)."""

    def __init__(self, n_pca: int = 64, knn_bank: int = 20000, k: int = 10, seed: int = 20261006):
        self.n_pca, self.knn_bank, self.k, self.seed = n_pca, knn_bank, k, seed

    def _fit_space(self, X):
        from sklearn.covariance import LedoitWolf
        from sklearn.decomposition import PCA

        pca = PCA(self.n_pca, random_state=self.seed).fit(X)
        Z = pca.transform(X)
        lw = LedoitWolf().fit(Z)
        return pca, lw.location_, np.linalg.inv(lw.covariance_)

    def fit(self, bank: dict) -> "NoveltyModel":
        rng = np.random.default_rng(self.seed)
        pooled = bank["enc_pooled"].reshape(len(bank["enc_pooled"]), -1).astype(np.float32)
        queries = bank["top_embeds"].reshape(-1, bank["top_embeds"].shape[-1]).astype(np.float32)
        q_fit = queries[rng.choice(len(queries), min(len(queries), 200000), replace=False)]
        self.pooled = self._fit_space(pooled)
        self.query = self._fit_space(q_fit)
        sub = rng.choice(len(pooled), min(len(pooled), self.knn_bank), replace=False)
        self.knn_pooled = self._unit(self.pooled[0].transform(pooled[sub]))
        qsub = rng.choice(len(queries), min(len(queries), self.knn_bank * 5), replace=False)
        self.knn_query = self._unit(self.query[0].transform(queries[qsub]))
        self.budget = {"pooled_bank": int(len(sub)), "query_bank": int(len(qsub)), "pca_dims": self.n_pca, "k": self.k}
        return self

    @staticmethod
    def _unit(Z):
        return (Z / np.maximum(np.linalg.norm(Z, axis=-1, keepdims=True), 1e-9)).astype(np.float32)

    @staticmethod
    def _maha(space, X):
        pca, mu, P = space
        d = pca.transform(X) - mu
        return np.einsum("ij,jk,ik->i", d, P, d)

    def _knn(self, space, bank, X, chunk: int = 2048):
        """1 - mean cosine similarity to the k nearest bank items. Chunked: Router-dev's
        80,000 query vectors against a 100,000-item bank would be a 32 GB matrix at once."""
        Z = self._unit(space[0].transform(X))
        out = np.empty(len(Z))
        for i in range(0, len(Z), chunk):
            sim = Z[i:i + chunk] @ bank.T
            out[i:i + chunk] = 1.0 - np.partition(sim, -self.k, axis=1)[:, -self.k:].mean(1)
        return out

    def score(self, pooled: np.ndarray, queries: np.ndarray) -> dict[str, np.ndarray]:
        """pooled: (N, 1536); queries: (N, k, 256). Image-level novelty scores."""
        n, kq, dq = queries.shape
        q = queries.reshape(-1, dq)
        qm = self._maha(self.query, q).reshape(n, kq)
        qk = self._knn(self.query, self.knn_query, q).reshape(n, kq)
        return {"n_maha_pooled": self._maha(self.pooled, pooled), "n_knn_pooled": self._knn(self.pooled, self.knn_pooled, pooled),
                "n_maha_query_mean": qm.mean(1), "n_maha_query_max": qm.max(1),
                "n_knn_query_mean": qk.mean(1), "n_knn_query_max": qk.max(1)}


FAMILIES = {
    "query": lambda names: [n for n in names if n.startswith("q_")],
    "dynamics": lambda names: [n for n in names if n.startswith("d_")],
    "novelty": lambda names: [n for n in names if n.startswith("n_")],
}


def extract_partition(partition: str, novelty: NoveltyModel, *, unseal: bool = False) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """All 11-B/C/D features for one routing partition, one shard in memory at a time."""
    from owr import specialist_cache as S
    from owr.cache_io import iter_shards

    keys = ("image_id", "final_logits", "layer_logits", "layer_boxes", "layer_embeds", "enc_pooled")
    ids, rows, pooled, queries = [], [], [], []
    for sh in iter_shards(S.CACHE_DIR, partition, unseal=unseal, keys=keys):
        for i in range(len(sh["image_id"])):
            fl = sh["final_logits"][i]
            rows.append({**query_features(fl),
                         **dynamics_features(sh["layer_logits"][i], sh["layer_boxes"][i], sh["layer_embeds"][i]),
                         **logit_novelty(fl)})
            p, q = image_vectors(sh["enc_pooled"][i], sh["layer_embeds"][i], fl)
            pooled.append(p)
            queries.append(q)
        ids.append(sh["image_id"])
    feats = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    feats.update(novelty.score(np.stack(pooled), np.stack(queries)))
    return np.concatenate(ids), feats
