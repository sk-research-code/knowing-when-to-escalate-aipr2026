"""Router definitions shared by Phase 7, Phase 8 and the final evaluation (spec 10-13)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from owr import internal_features as IF
from owr import router_features as RF
from owr import siglip_cache as SG
from owr.ovcoco_split import NOVEL_EVAL_IDX

ROOT = Path(__file__).resolve().parents[1]
FEAT_CACHE = ROOT / "cache/phase7_features"

CONF_STATS = ("max_conf", "mean_top5", "mean_top10", "mean_top30", "min_conf_det", "mean_conf_det",
              "margin_mean", "margin_min")
CONF_COLS = list(CONF_STATS) + ["n_det_0.3", "n_det_0.5"]


def final_output_and_siglip(partition: str, *, unseal: bool = False) -> tuple[np.ndarray, dict]:
    """Phase 6 features: specialist final-output statistics + SigLIP novel-name logits."""
    ids, f = RF.final_output_features(partition, unseal=unseal)
    sg = SG.load_partition(partition, unseal=unseal, keys=("image_id", "sim_eval"))
    assert (sg["image_id"] == ids).all()
    nov = sg["sim_eval"][:, list(NOVEL_EVAL_IDX)]
    f["siglip_max"] = nov.max(1)
    f["siglip_top3"] = np.sort(nov, 1)[:, -3:].mean(1)
    for k in range(len(NOVEL_EVAL_IDX)):
        f[f"siglip_nov{k:02d}"] = nov[:, k]
    return ids, f


def all_features(partition: str, novelty: IF.NoveltyModel | None, *, unseal: bool = False,
                 cache_dir: Path = FEAT_CACHE) -> tuple[np.ndarray, dict]:
    """Phase 6 + 11-B/C/D features for one partition, cached as one .npz per partition."""
    path = cache_dir / f"{partition}.npz"
    if path.exists():
        z = np.load(path)
        return z["image_id"], {k: z[k] for k in z.files if k != "image_id"}
    if novelty is None:
        raise FileNotFoundError(f"{path} not cached; pass a fitted NoveltyModel to compute it")
    ids6, f6 = final_output_and_siglip(partition, unseal=unseal)
    ids7, f7 = IF.extract_partition(partition, novelty, unseal=unseal)
    assert (ids6 == ids7).all()
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(path, image_id=ids6, **f6, **f7)
    return ids6, {**f6, **f7}


def internal_names(features: dict) -> list[str]:
    """11-B/C/D feature columns, in a fixed order (the order features were extracted)."""
    return [n for n in features if n[:2] in ("q_", "d_", "n_") and not n.startswith("n_det")]


def ladder(names: list[str]) -> dict[str, list[str]]:
    """13 ablation ladder: each family alone, then cumulative. '+novelty' = Proposed."""
    fam = {k: f(names) for k, f in IF.FAMILIES.items()}
    return {"confidence": CONF_COLS, "query": fam["query"], "dynamics": fam["dynamics"], "novelty": fam["novelty"],
            "conf+query": CONF_COLS + fam["query"], "+dynamics": CONF_COLS + fam["query"] + fam["dynamics"],
            "+novelty": CONF_COLS + fam["query"] + fam["dynamics"] + fam["novelty"]}


def learned_routers(features: dict) -> dict[str, list[str]]:
    """Every learned router of the main comparison: the ladder plus 13.1 combined."""
    rungs = ladder(internal_names(features))
    rungs["combined"] = rungs["+novelty"] + ["siglip_max"]
    return rungs


# Category-disjoint evaluation (4.4, 10.5, 13.3): no router that uses novel class names.
DISJOINT_LEARNED = ("confidence", "novelty", "+novelty")
PROPOSED = "+novelty"
