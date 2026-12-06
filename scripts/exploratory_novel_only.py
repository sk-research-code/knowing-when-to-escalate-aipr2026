"""EXPLORATORY, post-hoc, on test data (not confirmatory; spec 13.6.7)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from owr import frozen as FZ
from owr import gd_cache as G
from owr import routing as R
from owr.evaluation import BUDGETS, random_scores
from owr.gt import novel_gt
from scripts.final_eval import FROZEN, OUT, VAL_ANN, composition, test_features

ROUTERS = ("confidence", "+novelty", "novelty", "e1_base_mismatch", "count_fewest_first")


def main() -> None:
    config = json.loads(FROZEN.read_text())
    ids, feats = test_features(config)  # the final run's loader: cached features + E1/E2
    frozen = config["main"]
    novel_only = composition(ids)["novel-only"]
    test = R.build_routing_data("test", cache=G.load_partition("test", unseal=True), gts=novel_gt(VAL_ANN, ids))
    rest = test.subset(~novel_only)

    out = {"note": "EXPLORATORY, post-hoc, test data; point estimates only",
           "n_test": int(len(ids)), "n_novel_only": int(novel_only.sum()), "routers": {}}
    for name in ROUTERS:
        s = FZ.score(frozen[name], feats)
        out["routers"][name] = {
            f"{r:.2f}": {"novel_only_escalated": int((R.top_r(s, r) & novel_only).sum()),
                         "ap_all": test.ap(R.top_r(s, r)),
                         "ap_excluding_novel_only": rest.ap(R.top_r(s[~novel_only], r))}
            for r in BUDGETS}
    seeds_all, seeds_rest = random_scores(len(ids)), random_scores(int((~novel_only).sum()))
    out["routers"]["random"] = {
        f"{r:.2f}": {"novel_only_escalated": float(np.mean([(R.top_r(x, r) & novel_only).sum() for x in seeds_all])),
                     "ap_all": float(np.mean([test.ap(R.top_r(x, r)) for x in seeds_all])),
                     "ap_excluding_novel_only": float(np.mean([rest.ap(R.top_r(x, r)) for x in seeds_rest]))}
        for r in BUDGETS}  # mean over the same 20 seeds the final run used
    (OUT / "exploratory_novel_only.json").write_text(json.dumps(out, indent=1))

    print(f"novel-only: {out['n_novel_only']} of {out['n_test']} test images\n")
    print(f"{'router':20} {'r':>4} {'n-o esc':>8} {'AP all':>8} {'AP excl n-o':>12}")
    for name, rows in out["routers"].items():
        for r, v in rows.items():
            print(f"{name:20} {float(r):4.0%} {v['novel_only_escalated']:8.0f} {v['ap_all']:8.3f} "
                  f"{v['ap_excluding_novel_only']:12.3f}")


if __name__ == "__main__":
    main()
