"""tau_Delta sweep on Calibration (spec 6.4 utility path). CPU only."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from owr import gd_cache as C
from owr.ovcoco_split import NOVEL_CLASSES, NOVEL_EVAL_IDX
from owr.utility import IGNORED, TP, ImageGT, delta, match_image, novel_detections

ROOT = Path(__file__).resolve().parents[1]
GRID = np.round(np.arange(0.05, 0.801, 0.01), 2)
NOVEL_IDX = np.array(NOVEL_EVAL_IDX)


def load_gt(partition: str) -> dict[int, ImageGT]:
    raw = json.load(open(ROOT / f"outputs/phase3/novel_gt_{partition}.json"))["images"]
    out = {}
    for k, rows in raw.items():
        a = np.asarray(rows, float).reshape(-1, 6)
        out[int(k)] = ImageGT(a[:, :4], a[:, 4].astype(int), a[:, 5].astype(bool))
    return out


def sweep(partition: str = "calibration", grid=GRID):
    assert partition != "test", "tau_Delta must never be selected on the test set"
    cache = C.load_partition(partition)
    gts = load_gt(partition)
    assert sorted(gts) == sorted(cache["image_id"].tolist())
    T = len(grid)
    n_img = len(cache["image_id"])
    tp = np.zeros((n_img, T), int)
    fp = np.zeros((n_img, T), int)
    n_novel = np.zeros(n_img, int)
    per_class_tp = np.zeros((len(NOVEL_IDX), T), int)
    per_class_fp = np.zeros((len(NOVEL_IDX), T), int)
    cls_pos = {c: k for k, c in enumerate(NOVEL_IDX)}
    for r, img in enumerate(cache["image_id"]):
        g = gts[int(img)]
        n_novel[r] = g.n_novel
        boxes, classes, scores = novel_detections(cache["boxes"][r], cache["scores"][r], NOVEL_IDX, grid[0])
        if len(scores) == 0:
            continue
        outcome = match_image(boxes, classes, scores, g)
        above = scores[:, None] >= grid[None, :]  # (D, T)
        is_tp, is_fp = (outcome == TP)[:, None], ((outcome != TP) & (outcome != IGNORED))[:, None]
        tp[r] = (above & is_tp).sum(0)
        fp[r] = (above & is_fp).sum(0)
        for c in np.unique(classes):
            m = classes == c
            per_class_tp[cls_pos[c]] += (above[m] & is_tp[m]).sum(0)
            per_class_fp[cls_pos[c]] += (above[m] & is_fp[m]).sum(0)
    return grid, tp, fp, n_novel, per_class_tp, per_class_fp


def summarise(grid, tp, fp, n_novel):
    d = delta(tp, fp, n_novel[:, None])  # (images, T)
    has = n_novel > 0
    total_n = n_novel.sum()
    rows = []
    for t, tau in enumerate(grid):
        TPs, FPs = tp[:, t].sum(), fp[:, t].sum()
        rows.append({
            "tau": float(tau),
            "mean_delta": float(d[:, t].mean()),
            "mean_delta_novel_imgs": float(d[has, t].mean()),
            "mean_delta_empty_imgs": float(d[~has, t].mean()),
            "frac_helps": float((d[:, t] > 0).mean()),
            "frac_noop": float((d[:, t] == 0).mean()),
            "frac_hurts": float((d[:, t] < 0).mean()),
            "TP": int(TPs), "FP": int(FPs), "N": int(total_n),
            "recall": float(TPs / total_n), "precision": float(TPs / max(1, TPs + FPs)),
            "pooled_2tp_minus_fp": int(2 * TPs - FPs),
        })
    return rows


def main():
    grid, tp, fp, n_novel, pct, pcf = sweep()
    rows = summarise(grid, tp, fp, n_novel)
    best = max(rows, key=lambda r: r["mean_delta"])
    best_pooled = max(rows, key=lambda r: r["pooled_2tp_minus_fp"])
    t_best = list(grid).index(best["tau"])
    per_class = [{"class": n, "TP": int(pct[k, t_best]), "FP": int(pcf[k, t_best])} for k, n in enumerate(NOVEL_CLASSES)]
    out = {"partition": "calibration", "n_images": int(len(n_novel)), "n_with_novel": int((n_novel > 0).sum()),
           "n_novel_instances": int(n_novel.sum()), "grid": [float(x) for x in grid],
           "argmax_mean_delta": best, "argmax_pooled": best_pooled,
           "per_class_at_argmax_mean_delta": per_class, "rows": rows}
    (ROOT / "outputs/phase3/tau_sweep_calibration.json").write_text(json.dumps(out, indent=1))
    print(f"Calibration: {out['n_images']} images, {out['n_with_novel']} with novel GT, {out['n_novel_instances']} instances")
    print(f"{'tau':>5} {'meanD':>7} {'D|novel':>8} {'D|empty':>8} {'helps':>6} {'noop':>6} {'hurts':>6} {'TP':>5} {'FP':>6} {'rec':>5} {'prec':>5}")
    for r in rows:
        if round(r["tau"] * 100) % 5 == 0 or r is best:
            print(f"{r['tau']:5.2f} {r['mean_delta']:7.3f} {r['mean_delta_novel_imgs']:8.3f} {r['mean_delta_empty_imgs']:8.3f} "
                  f"{r['frac_helps']:6.3f} {r['frac_noop']:6.3f} {r['frac_hurts']:6.3f} {r['TP']:5d} {r['FP']:6d} "
                  f"{r['recall']:5.2f} {r['precision']:5.2f}{'  <- max mean Delta' if r is best else ''}")
    print(f"argmax mean Delta: tau={best['tau']:.2f} ({best['mean_delta']:.4f}); "
          f"argmax pooled 2TP-FP: tau={best_pooled['tau']:.2f}")


if __name__ == "__main__":
    main()
