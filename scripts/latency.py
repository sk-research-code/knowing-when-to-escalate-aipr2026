"""Latency of the three models on one GPU (spec 16). Batch 1, fp32, model forward only."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
N, WARM = 100, 10


def timed(fn, inputs, device):
    for x in inputs[:WARM]:
        fn(x)
    ms = []
    for x in inputs:
        torch.cuda.synchronize(device)
        t = time.perf_counter()
        fn(x)
        torch.cuda.synchronize(device)
        ms.append((time.perf_counter() - t) * 1000)
    return {"median_ms": float(np.median(ms)), "p90_ms": float(np.quantile(ms, 0.9)), "n": len(ms)}


@torch.no_grad()
def main(device="cuda:0", output=ROOT / "outputs/reproduction/latency.json"):
    from PIL import Image

    from owr import gd_cache as G
    from owr import siglip_cache as SG
    from owr import specialist_cache as S
    from owr.cache_io import image_path
    from owr.gd_prompt import build_prompt

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ids = sorted(json.load(open(ROOT / "outputs/phase1/split_router_dev.json")))[:N]
    ims = [Image.open(image_path("router_dev", i)).convert("RGB") for i in ids]
    out = {"device": torch.cuda.get_device_name(device), "batch": 1, "precision": "fp32", "tf32": False,
           "scope": "model forward only; decode/resize excluded for all models"}

    spec, _, _ = S.load_model(device)
    xs = [S.preprocess(im)[None].to(device) for im in ims]
    out["specialist_stock_forward"] = timed(lambda x: spec(x), xs, device)
    out["specialist_all_layers_forward"] = timed(lambda x: S.forward_all(spec, x), xs, device)
    del spec

    gd, proc = G.load_model(device)
    prompt = build_prompt(proc.tokenizer)
    encs = [G.preprocess(proc, prompt, im)[0].to(device) for im in ims]
    out["grounding_dino_t"] = timed(lambda e: gd(**e), encs, device)
    del gd

    sg, sproc = SG.load_model(device)
    temb = SG.text_embeddings(sg, sproc, device)
    pxs = [sproc(images=im, return_tensors="pt")["pixel_values"].to(device) for im in ims]
    out["siglip_base"] = timed(lambda p: SG.infer(sg, p, temb), pxs, device)

    cs, cg = out["specialist_stock_forward"]["median_ms"], out["grounding_dino_t"]["median_ms"]
    out["C_G_over_C_S"] = cg / cs
    out["expected_cost_ms"] = {f"{r:.2f}": cs + r * cg for r in (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(out, indent=1))
    for k in ("specialist_stock_forward", "specialist_all_layers_forward", "grounding_dino_t", "siglip_base"):
        print(f"{k:32} median {out[k]['median_ms']:7.1f} ms  p90 {out[k]['p90_ms']:7.1f} ms")
    print(f"C_G / C_S = {out['C_G_over_C_S']:.1f}; cost at r=30%: {out['expected_cost_ms']['0.30']:.1f} ms "
          f"({out['expected_cost_ms']['0.30'] / cs:.1f}x specialist-only)")


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    main(device=args.device)
