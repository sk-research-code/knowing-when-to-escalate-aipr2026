"""Run frozen SigLIP over the routing images and cache similarities (spec 10.4). Phase 6."""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # must precede the torch import

import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from owr import siglip_cache as SG  # noqa: E402
from owr.cache_io import (PARTITIONS, SEALED, check_memory, container_mem, image_path,  # noqa: E402
                          partition_ids, prefetched, sha256_file, shard_ids)

QUEUE_MAX = 4


def setup(device):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, proc = SG.load_model(device)
    return model, proc, SG.text_embeddings(model, proc, device)


def process(model, proc, text_emb, partition, chunk, device, tag, log_every=100):
    from PIL import Image

    load = lambda p: proc(images=Image.open(p).convert("RGB"), return_tensors="pt")["pixel_values"]  # noqa: E731
    sims, embeds, gpu_ms, t0 = [], [], [], time.time()
    for n, px in enumerate(prefetched([image_path(partition, i) for i in chunk], load, QUEUE_MAX), 1):
        px = px.to(device)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t = time.perf_counter()
        s, e = SG.infer(model, px, text_emb)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        gpu_ms.append((time.perf_counter() - t) * 1000)
        sims.append(s)
        embeds.append(e)
        if n % 10 == 0:
            check_memory(tag)
        if n % log_every == 0:
            print(f"[{tag}]   {partition} {n}/{len(chunk)}  {(time.time() - t0) / n * 1000:.0f} ms/img  "
                  f"mem {container_mem() / 2**30:.1f} GB", flush=True)
    return sims, embeds, gpu_ms


def run(device: str) -> None:
    tag = "siglip"
    ids = partition_ids()
    model, proc, text_emb = setup(device)
    todo = [(p, i, c) for p in PARTITIONS for i, c in enumerate(shard_ids(ids[p])) if not SG.shard_path(p, i).exists()]
    print(f"[{tag}] {len(todo)} shards to do on {device}", flush=True)
    all_ms = []
    for p, i, chunk in todo:
        t0 = time.time()
        sims, embeds, ms = process(model, proc, text_emb, p, chunk, device, tag)
        SG.write_shard(SG.shard_path(p, i), chunk, sims, embeds)
        all_ms += ms
        print(f"[{tag}] {p} shard {i:04d}: {len(chunk)} imgs in {time.time() - t0:.0f}s, "
              f"model {np.median(ms):.1f} ms/img median", flush=True)
    if all_ms:
        (SG.CACHE_DIR / "latency.json").write_text(json.dumps({
            "device": torch.cuda.get_device_name(device) if device.startswith("cuda") else device,
            "batch": 1, "precision": "fp32", "n": len(all_ms),
            "model_ms_median": float(np.median(all_ms)), "model_ms_p90": float(np.quantile(all_ms, 0.9)),
            "note": "image encoder + 65-way similarity, excludes JPEG decode/resize"}, indent=1))
    print(f"[{tag}] done", flush=True)


def pilot(n: int, device: str) -> None:
    ids = sorted(json.load(open(ROOT / "outputs/phase1/split_router_dev.json")))[:n]
    before = container_mem()
    model, proc, text_emb = setup(device)
    t0 = time.time()
    sims, _, ms = process(model, proc, text_emb, "router_dev", ids, device, "pilot", log_every=10)
    print(f"[pilot] {n} imgs: {(time.time() - t0) / n * 1000:.0f} ms/img wall, model {np.median(ms):.1f} ms median; "
          f"container mem {before / 2**30:.1f} -> {container_mem() / 2**30:.1f} GB; "
          f"GPU peak {torch.cuda.max_memory_allocated(device) / 2**30:.1f} GB; sim range "
          f"[{np.min(sims):.1f}, {np.max(sims):.1f}]", flush=True)


def build_manifests() -> None:
    ids = partition_ids()
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--", "owr", "scripts"],
                                         cwd=ROOT, text=True).strip())
    assert sha256_file(SG.WEIGHTS / "model.safetensors") == SG.CKPT_SHA256
    for p in PARTITIONS:
        shards, seen = [], []
        for i, chunk in enumerate(shard_ids(ids[p])):
            path = SG.shard_path(p, i)
            assert path.exists(), f"missing {path}"
            with np.load(path) as z:
                assert z["image_id"].tolist() == chunk
                assert z["sim_eval"].shape == (len(chunk), 65) and z["image_embed"].shape == (len(chunk), SG.D_EMBED)
                assert np.isfinite(z["sim_eval"]).all() and np.isfinite(z["image_embed"]).all()
            seen += chunk
            shards.append({"file": path.name, "n_images": len(chunk), "sha256": sha256_file(path)})
        assert sorted(seen) == sorted(ids[p])
        (SG.CACHE_DIR / p / "manifest.json").write_text(json.dumps({
            "partition": p, "n_images": len(seen), "sealed": p in SEALED,
            "checkpoint": {"repo": SG.REPO, "commit": SG.COMMIT, "sha256": SG.CKPT_SHA256, "license": "apache-2.0"},
            "template": SG.TEMPLATE, "classes": "EVAL_CLASSES order (48 base then 17 novel)",
            "dtypes": {"sim_eval": "float32 SigLIP logit", "image_embed": "float16 L2-normalised"},
            "git_sha": git_sha, "code_dirty": dirty,
            "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "shards": shards}, indent=1))
        print(f"{p}: {len(seen)} images, {len(shards)} shards, manifest written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--manifest", action="store_true")
    ap.add_argument("--pilot", type=int, default=0)
    a = ap.parse_args()
    if a.pilot:
        pilot(a.pilot, a.device)
    elif a.manifest:
        build_manifests()
    else:
        run(a.device)
