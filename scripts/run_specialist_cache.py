"""Run the frozen specialist over the routing images and cache its outputs (spec 20, Phase 4)."""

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

from owr import specialist_cache as S  # noqa: E402
from owr.cache_io import (PARTITIONS, SEALED, check_memory, container_mem, image_path,  # noqa: E402
                          partition_ids, prefetched, sha256_file, shard_ids)

QUEUE_MAX = 4  # a 640x640 fp32 image is ~4.9 MB, so <= ~20 MB buffered
EXPECTED_SHAPES = {"final_boxes": (300, 4), "final_logits": (300, 48), "layer_boxes": (6, 300, 4),
                   "layer_logits": (6, 300, 48), "layer_embeds": (6, 300, 256),
                   "enc_topk_embeds": (300, 256), "enc_topk_logits": (300, 48), "enc_pooled": (3, 2, 256)}


def load_image(p):
    from PIL import Image

    im = Image.open(p).convert("RGB")
    return S.preprocess(im), im.size


def process(model, partition, chunk, device, tag, log_every=100):
    outs, t0 = [], time.time()
    batches = prefetched([image_path(partition, i) for i in chunk], load_image, QUEUE_MAX)
    for n, (img_id, (x, size)) in enumerate(zip(chunk, batches), 1):
        outs.append(S.infer_one(model, x, size, img_id, device))
        if n % 10 == 0:
            check_memory(tag)
        if n % log_every == 0:
            print(f"[{tag}]   {partition} {n}/{len(chunk)}  {(time.time() - t0) / n * 1000:.0f} ms/img  "
                  f"mem {container_mem() / 2**30:.1f} GB", flush=True)
    return outs


def setup(device):
    torch.backends.cuda.matmul.allow_tf32 = False  # V100 has no TF32; explicit for A100 reruns
    torch.backends.cudnn.allow_tf32 = False
    model, _, epoch = S.load_model(device)
    return model, epoch


def run(device: str) -> None:
    tag = "specialist"
    ids = partition_ids()
    model, epoch = setup(device)
    todo = [(p, i, chunk) for p in PARTITIONS for i, chunk in enumerate(shard_ids(ids[p]))
            if not S.shard_path(p, i).exists()]
    print(f"[{tag}] checkpoint epoch index {epoch}; {len(todo)} shards to do on {device}; "
          f"container mem {container_mem() / 2**30:.1f} GB", flush=True)
    for p, i, chunk in todo:
        t0 = time.time()
        outs = process(model, p, chunk, device, tag)
        S.write_shard(S.shard_path(p, i), outs)
        dt = time.time() - t0
        print(f"[{tag}] {p} shard {i:04d}: {len(chunk)} imgs in {dt:.0f}s ({dt / len(chunk) * 1000:.0f} ms/img), "
              f"{S.shard_path(p, i).stat().st_size / 2**20:.0f} MB", flush=True)
    print(f"[{tag}] done", flush=True)


def pilot(n: int, device: str) -> None:
    """Timing, memory and on-disk size on the first n Router-dev images. Writes only to /tmp."""
    ids = sorted(json.load(open(ROOT / "outputs/phase1/split_router_dev.json")))[:n]
    before = container_mem()
    model, _ = setup(device)
    t0 = time.time()
    outs = process(model, "router_dev", ids, device, "pilot", log_every=10)
    dt = (time.time() - t0) / n
    tmp = Path("/tmp/specialist_pilot_shard.npz")
    S.write_shard(tmp, outs)
    per_img = tmp.stat().st_size / n
    tmp.unlink()
    print(f"[pilot] {n} imgs: {dt * 1000:.0f} ms/img; container mem {before / 2**30:.1f} -> "
          f"{container_mem() / 2**30:.1f} GB; GPU peak {torch.cuda.max_memory_allocated(device) / 2**30:.1f} GB; "
          f"{per_img / 2**20:.2f} MB/img on disk -> {per_img * 14836 / 2**30:.1f} GB for 14,836 imgs; "
          f"~{dt * 14836 / 3600:.1f} h total", flush=True)


def git_state() -> tuple[str, bool]:
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--", "owr", "scripts"],
                                         cwd=ROOT, text=True).strip())
    return sha, dirty


def build_manifests() -> None:
    ids = partition_ids()
    git_sha, dirty = git_state()
    ckpt_sha = sha256_file(S.CHECKPOINT)
    for p in PARTITIONS:
        shards, seen = [], []
        for i, chunk in enumerate(shard_ids(ids[p])):
            path = S.shard_path(p, i)
            assert path.exists(), f"missing {path}"
            with np.load(path) as z:
                got = z["image_id"].tolist()
                assert got == chunk, f"{path}: image ids differ from the expected shard"
                for k, shape in EXPECTED_SHAPES.items():
                    assert z[k].shape == (len(chunk), *shape), (path, k, z[k].shape)
                    assert np.isfinite(z[k]).all(), (path, k)
            seen += got
            shards.append({"file": path.name, "n_images": len(chunk), "sha256": sha256_file(path)})
        assert sorted(seen) == sorted(ids[p])
        manifest = {
            "partition": p, "n_images": len(seen), "sealed": p in SEALED,
            "arrays": {k: list(v) for k, v in EXPECTED_SHAPES.items()},
            "dtypes": {"final_boxes": "float32 xyxy abs pixels", "final_logits": "float32 pre-sigmoid",
                       "layer_boxes": "float16 cxcywh normalised", "others": "float16"},
            "checkpoint": {"path": str(S.CHECKPOINT.relative_to(ROOT)), "sha256": ckpt_sha,
                           "weights": "EMA", "epoch": 62},
            "inference": {"batch": 1, "precision": "fp32", "tf32": False, "input": "resize 640x640, [0,1]",
                          "torch": torch.__version__},
            "git_sha": git_sha, "code_dirty": dirty,
            "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "shards": shards,
        }
        (S.CACHE_DIR / p / "manifest.json").write_text(json.dumps(manifest, indent=1))
        print(f"{p}: {len(seen)} images, {len(shards)} shards, manifest written")


def run_bank(device: str, worker: int, n_workers: int) -> None:
    """Specialist-train novelty reference bank (spec 11-D, 20.1): pooled encoder features +
    top-10 query embeddings per image. Same forward pass as the routing cache, reduced by
    S.bank_record before it is kept, so memory stays at one shard of small records.
    Shards are dealt round-robin to workers (one per GPU)."""
    tag = f"bank{worker}"
    ids = json.load(open(ROOT / "outputs/phase1/split_specialist_train.json"))
    model, _ = setup(device)
    shards = shard_ids(ids)
    todo = [(i, c) for i, c in enumerate(shards) if i % n_workers == worker and not S.bank_shard_path(i).exists()]
    print(f"[{tag}] {len(todo)} of {len(shards)} bank shards to do on {device}", flush=True)
    path = lambda i: ROOT / "data/images/train2017" / f"{i:012d}.jpg"  # noqa: E731
    for i, chunk in todo:
        t0, recs = time.time(), []
        for n, (img_id, (x, size)) in enumerate(zip(chunk, prefetched([path(j) for j in chunk], load_image, QUEUE_MAX)), 1):
            recs.append(S.bank_record(S.infer_one(model, x, size, img_id, device)))
            if n % 10 == 0:
                check_memory(tag)
        S.write_bank_shard(S.bank_shard_path(i), chunk, recs)
        print(f"[{tag}] bank shard {i:04d}: {len(chunk)} imgs in {time.time() - t0:.0f}s", flush=True)
    print(f"[{tag}] done", flush=True)


def bank_manifest() -> None:
    ids = json.load(open(ROOT / "outputs/phase1/split_specialist_train.json"))
    git_sha, dirty = git_state()
    shards, seen = [], []
    for i, chunk in enumerate(shard_ids(ids)):
        p = S.bank_shard_path(i)
        with np.load(p) as z:
            assert z["image_id"].tolist() == chunk, p
            assert z["top_embeds"].shape == (len(chunk), S.BANK_TOPK, 256) and z["enc_pooled"].shape == (len(chunk), 3, 2, 256)
            assert all(np.isfinite(z[k]).all() for k in S.BANK_ARRAYS)
        seen += chunk
        shards.append({"file": p.name, "n_images": len(chunk), "sha256": sha256_file(p)})
    assert sorted(seen) == sorted(ids)
    (S.BANK_DIR / "manifest.json").write_text(json.dumps({
        "partition": "specialist_train", "n_images": len(seen), "sealed": False, "top_k": S.BANK_TOPK,
        "arrays": {"enc_pooled": [3, 2, 256], "top_embeds": [S.BANK_TOPK, 256], "top_scores": [S.BANK_TOPK],
                   "top_labels": [S.BANK_TOPK]},
        "selection": "top-k queries by max sigmoid class score, final decoder layer",
        "checkpoint": {"path": str(S.CHECKPOINT.relative_to(ROOT)), "sha256": sha256_file(S.CHECKPOINT)},
        "git_sha": git_sha, "code_dirty": dirty,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "shards": shards}, indent=1))
    print(f"bank: {len(seen)} images, {len(shards)} shards, manifest written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--manifest", action="store_true")
    ap.add_argument("--pilot", type=int, default=0)
    ap.add_argument("--bank", action="store_true", help="Specialist-train reference bank (spec 11-D)")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--n-workers", type=int, default=1)
    a = ap.parse_args()
    if a.pilot:
        pilot(a.pilot, a.device)
    elif a.bank and a.manifest:
        bank_manifest()
    elif a.bank:
        run_bank(a.device, a.worker, a.n_workers)
    elif a.manifest:
        build_manifests()
    else:
        run(a.device)
