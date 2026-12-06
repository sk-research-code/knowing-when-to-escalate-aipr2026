"""Run the frozen Grounding DINO-T over the routing images and cache outputs (spec 20)."""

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

import torch  # noqa: E402

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from owr import gd_cache as C  # noqa: E402
from owr.cache_io import check_memory, container_mem, image_path, partition_ids, prefetched  # noqa: E402
from owr.gd_prompt import build_prompt  # noqa: E402

QUEUE_MAX = 4  # ~18 MB per encoded image, so <= ~75 MB buffered per worker


def work_items(ids, worker: int, nworkers: int):
    items = [(p, i, chunk) for p in C.PARTITIONS for i, chunk in enumerate(C.shard_ids(ids[p]))]
    return items[worker::nworkers]


def run_worker(worker: int, nworkers: int, device: str) -> None:
    torch.backends.cuda.matmul.allow_tf32 = False  # V100 has no TF32; explicit for A100 reruns
    torch.backends.cudnn.allow_tf32 = False
    tag = f"worker {worker}"
    ids = partition_ids()
    model, proc = C.load_model(device)
    prompt = build_prompt(proc.tokenizer)
    todo = [(p, i, chunk) for p, i, chunk in work_items(ids, worker, nworkers) if not C.shard_path(p, i).exists()]
    print(f"[{tag}] {len(todo)} shards to do on {device}; container mem "
          f"{container_mem() / 2**30:.1f} GB", flush=True)
    for p, i, chunk in todo:
        t0 = time.time()
        outs = process(model, proc, prompt, p, chunk, device, tag)
        C.write_shard(C.shard_path(p, i), outs)
        dt = time.time() - t0
        print(f"[worker {worker}] {p} shard {i:04d}: {len(chunk)} imgs in {dt:.0f}s "
              f"({dt / len(chunk) * 1000:.0f} ms/img)", flush=True)
    print(f"[worker {worker}] done", flush=True)


def process(model, proc, prompt, partition, chunk, device, tag, log_every=50):
    """Decode + preprocess run one step ahead on a background thread (cache_io.prefetched),
    so the GPU doesn't wait on the CPU. Preprocessing costs about as much as the forward pass.

    History: the original ``ThreadPoolExecutor.map`` prefetch submitted every image of the
    shard up front and held each finished result until consumed, so its ``maxsize`` bounded
    nothing. Measured: queue=16 but all 40 test images (+0.94 GB) resident. Over a 500-image
    shard that's up to ~9 GB per worker, ~18 GB for two, against the container's 20 GB
    limit: the most likely cause of the three notebook crashes."""
    from PIL import Image

    load = lambda p: C.preprocess(proc, prompt, Image.open(p).convert("RGB"))  # noqa: E731
    outs, t0 = [], time.time()
    encoded = prefetched([image_path(partition, img) for img in chunk], load, QUEUE_MAX)
    for n, (img_id, (enc, size)) in enumerate(zip(chunk, encoded), 1):
        outs.append(C.infer_encoded(model, prompt, enc, size, img_id, device))
        if n % 10 == 0:
            check_memory(tag)
        if n % log_every == 0:
            print(f"[{tag}]   {partition} {n}/{len(chunk)}  {(time.time() - t0) / n * 1000:.0f} ms/img  "
                  f"mem {container_mem() / 2**30:.1f} GB", flush=True)
    return outs


def pilot(n: int, device: str) -> None:
    """Timing and memory on the first n Router-dev images. Writes nothing."""
    ids = sorted(json.load(open(ROOT / "outputs/phase1/split_router_dev.json")))[:n]
    before = container_mem()
    model, proc = C.load_model(device)
    prompt = build_prompt(proc.tokenizer)
    t0 = time.time()
    process(model, proc, prompt, "router_dev", ids, device, "pilot", log_every=10)
    dt = (time.time() - t0) / n
    print(f"[pilot] {n} imgs: {dt * 1000:.0f} ms/img; container mem {before / 2**30:.1f} -> "
          f"{container_mem() / 2**30:.1f} GB; GPU peak {torch.cuda.max_memory_allocated(device) / 2**30:.1f} GB",
          flush=True)


def build_manifests() -> None:
    import transformers

    ids = partition_ids()
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--", "owr", "scripts"],
                                         cwd=ROOT, text=True).strip())
    assert C.sha256_file(C.GD_WEIGHTS / "model.safetensors") == C.CKPT_SHA256
    from transformers import AutoTokenizer

    prompt = build_prompt(AutoTokenizer.from_pretrained(str(C.GD_WEIGHTS), local_files_only=True))
    for p in C.PARTITIONS:
        chunks = C.shard_ids(ids[p])
        shards, seen = [], []
        for i, chunk in enumerate(chunks):
            path = C.shard_path(p, i)
            assert path.exists(), f"missing {path}"
            import numpy as np

            with np.load(path) as z:
                got = z["image_id"].tolist()
                assert got == chunk, f"{path}: image ids differ from the expected shard"
                assert z["scores"].shape == (len(chunk), C.KEEP, 65) and z["boxes"].shape == (len(chunk), C.KEEP, 4)
                assert np.isfinite(z["scores"]).all() and np.isfinite(z["boxes"]).all()
            seen += got
            shards.append({"file": path.name, "n_images": len(chunk), "sha256": C.sha256_file(path)})
        assert sorted(seen) == sorted(ids[p])
        manifest = {
            "partition": p, "n_images": len(seen), "sealed": p in C.SEALED,
            "keep_queries": C.KEEP, "selection": "top-300 queries by max class score (see owr/gd_cache.py)",
            "dtypes": {"boxes": "float32 xyxy abs pixels", "scores": "float32 (65 classes)", "query_idx": "int16"},
            "checkpoint": {"repo": "IDEA-Research/grounding-dino-tiny",
                           "commit": "a2bb814dd30d776dcf7e30523b00659f4f141c71", "sha256": C.CKPT_SHA256},
            "inference": {"batch": 1, "precision": "fp32", "tf32": False,
                          "transformers": transformers.__version__, "torch": torch.__version__},
            "prompt": {"text": prompt.text, "class_names": list(prompt.class_names),
                       "token_spans": [list(s) for s in prompt.token_spans], "n_tokens": len(prompt.input_ids)},
            "git_sha": git_sha, "code_dirty": dirty,
            "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "shards": shards,
        }
        (C.CACHE_DIR / p / "manifest.json").write_text(json.dumps(manifest, indent=1))
        print(f"{p}: {len(seen)} images, {len(shards)} shards, manifest written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--nworkers", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--manifest", action="store_true")
    ap.add_argument("--pilot", type=int, default=0)
    a = ap.parse_args()
    if a.pilot:
        pilot(a.pilot, a.device)
    elif a.manifest:
        build_manifests()
    else:
        run_worker(a.worker, a.nworkers, a.device)
