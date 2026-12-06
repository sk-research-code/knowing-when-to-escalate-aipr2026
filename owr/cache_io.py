"""Shared storage and runtime helpers for the model output caches (spec 20)."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SHARD = 500
PARTITIONS = ("router_dev", "calibration", "test")
SEALED = frozenset({"test"})
IMAGE_DIRS = {"router_dev": "train2017", "calibration": "train2017", "test": "val2017"}
N_EXPECTED = {"router_dev": 8000, "calibration": 2000, "test": 4836}

# Preserve the study guard in finite cgroups; avoid machine-wide limits on bare metal.
CGROUP_DIR = Path("/sys/fs/cgroup")


def memory_guard_bytes() -> int:
    """OWR_MEMORY_GUARD_GIB=0 disables the guard; positive values override it."""
    override = os.environ.get("OWR_MEMORY_GUARD_GIB")
    if override is not None:
        gib = float(override)
        if not np.isfinite(gib) or gib < 0:
            raise ValueError("OWR_MEMORY_GUARD_GIB must be finite and non-negative")
        return int(gib * 2**30)
    limit = CGROUP_DIR / "memory.max"
    value = limit.read_text().strip() if limit.exists() else "max"
    return min(15 * 2**30, int(.75 * int(value))) if value.isdigit() else 0


UNRECLAIMABLE = ("anon", "shmem", "file_dirty", "file_writeback", "kernel_stack", "slab_unreclaimable")


# --- partitions -----------------------------------------------------------------------


def partition_ids() -> dict[str, list[int]]:
    """Image ids of the three routing partitions, checked against the frozen counts."""
    from owr.coco_data import load_coco_split

    ids = {p: json.load(open(ROOT / f"outputs/phase1/split_{p}.json")) for p in ("router_dev", "calibration")}
    val = load_coco_split(ROOT / "data/annotations/instances_val2017.json", "val2017")
    ids["test"] = sorted(i for i in val.image_ids if val.per_image_counts.get(i))
    for p, n in N_EXPECTED.items():
        assert len(ids[p]) == len(set(ids[p])) == n, (p, len(ids[p]))
    return ids


def image_path(partition: str, image_id: int) -> Path:
    return ROOT / "data/images" / IMAGE_DIRS[partition] / f"{image_id:012d}.jpg"


def shard_ids(image_ids: list[int]) -> list[list[int]]:
    ids = sorted(image_ids)
    return [ids[i:i + SHARD] for i in range(0, len(ids), SHARD)]


# --- files ----------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_savez(path: Path, **arrays: np.ndarray) -> None:
    """Write to a temp file in the same directory, then os.replace: never a half shard."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
    os.replace(tmp, path)


def iter_shards(cache_dir: Path, partition: str, *, unseal: bool = False,
                keys: tuple[str, ...] | None = None):
    """Yield each shard of a partition as a dict of arrays, checksum-verified against the
    manifest. One shard in memory at a time: what Phase 7 needs for the per-layer embeddings
    (~7.4 GB for Router-dev as a whole)."""
    if partition in SEALED and not unseal:
        raise PermissionError(f"{partition!r} is the sealed final test set (spec 4.1); pass unseal=True "
                              "only for the final preregistered evaluation")
    manifest = json.loads((cache_dir / partition / "manifest.json").read_text())
    for rec in manifest["shards"]:
        p = cache_dir / partition / rec["file"]
        if sha256_file(p) != rec["sha256"]:
            raise RuntimeError(f"checksum mismatch: {p}")
        with np.load(p) as z:
            yield {k: z[k] for k in (keys or z.files)}


def load_partition(cache_dir: Path, partition: str, *, unseal: bool = False,
                   keys: tuple[str, ...] | None = None) -> dict[str, np.ndarray]:
    """Concatenate all shards of a partition (see ``iter_shards``).

    ``keys`` restricts which arrays are read (npz reads each array lazily), so a light
    analysis need not pull the large embedding tensors into memory."""
    parts = list(iter_shards(cache_dir, partition, unseal=unseal, keys=keys))
    return {k: np.concatenate([d[k] for d in parts]) for k in parts[0]}


# --- runtime --------------------------------------------------------------------------


def prefetched(paths, load, maxsize: int = 4):
    """Yield ``load(path)`` for each path, decoded one step ahead on a background thread.

    The blocking ``put`` on a bounded queue is what bounds memory: the thread stops when
    ``maxsize`` items are waiting. (The Phase 3 crashes came from a ThreadPoolExecutor.map
    that held a whole shard of decoded images; see scripts/run_gd_cache.py.)
    An exception in ``load`` is re-raised in the consumer instead of hanging it.
    """
    import threading
    from queue import Queue

    q: Queue = Queue(maxsize=maxsize)
    done = object()

    def work():
        try:
            for p in paths:
                q.put(load(p))
            q.put(done)
        except BaseException as e:  # noqa: BLE001 - forwarded to the consumer
            q.put(e)

    threading.Thread(target=work, daemon=True).start()
    while (item := q.get()) is not done:
        if isinstance(item, BaseException):
            raise item
        yield item


def container_mem() -> int:
    """Total charged memory (memory.current), including reclaimable file cache. For logs."""
    p = CGROUP_DIR / "memory.current"
    return int(p.read_text()) if p.exists() else 0


def unreclaimable_mem(stat_path: Path = CGROUP_DIR / "memory.stat") -> int:
    """Container memory that can't be dropped under pressure (sum of ``UNRECLAIMABLE``)."""
    if not stat_path.exists():
        return 0
    stat = dict(line.split() for line in stat_path.read_text().splitlines())
    return sum(int(stat.get(k, 0)) for k in UNRECLAIMABLE)


def check_memory(tag: str) -> None:
    """Exit this worker (code 3) rather than let the container hit its memory limit.
    Nothing partial is written: shards are atomic, so a rerun resumes cleanly."""
    threshold = memory_guard_bytes()
    if not threshold:
        return
    used = unreclaimable_mem()
    if used > threshold:
        print(f"[{tag}] MEMORY GUARD: unreclaimable container memory {used / 2**30:.1f} GB > "
              f"{threshold / 2**30:.1f} GB, stopping this worker", flush=True)
        os._exit(3)
