"""Train the specialist with automatic resume and holdout checkpoint selection."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _proc import run_logged  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/specialist_rtdetrv2_r50_ovcoco48.yml"
OUT = ROOT / "runs/specialist/main"
ENTRY = ROOT / "jobs/_train_entry.py"
PY = sys.executable
EPOCHS = 72
SEED = 0


def epochs_done() -> int:
    """Completed epochs, from the resume state itself (not log.txt).

    The checkpoint, rather than the text log, determines the resume epoch.
    """
    last = OUT / "last.pth"
    if not last.exists():
        return 0
    state = torch.load(last, map_location="cpu", weights_only=False, mmap=True)
    return int(state["last_epoch"]) + 1


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    n_gpus = torch.cuda.device_count()
    if n_gpus < 1:
        print("[train] no GPUs visible", flush=True)
        return 1
    if 16 % n_gpus:
        print(f"[train] {n_gpus} GPUs does not divide total batch 16; refusing to change recipe", flush=True)
        return 1

    done = epochs_done()
    print(f"[train] GPUs={n_gpus} epochs_done={done}/{EPOCHS}", flush=True)
    if done >= EPOCHS:
        print("[train] already complete", flush=True)
        return 0

    cmd = [
        PY, "-m", "torch.distributed.run", f"--nproc_per_node={n_gpus}",
        "--master_port=29531", str(ENTRY),
        "-c", str(CONFIG), "--use-amp", f"--seed={SEED}",
        "--output-dir", str(OUT),
        "-u", "checkpoint_freq=100000", "print_freq=100",
    ]
    last = OUT / "last.pth"
    if last.exists():
        cmd += ["-r", str(last)]
        print(f"[train] resuming from {last}", flush=True)

    run_meta = OUT / "runs.jsonl"
    with run_meta.open("a") as f:
        f.write(json.dumps({"start": time.strftime("%Y-%m-%dT%H:%M:%S"), "gpus": n_gpus,
                            "epochs_done_at_start": done, "resume": last.exists(),
                            "cmd": cmd}) + "\n")

    print("[train] cmd:", " ".join(cmd), flush=True)
    rc = run_logged(cmd, OUT / "train_stdout.log")
    print(f"[train] exit code {rc}; epochs_done={epochs_done()}/{EPOCHS}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
