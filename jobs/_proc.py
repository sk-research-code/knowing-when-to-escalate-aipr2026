"""Run a subprocess and retain its combined output."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def run_logged(cmd: list[str], log_path: Path, cwd: str | None = None) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", buffering=1) as log:  # line-buffered: survives a kill
        log.write(f"\n===== CMD: {' '.join(cmd)}\n")
        proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            log.write(line)
            sys.stdout.write(line)
        rc = proc.wait()
        log.write(f"===== EXIT CODE: {rc}\n")
    return rc
