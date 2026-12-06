"""Tests for owr/cache_io.py: the memory guard ignores reclaimable file cache."""

from __future__ import annotations

from owr.cache_io import unreclaimable_mem

GB = 2**30


def test_unreclaimable_excludes_clean_file_cache(tmp_path):
    """The 2026-10-01 false trip: 15 GB charged, 10 GB of it clean page cache."""
    stat = tmp_path / "memory.stat"
    stat.write_text("\n".join([
        f"anon {int(2.6 * GB)}", f"file {10 * GB}", f"inactive_file {int(9.8 * GB)}",
        "shmem 0", "file_dirty 4096", "file_writeback 0", f"slab_unreclaimable {GB // 10}",
        "kernel_stack 1048576",
    ]))
    used = unreclaimable_mem(stat)
    assert 2.6 * GB < used < 3 * GB


def test_dirty_pages_count(tmp_path):
    """Dirty or in-flight pages can't be dropped until written, so they count."""
    stat = tmp_path / "memory.stat"
    stat.write_text(f"anon {GB}\nfile_dirty {GB}\nfile_writeback {GB}\nfile {5 * GB}")
    assert unreclaimable_mem(stat) == 3 * GB


def test_missing_stat_file(tmp_path):
    assert unreclaimable_mem(tmp_path / "nope") == 0


def test_prefetched_order_bound_and_errors():
    import threading
    import time

    import pytest

    from owr.cache_io import prefetched

    seen = []
    def load(p):
        seen.append(p)
        return p * 10
    gen = prefetched(range(20), load, maxsize=2)
    assert next(gen) == 0
    time.sleep(0.2)  # give the worker time to run ahead as far as it can
    assert len(seen) <= 4  # 1 consumed + 2 queued + 1 blocked in put: bounded, not all 20
    assert list(gen) == [p * 10 for p in range(1, 20)]

    def bad(p):
        if p == 3:
            raise ValueError("boom")
        return p
    with pytest.raises(ValueError, match="boom"):
        list(prefetched(range(10), bad))
    assert threading.active_count() < 50


def test_memory_guard_respects_host_and_override(tmp_path, monkeypatch):
    from owr import cache_io
    monkeypatch.setattr(cache_io, "CGROUP_DIR", tmp_path)
    monkeypatch.delenv("OWR_MEMORY_GUARD_GIB", raising=False)
    (tmp_path / "memory.max").write_text("max")
    assert cache_io.memory_guard_bytes() == 0
    (tmp_path / "memory.max").write_text(str(8 * GB))
    assert cache_io.memory_guard_bytes() == 6 * GB
    monkeypatch.setenv("OWR_MEMORY_GUARD_GIB", "2")
    assert cache_io.memory_guard_bytes() == 2 * GB
    monkeypatch.setenv("OWR_MEMORY_GUARD_GIB", "0")
    assert cache_io.memory_guard_bytes() == 0
