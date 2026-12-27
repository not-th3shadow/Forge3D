"""Lightweight stage profiler & process-tree resource sampler (Milestone 4C.1).

Records wall-clock time (ms) and call counts across explicit refinement buckets
and samples full process-tree memory (parent Python + all Blender child processes),
CPU utilization, and optional GPU VRAM via ``nvidia-smi``.
"""

from __future__ import annotations

import subprocess
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator

import psutil

PROFILER_BUCKETS: tuple[str, ...] = (
    "blender_init",
    "mesh_import_export",
    "rendering",
    "geometric_analysis",
    "self_intersection",
    "candidate_generation",
    "evaluation",
    "checkpoint_persistence",
    "reporting",
)


def query_gpu_metrics() -> dict[str, float | None]:
    """Best-effort RTX/CUDA metrics via nvidia-smi (gracefully returns None if absent)."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3.0,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {"vram_used_mb": None, "vram_total_mb": None, "gpu_util_pct": None}
        first = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        if len(parts) < 3:
            return {"vram_used_mb": None, "vram_total_mb": None, "gpu_util_pct": None}
        return {
            "vram_used_mb": float(parts[0]),
            "vram_total_mb": float(parts[1]),
            "gpu_util_pct": float(parts[2]),
        }
    except Exception:
        return {"vram_used_mb": None, "vram_total_mb": None, "gpu_util_pct": None}


def sample_process_tree_resources(pid: int | None = None, *, include_gpu: bool = False) -> dict[str, Any]:
    """Return RSS (MB) and CPU % summed across parent process and all recursive children."""
    parent_rss_mb = 0.0
    children_rss_mb = 0.0
    child_count = 0
    total_cpu_pct = 0.0
    try:
        root = psutil.Process(pid) if pid is not None else psutil.Process()
        parent_rss_mb = root.memory_info().rss / (1024.0 * 1024.0)
        total_cpu_pct += float(root.cpu_percent(interval=None))
        for child in root.children(recursive=True):
            try:
                children_rss_mb += child.memory_info().rss / (1024.0 * 1024.0)
                total_cpu_pct += float(child.cpu_percent(interval=None))
                child_count += 1
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass

    out: dict[str, Any] = {
        "parent_rss_mb": round(parent_rss_mb, 2),
        "children_rss_mb": round(children_rss_mb, 2),
        "tree_rss_mb": round(parent_rss_mb + children_rss_mb, 2),
        "child_count": child_count,
        "cpu_pct_sum": round(total_cpu_pct, 1),
    }
    if include_gpu:
        out.update(query_gpu_metrics())
    return out


@dataclass
class _BucketStat:
    total_ms: float = 0.0
    calls: int = 0
    max_ms: float = 0.0


@dataclass
class StageProfiler:
    """Thread-safe bucketed timer + peak process-tree resource tracker."""

    label: str = "refinement"
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _buckets: dict[str, _BucketStat] = field(default_factory=dict)
    _started_at: float = field(default_factory=time.monotonic)
    peak_parent_rss_mb: float = 0.0
    peak_children_rss_mb: float = 0.0
    peak_tree_rss_mb: float = 0.0
    peak_vram_used_mb: float | None = None
    peak_gpu_util_pct: float | None = None

    def record(self, bucket: str, duration_ms: float) -> None:
        if duration_ms < 0.0:
            duration_ms = 0.0
        with self._lock:
            st = self._buckets.get(bucket)
            if st is None:
                st = _BucketStat()
                self._buckets[bucket] = st
            st.total_ms += float(duration_ms)
            st.calls += 1
            if duration_ms > st.max_ms:
                st.max_ms = float(duration_ms)

    @contextmanager
    def measure(self, bucket: str) -> Iterator[None]:
        t0 = time.monotonic()
        try:
            yield
        finally:
            self.record(bucket, (time.monotonic() - t0) * 1000.0)

    def sample_resources(self, *, include_gpu: bool = False) -> dict[str, Any]:
        snap = sample_process_tree_resources(include_gpu=include_gpu)
        with self._lock:
            self.peak_parent_rss_mb = max(self.peak_parent_rss_mb, float(snap["parent_rss_mb"]))
            self.peak_children_rss_mb = max(self.peak_children_rss_mb, float(snap["children_rss_mb"]))
            self.peak_tree_rss_mb = max(self.peak_tree_rss_mb, float(snap["tree_rss_mb"]))
            vram = snap.get("vram_used_mb")
            if vram is not None:
                self.peak_vram_used_mb = float(vram) if self.peak_vram_used_mb is None else max(self.peak_vram_used_mb, float(vram))
            gutil = snap.get("gpu_util_pct")
            if gutil is not None:
                self.peak_gpu_util_pct = float(gutil) if self.peak_gpu_util_pct is None else max(self.peak_gpu_util_pct, float(gutil))
        return snap

    def total_wall_seconds(self) -> float:
        return max(0.0, time.monotonic() - self._started_at)

    def to_dict(self) -> dict[str, Any]:
        wall_ms = self.total_wall_seconds() * 1000.0
        with self._lock:
            bucket_sum_ms = sum(st.total_ms for st in self._buckets.values())
            denom = max(1e-6, bucket_sum_ms)
            buckets_out: dict[str, dict[str, Any]] = {}
            for name in PROFILER_BUCKETS:
                st = self._buckets.get(name)
                if st is None:
                    buckets_out[name] = {"total_ms": 0.0, "calls": 0, "max_ms": 0.0, "pct_of_measured": 0.0}
                else:
                    buckets_out[name] = {
                        "total_ms": round(st.total_ms, 2),
                        "calls": int(st.calls),
                        "max_ms": round(st.max_ms, 2),
                        "pct_of_measured": round(100.0 * st.total_ms / denom, 1),
                    }
            for name, st in self._buckets.items():
                if name not in buckets_out:
                    buckets_out[name] = {
                        "total_ms": round(st.total_ms, 2),
                        "calls": int(st.calls),
                        "max_ms": round(st.max_ms, 2),
                        "pct_of_measured": round(100.0 * st.total_ms / denom, 1),
                    }
            return {
                "label": self.label,
                "wall_seconds": round(wall_ms / 1000.0, 2),
                "measured_total_seconds": round(bucket_sum_ms / 1000.0, 2),
                "buckets": buckets_out,
                "resources": {
                    "peak_parent_rss_mb": round(self.peak_parent_rss_mb, 2),
                    "peak_children_rss_mb": round(self.peak_children_rss_mb, 2),
                    "peak_tree_rss_mb": round(self.peak_tree_rss_mb, 2),
                    "peak_vram_used_mb": round(self.peak_vram_used_mb, 1) if self.peak_vram_used_mb is not None else None,
                    "peak_gpu_util_pct": round(self.peak_gpu_util_pct, 1) if self.peak_gpu_util_pct is not None else None,
                },
            }
