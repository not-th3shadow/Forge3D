"""Resource-managed persistent headless Blender render worker with boundary-only recycling.

Addresses EEVEE/datablock memory growth across long refinement sessions while keeping the
user's Live Blender session, accepted checkpoints, and pending proposals untouched.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

import psutil

from forge3d.blender.bridge import BlenderBridge
from forge3d.core.models import BlenderMode, utc_now_iso

logger = logging.getLogger(__name__)


def _sample_process_rss_mb(pid: int | None) -> float:
    """Measure RSS (MB) of a Blender worker process including any child processes."""
    if not pid:
        return 0.0
    try:
        proc = psutil.Process(int(pid))
        total = proc.memory_info().rss
        for child in proc.children(recursive=True):
            try:
                total += child.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return round(total / (1024.0 * 1024.0), 2)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return 0.0


class ManagedRenderWorker:
    """Thread-safe persistent headless Blender renderer with RSS/job-count recycling."""

    def __init__(
        self,
        *,
        blender_executable: str = "",
        max_rss_mb: float = 1800.0,
        max_jobs: int = 24,
        idle_timeout_s: float = 300.0,
        startup_timeout_s: float = 30.0,
    ) -> None:
        self.blender_executable = blender_executable
        self.max_rss_mb = max(256.0, float(max_rss_mb))
        self.max_jobs = max(1, int(max_jobs))
        self.idle_timeout_s = max(10.0, float(idle_timeout_s))
        self.startup_timeout_s = max(5.0, float(startup_timeout_s))

        self._lock = threading.RLock()
        self._bridge = BlenderBridge()
        self._jobs_completed = 0
        self._total_jobs_completed = 0
        self._current_rss_mb = 0.0
        self._peak_rss_mb = 0.0
        self._recycle_count = 0
        self._last_recycle_reason = ""
        self._last_activity_ts = 0.0
        self._in_use = False
        self._recycle_history: list[dict[str, Any]] = []

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self._bridge.is_connected

    @property
    def owned_pid(self) -> int | None:
        with self._lock:
            return self._bridge.owned_pid

    def configure(
        self,
        *,
        blender_executable: str | None = None,
        max_rss_mb: float | None = None,
        max_jobs: int | None = None,
        idle_timeout_s: float | None = None,
    ) -> None:
        with self._lock:
            if blender_executable is not None:
                self.blender_executable = blender_executable
            if max_rss_mb is not None:
                self.max_rss_mb = max(256.0, float(max_rss_mb))
            if max_jobs is not None:
                self.max_jobs = max(1, int(max_jobs))
            if idle_timeout_s is not None:
                self.idle_timeout_s = max(10.0, float(idle_timeout_s))

    def acquire_bridge(self, blender_executable: str | None = None) -> BlenderBridge:
        """Return the connected headless BlenderBridge, launching lazily if needed."""
        with self._lock:
            exe = blender_executable or self.blender_executable
            if not self._bridge.is_connected:
                if not exe:
                    raise RuntimeError("No Blender executable configured for ManagedRenderWorker.")
                self._bridge.launch_and_connect(
                    exe,
                    mode=BlenderMode.BACKGROUND,
                    startup_timeout=self.startup_timeout_s,
                )
                self._jobs_completed = 0
                self._last_activity_ts = time.monotonic()
                self._current_rss_mb = _sample_process_rss_mb(self._bridge.owned_pid)
                self._peak_rss_mb = max(self._peak_rss_mb, self._current_rss_mb)
                logger.info(
                    "ManagedRenderWorker launched headless Blender PID=%s (rss=%.1f MB)",
                    self._bridge.owned_pid,
                    self._current_rss_mb,
                )
            self._in_use = True
            return self._bridge

    def release_bridge(self) -> None:
        with self._lock:
            self._in_use = False
            self._last_activity_ts = time.monotonic()

    def execute_tool(self, tool_name: str, params: dict[str, Any] | None = None, timeout: float | None = None) -> dict[str, Any]:
        """Proxy tool execution to the underlying bridge so ManagedRenderWorker is drop-in compatible."""
        with self._lock:
            if not self._bridge.is_connected:
                self.acquire_bridge()
            return self._bridge.execute_tool(tool_name, params, timeout=timeout)

    def record_job_completed(self, job_label: str = "", rss_override_mb: float | None = None) -> float:
        """Record one completed render/inspection job and sample worker memory usage."""
        with self._lock:
            self._jobs_completed += 1
            self._total_jobs_completed += 1
            self._last_activity_ts = time.monotonic()
            rss = float(rss_override_mb) if rss_override_mb is not None else _sample_process_rss_mb(self._bridge.owned_pid)
            self._current_rss_mb = round(rss, 2)
            self._peak_rss_mb = max(self._peak_rss_mb, self._current_rss_mb)
            self._in_use = False
            logger.debug(
                "ManagedRenderWorker job #%d (%s): rss=%.1f MB (peak=%.1f MB, limit=%.1f MB)",
                self._jobs_completed,
                job_label or "render",
                self._current_rss_mb,
                self._peak_rss_mb,
                self.max_rss_mb,
            )
            return self._current_rss_mb

    def should_recycle(self, *, now_monotonic: float | None = None) -> tuple[bool, str]:
        """Check whether RSS, job count, or idle timeout warrants recycling."""
        with self._lock:
            if not self._bridge.is_connected:
                return False, ""
            if self._current_rss_mb >= self.max_rss_mb:
                return True, f"rss_limit_reached({self._current_rss_mb:.1f}>={self.max_rss_mb:.1f}MB)"
            if self._jobs_completed >= self.max_jobs:
                return True, f"job_limit_reached({self._jobs_completed}>={self.max_jobs})"
            now = now_monotonic if now_monotonic is not None else time.monotonic()
            if self._last_activity_ts > 0.0 and (now - self._last_activity_ts) >= self.idle_timeout_s:
                idle_s = now - self._last_activity_ts
                return True, f"idle_timeout({idle_s:.0f}s>={self.idle_timeout_s:.0f}s)"
            return False, ""

    def maybe_recycle_at_boundary(
        self,
        *,
        force: bool = False,
        reason: str = "",
        now_monotonic: float | None = None,
    ) -> dict[str, Any] | None:
        """Recycle the headless worker strictly at a safe transaction/render boundary.

        Never touches accepted checkpoints, pending proposals, or unrelated Blender sessions.
        """
        with self._lock:
            if self._in_use and not force:
                return None
            if not self._bridge.is_connected:
                return None
            if not force:
                need, auto_reason = self.should_recycle(now_monotonic=now_monotonic)
                if not need:
                    return None
                eff_reason = reason or auto_reason
            else:
                eff_reason = reason or "manual_recycle"

            old_pid = self._bridge.owned_pid
            rss_before = self._current_rss_mb or _sample_process_rss_mb(old_pid)
            jobs_before = self._jobs_completed
            self._bridge.disconnect(graceful=True)
            self._recycle_count += 1
            self._last_recycle_reason = eff_reason
            self._jobs_completed = 0
            self._current_rss_mb = 0.0
            self._in_use = False
            event = {
                "timestamp": utc_now_iso(),
                "old_pid": old_pid,
                "rss_before_mb": round(rss_before, 2),
                "jobs_before": jobs_before,
                "reason": eff_reason,
                "recycle_index": self._recycle_count,
            }
            self._recycle_history.append(event)
            if len(self._recycle_history) > 40:
                self._recycle_history = self._recycle_history[-40:]
            logger.info(
                "ManagedRenderWorker recycled PID=%s (reason=%s, rss=%.1f MB, jobs=%d, count=%d)",
                old_pid,
                eff_reason,
                rss_before,
                jobs_before,
                self._recycle_count,
            )
            return event

    def shutdown(self) -> None:
        with self._lock:
            self._in_use = False
            if self._bridge.is_connected:
                self._bridge.disconnect(graceful=True)
            self._current_rss_mb = 0.0
            self._jobs_completed = 0

    def emergency_stop(self) -> int:
        with self._lock:
            self._in_use = False
            killed = self._bridge.emergency_stop()
            self._current_rss_mb = 0.0
            self._jobs_completed = 0
            return killed

    def telemetry(self) -> dict[str, Any]:
        with self._lock:
            connected = self._bridge.is_connected
            pid = self._bridge.owned_pid if connected else None
            if connected and pid:
                rss = _sample_process_rss_mb(pid)
                if rss > 0.0:
                    self._current_rss_mb = rss
                    self._peak_rss_mb = max(self._peak_rss_mb, rss)
            return {
                "connected": connected,
                "pid": pid,
                "jobs_completed": self._jobs_completed,
                "total_jobs_completed": self._total_jobs_completed,
                "max_jobs": self.max_jobs,
                "current_rss_mb": round(self._current_rss_mb, 2),
                "peak_rss_mb": round(self._peak_rss_mb, 2),
                "max_rss_mb": round(self.max_rss_mb, 2),
                "idle_timeout_s": round(self.idle_timeout_s, 1),
                "recycle_count": self._recycle_count,
                "last_recycle_reason": self._last_recycle_reason,
                "recycle_history": list(self._recycle_history[-10:]),
            }
