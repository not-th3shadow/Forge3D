"""Milestone 4D budget governance — Pause / Stop / Emergency-Stop control for refinement runs.

:class:`RefinementGovernor` owns the three control events handed to :meth:`RefinementEngine.run`
(``cancel_event``, ``pause_event``, ``emergency_event``) plus the set of Forge3D-owned Blender PIDs
that an Emergency Stop is allowed to terminate — *never* a user's interactive GUI session.

Semantics
----------
- **Pause**: the engine waits between refinement steps (never mid-transaction); resume continues.
- **Stop** (:meth:`stop`): cooperative cancel — the engine breaks out at its next check point,
  rolls back cleanly via the transaction machinery, and persists status ``cancelled``.
- **Emergency Stop** (:meth:`e_stop`): sets both the emergency and cancel events, then kills only
  registered Forge3D-owned PIDs (SIGTERM → grace period → SIGKILL). The engine observes the
  emergency flag at its next check point and persists status ``emergency_stopped``; because the
  sandbox's accepted GLB/blend already hold the last accepted state on disk, recovery is just
  re-importing :attr:`RefinementGovernor.last_accepted_mesh` into whichever session needs it.

Rollback target
---------------
After a run finishes (any status), ``last_accepted_mesh`` / ``last_accepted_blend`` point at the
sandbox's final accepted artifacts — the one-click "Restore Checkpoint" source for the UI timeline.
"""

from __future__ import annotations

import logging
import os
import signal
import threading
import time
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)


class RefinementGovernor:
    """Pause/Stop/E-Stop control surface for a refinement run."""

    def __init__(self) -> None:
        self.cancel_event = threading.Event()
        self.pause_event = threading.Event()
        self.emergency_event = threading.Event()
        self._owned_pids: set[int] = set()
        self.last_accepted_mesh: Path | None = None
        self.last_accepted_blend: Path | None = None

    # --- control surface -----------------------------------------------------

    @property
    def paused(self) -> bool:
        return self.pause_event.is_set()

    @property
    def cancelled(self) -> bool:
        return self.cancel_event.is_set()

    @property
    def emergency(self) -> bool:
        return self.emergency_event.is_set()

    def pause(self) -> None:
        """Ask the engine to wait between steps (never interrupts a running transaction)."""
        self.pause_event.set()

    def resume(self) -> None:
        self.pause_event.clear()

    def stop(self) -> None:
        """Cooperative cancel — clean rollback at the next engine check point."""
        self.cancel_event.set()

    def e_stop(
        self,
        bridge: Any | None = None,
        kill_pid: Callable[[int], bool] | None = None,
        grace_seconds: float = 2.0,
    ) -> list[int]:
        """Emergency stop: set emergency+cancel, then kill only Forge3D-owned PIDs.

        ``bridge`` (optional) contributes its :attr:`~forge3d.blender.bridge.BlenderBridge.owned_pid`
        so the engine's own background Blender is terminated too. ``kill_pid`` overrides the default
        SIGTERM→grace→SIGKILL sequence (used by tests). Returns every PID that was signalled.
        """
        self.emergency_event.set()
        self.cancel_event.set()
        if bridge is not None:
            pid = getattr(bridge, "owned_pid", None)
            if pid:
                self.register_owned_pid(int(pid))

        kill = kill_pid or (lambda pid: _default_kill_pid(pid, grace_seconds=grace_seconds))
        killed: list[int] = []
        for pid in sorted(self._owned_pids):
            try:
                if kill(pid):
                    killed.append(pid)
            except Exception:
                logger.warning("E-Stop failed to terminate PID %d", pid, exc_info=True)
        return killed

    def register_owned_pid(self, pid: int) -> None:
        self._owned_pids.add(int(pid))

    def unregister_owned_pid(self, pid: int) -> None:
        self._owned_pids.discard(int(pid))

    @property
    def owned_pids(self) -> list[int]:
        return sorted(self._owned_pids)

    def reset(self) -> None:
        """Clear all control events (keeps registered PIDs and rollback targets)."""
        self.cancel_event.clear()
        self.pause_event.clear()
        self.emergency_event.clear()

    def record_rollback_target(self, mesh_path: str | Path | None, blend_path: str | Path | None = None) -> None:
        if mesh_path:
            self.last_accepted_mesh = Path(mesh_path)
        if blend_path:
            self.last_accepted_blend = Path(blend_path)

    def restore_last_accepted(self, bridge: Any, timeout: float = 120.0) -> dict:
        """Re-import the last accepted mesh into a (live or background) Blender session."""
        if self.last_accepted_mesh is None or not Path(self.last_accepted_mesh).exists():
            raise FileNotFoundError(
                "No recorded last-accepted mesh — run the refinement engine once to populate it."
            )
        return bridge.execute_tool(
            "import_model", {"path": str(self.last_accepted_mesh)}, timeout=timeout
        )


def _default_kill_pid(pid: int, grace_seconds: float = 2.0) -> bool:
    """SIGTERM → wait up to ``grace_seconds`` → SIGKILL. Returns True if the PID still existed."""
    import psutil

    try:
        proc = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return False
    try:
        sig = signal.SIGTERM if os.name != "nt" else signal.SIGTERM
        proc.send_signal(sig)
    except psutil.NoSuchProcess:
        return True
    except Exception:
        pass
    deadline = time.monotonic() + grace_seconds
    while time.monotonic() < deadline:
        try:
            if not proc.is_running() or proc.status() == psutil.STATUS_ZOMBIE:
                return True
        except psutil.NoSuchProcess:
            return True
        time.sleep(0.1)
    try:
        proc.kill()
    except psutil.NoSuchProcess:
        return True
    except Exception:
        pass
    return True