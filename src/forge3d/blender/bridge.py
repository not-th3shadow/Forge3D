"""High-level BlenderBridge coordinator and interruptible progressive job worker."""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import QThread, Signal

from forge3d.blender.process import BlenderProcessManager
from forge3d.blender.protocol import BlenderIPCClient, BlenderIPCError
from forge3d.core.models import (
    BlenderMode,
    CheckpointRecord,
    JobRecord,
    OperationRecord,
)
from forge3d.project.manager import ProjectManager
from forge3d.tools.registry import ToolRegistry, build_default_tool_registry

logger = logging.getLogger(__name__)


POTION_STEP_NAMES: list[tuple[int, str]] = [
    (1, "Curved apothecary glass flask"),
    (2, "Glass fluting, foot rim & subsurf"),
    (3, "Emerald elixir liquid & meniscus"),
    (4, "Forged brass neck bands & rivets"),
    (5, "Shoulder clasps & belt loop ring"),
    (6, "Hand-carved tapered cork stopper"),
    (7, "Crimson wax collar & medallion seal"),
    (8, "Principled BSDF materials & finalize"),
]


class BlenderBridge:
    """Coordinates ToolRegistry validation, owned Blender subprocess, IPC client, and checkpoints."""

    def __init__(self, registry: ToolRegistry | None = None) -> None:
        self.registry = registry or build_default_tool_registry()
        self.process = BlenderProcessManager()
        self.client: BlenderIPCClient | None = None
        self._lock = threading.Lock()

    @property
    def is_connected(self) -> bool:
        return self.process.is_running() and self.client is not None

    @property
    def mode(self) -> BlenderMode | None:
        return self.process.mode if self.process.is_running() else None

    @property
    def owned_pid(self) -> int | None:
        return self.process.owned_pid

    def launch_and_connect(
        self,
        blender_executable: str,
        mode: BlenderMode,
        blend_file: Path | None = None,
        startup_timeout: float = 30.0,
    ) -> dict[str, Any]:
        with self._lock:
            if self.is_connected:
                self._disconnect_locked(graceful=True)
            host, port, token = self.process.launch(
                blender_executable=blender_executable,
                mode=mode,
                blend_file=blend_file,
                startup_timeout=startup_timeout,
            )
            client = BlenderIPCClient(host=host, port=port, token=token, timeout=60.0)
            client.connect()
            self.client = client
            return client.call("ping", timeout=10.0)

    def execute_tool(self, tool_name: str, params: dict[str, Any] | None = None, timeout: float | None = None) -> dict[str, Any]:
        validated = self.registry.validate_call(tool_name, params)
        with self._lock:
            if not self.is_connected or self.client is None:
                raise BlenderIPCError("Blender bridge is not connected. Launch Live or Background Blender first.")
            eff_timeout = timeout
            if eff_timeout is None:
                if tool_name == "ping":
                    eff_timeout = 10.0
                elif tool_name in {"import_generated_asset", "save_checkpoint", "export_glb", "export_blend"}:
                    eff_timeout = 60.0
            try:
                return self.client.call(tool_name, validated, timeout=eff_timeout)
            except BlenderIPCError:
                if not self.process.is_running() and self.client is not None:
                    self.client.close()
                    self.client = None
                raise

    def _disconnect_locked(self, graceful: bool = True) -> None:
        if self.client is not None:
            if graceful and self.process.is_running():
                try:
                    self.client.call("shutdown", {}, timeout=5.0)
                except Exception:
                    pass
            self.client.close()
            self.client = None
        if graceful:
            if not self.process.wait_for_exit(timeout=5.0):
                self.process.emergency_stop()
        else:
            self.process.emergency_stop()

    def disconnect(self, graceful: bool = True) -> None:
        with self._lock:
            self._disconnect_locked(graceful=graceful)

    def emergency_stop(self) -> int:
        with self._lock:
            if self.client is not None:
                self.client.close()
                self.client = None
            return self.process.emergency_stop()

    def save_checkpoint(self, project: ProjectManager, label: str, step_name: str = "") -> CheckpointRecord:
        ts_tag = time.strftime("%Y%m%d_%H%M%S")
        safe_lbl = "".join(c if c.isalnum() or c in "-_" else "_" for c in label).strip("_")[:40] or "checkpoint"
        chk_blend = project.checkpoints_dir / f"{ts_tag}_{safe_lbl}.blend"
        chk_glb = project.checkpoints_dir / f"{ts_tag}_{safe_lbl}.glb"
        res = self.execute_tool(
            "save_checkpoint",
            {"path": str(chk_blend), "preview_glb_path": str(chk_glb)},
        )
        stats = res.get("stats") or {}
        rec = CheckpointRecord(
            label=label,
            step_name=step_name,
            blend_path=res.get("blend_path", str(chk_blend)),
            preview_glb_path=res.get("preview_glb_path", str(chk_glb)),
            vertex_count=int(stats.get("vertex_count", 0)),
            face_count=int(stats.get("face_count", 0)),
        )
        project.record_checkpoint(rec)
        return rec

    def restore_checkpoint(self, checkpoint: CheckpointRecord, project: ProjectManager | None = None) -> dict[str, Any]:
        preview = str(project.preview_glb_path) if project else ""
        return self.execute_tool(
            "restore_checkpoint",
            {"path": checkpoint.blend_path, "preview_glb_path": preview},
        )

    # --- Milestone 4D Live Blender Sync --------------------------------------

    def sync_after_run(
        self, accepted_glb: str | Path, rename_refined: bool = True
    ) -> dict[str, Any]:
        """Re-import the engine's accepted mesh into a connected (live) session.

        The previous ``Forge3D_Refined`` object is removed first so repeated runs replace rather than
        accumulate; ``find_refined_objects`` then guarantees the persistent name exists even if the
        import produced nothing. Returns the import result plus the fingerprint of what landed.
        """
        self.execute_tool("select_all", {}, timeout=30.0)
        try:
            self.execute_tool("delete_selected", {}, timeout=30.0)
        except Exception:
            pass
        import_result = self.execute_tool(
            "import_model", {"path": str(accepted_glb)}, timeout=180.0
        )
        if rename_refined:
            self.execute_tool("find_refined_objects", {}, timeout=30.0)
        fingerprint = self.fingerprint_mesh()
        return {**import_result, "fingerprint": fingerprint.get("fingerprint", "")}

    def fingerprint_mesh(self) -> dict[str, Any]:
        """Deterministic geometry fingerprint of the live session's meshes (manual-edit detector)."""
        result = self.execute_tool("fingerprint_mesh", {}, timeout=60.0)
        return result if isinstance(result, dict) else {"raw": result}

    def find_refined_objects(self) -> dict[str, Any]:
        """Locate or create the persistent ``Forge3D_Refined`` object in the live session."""
        result = self.execute_tool("find_refined_objects", {}, timeout=30.0)
        return result if isinstance(result, dict) else {"raw": result}

    def switch_mode(
        self,
        target_mode: BlenderMode,
        project: ProjectManager,
        blender_executable: str = "",
    ) -> dict[str, Any]:
        """Safely transition between Live GUI and Background Headless via checkpoint + relaunch."""
        exe = blender_executable or self.process.executable
        if not exe:
            raise RuntimeError("No Blender executable configured for mode switch.")
        chk_path: Path | None = None
        if self.is_connected:
            rec = self.save_checkpoint(project, f"pre_switch_{target_mode.value}", step_name="mode_switch")
            chk_path = Path(rec.blend_path)
            self.disconnect(graceful=True)
        ping = self.launch_and_connect(exe, mode=target_mode, blend_file=chk_path)
        # Refresh preview GLB so viewport stays synchronized
        if project is not None:
            try:
                self.execute_tool("export_glb", {"path": str(project.preview_glb_path)})
            except Exception as exc:
                logger.warning("Preview GLB refresh after mode switch failed: %s", exc)
        return ping


class ProgressiveJobWorker(QThread):
    """Executes multi-step Blender tool sequences with immediate pause/resume/cancel control."""

    progress_changed = Signal(int, int, str, float, object)  # done, total, label, elapsed, eta_or_none
    step_completed = Signal(int, str, dict, str)  # step_idx, tool_name, stats, preview_glb_path
    checkpoint_created = Signal(object)  # CheckpointRecord
    state_changed = Signal(str)  # running, paused, cancelling, completed, cancelled, failed
    job_finished = Signal(bool, str)  # success, message

    def __init__(
        self,
        bridge: BlenderBridge,
        project: ProjectManager,
        title: str,
        steps: list[tuple[str, str, dict[str, Any]]],  # (label, tool_name, params)
        auto_checkpoint: bool = True,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.bridge = bridge
        self.project = project
        self.title = title
        self.steps = steps
        self.auto_checkpoint = auto_checkpoint
        self._pause_event = threading.Event()
        self._pause_event.set()  # set == not paused
        self._cancel_requested = False

    def pause(self) -> None:
        self._pause_event.clear()
        self.state_changed.emit("paused")

    def resume(self) -> None:
        self._pause_event.set()
        self.state_changed.emit("running")

    def cancel(self) -> None:
        self._cancel_requested = True
        self._pause_event.set()
        self.state_changed.emit("cancelling")

    def run(self) -> None:
        total = len(self.steps)
        start_time = time.monotonic()
        job = JobRecord(title=self.title, status="running", total_steps=total, completed_steps=0)
        self.project.record_job(job)
        self.state_changed.emit("running")

        try:
            for idx, (label, tool_name, params) in enumerate(self.steps, start=1):
                # Responsive pause / cancel gate before each step
                while not self._pause_event.is_set() and not self._cancel_requested:
                    self.msleep(80)
                if self._cancel_requested:
                    job.status = "cancelled"
                    job.current_step = f"Cancelled before step {idx}: {label}"
                    job.elapsed_seconds = time.monotonic() - start_time
                    self.project.record_job(job)
                    self.project.record_operation(
                        OperationRecord(
                            job_id=job.id,
                            tool_name=tool_name,
                            status="cancelled",
                            summary=f"Cancelled before: {label}",
                        )
                    )
                    self.state_changed.emit("cancelled")
                    self.job_finished.emit(False, f"Cancelled at step {idx}/{total} ({label}).")
                    return

                elapsed = time.monotonic() - start_time
                eta = (elapsed / (idx - 1)) * (total - (idx - 1)) if idx > 1 else None
                job.current_step = label
                job.elapsed_seconds = elapsed
                job.eta_seconds = eta
                self.project.record_job(job)
                self.progress_changed.emit(idx - 1, total, label, elapsed, eta)

                step_t0 = time.monotonic()
                res = self.bridge.execute_tool(tool_name, params)
                step_ms = (time.monotonic() - step_t0) * 1000.0
                stats = res.get("stats") or {}
                preview_glb = res.get("preview_glb_path") or params.get("preview_glb_path", "")

                self.project.record_operation(
                    OperationRecord(
                        job_id=job.id,
                        tool_name=tool_name,
                        status="ok",
                        duration_ms=round(step_ms, 1),
                        summary=f"{label} ({stats.get('vertex_count', 0)} verts, {stats.get('face_count', 0)} faces)",
                        details_json=json.dumps({"step": idx, "stats": stats}),
                    )
                )

                if self.auto_checkpoint and not self._cancel_requested:
                    try:
                        chk = self.bridge.save_checkpoint(
                            self.project,
                            label=f"step_{idx:02d}_{label[:24]}",
                            step_name=label,
                        )
                        self.checkpoint_created.emit(chk)
                    except Exception as chk_exc:
                        logger.warning("Auto-checkpoint failed at step %d: %s", idx, chk_exc)

                elapsed = time.monotonic() - start_time
                eta = (elapsed / idx) * (total - idx) if idx < total else 0.0
                job.completed_steps = idx
                job.elapsed_seconds = elapsed
                job.eta_seconds = eta
                self.project.record_job(job)
                self.progress_changed.emit(idx, total, label, elapsed, eta)
                self.step_completed.emit(idx, tool_name, stats, str(preview_glb))

            job.status = "completed"
            job.current_step = "Completed"
            job.elapsed_seconds = time.monotonic() - start_time
            job.eta_seconds = 0.0
            self.project.record_job(job)
            self.state_changed.emit("completed")
            self.job_finished.emit(True, f"Completed '{self.title}' in {job.elapsed_seconds:.1f}s.")
        except Exception as exc:
            logger.exception("Progressive job '%s' failed", self.title)
            job.status = "failed"
            job.error_message = str(exc)
            job.elapsed_seconds = time.monotonic() - start_time
            self.project.record_job(job)
            self.project.record_operation(
                OperationRecord(
                    job_id=job.id,
                    tool_name="job",
                    status="error",
                    summary=str(exc),
                )
            )
            self.state_changed.emit("failed")
            self.job_finished.emit(False, f"Job failed: {exc}")
