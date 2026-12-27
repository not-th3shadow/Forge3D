"""QThread worker driving the Milestone 4A–4C RefinementEngine from the Forge3D UI.

Owns a :class:`RefinementGovernor` (Pause / Stop / Emergency-Stop control surface), streams status
lines, and records the sandbox's last-accepted artifacts as the one-click rollback target when the
run finishes under any status.
"""

from __future__ import annotations

import logging
import traceback
from pathlib import Path
from typing import Any

from PySide6.QtCore import QThread, Signal

from forge3d.project.manager import ProjectManager
from forge3d.refinement.engine import RefinementEngine
from forge3d.refinement.governance import RefinementGovernor
from forge3d.refinement.schemas import ApprovalMode, RefinementBudget

logger = logging.getLogger(__name__)


class RefinementWorker(QThread):
    """Runs :class:`RefinementEngine` on a worker thread with governor events + status streaming."""

    status = Signal(str)
    succeeded = Signal(object)  # RefinementRunSummary (model_dump'd dict for UI convenience)
    failed = Signal(str, str)  # error_message, traceback_text

    def __init__(
        self,
        mesh_path: Path,
        project: ProjectManager,
        *,
        blender_executable: str = "",
        approval_mode: ApprovalMode = ApprovalMode.SUGGEST_ONLY,
        max_steps: int = 12,
        wall_seconds: float = 300.0,
        render_resolution: int = 512,
        enable_deformation: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._mesh_path = mesh_path
        self._project = project
        self._blender_executable = blender_executable
        self._approval_mode = approval_mode
        self._budget = RefinementBudget(
            max_steps_per_run=max(1, min(max_steps, 200)),
            max_wall_seconds=max(30.0, float(wall_seconds)),
        )
        self._render_resolution = render_resolution
        self._enable_deformation = enable_deformation
        self.governor = RefinementGovernor()
        self.setObjectName("Task-Refinement")

    def pause(self) -> None:
        self.governor.pause()

    def resume(self) -> None:
        self.governor.resume()

    def stop(self) -> None:
        self.governor.stop()

    def e_stop(self) -> None:
        # The engine's bridge is created in run(); E-Stop kills whatever PIDs the governor knows.
        self.governor.e_stop(bridge=self._last_bridge)

    _last_bridge: Any | None = None

    def run(self) -> None:
        import threading

        threading.current_thread().name = "Task-Refinement"
        try:
            from forge3d.blender.bridge import BlenderBridge

            bridge = BlenderBridge()
            self._last_bridge = bridge
            engine = RefinementEngine(
                blender_executable=self._blender_executable,
                bridge=bridge,
                db=self._project.db,
                budget=self._budget,
                approval_mode=self._approval_mode,
                render_resolution=self._render_resolution,
                enable_deformation=self._enable_deformation,
            )
            refs = _collect_reference_paths(self._project)
            self.status.emit(f"Refinement run: mode={self._approval_mode.value}, mesh={self._mesh_path.name}")
            summary = engine.run(
                mesh_path=self._mesh_path,
                work_root=self._project.root_dir / "refinement",
                project_name=self._project.metadata.name,
                reference_paths=refs,
                cancel_event=self.governor.cancel_event,
                pause_event=self.governor.pause_event,
                emergency_event=self.governor.emergency_event,
            )
            self.governor.record_rollback_target(summary.final_mesh_path, summary.final_blend_path or None)
            self.status.emit(
                f"Run {summary.run_id} finished ({summary.status}): "
                f"{summary.accepted_steps}/{summary.total_steps} steps accepted in {summary.wall_seconds:.1f}s."
            )
            payload = summary.model_dump(mode="json")
            self.succeeded.emit(payload)
        except Exception as exc:
            tb = traceback.format_exc()
            logger.error("Refinement worker failed: %s\n%s", exc, tb)
            self.failed.emit(str(exc), tb)


def _collect_reference_paths(project: ProjectManager | None) -> dict[str, Path]:
    if project is None:
        return {}
    out: dict[str, Path] = {}
    for ref in project.metadata.references:
        slot_key = ref.slot.value
        p = project.root_dir / ref.processed_rel_path
        if not p.exists():
            p = project.root_dir / ref.original_rel_path
        if p.exists():
            out[slot_key] = p
    return out