"""QThread worker driving the Phase 4 autonomous sculpt agent from the Forge3D UI.

Owns a dedicated background Blender instance (independent of any interactive GUI session),
imports the active mesh, runs the checkpoint-guarded Observe→Plan→Checkpoint→Modify→Evaluate→
Accept/Revert loop with live status streaming, and exports the corrected mesh on completion.
"""

from __future__ import annotations

import logging
import os
import threading
import traceback
from pathlib import Path
from typing import Any

from PySide6.QtCore import QThread, Signal

from forge3d.agent.sculpt_agent import AutonomousSculptAgent, SculptAgentConfig
from forge3d.blender.bridge import BlenderBridge
from forge3d.blender.detector import detect_blender_installations
from forge3d.core.models import BlenderMode
from forge3d.inspection.schemas import InspectionFinding
from forge3d.project.manager import ProjectManager

logger = logging.getLogger(__name__)


class SculptAgentWorker(QThread):
    """Runs :class:`AutonomousSculptAgent` on a worker thread with live status + cancel support."""

    status = Signal(str)  # human-readable progress line from the agent's status callback
    succeeded = Signal(object)  # SculptAgentResult
    failed = Signal(str, str)  # error_message, traceback_text

    def __init__(
        self,
        mesh_path: Path,
        project: ProjectManager,
        *,
        blender_executable: str = "",
        max_iterations: int = 6,
        stall_max_attempts: int = 3,
        vision_findings: list[InspectionFinding] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._mesh_path = mesh_path
        self._project = project
        self._blender_executable = blender_executable
        self._max_iterations = max_iterations
        self._stall_max_attempts = stall_max_attempts
        self._vision_findings = list(vision_findings or [])
        self._cancel = threading.Event()
        self.setObjectName("Task-SculptAgent")

    def cancel(self) -> None:
        self._cancel.set()

    def _resolve_blender(self) -> str:
        if self._blender_executable:
            return self._blender_executable
        env_override = os.environ.get("FORGE3D_BLENDER_EXECUTABLE", "")
        if env_override:
            return env_override
        installs = detect_blender_installations()
        if not installs:
            raise RuntimeError("No Blender installation detected — set blender_executable in settings.")
        return installs[0].executable

    def run(self) -> None:
        threading.current_thread().name = "Task-SculptAgent"
        try:
            exe = self._resolve_blender()
            bridge = BlenderBridge()
            bridge.launch_and_connect(exe, mode=BlenderMode.BACKGROUND, startup_timeout=30.0)
            try:
                self.status.emit(f"Importing mesh: {self._mesh_path.name}")
                bridge.execute_tool("import_model", {"path": str(self._mesh_path)}, timeout=120.0)

                config = SculptAgentConfig(
                    max_iterations=self._max_iterations,
                    stall_max_attempts=self._stall_max_attempts,
                    status_cb=self.status.emit,
                    cancel_event=self._cancel,
                    vision_findings=self._vision_findings,
                )
                agent = AutonomousSculptAgent(bridge, self._project, config=config)
                result: Any = agent.run()

                export_out = self._project.root_dir / "meshes" / "sculpt_agent_final.glb"
                bridge.execute_tool("export_glb", {"path": str(export_out), "apply_modifiers": True}, timeout=120.0)
                self.status.emit(f"Final mesh exported to {export_out}")
            finally:
                try:
                    bridge.disconnect(graceful=True)
                except Exception:
                    logger.exception("Sculpt worker bridge disconnect failed.")
            self.succeeded.emit(result)
        except Exception as exc:
            tb = traceback.format_exc()
            logger.error("Sculpt agent worker failed: %s\n%s", exc, tb)
            self.failed.emit(str(exc), tb)
