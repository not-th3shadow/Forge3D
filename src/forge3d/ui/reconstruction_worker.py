"""QThread worker driving the Phase 4.5 RegionalReconstructionEngine from the Forge3D UI.

Cancellation lands between candidates — never mid-generation: ``cancel()`` sets the event the engine
checks before starting each component's crop → generate → stitch cycle. The AI model loads once for
the whole run and unloads when it finishes, so VRAM is released even if the run fails or cancels.
"""

from __future__ import annotations

import logging
import threading
import traceback
from pathlib import Path

from PySide6.QtCore import QThread, Signal

from forge3d.generation.backends.base import GenerationBackendAdapter
from forge3d.inspection.schemas import InspectionReport
from forge3d.models.catalog import LocalModelEntry
from forge3d.project.manager import ProjectManager
from forge3d.reconstruction.engine import RegionalReconstructionEngine
from forge3d.reconstruction.schemas import ReconstructionCandidate

logger = logging.getLogger(__name__)


class ReconstructionWorker(QThread):
    """Runs :class:`RegionalReconstructionEngine` on a worker thread with status streaming."""

    status = Signal(str)
    succeeded = Signal(object)  # RegionalReconstructionSummary (model_dump'd dict for UI convenience)
    failed = Signal(str, str)  # error_message, traceback_text

    def __init__(
        self,
        mesh_path: Path,
        project: ProjectManager,
        *,
        backend: GenerationBackendAdapter,
        model_entry: LocalModelEntry,
        models_dir: Path,
        blender_executable: str = "",
        candidates: list[ReconstructionCandidate] | None = None,
        report: InspectionReport | None = None,
        max_components: int = 8,
        stitch: bool = True,
        overlap_scale: float = 1.08,
        seed: int = 42,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._mesh_path = mesh_path
        self._project = project
        self._backend = backend
        self._model_entry = model_entry
        self._models_dir = models_dir
        self._blender_executable = blender_executable
        self._candidates = candidates
        self._report = report
        self._max_components = max(1, min(max_components, 32))
        self._stitch = stitch
        self._overlap_scale = float(overlap_scale)
        self._seed = int(seed)
        self._cancel = threading.Event()
        self.setObjectName("Task-Reconstruction")

    def cancel(self) -> None:
        self._cancel.set()

    def run(self) -> None:
        threading.current_thread().name = "Task-Reconstruction"
        try:
            engine = RegionalReconstructionEngine(
                backend=self._backend,
                model_entry=self._model_entry,
                models_dir=self._models_dir,
                project=self._project,
                blender_executable=self._blender_executable,
            )
            self.status.emit(
                f"Regional reconstruction: model={self._model_entry.model_id}, mesh={self._mesh_path.name}"
            )
            summary = engine.run(
                self._mesh_path,
                candidates=self._candidates,
                report=None if self._candidates is not None else self._report,
                cancel_event=self._cancel,
                max_components=self._max_components,
                stitch=self._stitch,
                overlap_scale=self._overlap_scale,
                seed=self._seed,
            )
            self.status.emit(
                f"Run {summary.run_id} finished ({summary.status}): "
                f"{summary.stitched_components}/{summary.total_components} components stitched in {summary.wall_seconds:.1f}s."
            )
            payload = summary.model_dump(mode="json")
            self.succeeded.emit(payload)
        except Exception as exc:
            tb = traceback.format_exc()
            logger.error("Reconstruction worker failed: %s\n%s", exc, tb)
            self.failed.emit(str(exc), tb)