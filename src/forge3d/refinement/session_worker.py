"""Qt background thread runner for InteractiveRefinementSession (zero main-thread stalls)."""

from __future__ import annotations

import logging
import threading
from typing import Any, Literal

from PySide6.QtCore import QThread, Signal

from forge3d.refinement.session import InteractiveRefinementSession, InteractiveSessionConfig

logger = logging.getLogger(__name__)


class RefinementSessionWorker(QThread):
    """Runs inspect, preview, or bounded session tasks off the Qt GUI thread."""

    progress_updated = Signal(object)      # SessionProgressSnapshot
    proposals_ready = Signal(list)         # list[ProposalViewItem]
    preview_ready = Signal(object)         # RepairPreviewResult
    session_finished = Signal(dict)        # summary dict
    state_changed = Signal(str)            # running, paused, cancelling, completed, cancelled, failed
    error_occurred = Signal(str)

    def __init__(
        self,
        session: InteractiveRefinementSession,
        task: Literal["inspect", "preview", "run_session"],
        *,
        proposal_id: str = "",
        explicit_human_approval: bool = False,
        approval_note: str = "",
        skip_renders: bool = False,
        config: InteractiveSessionConfig | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.session = session
        self.task = task
        self.proposal_id = proposal_id
        self.explicit_human_approval = explicit_human_approval
        self.approval_note = approval_note
        self.skip_renders = skip_renders
        self.config = config or InteractiveSessionConfig()
        self._pause_event = threading.Event()
        self._pause_event.set()
        self._cancel_event = threading.Event()
        self.setObjectName(f"RefineWorker-{task}")

    def pause(self) -> None:
        self._pause_event.clear()
        self.state_changed.emit("paused")

    def resume(self) -> None:
        self._pause_event.set()
        self.state_changed.emit("running")

    def cancel(self) -> None:
        self._cancel_event.set()
        self._pause_event.set()
        self.state_changed.emit("cancelling")

    def run(self) -> None:
        threading.current_thread().name = f"RefineWorker-{self.task}"
        self.state_changed.emit("running")
        try:
            if self.task == "inspect":
                items = self.session.inspect_current(
                    cancel_event=self._cancel_event,
                    progress_cb=self.progress_updated.emit,
                    skip_renders=self.skip_renders,
                )
                self.proposals_ready.emit(items)
                self.state_changed.emit("completed")
                self.session_finished.emit({"task": "inspect", "status": "completed", "count": len(items)})
            elif self.task == "preview":
                prev = self.session.generate_preview(
                    self.proposal_id,
                    explicit_human_approval=self.explicit_human_approval,
                    approval_note=self.approval_note,
                    cancel_event=self._cancel_event,
                )
                self.preview_ready.emit(prev)
                self.state_changed.emit("completed")
                self.session_finished.emit({"task": "preview", "status": "completed", "can_accept": prev.can_accept})
            elif self.task == "run_session":
                res: dict[str, Any] = self.session.run_bounded_session(
                    self.config,
                    pause_event=self._pause_event,
                    cancel_event=self._cancel_event,
                    progress_cb=self.progress_updated.emit,
                )
                self.proposals_ready.emit(list(self.session.proposals))
                st = "cancelled" if res.get("status") == "cancelled" else "completed"
                self.state_changed.emit(st)
                self.session_finished.emit({"task": "run_session", **res})
        except InterruptedError:
            self.state_changed.emit("cancelled")
            self.session_finished.emit({"task": self.task, "status": "cancelled"})
        except Exception as exc:
            logger.exception("RefinementSessionWorker failed (%s)", self.task)
            self.state_changed.emit("failed")
            self.error_occurred.emit(str(exc))
            self.session_finished.emit({"task": self.task, "status": "failed", "error": str(exc)})
