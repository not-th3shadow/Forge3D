"""Refine tab: Milestone 4D approval workspace for the transactional refinement engine.

Approval-mode selector + budget controls, proposal queue, step timeline with one-click checkpoint
restore, Pause/Stop/E-Stop governance buttons, and before/after metrics readout.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

APPROVAL_MODES = [
    ("suggest_only", "Suggest-Only"),
    ("approve_each", "Approve-Each"),
    ("supervised_auto_safe", "Supervised Auto-Safe"),
    ("bounded_auto_verified", "Bounded Auto-Verified"),
]


class RefinePanel(QWidget):
    """Phase 4 refinement approval workspace (right-panel tab)."""

    refine_requested = Signal(str, int, float, bool)  # approval_mode, max_steps, wall_seconds, deformation
    pause_requested = Signal()
    resume_requested = Signal()
    stop_requested = Signal()
    estop_requested = Signal()
    restore_checkpoint_requested = Signal(str)  # checkpoint path (.blend / .glb)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._summary: dict[str, Any] | None = None
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.viewport().setObjectName("scrollViewport")

        cv = QWidget()
        lay = QVBoxLayout(cv)

        # --- Governance controls ---
        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Approval:"))
        self.mode_combo = QComboBox()
        for value, label in APPROVAL_MODES:
            self.mode_combo.addItem(label, value)
        mode_row.addWidget(self.mode_combo)
        lay.addLayout(mode_row)

        budget_row = QHBoxLayout()
        budget_row.addWidget(QLabel("Max steps:"))
        self.steps_spin = QSpinBox()
        self.steps_spin.setRange(1, 200)
        self.steps_spin.setValue(12)
        budget_row.addWidget(self.steps_spin)
        budget_row.addWidget(QLabel("Wall (s):"))
        self.wall_spin = QDoubleSpinBox()
        self.wall_spin.setRange(30.0, 7200.0)
        self.wall_spin.setValue(300.0)
        self.wall_spin.setDecimals(0)
        budget_row.addWidget(self.wall_spin)
        lay.addLayout(budget_row)

        self.deform_chk = QCheckBox("Enable deformation ops (4B masks)")
        lay.addWidget(self.deform_chk)

        run_row = QHBoxLayout()
        self.run_btn = QPushButton("Run Refinement")
        self.run_btn.setObjectName("cardBtn")
        run_row.addWidget(self.run_btn, 1)
        lay.addLayout(run_row)

        gov_row = QHBoxLayout()
        self.pause_btn = QPushButton("Pause")
        self.stop_btn = QPushButton("Stop")
        self.estop_btn = QPushButton("E-Stop")
        for w in (self.pause_btn, self.stop_btn, self.estop_btn):
            gov_row.addWidget(w, 1)
        lay.addLayout(gov_row)

        # --- Proposal queue ---
        lay.addWidget(QLabel("Proposal Queue"))
        self.proposal_list = QListWidget()
        self.proposal_list.setToolTip("Clusters → proposed operations from the latest run (Suggest-Only output).")
        self.proposal_list.setMaximumHeight(140)
        lay.addWidget(self.proposal_list)

        # --- Step timeline ---
        lay.addWidget(QLabel("Step Timeline"))
        self.step_list = QListWidget()
        self.step_list.setToolTip(
            "Transaction steps of the latest run. Select a step and Restore to roll the session back "
            "to its pre-edit checkpoint."
        )
        self.step_list.setMaximumHeight(160)
        lay.addWidget(self.step_list)

        restore_row = QHBoxLayout()
        self.restore_btn = QPushButton("Restore Checkpoint")
        self.restore_btn.setObjectName("cardBtn")
        restore_row.addWidget(self.restore_btn, 1)
        lay.addLayout(restore_row)

        # --- Metrics readout ---
        self.metrics_lbl = QLabel("No refinement run yet.")
        self.metrics_lbl.setWordWrap(True)
        self.metrics_lbl.setTextFormat(Qt.TextFormat.RichText)
        lay.addWidget(self.metrics_lbl)

        self.status_lbl = QLabel("")
        self.status_lbl.setWordWrap(True)
        lay.addWidget(self.status_lbl)

        lay.addStretch(1)
        scroll.setWidget(cv)
        outer.addWidget(scroll)

        self.run_btn.clicked.connect(self._emit_request)
        self.pause_btn.clicked.connect(self._toggle_pause)
        self.stop_btn.clicked.connect(self.stop_requested.emit)
        self.estop_btn.clicked.connect(self.estop_requested.emit)
        self.restore_btn.clicked.connect(self._emit_restore)

    # --- signals plumbing ----------------------------------------------------

    def _emit_request(self) -> None:
        mode = self.mode_combo.currentData()
        self.refine_requested.emit(
            mode, self.steps_spin.value(), float(self.wall_spin.value()), self.deform_chk.isChecked()
        )

    def _toggle_pause(self) -> None:
        if self.pause_btn.text() == "Resume":
            self.resume_requested.emit()
        else:
            self.pause_requested.emit()

    def _emit_restore(self) -> None:
        path = self.current_restore_path()
        if path:
            self.restore_checkpoint_requested.emit(path)

    # --- state ---------------------------------------------------------------

    def set_running(self, running: bool) -> None:
        for b in (self.run_btn, self.pause_btn, self.stop_btn, self.estop_btn):
            b.setEnabled(not running or b is not self.run_btn)
        if running:
            self.status_lbl.setText("Refinement run starting…")
        else:
            self.pause_btn.setText("Pause")

    def set_paused(self, paused: bool) -> None:
        self.pause_btn.setText("Resume" if paused else "Pause")

    def append_status(self, message: str) -> None:
        self.status_lbl.setText(message)

    def current_restore_path(self) -> str | None:
        row = self.step_list.currentRow()
        if row < 0 or self._summary is None:
            return None
        steps = self._summary.get("steps") or []
        if row >= len(steps):
            return None
        step = steps[row]
        for key in ("pre_checkpoint_path", "post_checkpoint_path"):
            p = step.get(key) or ""
            if p and Path(p).exists():
                return p
        return None

    def set_summary(self, summary: dict[str, Any]) -> None:
        """Populate proposal queue, step timeline, and before/after metrics from a run summary."""
        self._summary = summary
        self.proposal_list.clear()
        for prop in summary.get("proposals") or []:
            item = QListWidgetItem(
                f"{prop.get('defect_class', '?')} → {prop.get('operation_name', '?')} [{prop.get('risk_tier', '?')}]"
            )
            item.setToolTip(prop.get("rationale", "") or "")
            self.proposal_list.addItem(item)

        self.step_list.clear()
        for step in summary.get("steps") or []:
            verdict = step.get("verdict", "?")
            item = QListWidgetItem(
                f"#{step.get('step_index', '?')} {step.get('operation_name', '?')} — {verdict} [{step.get('risk_tier', '?')}]"
            )
            item.setToolTip(step.get("rollback_reason") or step.get("tx_state", ""))
            self.step_list.addItem(item)

        init = summary.get("initial_metrics") or {}
        final = summary.get("final_metrics") or {}
        rows = "".join(
            f"<tr><td>{k}</td><td>{init.get(k, '—')}</td><td>{final.get(k, '—')}</td></tr>"
            for k in sorted(set(init) | set(final))
        )
        self.metrics_lbl.setText(
            f"<b>Run {summary.get('run_id', '?')}</b> — status: {summary.get('status', '?')}, "
            f"{summary.get('accepted_steps', 0)}/{summary.get('total_steps', 0)} steps accepted, "
            f"{summary.get('wall_seconds', 0):.1f}s<br>"
            f"<table width='100%'><tr><th>Metric</th><th>Before</th><th>After</th></tr>{rows}</table>"
        )