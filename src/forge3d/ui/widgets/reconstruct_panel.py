"""Phase 4.5 Regional Reconstruction workspace panel (right-dock tab).

Artist-first controls for regional reconstruction: pick the generation model, tune run options,
preview planned candidates derived from the current inspection report, launch/cancel a run, and
read back the per-component summary. The worker thread does all heavy lifting; this widget only
displays state.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGroupBox,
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

from forge3d.models.catalog import get_model_catalog
from forge3d.reconstruction.schemas import ReconstructionCandidate

_ACCENT_TEAL = "#35B3A4"
_MUTED = "#8A98A8"


class ReconstructPanel(QWidget):
    """Regional reconstruction controls: model, options, planned candidates, run status & summary."""

    reconstruct_requested = Signal(object)  # options dict (model_id, max_components, stitch, overlap_scale, seed)
    cancel_requested = Signal()
    plan_candidates_requested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._candidates: list[ReconstructionCandidate] = []
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.viewport().setObjectName("scrollViewport")
        host = QWidget()
        host.setObjectName("scrollHost")
        v = QVBoxLayout(host)
        v.setContentsMargins(6, 8, 6, 8)
        v.setSpacing(10)

        banner = QLabel(
            "Regional reconstruction generates isolated high-res components for inspection-flagged "
            "regions: crop regional references → local Hunyuan generation → align & boolean-union "
            "stitch onto the active mesh. The model loads once per run; cancellation lands between "
            "candidates, never mid-generation."
        )
        banner.setWordWrap(True)
        banner.setStyleSheet("color: #A4AFBC; font-size: 7.7pt;")
        v.addWidget(banner)

        # --- Generation Model & Options ---
        mgrp = QGroupBox("Generation Model && Options")
        mv = QVBoxLayout(mgrp)
        mv.setSpacing(5)

        self.model_combo = QComboBox()
        for entry in get_model_catalog():
            if entry.model_role != "generation":
                continue
            self.model_combo.addItem(
                f"{entry.display_name} ({entry.estimated_vram_gb:.1f} GB VRAM)", entry.model_id
            )
        idx = self.model_combo.findData("hunyuan3d-2mv")
        self.model_combo.setCurrentIndex(max(0, idx))
        mv.addWidget(self.model_combo)

        opt_row = QHBoxLayout()
        opt_row.setSpacing(4)
        opt_row.addWidget(QLabel("Max comps:"))
        self.max_spin = QSpinBox()
        self.max_spin.setRange(1, 32)
        self.max_spin.setValue(8)
        opt_row.addWidget(self.max_spin)
        opt_row.addWidget(QLabel("Overlap ×:"))
        self.overlap_spin = QDoubleSpinBox()
        self.overlap_spin.setRange(1.0, 1.5)
        self.overlap_spin.setDecimals(2)
        self.overlap_spin.setSingleStep(0.02)
        self.overlap_spin.setValue(1.08)
        opt_row.addWidget(self.overlap_spin)
        mv.addLayout(opt_row)

        opt_row2 = QHBoxLayout()
        opt_row2.setSpacing(4)
        opt_row2.addWidget(QLabel("Seed:"))
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 9999)
        self.seed_spin.setValue(42)
        opt_row2.addWidget(self.seed_spin)
        self.stitch_chk = QCheckBox("Stitch onto mesh")
        self.stitch_chk.setToolTip(
            "Boolean-union each generated component into the active mesh (checkpointed, reversible)."
        )
        self.stitch_chk.setChecked(True)
        opt_row2.addWidget(self.stitch_chk)
        mv.addLayout(opt_row2)
        v.addWidget(mgrp)

        # --- Regional Candidates ---
        cgrp = QGroupBox("Regional Candidates")
        cv = QVBoxLayout(cgrp)
        cv.setSpacing(5)
        self.plan_btn = QPushButton("Plan Candidates from Inspection")
        self.plan_btn.setObjectName("cardBtn")
        self.plan_btn.setToolTip(
            "Derive reconstruction candidates from the current inspection report's flagged regions."
        )
        self.plan_btn.clicked.connect(self.plan_candidates_requested.emit)
        cv.addWidget(self.plan_btn)

        self.candidate_list = QListWidget()
        self.candidate_list.setMinimumHeight(90)
        self.candidate_list.setMaximumHeight(160)
        cv.addWidget(self.candidate_list)

        self.candidate_count_lbl = QLabel("No candidates planned yet.")
        self.candidate_count_lbl.setWordWrap(True)
        self.candidate_count_lbl.setObjectName("muted")
        cv.addWidget(self.candidate_count_lbl)
        v.addWidget(cgrp)

        # --- Run Controls & Summary ---
        rgrp = QGroupBox("Run")
        rv = QVBoxLayout(rgrp)
        rv.setSpacing(5)
        btn_row = QHBoxLayout()
        btn_row.setSpacing(4)
        self.run_btn = QPushButton("Run Reconstruction")
        self.run_btn.setObjectName("primaryBtn")
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setObjectName("cardBtn")
        self.cancel_btn.setEnabled(False)
        self.run_btn.clicked.connect(self._emit_request)
        self.cancel_btn.clicked.connect(self.cancel_requested.emit)
        btn_row.addWidget(self.run_btn, 2)
        btn_row.addWidget(self.cancel_btn, 1)
        rv.addLayout(btn_row)

        self.status_lbl = QLabel("Idle")
        self.status_lbl.setWordWrap(True)
        self.status_lbl.setObjectName("muted")
        rv.addWidget(self.status_lbl)

        self.summary_lbl = QLabel("")
        self.summary_lbl.setWordWrap(True)
        self.summary_lbl.setTextFormat(Qt.TextFormat.RichText)
        rv.addWidget(self.summary_lbl)

        self.result_list = QListWidget()
        self.result_list.setMinimumHeight(70)
        self.result_list.setMaximumHeight(140)
        rv.addWidget(self.result_list)
        v.addWidget(rgrp)

        v.addStretch(1)
        scroll.setWidget(host)
        outer.addWidget(scroll)

    # --- signals ------------------------------------------------------------------

    def _emit_request(self) -> None:
        self.reconstruct_requested.emit(
            {
                "model_id": self.model_combo.currentData(),
                "max_components": self.max_spin.value(),
                "stitch": self.stitch_chk.isChecked(),
                "overlap_scale": float(self.overlap_spin.value()),
                "seed": self.seed_spin.value(),
            }
        )

    # --- state ----------------------------------------------------------------------

    def set_running(self, running: bool) -> None:
        self.run_btn.setEnabled(not running)
        self.cancel_btn.setEnabled(running)
        for w in (self.model_combo, self.max_spin, self.overlap_spin, self.seed_spin, self.stitch_chk, self.plan_btn):
            w.setEnabled(not running)
        if running:
            self.status_lbl.setText("Regional reconstruction starting…")

    def append_status(self, message: str) -> None:
        self.status_lbl.setText(message)

    def set_candidates(self, candidates: list[ReconstructionCandidate]) -> None:
        self._candidates = list(candidates)
        self.candidate_list.clear()
        for c in candidates:
            prefix = "◇" if c.has_references else "○"
            item = QListWidgetItem(f"{prefix} {c.label}")
            item.setToolTip(
                f"region {c.region_id} · method {c.detection_method or '?'}\n{c.rationale}\n"
                f"{len(c.crop_paths)} regional reference(s)"
            )
            item.setForeground(QColor(_ACCENT_TEAL if c.has_references else _MUTED))
            self.candidate_list.addItem(item)
        with_refs = sum(1 for c in candidates if c.has_references)
        self.candidate_count_lbl.setText(
            f"{len(candidates)} candidate(s), {with_refs} with croppable references."
            if candidates
            else "No candidates planned yet."
        )

    def planned_candidates(self) -> list[ReconstructionCandidate]:
        return list(self._candidates)

    def set_summary(self, summary: dict[str, Any]) -> None:
        stitched = str(summary.get("stitched_mesh_path") or "")
        export_line = f"<br>Exported: <code>{Path(stitched).name}</code>" if stitched else ""
        self.summary_lbl.setText(
            f"<b>Run {summary.get('run_id', '?')}</b> — status: {summary.get('status', '?')}<br>"
            f"Stitched {summary.get('stitched_components', 0)} · unattached "
            f"{summary.get('unattached_components', 0)} · failed {summary.get('failed_components', 0)} of "
            f"{summary.get('total_components', 0)} · {float(summary.get('wall_seconds', 0)):.1f}s"
            f"{export_line}"
        )
        self.result_list.clear()
        for res in summary.get("results") or []:
            item = QListWidgetItem(
                f"[{res.get('status', '?')}] {res.get('label', '?')} ({float(res.get('wall_seconds', 0)):.1f}s)"
            )
            notes = "; ".join(res.get("notes") or [])
            glb = res.get("generated_glb_path", "")
            item.setToolTip(notes + (f"\nGLB: {glb}" if glb else ""))
            self.result_list.addItem(item)