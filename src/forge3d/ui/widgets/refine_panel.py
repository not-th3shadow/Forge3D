"""Interactive Milestone 4D Refine Workspace Panel (artist-first, dark charcoal + teal)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPixmap
from typing import Any

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from forge3d.config.settings import AppSettings
from forge3d.refinement.blender_sync import SyncStatusSnapshot
from forge3d.refinement.schemas import ApprovalMode
from forge3d.refinement.session import (
    APPROVAL_MODE_DESCRIPTIONS,
    UI_APPROVAL_MODES,
    InteractiveSessionConfig,
    ProposalViewItem,
    RepairPreviewResult,
    SessionProgressSnapshot,
)
from forge3d.ui.theme import ACCENT_EMERALD, ACCENT_TEAL, ERR_CRIMSON, TEXT_MUTED, WARN_AMBER

_SEV_DOT_COLOR: dict[str, str] = {
    "critical": "#E05252",
    "high": "#E88B48",
    "medium": "#E2C058",
    "low": "#5DA9E9",
    "informational": "#8A95A5",
}


class _CompactEvidenceTile(QLabel):
    """Compact thumbnail with crisp caption and optional ROI rectangle."""

    def __init__(self, caption: str, parent=None) -> None:
        super().__init__(parent)
        self._caption = caption
        self._pm: QPixmap | None = None
        self._bbox: list[float] | None = None
        self.setMinimumSize(94, 92)
        self.setMaximumHeight(112)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet("background-color:#14161A; border:1px solid #2E343D; border-radius:4px;")

    def set_image(self, path: str = "", bbox_norm: list[float] | None = None) -> None:
        if path and Path(path).exists():
            pm = QPixmap(path)
            self._pm = pm if not pm.isNull() else None
        else:
            self._pm = None
        self._bbox = bbox_norm
        self.update()

    def paintEvent(self, _ev) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(20, 22, 26))
        if self._pm is not None:
            sc = self._pm.scaled(
                max(1, self.width() - 4),
                max(1, self.height() - 18),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            ox = (self.width() - sc.width()) // 2
            oy = 2 + (self.height() - 18 - sc.height()) // 2
            p.drawPixmap(ox, oy, sc)
            if self._bbox and len(self._bbox) == 4:
                x0, y0, x1, y1 = self._bbox
                p.setPen(QColor(255, 185, 65))
                p.drawRect(
                    int(ox + x0 * sc.width()),
                    int(oy + y0 * sc.height()),
                    max(2, int((x1 - x0) * sc.width())),
                    max(2, int((y1 - y0) * sc.height())),
                )
        else:
            p.setPen(QColor(115, 125, 138))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "—")
        p.setPen(QColor(168, 178, 192))
        p.drawText(4, self.height() - 4, self._caption)
        p.end()


class _CollapsibleBox(QWidget):
    """Lightweight collapsible section keeping advanced technical info out of the default view."""

    def __init__(self, title: str, expanded: bool = False, parent=None) -> None:
        super().__init__(parent)
        self._title = title
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(4)

        self.toggle_btn = QToolButton()
        self.toggle_btn.setText(title)
        self.toggle_btn.setCheckable(True)
        self.toggle_btn.setChecked(expanded)
        self.toggle_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.toggle_btn.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
        self.toggle_btn.setStyleSheet(
            "QToolButton { border: none; color: #B4BEC9; font-weight: 600; font-size: 8.3pt; padding: 2px 0; }"
            "QToolButton:hover { color: #FFFFFF; }"
        )
        v.addWidget(self.toggle_btn)

        self.body = QFrame()
        self.body.setVisible(expanded)
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(4, 4, 4, 4)
        self.body_layout.setSpacing(6)
        v.addWidget(self.body)

        self.toggle_btn.toggled.connect(self._on_toggle)

    def _on_toggle(self, checked: bool) -> None:
        self.toggle_btn.setArrowType(Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow)
        self.body.setVisible(checked)


class RefineWorkspacePanel(QWidget):
    """Right-dock interactive refinement studio (proposals, approval modes, previews, sync)."""

    inspect_requested = Signal(bool)                # skip_renders
    approval_mode_changed = Signal(object)          # ApprovalMode
    proposal_selected = Signal(object)              # ProposalViewItem
    preview_requested = Signal(str)                 # proposal_id
    accept_preview_requested = Signal()
    reject_preview_requested = Signal()
    retry_preview_requested = Signal()
    compare_preview_mode_requested = Signal(str)    # "wipe" | "split"
    dismiss_finding_requested = Signal(str)         # cluster_key
    mark_intentional_requested = Signal(str)        # cluster_key
    protect_region_requested = Signal(object)       # ProposalViewItem | None
    run_session_requested = Signal(object)          # InteractiveSessionConfig
    pause_session_requested = Signal()
    resume_session_requested = Signal()
    stop_session_requested = Signal()
    recycle_worker_requested = Signal()
    open_live_blender_requested = Signal()
    sync_blender_requested = Signal()
    switch_blender_mode_requested = Signal()
    pull_blender_edits_requested = Signal()

    def __init__(self, settings: AppSettings | None = None, parent=None) -> None:
        super().__init__(parent)
        self.settings = settings or AppSettings()
        self._all_items: list[ProposalViewItem] = []
        self._filtered_items: list[ProposalViewItem] = []
        self._selected_item: ProposalViewItem | None = None
        self._active_preview: RepairPreviewResult | None = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        self.scroll = QScrollArea()
        scroll = self.scroll
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.viewport().setObjectName("scrollViewport")
        host = QWidget()
        host.setObjectName("scrollHost")
        v = QVBoxLayout(host)
        v.setContentsMargins(6, 8, 6, 8)
        v.setSpacing(8)

        # --- Top Asset Status & Inspect Actions ---
        top_row = QHBoxLayout()
        self.asset_state_pill = QLabel("No Asset")
        self.asset_state_pill.setObjectName("statusPill")
        self.asset_state_pill.setStyleSheet(
            f"background-color:#23272D; border:1px solid {TEXT_MUTED}; border-radius:9px; "
            f"padding:2px 9px; font-size:7.8pt; font-weight:600; color:{TEXT_MUTED};"
        )
        top_row.addWidget(self.asset_state_pill)
        top_row.addStretch(1)
        self.inspect_btn = QPushButton("Inspect")
        self.inspect_btn.setObjectName("primaryBtn")
        self.inspect_btn.setStyleSheet("padding: 3px 8px; font-size: 8pt;")
        self.inspect_btn.clicked.connect(lambda: self.inspect_requested.emit(False))
        top_row.addWidget(self.inspect_btn)
        self.reinspect_btn = QPushButton("Re-run")
        self.reinspect_btn.setObjectName("cardBtn")
        self.reinspect_btn.setToolTip("Reinspect active mesh and rebuild proposals")
        self.reinspect_btn.clicked.connect(lambda: self.inspect_requested.emit(False))
        top_row.addWidget(self.reinspect_btn)
        v.addLayout(top_row)

        # --- Approval Mode Card ---
        mgrp = QGroupBox("Approval Mode")
        mv = QVBoxLayout(mgrp)
        mv.setSpacing(5)
        self.mode_combo = QComboBox()
        self.mode_combo.setMinimumContentsLength(8)
        self.mode_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        for mode in UI_APPROVAL_MODES:
            lbl = {
                ApprovalMode.SUGGEST_ONLY: "Suggest Only (Default)",
                ApprovalMode.APPROVE_EACH: "Approve Each",
                ApprovalMode.SUPERVISED_AUTO_SAFE: "Supervised Auto Safe (T0)",
                ApprovalMode.BOUNDED_AUTO_VERIFIED: "Bounded Auto Verified (T0–T1)",
            }[mode]
            self.mode_combo.addItem(lbl, mode)
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        mv.addWidget(self.mode_combo)

        self.mode_desc_lbl = QLabel(APPROVAL_MODE_DESCRIPTIONS[ApprovalMode.SUGGEST_ONLY])
        self.mode_desc_lbl.setWordWrap(True)
        self.mode_desc_lbl.setMinimumWidth(0)
        self.mode_desc_lbl.setStyleSheet("color: #A4AFBC; font-size: 7.7pt;")
        mv.addWidget(self.mode_desc_lbl)
        v.addWidget(mgrp)

        # --- Defect & Proposal Queue ---
        qgrp = QGroupBox("Defect && Proposal Queue")
        qv = QVBoxLayout(qgrp)
        qv.setSpacing(5)

        flt1 = QHBoxLayout()
        flt1.setSpacing(3)
        self.sev_filter = QComboBox()
        self.sev_filter.addItem("All Sev", "")
        for s in ("critical", "high", "medium", "low", "informational"):
            self.sev_filter.addItem(s.title(), s)
        self.elig_filter = QComboBox()
        self.elig_filter.addItem("All Elig", "")
        self.elig_filter.addItem("Eligible", "eligible")
        self.elig_filter.addItem("Blocked / Advisory", "blocked")
        for cb in (self.sev_filter, self.elig_filter):
            cb.setMinimumContentsLength(4)
            cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            cb.currentIndexChanged.connect(self._apply_filters)
        flt1.addWidget(self.sev_filter, 1)
        flt1.addWidget(self.elig_filter, 1)
        qv.addLayout(flt1)

        flt2 = QHBoxLayout()
        flt2.setSpacing(3)
        self.src_filter = QComboBox()
        self.src_filter.addItem("All Src", "")
        self.src_filter.addItem("Measured", "Measured Geometry")
        self.src_filter.addItem("Ref CV", "Reference CV")
        self.src_filter.addItem("AI Advisory", "AI Advisory")
        self.status_filter = QComboBox()
        self.status_filter.addItem("All Status", "")
        for st in ("open", "repaired", "partial", "dismissed", "intentional", "rejected", "stale"):
            self.status_filter.addItem(st.title(), st)
        for cb in (self.src_filter, self.status_filter):
            cb.setMinimumContentsLength(4)
            cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            cb.currentIndexChanged.connect(self._apply_filters)
        flt2.addWidget(self.src_filter, 1)
        flt2.addWidget(self.status_filter, 1)
        qv.addLayout(flt2)

        self.queue_list = QListWidget()
        self.queue_list.setMinimumHeight(118)
        self.queue_list.setMaximumHeight(170)
        self.queue_list.currentRowChanged.connect(self._on_queue_row_changed)
        qv.addWidget(self.queue_list)
        v.addWidget(qgrp)

        # --- Selected Proposal Card ---
        dgrp = QGroupBox("Selected Finding && Proposal")
        dv = QVBoxLayout(dgrp)
        dv.setSpacing(5)

        self.prop_title_lbl = QLabel("Select a finding from the queue above.")
        self.prop_title_lbl.setStyleSheet("font-weight: 700; font-size: 9.2pt;")
        self.prop_title_lbl.setWordWrap(True)
        dv.addWidget(self.prop_title_lbl)

        self.prop_badges_lbl = QLabel("")
        self.prop_badges_lbl.setStyleSheet("color: #35B3A4; font-size: 7.9pt; font-weight: 600;")
        self.prop_badges_lbl.setWordWrap(True)
        dv.addWidget(self.prop_badges_lbl)

        self.prop_desc_lbl = QLabel("")
        self.prop_desc_lbl.setWordWrap(True)
        self.prop_desc_lbl.setObjectName("muted")
        dv.addWidget(self.prop_desc_lbl)

        ev_row = QHBoxLayout()
        ev_row.setSpacing(4)
        self.ev_ref = _CompactEvidenceTile("Reference")
        self.ev_clay = _CompactEvidenceTile("Clay + ROI")
        self.ev_diff = _CompactEvidenceTile("Diff (R=Miss B=Ex)")
        for t in (self.ev_ref, self.ev_clay, self.ev_diff):
            ev_row.addWidget(t, 1)
        dv.addLayout(ev_row)

        act1 = QHBoxLayout()
        act1.setSpacing(4)
        self.preview_btn = QPushButton("Preview Repair")
        self.preview_btn.setObjectName("primaryBtn")
        self.preview_btn.setEnabled(False)
        self.preview_btn.clicked.connect(self._on_preview_clicked)
        self.protect_btn = QPushButton("Protect…")
        self.protect_btn.clicked.connect(lambda: self.protect_region_requested.emit(self._selected_item))
        act1.addWidget(self.preview_btn, 2)
        act1.addWidget(self.protect_btn, 1)
        dv.addLayout(act1)

        act2 = QHBoxLayout()
        act2.setSpacing(4)
        self.dismiss_btn = QPushButton("Dismiss")
        self.intentional_btn = QPushButton("Mark Intentional")
        self.dismiss_btn.setObjectName("cardBtn")
        self.intentional_btn.setObjectName("cardBtn")
        self.dismiss_btn.clicked.connect(self._on_dismiss)
        self.intentional_btn.clicked.connect(self._on_intentional)
        act2.addWidget(self.dismiss_btn, 1)
        act2.addWidget(self.intentional_btn, 1)
        dv.addLayout(act2)

        self.adv_box = _CollapsibleBox("Advanced Details", expanded=False)
        self.adv_lbl = QLabel("—")
        self.adv_lbl.setWordWrap(True)
        self.adv_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.adv_lbl.setStyleSheet("color:#9BA7B5; font-size:7.8pt;")
        self.adv_box.body_layout.addWidget(self.adv_lbl)
        dv.addWidget(self.adv_box)
        v.addWidget(dgrp)

        # --- Non-Destructive Preview Review Card ---
        self.preview_grp = QGroupBox("Preview Review (Not Yet Applied)")
        self.preview_grp.setVisible(False)
        pv = QVBoxLayout(self.preview_grp)
        pv.setSpacing(5)
        self.prev_summary_lbl = QLabel("")
        self.prev_summary_lbl.setWordWrap(True)
        pv.addWidget(self.prev_summary_lbl)

        pcmp = QHBoxLayout()
        pcmp.setSpacing(4)
        b_wipe = QPushButton("Wipe Slider")
        b_split = QPushButton("Side-by-Side")
        b_wipe.setObjectName("cardBtn")
        b_split.setObjectName("cardBtn")
        b_wipe.clicked.connect(lambda: self.compare_preview_mode_requested.emit("wipe"))
        b_split.clicked.connect(lambda: self.compare_preview_mode_requested.emit("split"))
        pcmp.addWidget(b_wipe, 1)
        pcmp.addWidget(b_split, 1)
        pv.addLayout(pcmp)

        pact = QHBoxLayout()
        pact.setSpacing(4)
        self.accept_prev_btn = QPushButton("Accept")
        self.accept_prev_btn.setObjectName("primaryBtn")
        self.reject_prev_btn = QPushButton("Reject")
        self.reject_prev_btn.setObjectName("dangerBtn")
        self.retry_prev_btn = QPushButton("Retry")
        self.accept_prev_btn.clicked.connect(self.accept_preview_requested.emit)
        self.reject_prev_btn.clicked.connect(self.reject_preview_requested.emit)
        self.retry_prev_btn.clicked.connect(self.retry_preview_requested.emit)
        pact.addWidget(self.accept_prev_btn, 1)
        pact.addWidget(self.reject_prev_btn, 1)
        pact.addWidget(self.retry_prev_btn, 1)
        pv.addLayout(pact)
        v.addWidget(self.preview_grp)

        # --- Collapsible Session & Resource Controls ---
        self.session_box = _CollapsibleBox("Session && Resource Controls", expanded=False)
        sf = QFormLayout()
        sf.setSpacing(4)
        self.scope_combo = QComboBox()
        self.scope_combo.addItem("Eligible Whole Model", "whole_model")
        self.scope_combo.addItem("Selected Region Only", "selected_region")
        self.max_iter_spin = QSpinBox()
        self.max_iter_spin.setRange(1, 20)
        self.max_iter_spin.setValue(6)
        self.max_time_spin = QDoubleSpinBox()
        self.max_time_spin.setRange(15.0, 3600.0)
        self.max_time_spin.setValue(180.0)
        self.max_time_spin.setSuffix(" s")
        self.max_ops_spin = QSpinBox()
        self.max_ops_spin.setRange(1, 25)
        self.max_ops_spin.setValue(4)
        self.disk_spin = QSpinBox()
        self.disk_spin.setRange(64, 16384)
        self.disk_spin.setValue(int(self.settings.refinement_max_disk_mb))
        self.disk_spin.setSuffix(" MB")
        self.qual_combo = QComboBox()
        self.qual_combo.addItem("Balanced (512px)", 512)
        self.qual_combo.addItem("High Detail (1024px)", 1024)
        sf.addRow("Scope:", self.scope_combo)
        sf.addRow("Max Steps:", self.max_iter_spin)
        sf.addRow("Max Time:", self.max_time_spin)
        sf.addRow("Max Edits:", self.max_ops_spin)
        sf.addRow("Disk Limit:", self.disk_spin)
        sf.addRow("Render Q:", self.qual_combo)
        self.session_box.body_layout.addLayout(sf)

        sbtns = QHBoxLayout()
        sbtns.setSpacing(3)
        self.run_sess_btn = QPushButton("Run Session")
        self.run_sess_btn.setObjectName("primaryBtn")
        self.pause_btn = QPushButton("Pause")
        self.resume_btn = QPushButton("Resume")
        self.stop_btn = QPushButton("Stop")
        self.run_sess_btn.clicked.connect(self._on_run_session)
        self.pause_btn.clicked.connect(self.pause_session_requested.emit)
        self.resume_btn.clicked.connect(self.resume_session_requested.emit)
        self.stop_btn.clicked.connect(self.stop_session_requested.emit)
        for b in (self.run_sess_btn, self.pause_btn, self.resume_btn, self.stop_btn):
            b.setObjectName("cardBtn" if b is not self.run_sess_btn else "primaryBtn")
            b.setMinimumWidth(0)
            sbtns.addWidget(b, 1)
        self.session_box.body_layout.addLayout(sbtns)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.session_box.body_layout.addWidget(self.progress_bar)

        self.progress_lbl = QLabel("Idle")
        self.progress_lbl.setWordWrap(True)
        self.progress_lbl.setObjectName("muted")
        self.session_box.body_layout.addWidget(self.progress_lbl)

        self.worker_lbl = QLabel("Render Worker: Idle")
        self.worker_lbl.setWordWrap(True)
        self.worker_lbl.setStyleSheet("color:#8A98A8; font-size:7.7pt;")
        self.session_box.body_layout.addWidget(self.worker_lbl)

        self.recycle_btn = QPushButton("Recycle Render Worker Now")
        self.recycle_btn.setObjectName("cardBtn")
        self.recycle_btn.clicked.connect(self.recycle_worker_requested.emit)
        self.session_box.body_layout.addWidget(self.recycle_btn)
        v.addWidget(self.session_box)

        # --- Live Blender Forge3D_Refined Sync Card ---
        bgrp = QGroupBox("Live Blender Sync (Forge3D_Refined)")
        bv = QVBoxLayout(bgrp)
        bv.setSpacing(5)
        self.sync_status_lbl = QLabel("Disconnected")
        self.sync_status_lbl.setWordWrap(True)
        self.sync_status_lbl.setStyleSheet(f"color:{TEXT_MUTED}; font-size:8pt; font-weight:600;")
        bv.addWidget(self.sync_status_lbl)

        sr1 = QHBoxLayout()
        sr1.setSpacing(4)
        self.open_live_btn = QPushButton("Open in Live")
        self.sync_push_btn = QPushButton("Sync Refined")
        self.open_live_btn.clicked.connect(self.open_live_blender_requested.emit)
        self.sync_push_btn.clicked.connect(self.sync_blender_requested.emit)
        for b in (self.open_live_btn, self.sync_push_btn):
            b.setObjectName("cardBtn")
            sr1.addWidget(b, 1)
        bv.addLayout(sr1)

        sr2 = QHBoxLayout()
        sr2.setSpacing(4)
        self.switch_mode_btn = QPushButton("Switch Live/BG")
        self.pull_edits_btn = QPushButton("Pull Edits")
        self.switch_mode_btn.clicked.connect(self.switch_blender_mode_requested.emit)
        self.pull_edits_btn.clicked.connect(self.pull_blender_edits_requested.emit)
        for b in (self.switch_mode_btn, self.pull_edits_btn):
            b.setObjectName("cardBtn")
            sr2.addWidget(b, 1)
        bv.addLayout(sr2)

        lim_lbl = QLabel("Note: Modifiers bake on GLB round-trip; custom shader nodes stay in .blend.")
        lim_lbl.setWordWrap(True)
        lim_lbl.setStyleSheet("color:#7D8896; font-size:7.4pt;")
        bv.addWidget(lim_lbl)
        v.addWidget(bgrp)

        v.addStretch(1)
        scroll.setWidget(host)
        outer.addWidget(scroll)

        self.set_running(False)

    # --- Public Update API ---
    def set_asset_badge(self, text: str, color: str = ACCENT_TEAL) -> None:
        self.asset_state_pill.setText(text)
        self.asset_state_pill.setStyleSheet(
            f"background-color:#23272D; border:1px solid {color}; border-radius:9px; "
            f"padding:2px 9px; font-size:7.8pt; font-weight:600; color:{color};"
        )

    def set_approval_mode(self, mode: ApprovalMode) -> None:
        idx = self.mode_combo.findData(mode)
        if idx < 0:
            for i in range(self.mode_combo.count()):
                d = self.mode_combo.itemData(i)
                if d == mode or str(d) == mode.value:
                    idx = i
                    break
        if idx >= 0:
            self.mode_combo.blockSignals(True)
            self.mode_combo.setCurrentIndex(idx)
            self.mode_combo.blockSignals(False)
        self.mode_desc_lbl.setText(APPROVAL_MODE_DESCRIPTIONS.get(mode, ""))

    def set_proposals(self, items: list[ProposalViewItem]) -> None:
        self._all_items = list(items)
        self._apply_filters()

    def set_preview(self, preview: RepairPreviewResult | None) -> None:
        self._active_preview = preview
        if preview is None:
            self.preview_grp.setVisible(False)
            return
        self.preview_grp.setVisible(True)
        mb, ma = preview.metrics_before, preview.metrics_after
        parts = [f"Outcome: {preview.outcome.value}"]
        if "degenerate_triangles" in mb and "degenerate_triangles" in ma:
            parts.append(f"Degenerate: {mb['degenerate_triangles']} → {ma['degenerate_triangles']}")
        if "duplicate_vertices" in mb and "duplicate_vertices" in ma:
            parts.append(f"Duplicates: {mb['duplicate_vertices']} → {ma['duplicate_vertices']}")
        if "mean_iou" in mb and "mean_iou" in ma:
            parts.append(f"Mean IoU: {mb['mean_iou']:.3f} → {ma['mean_iou']:.3f}")
        parts.append(f"Time: op {preview.operation_ms:.0f}ms · eval {preview.eval_ms:.0f}ms")
        if preview.rejection_reasons:
            parts.append("Blocked: " + "; ".join(preview.rejection_reasons[:3]))
        if preview.remaining_discrepancies:
            parts.append("Remaining: " + "; ".join(preview.remaining_discrepancies[:2]))
        self.prev_summary_lbl.setText("\n".join(parts))
        self.accept_prev_btn.setEnabled(preview.can_accept)
        self.accept_prev_btn.setToolTip(
            "Promote preview to a new timeline checkpoint."
            if preview.can_accept
            else "Disabled: mandatory safety or acceptance gates did not pass."
        )

    def set_running(self, running: bool) -> None:
        self.inspect_btn.setEnabled(not running)
        self.reinspect_btn.setEnabled(not running)
        self.run_sess_btn.setEnabled(not running)
        self.preview_btn.setEnabled((not running) and self._can_preview_selected())
        self.pause_btn.setEnabled(running)
        self.resume_btn.setEnabled(running)
        self.stop_btn.setEnabled(running)

    def update_progress(self, snap: SessionProgressSnapshot) -> None:
        self.progress_bar.setValue(max(0, min(100, snap.progress_pct)))
        eta_txt = f" · ETA {snap.eta_seconds:.0f}s" if snap.eta_seconds is not None else ""
        self.progress_lbl.setText(
            f"{snap.phase.title()}: {snap.current_operation}\n"
            f"Elapsed {snap.elapsed_seconds:.1f}s{eta_txt} · Acc {snap.accepted_count} / Rej {snap.rejected_count}"
        )
        self.worker_lbl.setText(
            f"Render Worker: {snap.worker_rss_mb:.0f} MB RSS · {snap.worker_jobs} jobs · {snap.worker_recycles} recycles"
        )

    def update_worker_telemetry(self, tel: dict) -> None:
        if tel.get("connected"):
            self.worker_lbl.setText(
                f"Render Worker PID {tel.get('pid')}: {tel.get('current_rss_mb', 0):.0f} / "
                f"{tel.get('max_rss_mb', 1800):.0f} MB · {tel.get('jobs_completed', 0)}/{tel.get('max_jobs', 24)} jobs · "
                f"{tel.get('recycle_count', 0)} recycles"
            )
        else:
            self.worker_lbl.setText(
                f"Render Worker: Idle (peak {tel.get('peak_rss_mb', 0):.0f} MB · {tel.get('recycle_count', 0)} recycles)"
            )

    def update_sync_status(self, snap: SyncStatusSnapshot) -> None:
        col = {
            "in_sync": ACCENT_EMERALD,
            "manual_edits_detected": WARN_AMBER,
            "stale_proposals": WARN_AMBER,
            "out_of_sync": ACCENT_TEAL,
            "disconnected": TEXT_MUTED,
        }.get(snap.state, TEXT_MUTED)
        self.sync_status_lbl.setText(f"[{snap.state.replace('_', ' ').title()}] {snap.message}")
        self.sync_status_lbl.setStyleSheet(f"color:{col}; font-size:8pt; font-weight:600;")

    # --- Internal Slots ---
    def _on_mode_changed(self) -> None:
        raw = self.mode_combo.currentData()
        mode: ApprovalMode | None = None
        if isinstance(raw, ApprovalMode):
            mode = raw
        elif raw:
            try:
                mode = ApprovalMode(str(raw))
            except ValueError:
                mode = None
        if mode is not None:
            self.mode_desc_lbl.setText(APPROVAL_MODE_DESCRIPTIONS.get(mode, ""))
            self.approval_mode_changed.emit(mode)

    def _apply_filters(self) -> None:
        sev_f = str(self.sev_filter.currentData() or "")
        elig_f = str(self.elig_filter.currentData() or "")
        src_f = str(self.src_filter.currentData() or "")
        st_f = str(self.status_filter.currentData() or "")

        items = []
        for it in self._all_items:
            if sev_f and it.severity != sev_f:
                continue
            if elig_f == "eligible" and not it.eligible:
                continue
            if elig_f == "blocked" and it.eligible:
                continue
            if src_f and it.source_label != src_f:
                continue
            if st_f and it.user_status != st_f:
                continue
            items.append(it)

        self._filtered_items = items
        self.queue_list.clear()
        for it in items:
            tag = "AI" if it.is_ai_only else (it.risk_tier or "INFO")
            st = "" if it.user_status == "open" else f" [{it.user_status}]"
            prefix = "◇" if it.is_ai_only else "●"
            row_txt = f"{prefix} [{tag}] {it.title} — {it.region_label}{st}"
            li = QListWidgetItem(row_txt)
            li.setForeground(QColor("#9BA6B4" if it.is_ai_only else _SEV_DOT_COLOR.get(it.severity, "#DCE3EB")))
            self.queue_list.addItem(li)

        if items:
            self.queue_list.setCurrentRow(0)
        else:
            self._selected_item = None
            self.prop_title_lbl.setText("No findings match the current filter.")
            self.prop_badges_lbl.setText("")
            self.prop_desc_lbl.setText("")
            self.preview_btn.setEnabled(False)
            self.ev_ref.set_image("")
            self.ev_clay.set_image("")
            self.ev_diff.set_image("")

    def _can_preview_selected(self) -> bool:
        it = self._selected_item
        if it is None or it.is_ai_only or it.stale or it.proposal is None:
            return False
        if it.risk_tier in ("T3", "T4"):
            return False
        return it.eligible

    def _on_queue_row_changed(self, row: int) -> None:
        if row < 0 or row >= len(self._filtered_items):
            return
        it = self._filtered_items[row]
        self._selected_item = it
        self.prop_title_lbl.setText(it.title)
        badge_parts = [it.source_label, it.region_label]
        if it.risk_tier:
            badge_parts.append(f"Risk {it.risk_tier}")
        badge_parts.append(it.user_status.title())
        self.prop_badges_lbl.setText("  ·  ".join(badge_parts))
        desc = it.description
        if it.expected_improvement and not it.is_ai_only:
            desc += f"\n\nExpected: {it.expected_improvement}"
        if it.stale:
            desc += f"\n\n⚠ Stale ({it.stale_reason}) — click Reinspect before previewing."
        self.prop_desc_lbl.setText(desc)

        self.ev_ref.set_image(it.ref_image_path)
        self.ev_clay.set_image(it.clay_image_path, it.clay_bbox_2d_norm or it.bbox_2d_norm)
        self.ev_diff.set_image(it.overlay_image_path, it.bbox_2d_norm)

        adv_lines = [
            f"Evidence Tier: {it.evidence_tier}",
            f"Evidence Quality: {it.evidence_quality}",
            f"Localization: {it.localization_class}",
            f"Detector Confidence: {int(it.confidence * 100)}%",
            f"Proposed Op: {it.operation_name or 'none'}",
            f"Protected: {it.protected_summary}",
            f"Blocking Reasons: {', '.join(it.blocking_reasons) if it.blocking_reasons else 'none'}",
        ]
        if it.ai_notes:
            adv_lines.append("AI Advisory Notes: " + " | ".join(it.ai_notes))
        self.adv_lbl.setText("\n".join(adv_lines))

        self.preview_btn.setEnabled(self._can_preview_selected())
        self.dismiss_btn.setEnabled(not it.stale)
        self.intentional_btn.setEnabled(not it.stale)
        self.proposal_selected.emit(it)

    def _on_preview_clicked(self) -> None:
        if self._selected_item is not None and self._can_preview_selected():
            self.preview_requested.emit(self._selected_item.proposal_id)

    def _on_dismiss(self) -> None:
        if self._selected_item is not None:
            self.dismiss_finding_requested.emit(self._selected_item.cluster_key)

    def _on_intentional(self) -> None:
        if self._selected_item is not None:
            self.mark_intentional_requested.emit(self._selected_item.cluster_key)

    def _on_run_session(self) -> None:
        cfg = InteractiveSessionConfig(
            scope=str(self.scope_combo.currentData() or "whole_model"),  # type: ignore[arg-type]
            selected_proposal_id=self._selected_item.proposal_id if self._selected_item else "",
            max_iterations=self.max_iter_spin.value(),
            max_wall_seconds=self.max_time_spin.value(),
            max_accepted_ops=self.max_ops_spin.value(),
            max_disk_mb=float(self.disk_spin.value()),
            render_resolution=int(self.qual_combo.currentData() or 512),
        )
        self.run_session_requested.emit(cfg)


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