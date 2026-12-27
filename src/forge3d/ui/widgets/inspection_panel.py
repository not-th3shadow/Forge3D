"""Professional Phase 3 Inspect Workspace panel inside RightPanel."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from forge3d.core.models import AssetCategory, MeshStats
from forge3d.inspection.exporter import export_report_html, export_report_json
from forge3d.inspection.schemas import (
    AssetRegion,
    FindingSeverity,
    FindingStatus,
    InspectionFinding,
    InspectionReport,
)
from forge3d.inspection.storage import list_project_reports, update_finding_review_state
from forge3d.project.manager import ProjectManager
from forge3d.ui.theme import ACCENT_EMERALD, ACCENT_TEAL, ERR_CRIMSON, TEXT_MUTED, WARN_AMBER

_SEV_COLORS: dict[FindingSeverity, str] = {
    FindingSeverity.CRITICAL: "#E05252",
    FindingSeverity.HIGH: "#E88B48",
    FindingSeverity.MEDIUM: "#E2C058",
    FindingSeverity.LOW: "#5DA9E9",
    FindingSeverity.INFORMATIONAL: "#8A95A5",
}


class _EvidencePreviewLabel(QLabel):
    """Composites a rendered view with an optional toggleable Red/Blue silhouette overlay."""

    def __init__(self, caption: str, parent=None) -> None:
        super().__init__(parent)
        self._caption = caption
        self._base_pm: QPixmap | None = None
        self._overlay_pm: QPixmap | None = None
        self._show_overlay = True
        self._opacity = 0.65
        self.setMinimumSize(118, 118)
        self.setMaximumHeight(150)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet("background-color:#14161A; border:1px solid #2E343D; border-radius:4px;")

    def set_images(self, base_path: str = "", overlay_path: str = "") -> None:
        self._base_pm = QPixmap(base_path) if (base_path and Path(base_path).exists()) else None
        if self._base_pm and self._base_pm.isNull():
            self._base_pm = None
        self._overlay_pm = QPixmap(overlay_path) if (overlay_path and Path(overlay_path).exists()) else None
        if self._overlay_pm and self._overlay_pm.isNull():
            self._overlay_pm = None
        self.update()

    def set_overlay_state(self, show: bool, opacity: float) -> None:
        self._show_overlay = bool(show)
        self._opacity = max(0.0, min(1.0, float(opacity)))
        self.update()

    def paintEvent(self, _ev) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(20, 22, 26))
        if self._base_pm is not None:
            sc = self._base_pm.scaled(
                max(1, self.width() - 4),
                max(1, self.height() - 18),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            ox = (self.width() - sc.width()) // 2
            oy = 2 + (self.height() - 18 - sc.height()) // 2
            p.drawPixmap(ox, oy, sc)
            if self._show_overlay and self._overlay_pm is not None and self._opacity > 0.01:
                p.save()
                p.setOpacity(self._opacity)
                osc = self._overlay_pm.scaled(
                    sc.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                p.drawPixmap(ox, oy, osc)
                p.restore()
        elif self._show_overlay and self._overlay_pm is not None:
            osc = self._overlay_pm.scaled(
                max(1, self.width() - 4),
                max(1, self.height() - 18),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            ox = (self.width() - osc.width()) // 2
            oy = 2 + (self.height() - 18 - osc.height()) // 2
            p.drawPixmap(ox, oy, osc)
        else:
            p.setPen(QColor(115, 125, 138))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No image")
        p.setPen(QColor(156, 168, 182))
        p.drawText(4, self.height() - 4, self._caption)
        p.end()


class InspectionPanel(QWidget):
    """Full Phase 3 inspection workspace with quality indicators, filterable findings, evidence viewer, and review actions."""

    inspect_requested = Signal(str, object, int)  # mode, AssetCategory, resolution
    cancel_inspection_requested = Signal()
    sculpt_agent_requested = Signal()  # Phase 4 autonomous sculpt loop over the active mesh
    inspect_blender_clicked = Signal()
    regional_inspection_requested = Signal(object)  # InspectionReport
    focus_finding_requested = Signal(object)        # InspectionFinding
    compare_reports_requested = Signal(object)      # InspectionReport (current)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._project: ProjectManager | None = None
        self._current_report: InspectionReport | None = None
        self._filtered_findings: list[InspectionFinding] = []
        self._stat_labels: dict[str, QLabel] = {}
        self._ind_labels: dict[str, QLabel] = {}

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
        v.setSpacing(8)

        # --- Controls ---
        cgrp = QGroupBox("Inspection Controls")
        cv = QVBoxLayout(cgrp)
        cv.setSpacing(5)

        opt_row = QHBoxLayout()
        self.profile_combo = QComboBox()
        self.profile_combo.setMinimumContentsLength(6)
        self.profile_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        for c in AssetCategory:
            self.profile_combo.addItem(c.value.title(), c)
        self.profile_combo.setToolTip("Category-specific inspection profile")
        self.res_combo = QComboBox()
        self.res_combo.setMinimumWidth(68)
        for r in (512, 1024, 2048):
            self.res_combo.addItem(f"{r}px", r)
        opt_row.addWidget(QLabel("Profile:"))
        opt_row.addWidget(self.profile_combo, 1)
        opt_row.addWidget(self.res_combo)
        cv.addLayout(opt_row)

        self.inspect_current_btn = QPushButton("Inspect Current Model")
        self.inspect_current_btn.setObjectName("primaryBtn")
        self.inspect_current_btn.clicked.connect(lambda: self._emit_inspect("full"))
        cv.addWidget(self.inspect_current_btn)

        r1 = QHBoxLayout()
        r1.setSpacing(4)
        self.quick_geo_btn = QPushButton("Quick Geom")
        self.ref_cmp_btn = QPushButton("Ref Compare")
        self.quick_geo_btn.clicked.connect(lambda: self._emit_inspect("quick_geometry"))
        self.ref_cmp_btn.clicked.connect(lambda: self._emit_inspect("reference_comparison"))
        for b in (self.quick_geo_btn, self.ref_cmp_btn):
            b.setObjectName("cardBtn")
            b.setMinimumWidth(0)
        r1.addWidget(self.quick_geo_btn, 1)
        r1.addWidget(self.ref_cmp_btn, 1)
        cv.addLayout(r1)

        r2 = QHBoxLayout()
        r2.setSpacing(4)
        self.full_ai_btn = QPushButton("Full AI Inspect")
        self.regional_btn = QPushButton("Regions…")
        self.full_ai_btn.clicked.connect(lambda: self._emit_inspect("full"))
        self.regional_btn.clicked.connect(self._on_regional)
        for b in (self.full_ai_btn, self.regional_btn):
            b.setObjectName("cardBtn")
            b.setMinimumWidth(0)
        r2.addWidget(self.full_ai_btn, 1)
        r2.addWidget(self.regional_btn, 1)
        cv.addLayout(r2)

        r3 = QHBoxLayout()
        r3.setSpacing(4)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setObjectName("dangerBtn")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.setMinimumWidth(0)
        self.cancel_btn.clicked.connect(self.cancel_inspection_requested.emit)
        self.history_btn = QPushButton("History")
        self.history_btn.setObjectName("cardBtn")
        self.history_btn.setMinimumWidth(0)
        self.history_btn.clicked.connect(self._on_history)
        self.export_btn = QPushButton("Export…")
        self.export_btn.setObjectName("cardBtn")
        self.export_btn.setMinimumWidth(0)
        self.export_btn.clicked.connect(self._on_export)
        r3.addWidget(self.cancel_btn, 1)
        r3.addWidget(self.history_btn, 1)
        r3.addWidget(self.export_btn, 1)
        cv.addLayout(r3)

        self.sculpt_btn = QPushButton("Autonomous Sculpt (Phase 4)")
        self.sculpt_btn.setObjectName("cardBtn")
        self.sculpt_btn.setToolTip(
            "Run the checkpoint-guarded Observe→Plan→Checkpoint→Modify→Evaluate→Accept/Revert loop "
            "in a background Blender instance. AI findings from the current report are injected as targets."
        )
        self.sculpt_btn.clicked.connect(self.sculpt_agent_requested.emit)
        cv.addWidget(self.sculpt_btn)

        self.status_lbl = QLabel("Idle — select a model and run an inspection.")
        self.status_lbl.setWordWrap(True)
        self.status_lbl.setObjectName("muted")
        cv.addWidget(self.status_lbl)

        self.insp_progress = QProgressBar()
        self.insp_progress.setRange(0, 100)
        self.insp_progress.setValue(0)
        self.insp_progress.setVisible(False)
        cv.addWidget(self.insp_progress)
        v.addWidget(cgrp)

        # --- Model Statistics ---
        sgrp = QGroupBox("Active Model Statistics")
        sf = QFormLayout(sgrp)
        sf.setSpacing(3)
        for key, caption in (
            ("source", "Source:"),
            ("objects", "Objects / Mats:"),
            ("vertices", "Verts / Tris:"),
            ("topology", "Non-Man / Degen:"),
            ("components", "Components:"),
            ("dimensions", "Dimensions:"),
            ("candidate", "Candidate / Gen:"),
        ):
            lbl = QLabel("—")
            lbl.setWordWrap(True)
            lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            self._stat_labels[key] = lbl
            sf.addRow(caption, lbl)
        self.inspect_btn = QPushButton("Deep Blender Mesh Stats")
        self.inspect_btn.clicked.connect(self.inspect_blender_clicked.emit)
        sf.addRow(self.inspect_btn)
        v.addWidget(sgrp)

        # --- Quality Indicators (single-column form prevents horizontal clipping in narrow dock) ---
        qgrp = QGroupBox("Quality Indicators (Measured / N/A)")
        qg = QFormLayout(qgrp)
        qg.setSpacing(3)
        ind_defs = (
            ("mesh_integrity", "Mesh Integrity:"),
            ("silhouette_agreement", "Silhouette:"),
            ("proportion_agreement", "Proportions:"),
            ("feature_completeness", "Features:"),
            ("surface_definition", "Surface Detail:"),
            ("symmetry_consistency", "Symmetry:"),
            ("polygon_efficiency", "Poly Efficiency:"),
            ("game_readiness", "Game Ready:"),
        )
        for ikey, ilbl in ind_defs:
            val_l = QLabel("N/A")
            val_l.setWordWrap(True)
            val_l.setStyleSheet("font-weight:600;")
            self._ind_labels[ikey] = val_l
            qg.addRow(ilbl, val_l)
        v.addWidget(qgrp)

        # --- Findings List & Filter ---
        fgrp = QGroupBox("Findings")
        fv = QVBoxLayout(fgrp)
        flt = QHBoxLayout()
        flt.setSpacing(3)
        self.sev_filter = QComboBox()
        self.sev_filter.setMinimumContentsLength(4)
        self.sev_filter.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.sev_filter.addItem("All Sev", "")
        for s in FindingSeverity:
            self.sev_filter.addItem(s.value.title(), s.value)
        self.sev_filter.currentIndexChanged.connect(self._apply_filters)
        self.src_filter = QComboBox()
        self.src_filter.setMinimumContentsLength(4)
        self.src_filter.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.src_filter.addItem("All Src", "")
        self.src_filter.addItem("Geometry", "measured_geometry")
        self.src_filter.addItem("Reference", "quantitative_reference")
        self.src_filter.addItem("AI Vision", "ai_visual_inference")
        self.src_filter.currentIndexChanged.connect(self._apply_filters)
        self.sort_combo = QComboBox()
        self.sort_combo.setMinimumContentsLength(4)
        self.sort_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.sort_combo.addItem("Severity", "severity")
        self.sort_combo.addItem("Confidence", "confidence")
        self.sort_combo.currentIndexChanged.connect(self._apply_filters)
        flt.addWidget(self.sev_filter, 1)
        flt.addWidget(self.src_filter, 1)
        flt.addWidget(self.sort_combo, 1)
        fv.addLayout(flt)

        self.findings_list = QListWidget()
        self.findings_list.setMinimumHeight(140)
        self.findings_list.setMaximumHeight(210)
        self.findings_list.currentRowChanged.connect(self._on_finding_selected)
        fv.addWidget(self.findings_list)
        v.addWidget(fgrp)

        # --- Evidence & Review Box ---
        egrp = QGroupBox("Selected Finding & Evidence")
        ev = QVBoxLayout(egrp)
        self.finding_detail_lbl = QLabel("Select a finding above to inspect evidence and focus geometry.")
        self.finding_detail_lbl.setWordWrap(True)
        ev.addWidget(self.finding_detail_lbl)

        imgs = QHBoxLayout()
        self.ev_ref = _EvidencePreviewLabel("Reference")
        self.ev_ren = _EvidencePreviewLabel("Rendered + Overlay")
        imgs.addWidget(self.ev_ref)
        imgs.addWidget(self.ev_ren)
        ev.addLayout(imgs)

        self.ov_toggle = QCheckBox("Overlay (Red=Miss, Blue=Excess)")
        self.ov_toggle.setChecked(True)
        self.ov_toggle.toggled.connect(self._sync_overlay)
        ev.addWidget(self.ov_toggle)
        ov_row = QHBoxLayout()
        ov_row.addWidget(QLabel("Opacity:"))
        self.ov_slider = QSlider(Qt.Orientation.Horizontal)
        self.ov_slider.setRange(0, 100)
        self.ov_slider.setValue(65)
        self.ov_slider.valueChanged.connect(self._sync_overlay)
        ov_row.addWidget(self.ov_slider, 1)
        ev.addLayout(ov_row)

        rev_row = QHBoxLayout()
        rev_row.setSpacing(3)
        b_conf = QPushButton("Confirm")
        b_dism = QPushButton("Dismiss")
        b_need = QPushButton("Evidence?")
        b_conf.clicked.connect(lambda: self._update_selected_status(FindingStatus.CONFIRMED))
        b_dism.clicked.connect(lambda: self._update_selected_status(FindingStatus.DISMISSED))
        b_need.clicked.connect(lambda: self._update_selected_status(FindingStatus.NEEDS_ADDITIONAL_EVIDENCE))
        for b in (b_conf, b_dism, b_need):
            b.setObjectName("cardBtn")
            b.setMinimumWidth(0)
            rev_row.addWidget(b, 1)
        ev.addLayout(rev_row)
        v.addWidget(egrp)

        # Compatibility shim for legacy callers referencing self.mat_list
        self.mat_list = QListWidget()
        self.mat_list.setVisible(False)
        v.addStretch(1)

        scroll.setWidget(host)
        outer.addWidget(scroll)

    def set_project(self, project: ProjectManager | None) -> None:
        self._project = project
        if project is not None:
            idx = self.profile_combo.findData(project.metadata.asset_category)
            if idx >= 0:
                self.profile_combo.setCurrentIndex(idx)
            # Load latest saved report if present
            rows = list_project_reports(project, limit=1)
            if rows and rows[0][1] is not None:
                self.set_report(rows[0][1])
            else:
                self.clear_report()
        else:
            self.clear_report()

    def set_running(self, running: bool) -> None:
        for b in (self.inspect_current_btn, self.quick_geo_btn, self.ref_cmp_btn, self.full_ai_btn):
            b.setEnabled(not running)
        self.cancel_btn.setEnabled(running)
        self.insp_progress.setVisible(running)
        if not running:
            self.insp_progress.setRange(0, 100)

    def set_sculpt_running(self, running: bool) -> None:
        """Toggle the Phase 4 sculpt controls while the autonomous agent loop is active."""
        self.sculpt_btn.setEnabled(not running)
        if running:
            self.cancel_btn.setEnabled(True)
            self.status_lbl.setText("Autonomous sculpt agent starting…")
        else:
            self.cancel_btn.setEnabled(False)

    def current_report(self) -> InspectionReport | None:
        """The report currently displayed in the panel (None until an inspection completes)."""
        return self._current_report

    def update_stage(self, message: str, done: int, total: int) -> None:
        self.status_lbl.setText(message)
        if total <= 0:
            self.insp_progress.setRange(0, 0)
        else:
            self.insp_progress.setRange(0, total)
            self.insp_progress.setValue(min(done, total))

    def clear_report(self) -> None:
        self._current_report = None
        self._filtered_findings = []
        self.findings_list.clear()
        for lbl in self._ind_labels.values():
            lbl.setText("N/A")
            lbl.setToolTip("")
        self.finding_detail_lbl.setText("No inspection report yet.")
        self.ev_ref.set_images("", "")
        self.ev_ren.set_images("", "")

    def set_report(self, report: InspectionReport) -> None:
        self._current_report = report
        v_tag = f"VLM: {report.vision_status}"
        self.status_lbl.setText(
            f"Report {report.report_id} | {len(report.findings)} findings | {report.total_duration_seconds:.1f}s | {v_tag}"
        )
        # Update quality indicators
        for ind in report.scorecard.indicators:
            lbl = self._ind_labels.get(ind.key)
            if lbl is not None:
                lbl.setText(ind.display_text)
                lbl.setToolTip(f"[{ind.basis}] {ind.explanation}")
                if ind.value is None:
                    lbl.setStyleSheet(f"color:{TEXT_MUTED}; font-weight:600;")
                elif ind.value >= 80:
                    lbl.setStyleSheet(f"color:{ACCENT_EMERALD}; font-weight:600;")
                elif ind.value >= 55:
                    lbl.setStyleSheet(f"color:{WARN_AMBER}; font-weight:600;")
                else:
                    lbl.setStyleSheet(f"color:{ERR_CRIMSON}; font-weight:600;")

        # Candidate / gen info
        if report.active_candidate_id:
            preset = report.generation_settings.get("quality_preset", "")
            pk = f"{report.generation_peak_vram_mb:.0f} MiB" if report.generation_peak_vram_mb else "—"
            gt = f"{report.generation_duration_seconds:.1f}s" if report.generation_duration_seconds else "—"
            self._stat_labels["candidate"].setText(f"{report.active_candidate_id[-6:]} ({preset}) | {gt} | {pk}")
        self._apply_filters()

    def update_mesh_stats(self, stats: MeshStats) -> None:
        self._stat_labels["source"].setText(stats.source)
        self._stat_labels["objects"].setText(f"{stats.object_count} obj / {len(stats.material_names)} mat")
        self._stat_labels["vertices"].setText(f"{stats.vertex_count:,}v / {stats.triangle_count:,}t")
        self._stat_labels["topology"].setText(f"{stats.non_manifold_edges} nm / {stats.degenerate_faces} deg")
        self._stat_labels["components"].setText(str(stats.disconnected_components))
        d = stats.dimensions
        if len(d) == 3:
            self._stat_labels["dimensions"].setText(f"{d[0]:.3f} × {d[1]:.3f} × {d[2]:.3f} m")
        self.mat_list.clear()
        for name in stats.material_names:
            self.mat_list.addItem(QListWidgetItem(name))

    def _emit_inspect(self, mode: str) -> None:
        cat = self.profile_combo.currentData() or AssetCategory.PROP
        res = int(self.res_combo.currentData() or 512)
        self.inspect_requested.emit(mode, cat, res)

    def _apply_filters(self) -> None:
        self.findings_list.clear()
        self._filtered_findings = []
        if self._current_report is None:
            return
        sev_f = str(self.sev_filter.currentData() or "")
        src_f = str(self.src_filter.currentData() or "")
        sort_by = str(self.sort_combo.currentData() or "severity")
        rank = {
            FindingSeverity.CRITICAL: 5,
            FindingSeverity.HIGH: 4,
            FindingSeverity.MEDIUM: 3,
            FindingSeverity.LOW: 2,
            FindingSeverity.INFORMATIONAL: 1,
        }
        items = [
            f
            for f in self._current_report.findings
            if (not sev_f or f.severity.value == sev_f) and (not src_f or f.source_type.value == src_f)
        ]
        if sort_by == "confidence":
            items.sort(key=lambda f: (f.confidence, rank.get(f.severity, 0)), reverse=True)
        else:
            items.sort(key=lambda f: (rank.get(f.severity, 0), f.confidence), reverse=True)

        self._filtered_findings = items
        for f in items:
            ev_mark = "🖼" if (f.relevant_rendered_view or f.overlay_image) else "●"
            st_mark = "" if f.status == FindingStatus.UNREVIEWED else f" [{f.status.value}]"
            item = QListWidgetItem(
                f"{ev_mark} [{f.severity.value.upper()}] {f.region_label}: {f.description[:58]} ({int(f.confidence * 100)}%){st_mark}"
            )
            item.setForeground(QColor(_SEV_COLORS.get(f.severity, "#DCE3EB")))
            self.findings_list.addItem(item)
        if items:
            self.findings_list.setCurrentRow(0)

    def _on_finding_selected(self, row: int) -> None:
        if row < 0 or row >= len(self._filtered_findings):
            return
        f = self._filtered_findings[row]
        rec = f"\nRecommended: {f.recommended_correction}" if f.recommended_correction else ""
        tool = f"\nSuggested Future Tool: {f.suggested_blender_tool}" if f.suggested_blender_tool else ""
        self.finding_detail_lbl.setText(
            f"[{f.severity.value.upper()} | {f.source_type.value} | Conf {int(f.confidence * 100)}% | {f.status.value}]\n"
            f"Region: {f.region_label}\n{f.description}{rec}{tool}"
        )
        self.ev_ref.set_images(f.relevant_reference_image, "")
        self.ev_ren.set_images(f.relevant_rendered_view, f.overlay_image)
        self._sync_overlay()
        self.focus_finding_requested.emit(f)

    def _sync_overlay(self) -> None:
        self.ev_ren.set_overlay_state(self.ov_toggle.isChecked(), self.ov_slider.value() / 100.0)

    def _update_selected_status(self, status: FindingStatus) -> None:
        row = self.findings_list.currentRow()
        if self._current_report is None or row < 0 or row >= len(self._filtered_findings):
            return
        f = self._filtered_findings[row]
        if self._project is not None:
            update_finding_review_state(self._current_report, f.id, status, project=self._project)
        else:
            f.status = status
        self.set_report(self._current_report)

    def _on_regional(self) -> None:
        if self._current_report is None:
            QMessageBox.information(self, "No Report", "Run an inspection first to view or edit regions.")
            return
        self.regional_inspection_requested.emit(self._current_report)

    def _on_history(self) -> None:
        if self._project is None:
            QMessageBox.information(self, "No Project", "Open a project to view inspection history.")
            return
        rows = list_project_reports(self._project, limit=25)
        if not rows:
            QMessageBox.information(self, "No History", "No inspection reports saved for this project yet.")
            return
        lines = [
            f"• {r['created_at'][:19]} | {r['mode']} | {r['finding_count']} findings | VLM: {r['vision_status']}"
            for r, _rep in rows
        ]
        QMessageBox.information(self, "Inspection History", "\n".join(lines))

    def _on_export(self) -> None:
        if self._current_report is None:
            QMessageBox.information(self, "No Report", "Run an inspection before exporting.")
            return
        path, sel = QFileDialog.getSaveFileName(
            self,
            "Export Inspection Report",
            f"{self._current_report.report_id}.html",
            "HTML Report (*.html);;JSON Report (*.json)",
        )
        if not path:
            return
        if path.lower().endswith(".json") or "JSON" in sel:
            out = export_report_json(self._current_report, path)
        else:
            out = export_report_html(self._current_report, path)
        QMessageBox.information(self, "Report Exported", f"Saved inspection report to:\n{out}")
