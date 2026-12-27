"""Right Workspace Panel: Blender Workflow Demo, Mesh Quality Inspection, and Agent Instructions."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from forge3d.blender.bridge import POTION_STEP_NAMES
from forge3d.config.settings import AppSettings
from forge3d.core.models import MeshStats
from forge3d.project.manager import ProjectManager
from forge3d.ui.widgets.generation_panel import GenerationPanel
from forge3d.ui.widgets.inspection_panel import InspectionPanel
from forge3d.ui.widgets.reconstruct_panel import ReconstructPanel
from forge3d.ui.widgets.refine_panel import RefinePanel, RefineWorkspacePanel


class RightPanel(QFrame):
    """Right dock with AI Generate, Blender operations, mesh quality metrics, and agent notes."""

    launch_live_clicked = Signal()
    launch_bg_clicked = Signal()
    run_potion_demo_clicked = Signal(bool)  # auto_checkpoint
    run_geometry_op_clicked = Signal(str)   # subdivide, bevel, smooth, recalc_normals, decimate
    sync_manual_edits_clicked = Signal()
    inspect_blender_clicked = Signal()
    instructions_saved = Signal(str)

    def __init__(self, settings: AppSettings | None = None, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("panel")
        self.setMinimumWidth(330)
        self._project: ProjectManager | None = None
        self.settings = settings or AppSettings()

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        self.tabs = QTabWidget()
        self.tabs.setStyleSheet("QTabBar::tab { padding: 5px 8px; font-size: 8.2pt; }")
        self.generation_panel = GenerationPanel(self.settings)
        self.inspection_panel = InspectionPanel()
        self.refine_panel = RefineWorkspacePanel(self.settings)
        self.run_refine_panel = RefinePanel()
        self.recon_panel = ReconstructPanel()
        self.inspection_panel.inspect_blender_clicked.connect(self.inspect_blender_clicked.emit)
        self.tabs.addTab(self.generation_panel, "Generate")
        self.tabs.addTab(self._build_workflow_tab(), "Blender")
        self.tabs.addTab(self.inspection_panel, "Inspect")
        self.tabs.addTab(self.refine_panel, "Refine")
        self.tabs.addTab(self.run_refine_panel, "Refine Run")
        self.tabs.addTab(self.recon_panel, "Reconstruct")
        self.tabs.addTab(self._build_assistant_tab(), "Agent")
        # Legacy attribute aliases for backwards compatibility
        self._stat_labels = self.inspection_panel._stat_labels
        self.mat_list = self.inspection_panel.mat_list
        self.inspect_btn = self.inspection_panel.inspect_btn
        root.addWidget(self.tabs)

    def _build_workflow_tab(self) -> QWidget:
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

        # Blender launch group
        bgrp = QGroupBox("Blender Session")
        bv = QVBoxLayout(bgrp)
        row = QHBoxLayout()
        self.live_btn = QPushButton("Launch Live")
        self.bg_btn = QPushButton("Launch Background")
        self.live_btn.clicked.connect(self.launch_live_clicked.emit)
        self.bg_btn.clicked.connect(self.launch_bg_clicked.emit)
        row.addWidget(self.live_btn)
        row.addWidget(self.bg_btn)
        bv.addLayout(row)

        self.sync_btn = QPushButton("Sync Manual Edits → Viewport")
        self.sync_btn.clicked.connect(self.sync_manual_edits_clicked.emit)
        bv.addWidget(self.sync_btn)
        v.addWidget(bgrp)

        # Progressive Medieval Potion Bottle Demo
        pgrp = QGroupBox("Progressive Demo: Medieval Potion Bottle")
        pv = QVBoxLayout(pgrp)
        desc = QLabel(
            "Constructs a detailed curved glass flask, elixir liquid, forged brass neck rings, "
            "shoulder clasps, cork stopper, wax seal, and 5 PBR materials step-by-step in Blender."
        )
        desc.setObjectName("muted")
        desc.setWordWrap(True)
        pv.addWidget(desc)

        self.auto_chk_box = QCheckBox("Save checkpoint after each step")
        self.auto_chk_box.setChecked(True)
        pv.addWidget(self.auto_chk_box)

        self.run_demo_btn = QPushButton("Run Potion Bottle (8 Steps)")
        self.run_demo_btn.setObjectName("primaryBtn")
        self.run_demo_btn.clicked.connect(lambda: self.run_potion_demo_clicked.emit(self.auto_chk_box.isChecked()))
        pv.addWidget(self.run_demo_btn)

        self.steps_list = QListWidget()
        self.steps_list.setMaximumHeight(210)
        self.steps_list.setWordWrap(True)
        self.steps_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        for num, label in POTION_STEP_NAMES:
            self.steps_list.addItem(f"[ ] {num}. {label}")
        pv.addWidget(self.steps_list)
        v.addWidget(pgrp)

        # Direct Geometry Ops
        ogrp = QGroupBox("Quick Blender Geometry Ops")
        ov = QVBoxLayout(ogrp)
        for op_id, label in (
            ("subdivide_object", "Subdivide Active Mesh (Level 1)"),
            ("bevel_object", "Bevel Edges (Angle Limit)"),
            ("smooth_normals", "Set Smooth Shading"),
            ("recalculate_normals", "Recalculate Outward Normals"),
            ("decimate_object", "Decimate 50% (Collapse)"),
        ):
            b = QPushButton(label)
            b.clicked.connect(lambda _c=False, oid=op_id: self.run_geometry_op_clicked.emit(oid))
            ov.addWidget(b)
        v.addWidget(ogrp)
        v.addStretch(1)

        scroll.setWidget(host)
        return scroll

    def _build_inspection_tab(self) -> QWidget:
        w = QWidget()
        w.setObjectName("tabPage")
        v = QVBoxLayout(w)
        v.setContentsMargins(8, 8, 8, 8)
        v.setSpacing(8)

        title = QLabel("GEOMETRY INSPECTION")
        title.setObjectName("sectionTitle")
        v.addWidget(title)

        form = QFormLayout()
        form.setSpacing(6)
        self._stat_labels: dict[str, QLabel] = {}
        for key, caption in (
            ("source", "Source:"),
            ("objects", "Objects:"),
            ("vertices", "Vertices:"),
            ("edges", "Edges:"),
            ("faces", "Faces / Polygons:"),
            ("triangles", "Triangles:"),
            ("materials", "Materials:"),
            ("non_manifold", "Non-Manifold Edges:"),
            ("components", "Components:"),
            ("degenerate", "Degenerate Faces:"),
            ("dimensions", "Dimensions (XYZ):"),
        ):
            lbl = QLabel("—")
            lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            self._stat_labels[key] = lbl
            form.addRow(caption, lbl)
        v.addLayout(form)

        self.mat_list = QListWidget()
        self.mat_list.setMaximumHeight(120)
        v.addWidget(QLabel("Detected Materials:"))
        v.addWidget(self.mat_list)

        self.inspect_btn = QPushButton("Run Deep Blender Inspection")
        self.inspect_btn.clicked.connect(self.inspect_blender_clicked.emit)
        v.addWidget(self.inspect_btn)
        v.addStretch(1)
        return w

    def _build_assistant_tab(self) -> QWidget:
        w = QWidget()
        w.setObjectName("tabPage")
        v = QVBoxLayout(w)
        v.setContentsMargins(8, 8, 8, 8)
        v.setSpacing(8)

        banner = QLabel(
            "Human-Supervised Refinement Studio is active in the 'Refine' tab. "
            "Record artist lock notes and project instructions below — AI observations "
            "remain strictly advisory and never authorize destructive edits."
        )
        banner.setObjectName("bannerUpcoming")
        banner.setWordWrap(True)
        v.addWidget(banner)

        v.addWidget(QLabel("Agent / Artist Instructions:"))
        self.instructions_edit = QTextEdit()
        self.instructions_edit.setPlaceholderText(
            "e.g., Keep the glass flask silhouette symmetrical; make the shoulders slightly broader; "
            "do not alter the cork stopper..."
        )
        v.addWidget(self.instructions_edit, 1)

        save_btn = QPushButton("Save Instructions to Project")
        save_btn.clicked.connect(self._on_save_instructions)
        v.addWidget(save_btn)

        open_refine_btn = QPushButton("Open Refine Workspace →")
        open_refine_btn.setObjectName("primaryBtn")
        open_refine_btn.clicked.connect(lambda: self.tabs.setCurrentWidget(self.refine_panel))
        v.addWidget(open_refine_btn)
        return w

    def set_project(self, project: ProjectManager | None) -> None:
        self._project = project
        self.generation_panel.set_project(project)
        self.inspection_panel.set_project(project)
        if project is not None:
            self.instructions_edit.setPlainText(project.metadata.agent_instructions)
        else:
            self.instructions_edit.clear()

    def reset_potion_checklist(self) -> None:
        for idx, (num, label) in enumerate(POTION_STEP_NAMES):
            item = self.steps_list.item(idx)
            if item:
                item.setText(f"[ ] {num}. {label}")
                item.setForeground(Qt.GlobalColor.lightGray)

    def mark_potion_step_done(self, step_num: int) -> None:
        idx = step_num - 1
        if 0 <= idx < len(POTION_STEP_NAMES):
            num, label = POTION_STEP_NAMES[idx]
            item = self.steps_list.item(idx)
            if item:
                item.setText(f"[✓] {num}. {label}")
                item.setForeground(Qt.GlobalColor.green)

    def update_mesh_stats(self, stats: MeshStats) -> None:
        self.inspection_panel.update_mesh_stats(stats)

    def _on_save_instructions(self) -> None:
        txt = self.instructions_edit.toPlainText().strip()
        if self._project is not None:
            self._project.metadata.agent_instructions = txt
            self._project.save()
        self.instructions_saved.emit(txt)
