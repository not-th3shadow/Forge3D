"""Center Viewport panel wrapping GLViewportWidget with unclipped icon toolbar, compare, and ref overlay."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QSizePolicy,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidgetAction,
)

from forge3d.core.models import CheckpointRecord
from forge3d.project.manager import ProjectManager
from forge3d.references.slots import SLOT_SPEC_MAP
from forge3d.ui.icons import make_icon
from forge3d.viewport.gl_viewport import GLViewportWidget


def _make_separator() -> QFrame:
    sep = QFrame()
    sep.setObjectName("toolbarSep")
    sep.setFrameShape(QFrame.Shape.VLine)
    sep.setFixedWidth(1)
    return sep


class ViewportPanel(QFrame):
    """Center workspace hosting the OpenGL 3.3 Core viewport and responsive unclipped toolbar."""

    import_model_clicked = Signal()
    studio_preview_requested = Signal()
    toggle_original_requested = Signal(bool)
    expand_viewport_toggled = Signal(bool)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("panel")
        self._project: ProjectManager | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(5)

        # Row 1: Shading, Diagnostics, Projection, Frame, Expand, Import
        bar1 = QHBoxLayout()
        bar1.setSpacing(3)

        self._shading_group = QButtonGroup(self)
        for mode_id, lbl, tip in (
            ("solid", "Solid", "Neutral solid shading"),
            ("clay", "Clay", "Neutral studio clay inspection shader"),
            ("material", "Mat", "Material preview with studio lighting & glass translucency"),
            ("wireframe", "Wire", "Wireframe edge topology overlay"),
            ("normals", "Nrm", "World-space surface normal diagnostic shading"),
            ("curvature", "Curv", "Surface curvature / faceting / cavity diagnostic shading"),
        ):
            b = QPushButton(lbl)
            b.setObjectName("toolbarBtn")
            b.setStyleSheet("padding: 3px 6px; font-size: 7.9pt;")
            if mode_id in ("solid", "clay", "material", "wireframe"):
                b.setIcon(make_icon(mode_id))
                b.setIconSize(QSize(12, 12))
            b.setCheckable(True)
            b.setChecked(mode_id == "material")
            b.setToolTip(tip)
            b.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
            b.clicked.connect(lambda _c=False, m=mode_id: self._set_shading(m))
            self._shading_group.addButton(b)
            bar1.addWidget(b)

        bar1.addWidget(_make_separator())

        self.ortho_btn = QPushButton("Persp")
        self.ortho_btn.setObjectName("toolbarBtn")
        self.ortho_btn.setStyleSheet("padding: 3px 6px; font-size: 7.9pt;")
        self.ortho_btn.setIcon(make_icon("persp"))
        self.ortho_btn.setIconSize(QSize(12, 12))
        self.ortho_btn.setCheckable(True)
        self.ortho_btn.setToolTip("Toggle Perspective / Orthographic projection")
        self.ortho_btn.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        self.ortho_btn.toggled.connect(self._toggle_ortho)
        bar1.addWidget(self.ortho_btn)

        bar1.addWidget(_make_separator())

        frame_btn = QPushButton("Frame")
        frame_btn.setObjectName("toolbarBtn")
        frame_btn.setStyleSheet("padding: 3px 6px; font-size: 7.9pt;")
        frame_btn.setIcon(make_icon("frame"))
        frame_btn.setIconSize(QSize(12, 12))
        frame_btn.setToolTip("Frame active model in view (or double-click viewport)")
        frame_btn.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        frame_btn.clicked.connect(lambda: self.viewport.frame_model())
        bar1.addWidget(frame_btn)

        bar1.addStretch(1)
        self.expand_btn = QPushButton("Expand")
        self.expand_btn.setObjectName("toolbarBtn")
        self.expand_btn.setStyleSheet("padding: 3px 7px; font-size: 7.9pt;")
        self.expand_btn.setCheckable(True)
        self.expand_btn.setToolTip("Toggle distraction-free expanded viewport (F11)")
        self.expand_btn.toggled.connect(self.expand_viewport_toggled.emit)
        bar1.addWidget(self.expand_btn)

        import_btn = QPushButton("Import")
        import_btn.setObjectName("toolbarBtn")
        import_btn.setStyleSheet("padding: 3px 7px; font-size: 7.9pt;")
        import_btn.setIcon(make_icon("import"))
        import_btn.setIconSize(QSize(12, 12))
        import_btn.setToolTip("Import GLB, glTF, OBJ, or STL mesh into viewport")
        import_btn.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        import_btn.clicked.connect(self.import_model_clicked.emit)
        bar1.addWidget(import_btn)
        root.addLayout(bar1)

        # Row 2: Camera View Presets + Before/After Comparison + Reference Overlay
        bar2 = QHBoxLayout()
        bar2.setSpacing(4)
        for view_key, lbl, tip in (
            ("front", "Front", "Front orthographic direction (facing subject)"),
            ("back", "Back", "Rear view"),
            ("left", "Left", "Subject's anatomical Left side view"),
            ("right", "Right", "Subject's anatomical Right side view"),
            ("top", "Top", "Overhead top-down view"),
            ("three_quarter", "3/4", "Three-quarter studio hero angle"),
        ):
            vb = QPushButton(lbl)
            vb.setObjectName("toolbarBtn")
            vb.setStyleSheet("padding: 2px 6px; font-size: 7.8pt; min-height: 20px;")
            vb.setToolTip(tip)
            vb.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
            vb.clicked.connect(lambda _c=False, v=view_key: self.viewport.set_view_preset(v))
            bar2.addWidget(vb)

        bar2.addWidget(_make_separator())
        cmp_lbl = QLabel("Cmp:")
        cmp_lbl.setObjectName("secondary")
        bar2.addWidget(cmp_lbl)
        self.compare_combo = QComboBox()
        self.compare_combo.setMinimumWidth(85)
        self.compare_combo.setMaximumWidth(150)
        self.compare_combo.setToolTip("Select a saved checkpoint to compare as 'Before'")
        self.compare_combo.addItem("None", "")
        self.compare_combo.currentIndexChanged.connect(self._on_compare_changed)
        bar2.addWidget(self.compare_combo, 1)

        self.compare_mode_combo = QComboBox()
        self.compare_mode_combo.setMinimumWidth(68)
        self.compare_mode_combo.addItem("Off", "none")
        self.compare_mode_combo.addItem("Ghost", "ghost")
        self.compare_mode_combo.addItem("Split", "split")
        self.compare_mode_combo.addItem("Wipe", "wipe")
        self.compare_mode_combo.setToolTip("Comparison mode: Off, Ghost wireframe, Side-by-side Split, or draggable Wipe slider")
        self.compare_mode_combo.currentIndexChanged.connect(self._on_compare_changed)
        bar2.addWidget(self.compare_mode_combo)

        self.wipe_slider = QSlider(Qt.Orientation.Horizontal)
        self.wipe_slider.setRange(5, 95)
        self.wipe_slider.setValue(50)
        self.wipe_slider.setMinimumWidth(46)
        self.wipe_slider.setMaximumWidth(78)
        self.wipe_slider.setToolTip("Before / After wipe divider position")
        self.wipe_slider.setVisible(False)
        self.wipe_slider.valueChanged.connect(lambda v: self.viewport.set_compare_wipe_ratio(v / 100.0))
        bar2.addWidget(self.wipe_slider)

        self.orig_toggle_btn = QPushButton("Show Orig")
        self.orig_toggle_btn.setObjectName("toolbarBtn")
        self.orig_toggle_btn.setStyleSheet("padding: 2px 6px; font-size: 7.8pt; min-height: 20px;")
        self.orig_toggle_btn.setCheckable(True)
        self.orig_toggle_btn.setToolTip("Quickly toggle between Original baseline and current Refined mesh")
        self.orig_toggle_btn.toggled.connect(self._on_orig_toggled)
        bar2.addWidget(self.orig_toggle_btn)

        bar2.addWidget(_make_separator())

        ref_lbl = QLabel("Ref:")
        ref_lbl.setObjectName("secondary")
        bar2.addWidget(ref_lbl)
        self.ref_combo = QComboBox()
        self.ref_combo.setMinimumWidth(75)
        self.ref_combo.setMaximumWidth(140)
        self.ref_combo.setToolTip("Overlay a processed project reference image over the viewport")
        self.ref_combo.addItem("None", "")
        self.ref_combo.currentIndexChanged.connect(self._on_ref_changed)
        bar2.addWidget(self.ref_combo, 1)

        self.ref_opacity = QSlider(Qt.Orientation.Horizontal)
        self.ref_opacity.setRange(5, 100)
        self.ref_opacity.setValue(35)
        self.ref_opacity.setMinimumWidth(42)
        self.ref_opacity.setMaximumWidth(76)
        self.ref_opacity.setToolTip("Reference overlay opacity")
        self.ref_opacity.valueChanged.connect(self._on_opacity_changed)
        bar2.addWidget(self.ref_opacity)

        self.ref_opacity_lbl = QLabel("35%")
        self.ref_opacity_lbl.setObjectName("muted")
        self.ref_opacity_lbl.setMinimumWidth(28)
        bar2.addWidget(self.ref_opacity_lbl)

        bar2.addStretch(0)
        root.addLayout(bar2)

        # Row 3: Viewport Lighting Preset, Exposure & Grid Options
        bar3 = QHBoxLayout()
        bar3.setSpacing(6)
        light_lbl = QLabel("Light:")
        light_lbl.setObjectName("secondary")
        bar3.addWidget(light_lbl)

        self.lighting_combo = QComboBox()
        self.lighting_combo.setMinimumWidth(120)
        self.lighting_combo.setMaximumWidth(165)
        self.lighting_combo.setToolTip("Viewport studio lighting preset")
        for pid, plbl in (
            ("neutral_studio", "Neutral Studio"),
            ("sculpt_inspection", "Sculpt Inspection"),
            ("soft_studio", "Soft Studio"),
            ("high_contrast", "High Contrast"),
            ("original_material", "Original Material"),
        ):
            self.lighting_combo.addItem(plbl, pid)
        self.lighting_combo.currentIndexChanged.connect(self._on_lighting_changed)
        bar3.addWidget(self.lighting_combo)

        exp_lbl = QLabel("Exp:")
        exp_lbl.setObjectName("secondary")
        bar3.addWidget(exp_lbl)
        self.exposure_slider = QSlider(Qt.Orientation.Horizontal)
        self.exposure_slider.setRange(40, 240)
        self.exposure_slider.setValue(118)
        self.exposure_slider.setMinimumWidth(60)
        self.exposure_slider.setMaximumWidth(100)
        self.exposure_slider.setToolTip("Adjust viewport lighting exposure")
        self.exposure_slider.valueChanged.connect(self._on_exposure_changed)
        bar3.addWidget(self.exposure_slider)
        self.exposure_val_lbl = QLabel("1.18×")
        self.exposure_val_lbl.setObjectName("muted")
        self.exposure_val_lbl.setMinimumWidth(36)
        bar3.addWidget(self.exposure_val_lbl)

        bar3.addWidget(_make_separator())

        self.grid_btn = QToolButton()
        self.grid_btn.setText("Grid")
        self.grid_btn.setObjectName("toolbarBtn")
        self.grid_btn.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        self.grid_btn.setCheckable(True)
        self.grid_btn.setChecked(True)
        self.grid_btn.setToolTip("Toggle viewport ground grid (dropdown for axes, below-asset & opacity)")
        self.grid_btn.toggled.connect(lambda c: self.viewport.set_grid_options(show_grid=c))

        grid_menu = QMenu(self.grid_btn)
        self.act_show_axes = grid_menu.addAction("Show Center Axes")
        self.act_show_axes.setCheckable(True)
        self.act_show_axes.setChecked(True)
        self.act_show_axes.toggled.connect(lambda c: self.viewport.set_grid_options(show_axes=c))

        self.act_grid_below = grid_menu.addAction("Place Grid Below Asset")
        self.act_grid_below.setCheckable(True)
        self.act_grid_below.setChecked(True)
        self.act_grid_below.toggled.connect(lambda c: self.viewport.set_grid_options(grid_below_asset=c))

        op_widget = QFrame()
        op_l = QHBoxLayout(op_widget)
        op_l.setContentsMargins(10, 4, 10, 4)
        op_l.addWidget(QLabel("Opacity:"))
        self.grid_opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.grid_opacity_slider.setRange(0, 100)
        self.grid_opacity_slider.setValue(75)
        self.grid_opacity_slider.setMinimumWidth(90)
        self.grid_opacity_slider.valueChanged.connect(lambda v: self.viewport.set_grid_options(grid_opacity=v / 100.0))
        op_l.addWidget(self.grid_opacity_slider)
        op_action = QWidgetAction(grid_menu)
        op_action.setDefaultWidget(op_widget)
        grid_menu.addAction(op_action)
        self.grid_btn.setMenu(grid_menu)
        bar3.addWidget(self.grid_btn)

        self.axes_chk = QCheckBox("Axes")
        self.axes_chk.setChecked(True)
        self.axes_chk.toggled.connect(self.act_show_axes.setChecked)
        self.act_show_axes.toggled.connect(self.axes_chk.setChecked)
        bar3.addWidget(self.axes_chk)

        self.grid_below_chk = QCheckBox("Grid Below")
        self.grid_below_chk.setChecked(True)
        self.grid_below_chk.setToolTip("Visually offset grid beneath model bounding box without altering model coordinates")
        self.grid_below_chk.toggled.connect(self.act_grid_below.setChecked)
        self.act_grid_below.toggled.connect(self.grid_below_chk.setChecked)
        bar3.addWidget(self.grid_below_chk)

        bar3.addWidget(_make_separator())

        self.ov_defects_chk = QCheckBox("Defects")
        self.ov_defects_chk.setChecked(True)
        self.ov_defects_chk.setToolTip("Show 3D defect region bounding boxes")
        self.ov_defects_chk.toggled.connect(lambda c: self.viewport.set_overlay_visibility(show_defects=c))
        bar3.addWidget(self.ov_defects_chk)

        self.ov_protected_chk = QCheckBox("Prot")
        self.ov_protected_chk.setChecked(True)
        self.ov_protected_chk.setToolTip("Show 3D protected/locked region boxes (blue)")
        self.ov_protected_chk.toggled.connect(lambda c: self.viewport.set_overlay_visibility(show_protected=c))
        bar3.addWidget(self.ov_protected_chk)

        self.ov_target_chk = QCheckBox("Tgt")
        self.ov_target_chk.setChecked(True)
        self.ov_target_chk.setToolTip("Show active repair target highlight (teal)")
        self.ov_target_chk.toggled.connect(lambda c: self.viewport.set_overlay_visibility(show_target=c))
        bar3.addWidget(self.ov_target_chk)

        bar3.addStretch(1)
        self.studio_preview_btn = QPushButton("EEVEE")
        self.studio_preview_btn.setObjectName("toolbarBtn")
        self.studio_preview_btn.setStyleSheet("padding: 2px 7px; font-size: 7.8pt; min-height: 20px;")
        self.studio_preview_btn.setToolTip("Render an on-demand Blender 5.2 EEVEE studio preview (separate from OpenGL viewport)")
        self.studio_preview_btn.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        self.studio_preview_btn.clicked.connect(self.studio_preview_requested.emit)
        bar3.addWidget(self.studio_preview_btn)
        root.addLayout(bar3)

        # Modern OpenGL 3.3 Core viewport
        self.viewport = GLViewportWidget()
        root.addWidget(self.viewport, 1)

    def _set_shading(self, mode: str) -> None:
        self.viewport.set_shading_mode(mode)  # type: ignore[arg-type]

    def _toggle_ortho(self, checked: bool) -> None:
        self.viewport.set_orthographic(checked)
        self.ortho_btn.setText("Ortho" if checked else "Persp")
        self.ortho_btn.setIcon(make_icon("ortho" if checked else "persp"))

    def _on_opacity_changed(self, val: int) -> None:
        self.ref_opacity_lbl.setText(f"{val}%")
        self.viewport.set_reference_opacity(val / 100.0)

    def _on_lighting_changed(self) -> None:
        preset = str(self.lighting_combo.currentData() or "neutral_studio")
        self.viewport.set_lighting_preset(preset)  # type: ignore[arg-type]

    def _on_exposure_changed(self, val: int) -> None:
        exp = val / 100.0
        self.exposure_val_lbl.setText(f"{exp:.2f}×")
        self.viewport.set_exposure(exp)

    def _on_orig_toggled(self, checked: bool) -> None:
        self.orig_toggle_btn.setText("Show Refined" if checked else "Show Orig")
        self.toggle_original_requested.emit(checked)

    def set_project(self, project: ProjectManager | None) -> None:
        self._project = project
        self.refresh_references()
        self.refresh_checkpoints()

    def refresh_references(self) -> None:
        prev = self.ref_combo.currentData()
        self.ref_combo.blockSignals(True)
        self.ref_combo.clear()
        self.ref_combo.addItem("None", "")
        if self._project is not None:
            for ref in self._project.metadata.references:
                spec = SLOT_SPEC_MAP[ref.slot]
                proc = str(self._project.root_dir / ref.processed_rel_path)
                self.ref_combo.addItem(f"{spec.short_label}: {ref.source_filename[:18]}", proc)
        if prev:
            idx = self.ref_combo.findData(prev)
            if idx >= 0:
                self.ref_combo.setCurrentIndex(idx)
        self.ref_combo.blockSignals(False)
        self._on_ref_changed()

    def refresh_checkpoints(self, checkpoints: list[CheckpointRecord] | None = None) -> None:
        prev = self.compare_combo.currentData()
        self.compare_combo.blockSignals(True)
        self.compare_combo.clear()
        self.compare_combo.addItem("None", "")
        if checkpoints is None and self._project is not None:
            checkpoints = self._project.db.list_checkpoints(limit=50)
        for chk in checkpoints or []:
            if chk.preview_glb_path and Path(chk.preview_glb_path).exists():
                self.compare_combo.addItem(f"{chk.label} ({chk.vertex_count:,}v)", chk.preview_glb_path)
        if prev:
            idx = self.compare_combo.findData(prev)
            if idx >= 0:
                self.compare_combo.setCurrentIndex(idx)
        self.compare_combo.blockSignals(False)

    def set_direct_compare_mode(self, mode: str) -> None:
        """Update comparison dropdown/slider UI without clearing a direct loaded compare mesh."""
        idx = self.compare_mode_combo.findData(mode)
        if idx >= 0:
            self.compare_mode_combo.blockSignals(True)
            self.compare_mode_combo.setCurrentIndex(idx)
            self.compare_mode_combo.blockSignals(False)
        self.wipe_slider.setVisible(mode == "wipe")
        self.viewport.set_compare_mode(mode)  # type: ignore[arg-type]

    def set_compare_checkpoint(self, glb_path: str) -> None:
        idx = self.compare_combo.findData(glb_path)
        if idx >= 0:
            self.compare_combo.setCurrentIndex(idx)
            if self.compare_mode_combo.currentData() == "none":
                self.compare_mode_combo.setCurrentIndex(2)  # Split Before/After
            self._on_compare_changed()

    def _on_compare_changed(self) -> None:
        glb_path = str(self.compare_combo.currentData() or "")
        mode = str(self.compare_mode_combo.currentData() or "none")
        self.wipe_slider.setVisible(mode == "wipe")
        if not glb_path or mode == "none":
            self.viewport.set_compare_mode("none")
            self.viewport.load_compare_model_async(None)
            return
        self.viewport.load_compare_model_async(
            glb_path,
            on_loaded=lambda _m, m=mode: self.viewport.set_compare_mode(m),  # type: ignore[arg-type]
            on_error=lambda _e: self.viewport.set_compare_mode("none"),
        )

    def _on_ref_changed(self) -> None:
        path = str(self.ref_combo.currentData() or "")
        if not path or not Path(path).exists():
            self.viewport.set_reference_overlay(None)
            return
        self.viewport.set_reference_overlay(
            path,
            opacity=self.ref_opacity.value() / 100.0,
            label=self.ref_combo.currentText(),
        )
