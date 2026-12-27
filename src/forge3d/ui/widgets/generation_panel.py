"""Workspace AI Generation panel exposing only real Hunyuan3D-2mv supported parameters."""

from __future__ import annotations

import random
import tempfile
from pathlib import Path

from PySide6.QtCore import Qt, Signal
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
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from forge3d.config.settings import AppSettings
from forge3d.core.models import (
    AssetCategory,
    BackgroundIsolationMode,
    GenerationQualityPreset,
    GenerationRecord,
)
from forge3d.generation.preprocessor import prepare_references_for_generation, route_references_preview
from forge3d.generation.schemas import GenerationParams, QUALITY_PRESETS
from forge3d.models.catalog import LocalModelEntry
from forge3d.models.manager import ModelManagerService
from forge3d.project.manager import ProjectManager
from forge3d.ui.theme import ACCENT_EMERALD, ACCENT_TEAL, ERR_CRIMSON, WARN_AMBER
from forge3d.ui.widgets.reference_preview_dialog import ProcessedReferencePreviewDialog


class GenerationPanel(QWidget):
    """Primary Phase 2 AI Image-to-3D generation control panel integrated inside RightPanel."""

    generate_requested = Signal(object)            # GenerationParams
    cancel_requested = Signal()
    manage_models_requested = Signal()
    preview_candidate_requested = Signal(str)      # raw_mesh_path
    compare_candidate_requested = Signal(str)      # raw_mesh_path
    import_candidate_blender_requested = Signal(str)
    clean_copy_requested = Signal(object)          # GenerationRecord

    def __init__(self, settings: AppSettings, parent=None) -> None:
        super().__init__(parent)
        self.settings = settings
        self._project: ProjectManager | None = None
        self._models: list[LocalModelEntry] = []
        self._candidates: list[GenerationRecord] = []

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

        # --- Backend & Model ---
        mgrp = QGroupBox("Backend && Model")
        mf = QFormLayout(mgrp)
        mf.setSpacing(6)
        mf.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        self.backend_combo = QComboBox()
        self.backend_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.backend_combo.setMinimumContentsLength(10)
        self.backend_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.backend_combo.addItem("Hunyuan3D Local (.venv-ai)", "hy3dgen_local")
        self.backend_combo.setToolTip("Runs inside isolated D:\\Forge3D\\.venv-ai on your local NVIDIA GPU.")
        mf.addRow("Backend:", self.backend_combo)

        self.model_combo = QComboBox()
        self.model_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.model_combo.setMinimumContentsLength(10)
        self.model_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.model_combo.setToolTip("Select an installed Phase 2 local image-to-3D geometry model.")
        self.model_combo.currentIndexChanged.connect(self._on_model_changed)
        mf.addRow("Model:", self.model_combo)

        status_row = QHBoxLayout()
        status_row.setContentsMargins(0, 0, 0, 0)
        self.model_status_lbl = QLabel("")
        self.model_status_lbl.setWordWrap(True)
        self.model_status_lbl.setObjectName("muted")
        mgr_btn = QPushButton("Manage…")
        mgr_btn.clicked.connect(self.manage_models_requested.emit)
        status_row.addWidget(self.model_status_lbl, 1)
        status_row.addWidget(mgr_btn, 0, Qt.AlignmentFlag.AlignTop)
        mf.addRow(status_row)
        v.addWidget(mgrp)

        # --- Inputs & Multiview Routing ---
        rgrp = QGroupBox("Reference Inputs")
        rv = QVBoxLayout(rgrp)
        rf = QFormLayout()
        rf.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.category_combo = QComboBox()
        self.category_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.category_combo.setMinimumContentsLength(10)
        self.category_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        for c in AssetCategory:
            self.category_combo.addItem(c.value.title(), c)
        rf.addRow("Category:", self.category_combo)

        self.input_mode_combo = QComboBox()
        self.input_mode_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.input_mode_combo.setMinimumContentsLength(10)
        self.input_mode_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.input_mode_combo.addItem("Multiview (1–4 views)", "multiview")
        self.input_mode_combo.addItem("Single-Image (Front)", "single")
        self.input_mode_combo.setToolTip("Hunyuan3D-2mv supports 1–4 orthogonal views natively (Front, Back, Left, Right).")
        self.input_mode_combo.currentIndexChanged.connect(self.refresh_view_routing)
        rf.addRow("Input Mode:", self.input_mode_combo)

        self.bg_mode_combo = QComboBox()
        self.bg_mode_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.bg_mode_combo.setMinimumContentsLength(10)
        self.bg_mode_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.bg_mode_combo.addItem("Auto (alpha / GrabCut)", BackgroundIsolationMode.AUTO)
        self.bg_mode_combo.addItem("Preserve Alpha", BackgroundIsolationMode.PRESERVE_ALPHA)
        self.bg_mode_combo.addItem("Force GrabCut", BackgroundIsolationMode.GRABCUT)
        rf.addRow("Background:", self.bg_mode_combo)

        self.padding_spin = QDoubleSpinBox()
        self.padding_spin.setRange(0.05, 0.35)
        self.padding_spin.setSingleStep(0.02)
        self.padding_spin.setValue(0.15)
        self.padding_spin.setToolTip("Border margin around centered subject (default 0.15 matches Hunyuan3D-2mv).")
        rf.addRow("Padding:", self.padding_spin)
        rv.addLayout(rf)

        self.routing_lbl = QLabel("Used: — | Retained: —")
        self.routing_lbl.setWordWrap(True)
        self.routing_lbl.setObjectName("secondary")
        rv.addWidget(self.routing_lbl)

        self.preview_inputs_btn = QPushButton("Preview AI Inputs…")
        self.preview_inputs_btn.clicked.connect(self._on_preview_inputs)
        rv.addWidget(self.preview_inputs_btn)
        v.addWidget(rgrp)

        # --- Parameters ---
        pgrp = QGroupBox("Generation Parameters")
        pf = QFormLayout(pgrp)
        pf.setSpacing(6)
        pf.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        self.preset_combo = QComboBox()
        self.preset_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.preset_combo.setMinimumContentsLength(10)
        self.preset_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.preset_combo.addItem("Draft (15 steps, 192³)", GenerationQualityPreset.DRAFT)
        self.preset_combo.addItem("Balanced (30 steps, 256³)", GenerationQualityPreset.BALANCED)
        self.preset_combo.addItem("High (50 steps, 380³)", GenerationQualityPreset.HIGH)
        self.preset_combo.addItem("Custom", GenerationQualityPreset.CUSTOM)
        self.preset_combo.setCurrentIndex(1)
        self.preset_combo.currentIndexChanged.connect(self._on_preset_changed)
        pf.addRow("Preset:", self.preset_combo)

        seed_row = QHBoxLayout()
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 2147483647)
        self.seed_spin.setValue(42)
        rand_btn = QPushButton("Random")
        rand_btn.clicked.connect(lambda: self.seed_spin.setValue(random.randint(1, 99999999)))
        seed_row.addWidget(self.seed_spin, 1)
        seed_row.addWidget(rand_btn)
        pf.addRow("Seed:", seed_row)

        self.candidates_spin = QSpinBox()
        self.candidates_spin.setRange(1, 8)
        self.candidates_spin.setValue(1)
        self.candidates_spin.setToolTip("Generated sequentially to stay safely inside 16 GB VRAM.")
        pf.addRow("Candidates:", self.candidates_spin)

        self.steps_spin = QSpinBox()
        self.steps_spin.setRange(5, 100)
        self.steps_spin.setValue(30)
        self.steps_spin.setToolTip("Number of flow-matching diffusion sampling steps.")
        self.steps_spin.valueChanged.connect(self._mark_custom_if_manual)
        pf.addRow("Steps:", self.steps_spin)

        self.cfg_spin = QDoubleSpinBox()
        self.cfg_spin.setRange(1.0, 15.0)
        self.cfg_spin.setSingleStep(0.5)
        self.cfg_spin.setValue(5.0)
        self.cfg_spin.setToolTip("Classifier-free guidance scale (disabled for Turbo distilled variant).")
        self.cfg_spin.valueChanged.connect(self._mark_custom_if_manual)
        pf.addRow("Guidance Scale:", self.cfg_spin)

        self.octree_spin = QSpinBox()
        self.octree_spin.setRange(128, 512)
        self.octree_spin.setSingleStep(32)
        self.octree_spin.setValue(256)
        self.octree_spin.setToolTip("Marching-cubes SDF extraction grid resolution (higher = sharper detail & more VRAM).")
        self.octree_spin.valueChanged.connect(self._mark_custom_if_manual)
        pf.addRow("Octree Res:", self.octree_spin)

        self.low_vram_chk = QCheckBox("Low-VRAM CPU offload")
        self.low_vram_chk.setChecked(settings.low_vram_cpu_offload)
        self.low_vram_chk.setToolTip("Offloads inactive pipeline modules to RAM via accelerate.")
        pf.addRow(self.low_vram_chk)

        self.auto_unload_chk = QCheckBox("Auto-unload model after job")
        self.auto_unload_chk.setChecked(settings.auto_unload_ai_model)
        pf.addRow(self.auto_unload_chk)

        self.blender_target_combo = QComboBox()
        self.blender_target_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.blender_target_combo.setMinimumContentsLength(10)
        self.blender_target_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.blender_target_combo.addItem("Viewport Only", "viewport_only")
        self.blender_target_combo.addItem("Blender + Checkpoint", "current_blender")
        self.blender_target_combo.addItem("Live Blender + Checkpoint", "live_blender")
        pf.addRow("After Run:", self.blender_target_combo)
        v.addWidget(pgrp)

        # Upcoming Modes note (honest labeling)
        upcoming = QLabel("Studio, Overnight, and Precision autonomous refinement modes are upcoming (Phases 4 & 8).")
        upcoming.setObjectName("bannerUpcoming")
        upcoming.setWordWrap(True)
        v.addWidget(upcoming)

        # --- Actions & Live Telemetry ---
        act_row = QHBoxLayout()
        self.generate_btn = QPushButton("Generate 3D Geometry")
        self.generate_btn.setObjectName("primaryBtn")
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setObjectName("dangerBtn")
        self.cancel_btn.setEnabled(False)
        self.generate_btn.clicked.connect(self._on_generate)
        self.cancel_btn.clicked.connect(self.cancel_requested.emit)
        act_row.addWidget(self.generate_btn, 1)
        act_row.addWidget(self.cancel_btn)
        v.addLayout(act_row)

        self.state_lbl = QLabel("Idle")
        self.state_lbl.setWordWrap(True)
        self.state_lbl.setStyleSheet("font-weight: 600;")
        v.addWidget(self.state_lbl)

        self.gen_progress = QProgressBar()
        self.gen_progress.setRange(0, 100)
        self.gen_progress.setValue(0)
        v.addWidget(self.gen_progress)

        self.telemetry_lbl = QLabel("Elapsed: 0.0s  |  VRAM: —  |  Peak: —")
        self.telemetry_lbl.setObjectName("muted")
        v.addWidget(self.telemetry_lbl)

        # --- Generated Candidates ---
        cgrp = QGroupBox("Generated Candidates")
        cv = QVBoxLayout(cgrp)
        self.cand_list = QListWidget()
        self.cand_list.setMaximumHeight(130)
        self.cand_list.itemDoubleClicked.connect(lambda _i: self._emit_cand_path(self.preview_candidate_requested))
        cv.addWidget(self.cand_list)

        cb_row1 = QHBoxLayout()
        b_view = QPushButton("View")
        b_cmp = QPushButton("Compare")
        b_bl = QPushButton("→ Blender")
        b_clean = QPushButton("Clean Copy")
        b_view.clicked.connect(lambda: self._emit_cand_path(self.preview_candidate_requested))
        b_cmp.clicked.connect(lambda: self._emit_cand_path(self.compare_candidate_requested))
        b_bl.clicked.connect(lambda: self._emit_cand_path(self.import_candidate_blender_requested))
        b_clean.clicked.connect(self._on_clean_copy)
        for b in (b_view, b_cmp, b_bl, b_clean):
            b.setObjectName("cardBtn")
            cb_row1.addWidget(b)
        cv.addLayout(cb_row1)
        v.addWidget(cgrp)
        v.addStretch(1)

        scroll.setWidget(host)
        outer.addWidget(scroll)

        self._updating_preset = False
        self.refresh_models()

    # --- Public Refresh API ---
    def set_project(self, project: ProjectManager | None) -> None:
        self._project = project
        if project is not None:
            idx = self.category_combo.findData(project.metadata.asset_category)
            if idx >= 0:
                self.category_combo.setCurrentIndex(idx)
        self.refresh_view_routing()
        self.refresh_candidates()

    def refresh_models(self) -> None:
        prev = self.model_combo.currentData()
        svc = ModelManagerService(self.settings.resolve_models_dir())
        self._models = [m for m in svc.list_models() if m.installable_in_phase2]
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        for m in self._models:
            tag = " [Installed]" if m.installed else " [Not installed]"
            self.model_combo.addItem(f"{m.display_name}{tag}", m.model_id)
        if prev:
            idx = self.model_combo.findData(prev)
            if idx >= 0:
                self.model_combo.setCurrentIndex(idx)
        self.model_combo.blockSignals(False)
        self._on_model_changed()

    def selected_model(self) -> LocalModelEntry | None:
        mid = str(self.model_combo.currentData() or "")
        return next((m for m in self._models if m.model_id == mid), None)

    def refresh_view_routing(self) -> None:
        if self._project is None:
            self.routing_lbl.setText("Open a project and add reference images.")
            return
        entry = self.selected_model()
        if entry is None:
            self.routing_lbl.setText("No model selected.")
            return
        mode = str(self.input_mode_combo.currentData() or "multiview")
        used, retained, warnings = route_references_preview(
            self._project.metadata.references,
            entry,
            mode,  # type: ignore[arg-type]
        )
        u_txt = ", ".join(k.title() for k in used.keys()) if used else "None"
        r_txt = ", ".join(f"{r.source_slot}" for r in retained) if retained else "None"
        lines = [f"Used ({len(used)}): {u_txt}  |  Retained ({len(retained)}): {r_txt}"]
        lines.extend(f"⚠ {w}" for w in warnings)
        self.routing_lbl.setText("\n".join(lines))

    def refresh_candidates(self) -> None:
        self.cand_list.clear()
        self._candidates = []
        if self._project is None:
            return
        self._candidates = self._project.db.list_generations(limit=50)
        import json

        for rec in self._candidates:
            tag = Path(rec.raw_mesh_path).name
            try:
                views = json.loads(rec.views_used_json or "[]")
            except Exception:
                views = []
            try:
                params = json.loads(rec.params_json or "{}")
            except Exception:
                params = {}
            preset_lbl = str(params.get("quality_preset", "")).title()
            steps_lbl = params.get("num_inference_steps", "")
            view_lbl = f"{len(views)}v" if views else "?v"
            item = QListWidgetItem(
                f"{view_lbl} {preset_lbl} s{rec.seed}  |  {rec.vertex_count:,}v / {rec.triangle_count:,}t  |  "
                f"{rec.duration_seconds:.1f}s"
            )
            item.setToolTip(
                f"Model: {rec.model_id} ({rec.model_version})\n"
                f"Views Used: {', '.join(views) if views else '—'}\n"
                f"Preset: {preset_lbl} ({steps_lbl} steps, octree {params.get('octree_resolution', '')})\n"
                f"Load: {rec.load_seconds:.2f}s | Infer: {rec.inference_seconds:.2f}s | "
                f"Extract: {rec.mesh_extraction_seconds:.2f}s | Total: {rec.duration_seconds:.2f}s\n"
                f"Peak VRAM: {rec.peak_vram_mb:.0f} MiB\n"
                f"File: {tag}\n"
                f"Raw Mesh: {rec.raw_mesh_path}\n"
                f"Working Copy: {rec.working_mesh_path or 'None'}"
            )
            self.cand_list.addItem(item)

    def set_running(self, running: bool) -> None:
        self.generate_btn.setEnabled(not running)
        self.cancel_btn.setEnabled(running)

    def update_state(self, state: str, message: str) -> None:
        self.state_lbl.setText(f"{state.replace('_', ' ').title()}: {message}")
        if state == "completed":
            self.state_lbl.setStyleSheet(f"font-weight: 600; color: {ACCENT_EMERALD};")
        elif state == "failed":
            self.state_lbl.setStyleSheet(f"font-weight: 600; color: {ERR_CRIMSON};")
        elif state == "cancelled":
            self.state_lbl.setStyleSheet(f"font-weight: 600; color: {WARN_AMBER};")
        else:
            self.state_lbl.setStyleSheet(f"font-weight: 600; color: {ACCENT_TEAL};")

    def update_progress(
        self,
        step: int,
        total: int,
        indeterminate: bool,
        elapsed: float,
        vram_mb: float,
        peak_vram_mb: float,
    ) -> None:
        if indeterminate or total <= 0:
            self.gen_progress.setRange(0, 0)
        else:
            self.gen_progress.setRange(0, total)
            self.gen_progress.setValue(min(step, total))
        self.telemetry_lbl.setText(
            f"Elapsed: {elapsed:.1f}s  |  VRAM: {vram_mb:.0f} MiB  |  Peak: {peak_vram_mb:.0f} MiB"
        )

    def finish_progress(
        self,
        ok: bool,
        cancelled: bool = False,
        elapsed: float = 0.0,
        peak_vram_mb: float = 0.0,
    ) -> None:
        """Guarantee indeterminate progress bars reset cleanly when generation finishes/cancels/fails."""
        self.gen_progress.setRange(0, 100)
        self.gen_progress.setValue(100 if ok else 0)
        status_word = "Done" if ok else ("Cancelled" if cancelled else "Failed")
        peak_txt = f"{peak_vram_mb:.0f} MiB" if peak_vram_mb > 0 else "—"
        self.telemetry_lbl.setText(f"Total: {elapsed:.1f}s  |  Peak VRAM: {peak_txt}  |  {status_word}")

    # --- Internal Slots ---
    def _on_model_changed(self) -> None:
        entry = self.selected_model()
        if entry is None:
            self.model_status_lbl.setText("No Phase 2 model found.")
            return
        self.cfg_spin.setEnabled(entry.supports_guidance_scale)
        if entry.installed:
            self.model_status_lbl.setText(f"Installed ({entry.install_status.replace('_', ' ')}) — {entry.version}")
            self.model_status_lbl.setStyleSheet(f"color: {ACCENT_EMERALD}; font-size: 8pt;")
        else:
            self.model_status_lbl.setText(
                f"Not installed (~{entry.estimated_download_gb:.2f} GiB). Click 'Manage…' to install."
            )
            self.model_status_lbl.setStyleSheet(f"color: {WARN_AMBER}; font-size: 8pt;")
        self.refresh_view_routing()

    def _on_preset_changed(self) -> None:
        preset = self.preset_combo.currentData()
        if preset not in QUALITY_PRESETS:
            return
        cfg = QUALITY_PRESETS[preset]
        self._updating_preset = True
        try:
            self.steps_spin.setValue(int(cfg["num_inference_steps"]))
            self.cfg_spin.setValue(float(cfg["guidance_scale"]))
            self.octree_spin.setValue(int(cfg["octree_resolution"]))
        finally:
            self._updating_preset = False

    def _mark_custom_if_manual(self) -> None:
        if not self._updating_preset:
            idx = self.preset_combo.findData(GenerationQualityPreset.CUSTOM)
            if idx >= 0:
                self.preset_combo.blockSignals(True)
                self.preset_combo.setCurrentIndex(idx)
                self.preset_combo.blockSignals(False)

    def _on_preview_inputs(self) -> None:
        if self._project is None:
            QMessageBox.information(self, "No Project", "Create or open a project first.")
            return
        entry = self.selected_model()
        if entry is None:
            return
        tmp_dir = Path(tempfile.gettempdir()) / "forge3d_ref_preview"
        try:
            bundle = prepare_references_for_generation(
                project=self._project,
                model_entry=entry,
                input_mode=str(self.input_mode_combo.currentData()),  # type: ignore[arg-type]
                bg_mode=self.bg_mode_combo.currentData(),
                border_ratio=self.padding_spin.value(),
                output_dir=tmp_dir,
                target_size=512,
                require_front=False,
            )
            dlg = ProcessedReferencePreviewDialog(bundle, self)
            dlg.exec()
        except Exception as exc:
            QMessageBox.warning(self, "Reference Preview Error", str(exc))

    def _on_generate(self) -> None:
        if self._project is None:
            QMessageBox.information(self, "No Project", "Create or open a Forge3D project first.")
            return
        entry = self.selected_model()
        if entry is None:
            QMessageBox.warning(self, "No Model", "Select a model first.")
            return
        if not entry.installed:
            QMessageBox.information(
                self,
                "Model Not Installed",
                f"'{entry.display_name}' is not installed locally yet.\n"
                "Click 'Manage…' to review file sizes and install it.",
            )
            return

        preset = self.preset_combo.currentData()
        num_chunks = int(QUALITY_PRESETS.get(preset, {}).get("num_chunks", 10000))
        params = GenerationParams(
            backend_id=str(self.backend_combo.currentData() or "hy3dgen_local"),
            model_id=entry.model_id,
            asset_category=self.category_combo.currentData(),
            input_mode=str(self.input_mode_combo.currentData()),  # type: ignore[arg-type]
            quality_preset=preset,
            seed=self.seed_spin.value(),
            candidate_count=self.candidates_spin.value(),
            num_inference_steps=self.steps_spin.value(),
            guidance_scale=self.cfg_spin.value(),
            octree_resolution=self.octree_spin.value(),
            num_chunks=num_chunks,
            background_mode=self.bg_mode_combo.currentData(),
            border_ratio=self.padding_spin.value(),
            low_vram_offload=self.low_vram_chk.isChecked(),
            auto_unload_model=self.auto_unload_chk.isChecked(),
            blender_target=str(self.blender_target_combo.currentData()),  # type: ignore[arg-type]
        )
        self.generate_requested.emit(params)

    def _selected_candidate(self) -> GenerationRecord | None:
        row = self.cand_list.currentRow()
        if 0 <= row < len(self._candidates):
            return self._candidates[row]
        return None

    def _emit_cand_path(self, sig) -> None:
        rec = self._selected_candidate()
        if rec and rec.raw_mesh_path:
            sig.emit(rec.raw_mesh_path)

    def _on_clean_copy(self) -> None:
        rec = self._selected_candidate()
        if rec:
            self.clean_copy_requested.emit(rec)
