"""Primary Forge3D desktop MainWindow orchestrating UI, Blender bridge, jobs, and telemetry."""

from __future__ import annotations

import base64
import logging
import os
import traceback
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import Qt, QByteArray, QObject, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from forge3d import __app_name__, __version__
from forge3d.blender.bridge import BlenderBridge, POTION_STEP_NAMES, ProgressiveJobWorker
from forge3d.blender.detector import detect_blender_installations
from forge3d.config.logging_setup import get_ui_log_handler
from forge3d.config.settings import AppSettings
from forge3d.core.models import (
    AssetCategory,
    BlenderMode,
    CheckpointRecord,
    ExportRecord,
    GenerationRecord,
    HardwareSnapshot,
    MeshStats,
    ProcessingMode,
)
from forge3d.diagnostics.watchdog import GuiResponsivenessWatchdog
from forge3d.generation.backends.hy3dgen_backend import Hunyuan3DLocalBackend
from forge3d.generation.job_runner import GenerationJobWorker
from forge3d.generation.schemas import CandidateResult, GenerationJobResult, GenerationParams
from forge3d.generation.validator import create_optional_cleaned_copy
from forge3d.hardware.gpu_manager import GpuResourceManager
from forge3d.hardware.monitor import HardwareMonitor
from forge3d.inspection.job_runner import InspectionJobWorker
from forge3d.inspection.schemas import AssetRegion, InspectionFinding, InspectionReport
from forge3d.inspection.storage import save_inspection_report
from forge3d.models.manager import ModelManagerService
from forge3d.project.exporter import resolve_safe_export_path
from forge3d.project.manager import ProjectManager
from forge3d.project.recovery import apply_project_recovery, scan_project_for_recovery
from forge3d.refinement.blender_sync import RefinedBlenderSyncManager
from forge3d.refinement.schemas import ApprovalMode
from forge3d.refinement.session import (
    InteractiveRefinementSession,
    InteractiveSessionConfig,
    ProposalViewItem,
    RepairPreviewResult,
    SessionProgressSnapshot,
)
from forge3d.refinement.session_worker import RefinementSessionWorker
from forge3d.refinement.worker_pool import ManagedRenderWorker
from forge3d.ui.async_tasks import BackgroundTaskWorker
from forge3d.ui.reconstruction_worker import ReconstructionWorker
from forge3d.ui.refinement_worker import RefinementWorker
from forge3d.ui.sculpt_worker import SculptAgentWorker
from forge3d.ui.pages.asset_library_page import AssetLibraryPage
from forge3d.ui.pages.blender_page import BlenderPage
from forge3d.ui.pages.diagnostics_page import DiagnosticsPage
from forge3d.ui.pages.model_manager_page import ModelManagerPage
from forge3d.ui.pages.queue_page import QueuePage
from forge3d.ui.pages.settings_page import SettingsPage
from forge3d.ui.widgets.approval_dialog import (
    ProtectedRegionDialog,
    RepairApprovalDialog,
    SyncConflictDialog,
)
from forge3d.ui.widgets.bottom_panel import BottomPanel
from forge3d.ui.widgets.control_bar import ControlBar
from forge3d.ui.widgets.left_panel import LeftPanel
from forge3d.ui.widgets.regional_dialog import RegionalInspectionDialog
from forge3d.ui.widgets.right_panel import RightPanel
from forge3d.ui.widgets.studio_preview_dialog import BlenderStudioPreviewDialog
from forge3d.ui.widgets.viewport_panel import ViewportPanel
from forge3d.vision.backends.external_openai_backend import ExternalOpenAIVisionBackend
from forge3d.vision.backends.llamacpp_backend import LlamaCppVisionBackend
from forge3d.vision.backends.transformers_backend import TransformersVisionBackend
from forge3d.vision.inspector import VisionInspector

logger = logging.getLogger(__name__)


def _blender_aabb_to_gltf(bmin: list[float], bmax: list[float]) -> tuple[list[float], list[float]]:
    """Convert Blender Z-up AABB to glTF Y-up AABB for viewport overlay rendering."""
    x0, y0, z0 = float(bmin[0]), float(bmin[1]), float(bmin[2])
    x1, y1, z1 = float(bmax[0]), float(bmax[1]), float(bmax[2])
    return [min(x0, x1), min(z0, z1), min(-y1, -y0)], [max(x0, x1), max(z0, z1), max(-y1, -y0)]


def _gltf_aabb_to_blender(bmin: list[float], bmax: list[float]) -> tuple[list[float], list[float]]:
    """Convert glTF Y-up AABB from viewport/finding into Blender Z-up AABB."""
    x0, y0, z0 = float(bmin[0]), float(bmin[1]), float(bmin[2])
    x1, y1, z1 = float(bmax[0]), float(bmax[1]), float(bmax[2])
    return [min(x0, x1), min(-z1, -z0), min(y0, y1)], [max(x0, x1), max(-z1, -z0), max(y0, y1)]


class _QtLogRelay(QObject):
    """Marshals background-thread log entries onto the Qt main thread."""

    log_emitted = Signal(str, str, str)


class NewProjectDialog(QDialog):
    def __init__(self, default_parent_dir: str, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("New Forge3D Project")
        self.resize(480, 210)
        form = QFormLayout(self)

        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("e.g., Medieval_Potion_Bottle")

        dir_row = QHBoxLayout()
        self.dir_edit = QLineEdit(default_parent_dir)
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        dir_row.addWidget(self.dir_edit, 1)
        dir_row.addWidget(browse)

        self.category_combo = QComboBox()
        for c in AssetCategory:
            self.category_combo.addItem(c.value.title(), c)
        self.category_combo.setCurrentIndex(3)  # prop

        self.mode_combo = QComboBox()
        for m in ProcessingMode:
            self.mode_combo.addItem(m.value.title(), m)

        self.desc_edit = QLineEdit()
        self.desc_edit.setPlaceholderText("Optional asset description…")

        form.addRow("Project Name:", self.name_edit)
        form.addRow("Parent Folder:", dir_row)
        form.addRow("Asset Pipeline:", self.category_combo)
        form.addRow("Processing Mode:", self.mode_combo)
        form.addRow("Description:", self.desc_edit)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self._validate)
        btns.rejected.connect(self.reject)
        form.addRow(btns)

    def _browse(self) -> None:
        p = QFileDialog.getExistingDirectory(self, "Select Projects Folder", self.dir_edit.text())
        if p:
            self.dir_edit.setText(p)

    def _validate(self) -> None:
        if not self.name_edit.text().strip():
            QMessageBox.warning(self, "Missing Name", "Please enter a project name.")
            return
        if not self.dir_edit.text().strip():
            QMessageBox.warning(self, "Missing Folder", "Please select a parent folder.")
            return
        self.accept()


class MainWindow(QMainWindow):
    """Forge3D Studio main desktop window."""

    def __init__(self, settings: AppSettings | None = None, start_monitor: bool = True) -> None:
        super().__init__()
        self.settings = settings or AppSettings.load()
        self.bridge = BlenderBridge()
        self.ai_backend = Hunyuan3DLocalBackend(self.settings.resolve_ai_worker_python())
        if self.settings.vision_backend_type == "transformers_vision_local":
            self.vision_backend = TransformersVisionBackend(self.settings.resolve_vision_worker_python())
        elif self.settings.vision_backend_type == "external_openai_local":
            self.vision_backend = ExternalOpenAIVisionBackend(
                endpoint=self.settings.external_vision_endpoint,
                model_name=self.settings.external_vision_model,
            )
        else:
            self.vision_backend = LlamaCppVisionBackend(
                server_executable=self.settings.resolve_llama_server_path(),
                endpoint_url=self.settings.llama_server_url,
                api_key=self.settings.llama_server_api_key,
            )
        self.vision_inspector = VisionInspector(self.vision_backend)
        self.gpu_manager = GpuResourceManager(
            reserve_mb=float(self.settings.gpu_vram_reserve_mb),
            budget_mb=float(self.settings.gpu_vram_budget_mb),
        )
        self.gpu_manager.register_unload_hook("generation", self.ai_backend.unload_model)
        self.gpu_manager.register_unload_hook("vision", self.vision_backend.unload_model)
        self.project: ProjectManager | None = None
        self._worker: ProgressiveJobWorker | None = None
        self._gen_worker: GenerationJobWorker | None = None
        self._insp_worker: InspectionJobWorker | None = None
        self._sculpt_worker: SculptAgentWorker | None = None
        self._refine_worker: RefinementSessionWorker | None = None
        self._refine_run_worker: RefinementWorker | None = None
        self._recon_worker: ReconstructionWorker | None = None
        self._bg_tasks: list[BackgroundTaskWorker] = []
        self.auto_apply_recovery: bool = False
        self._expand_saved_sizes: tuple[list[int], list[int]] | None = None

        self.setWindowTitle(f"{__app_name__} v{__version__} — Local 3D Asset Studio")
        self.resize(1480, 900)
        self.setMinimumSize(1024, 680)

        # Auto-detect Blender on first run
        if not self.settings.blender_executable:
            installs = detect_blender_installations()
            if installs:
                self.settings.blender_executable = installs[0].executable

        # Milestone 4D resource-managed render worker, interactive refine session & Blender sync
        self.render_worker = ManagedRenderWorker(
            blender_executable=self.settings.blender_executable,
            max_rss_mb=float(self.settings.render_worker_max_rss_mb),
            max_jobs=int(self.settings.render_worker_max_jobs),
            idle_timeout_s=float(self.settings.render_worker_idle_timeout_s),
        )
        self.refine_session = InteractiveRefinementSession(
            blender_executable=self.settings.blender_executable,
            render_worker=self.render_worker,
            approval_mode=ApprovalMode(self.settings.refinement_default_approval_mode),
        )
        self.blender_sync = RefinedBlenderSyncManager()

        # GUI responsiveness watchdog (detects >= 2.0s stalls & dumps thread stacks)
        self.watchdog = GuiResponsivenessWatchdog(interval_ms=100, freeze_threshold_s=2.0, parent=self)
        self.watchdog.start()

        self._build_menus()
        self._build_shell()
        self._connect_signals()

        # Thread-safe log relay
        self._log_relay = _QtLogRelay(self)
        self._log_relay.log_emitted.connect(self.bottom_panel.append_log)
        self._log_cb = lambda ts, lvl, msg: self._log_relay.log_emitted.emit(ts, lvl, msg)
        get_ui_log_handler().subscribe(self._log_cb)

        # Hardware & VRAM monitor
        self._hw_monitor: HardwareMonitor | None = None
        if start_monitor:
            self._hw_monitor = HardwareMonitor(interval_ms=1500, parent=self)
            self._hw_monitor.snapshot_ready.connect(self._on_hardware_snapshot)
            self._hw_monitor.start()

        self._restore_layout()
        self.statusBar().showMessage("Ready — Create or open a project to begin.")
        logger.info("Forge3D v%s initialized.", __version__)

    def _build_menus(self) -> None:
        mb = self.menuBar()

        file_m = mb.addMenu("&File")
        self._add_action(file_m, "New Project…", self.new_project, "Ctrl+N")
        self._add_action(file_m, "Open Project…", self.open_project, "Ctrl+O")
        self._add_action(file_m, "Save Project", self.save_project, "Ctrl+S")
        self._add_action(file_m, "Recover Interrupted Jobs && Candidates…", self.recover_current_project)
        file_m.addSeparator()
        self._add_action(file_m, "Import GLB / OBJ / STL…", self.import_model_dialog)
        self._add_action(file_m, "Export GLB…", self.export_glb)
        self._add_action(file_m, "Export BLEND…", self.export_blend)
        file_m.addSeparator()
        self._add_action(file_m, "Exit", self.close, "Ctrl+Q")

        bl_m = mb.addMenu("&Blender")
        self._add_action(bl_m, "Launch Live GUI Mode", lambda: self.launch_blender(BlenderMode.LIVE))
        self._add_action(bl_m, "Launch Background Mode", lambda: self.launch_blender(BlenderMode.BACKGROUND))
        self._add_action(bl_m, "Switch Mode (Checkpoint & Relaunch)", self.switch_blender_mode)
        self._add_action(bl_m, "Sync Manual Edits → Viewport", self.sync_manual_edits)
        bl_m.addSeparator()
        self._add_action(bl_m, "Disconnect Blender", self.disconnect_blender)

        view_m = mb.addMenu("&View")
        self._add_action(view_m, "Toggle Left Panel", lambda: self.left_panel.setVisible(not self.left_panel.isVisible()))
        self._add_action(view_m, "Toggle Right Panel", lambda: self.right_panel.setVisible(not self.right_panel.isVisible()))
        self._add_action(view_m, "Toggle Bottom Panel", lambda: self.bottom_panel.setVisible(not self.bottom_panel.isVisible()))
        self._add_action(
            view_m,
            "Expand Viewport (Distraction-Free)",
            lambda: self.viewport_panel.expand_btn.setChecked(not self.viewport_panel.expand_btn.isChecked()),
            "F11",
        )
        view_m.addSeparator()
        self._add_action(view_m, "Reset Layout", self.reset_layout)

    def _add_action(self, menu, text: str, slot, shortcut: str | None = None) -> QAction:
        act = QAction(text, self)
        if shortcut:
            act.setShortcut(shortcut)
        act.triggered.connect(slot)
        menu.addAction(act)
        return act

    def _build_shell(self) -> None:
        central = QWidget()
        central.setObjectName("rootWidget")
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Always-accessible Control Bar
        self.control_bar = ControlBar()
        outer.addWidget(self.control_bar)

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)

        # Left Navigation Rail
        nav = QFrame()
        nav.setObjectName("navRail")
        nav.setFixedWidth(164)
        nav_l = QVBoxLayout(nav)
        nav_l.setContentsMargins(0, 8, 0, 8)
        nav_l.setSpacing(2)

        brand = QLabel("  FORGE3D")
        brand.setStyleSheet("font-size: 10.5pt; font-weight: 700; letter-spacing: 1.5px; color: #2D9C8F; padding: 4px 10px 8px 10px;")
        nav_l.addWidget(brand)

        new_btn = QPushButton("+ New Project")
        new_btn.setObjectName("primaryBtn")
        new_btn.setStyleSheet("margin: 0 10px 8px 10px;")
        new_btn.clicked.connect(self.new_project)
        nav_l.addWidget(new_btn)

        self._nav_group = QButtonGroup(self)
        self._nav_buttons: dict[str, QPushButton] = {}
        nav_items = [
            ("workspace", "Workspace"),
            ("refine", "Refine Studio"),
            ("library", "Asset Library"),
            ("queue", "Generation Queue"),
            ("models", "Model Manager"),
            ("blender", "Blender Connection"),
            ("settings", "Settings"),
            ("diagnostics", "Diagnostics"),
        ]
        for key, label in nav_items:
            b = QPushButton(label)
            b.setObjectName("navBtn")
            b.setCheckable(True)
            b.clicked.connect(lambda _c=False, k=key: self.navigate_to(k))
            self._nav_group.addButton(b)
            self._nav_buttons[key] = b
            nav_l.addWidget(b)
        nav_l.addStretch(1)
        ver_lbl = QLabel(f"  Phase 4D  •  v{__version__}")
        ver_lbl.setObjectName("muted")
        ver_lbl.setStyleSheet("padding: 6px 10px;")
        nav_l.addWidget(ver_lbl)
        body.addWidget(nav)

        # Stacked content area
        self.stack = QStackedWidget()
        self.page_indices: dict[str, int] = {}

        # 0: Workspace page (Left | Center | Right over Bottom)
        workspace = QWidget()
        ws_l = QVBoxLayout(workspace)
        ws_l.setContentsMargins(6, 6, 6, 6)
        ws_l.setSpacing(4)

        self.v_splitter = QSplitter(Qt.Orientation.Vertical)
        self.h_splitter = QSplitter(Qt.Orientation.Horizontal)

        self.left_panel = LeftPanel()
        self.viewport_panel = ViewportPanel()
        self.right_panel = RightPanel(settings=self.settings)

        self.h_splitter.addWidget(self.left_panel)
        self.h_splitter.addWidget(self.viewport_panel)
        self.h_splitter.addWidget(self.right_panel)
        self.h_splitter.setSizes([240, 720, 360])
        self.h_splitter.setStretchFactor(0, 0)
        self.h_splitter.setStretchFactor(1, 1)
        self.h_splitter.setStretchFactor(2, 0)

        self.bottom_panel = BottomPanel(vram_budget_mb=self.settings.gpu_vram_budget_mb)
        self.v_splitter.addWidget(self.h_splitter)
        self.v_splitter.addWidget(self.bottom_panel)
        self.v_splitter.setSizes([600, 195])
        self.v_splitter.setStretchFactor(0, 1)
        self.v_splitter.setStretchFactor(1, 0)

        ws_l.addWidget(self.v_splitter)
        self.page_indices["workspace"] = self.stack.addWidget(workspace)

        # Secondary pages
        self.library_page = AssetLibraryPage(self.settings)
        self.queue_page = QueuePage()
        self.model_manager_page = ModelManagerPage(self.settings, backend=self.ai_backend)
        self.blender_page = BlenderPage(self.settings, self.bridge.registry)
        self.settings_page = SettingsPage(self.settings)
        self.diagnostics_page = DiagnosticsPage(watchdog=self.watchdog)

        self.page_indices["library"] = self.stack.addWidget(self.library_page)
        self.page_indices["queue"] = self.stack.addWidget(self.queue_page)
        self.page_indices["models"] = self.stack.addWidget(self.model_manager_page)
        self.page_indices["blender"] = self.stack.addWidget(self.blender_page)
        self.page_indices["settings"] = self.stack.addWidget(self.settings_page)
        self.page_indices["diagnostics"] = self.stack.addWidget(self.diagnostics_page)

        body.addWidget(self.stack, 1)
        outer.addLayout(body, 1)

        self._nav_buttons["workspace"].setChecked(True)
        self.stack.setCurrentIndex(0)

    def _connect_signals(self) -> None:
        cb = self.control_bar
        cb.pause_clicked.connect(self.pause_job)
        cb.resume_clicked.connect(self.resume_job)
        cb.stop_clicked.connect(self.stop_job)
        cb.emergency_stop_clicked.connect(self.emergency_stop)
        cb.save_checkpoint_clicked.connect(self.save_manual_checkpoint)
        cb.restore_checkpoint_clicked.connect(self.restore_selected_or_latest_checkpoint)
        cb.switch_mode_clicked.connect(self.switch_blender_mode)
        cb.export_glb_clicked.connect(self.export_glb)
        cb.export_blend_clicked.connect(self.export_blend)

        self.left_panel.references_changed.connect(self.viewport_panel.refresh_references)
        self.left_panel.references_changed.connect(self.right_panel.generation_panel.refresh_view_routing)
        self.left_panel.asset_activated.connect(self._load_asset_path)

        gp = self.right_panel.generation_panel
        gp.generate_requested.connect(self.start_ai_generation)
        gp.cancel_requested.connect(self.stop_job)
        gp.manage_models_requested.connect(lambda: self.navigate_to("models"))
        gp.preview_candidate_requested.connect(self._load_asset_path)
        gp.compare_candidate_requested.connect(self._compare_candidate_in_viewport)
        gp.import_candidate_blender_requested.connect(self._import_candidate_into_blender)
        gp.clean_copy_requested.connect(self._create_cleaned_candidate_copy)

        self.model_manager_page.models_updated.connect(gp.refresh_models)
        self.model_manager_page.load_model_requested.connect(self._load_ai_model)
        self.model_manager_page.unload_model_requested.connect(self._unload_ai_model)

        self.viewport_panel.import_model_clicked.connect(self.import_model_dialog)
        self.viewport_panel.studio_preview_requested.connect(self.open_blender_studio_preview)
        self.viewport_panel.toggle_original_requested.connect(self._on_toggle_original_view)
        self.viewport_panel.expand_viewport_toggled.connect(self._on_expand_viewport)
        self.viewport_panel.viewport.model_loaded.connect(self.right_panel.update_mesh_stats)

        rp = self.right_panel
        rp.launch_live_clicked.connect(lambda: self.launch_blender(BlenderMode.LIVE))
        rp.launch_bg_clicked.connect(lambda: self.launch_blender(BlenderMode.BACKGROUND))
        rp.run_potion_demo_clicked.connect(self.run_potion_bottle_demo)
        rp.run_geometry_op_clicked.connect(self.run_quick_geometry_op)
        rp.sync_manual_edits_clicked.connect(self.sync_manual_edits)
        rp.inspect_blender_clicked.connect(self.run_blender_inspection)
        rp.instructions_saved.connect(lambda _t: self.statusBar().showMessage("Instructions saved to project.", 3000))
        ip = rp.inspection_panel
        ip.inspect_requested.connect(self.start_inspection)
        ip.cancel_inspection_requested.connect(self.cancel_inspection)
        ip.sculpt_agent_requested.connect(self.start_sculpt_agent)
        ip.regional_inspection_requested.connect(self.open_regional_inspection_dialog)
        fp = rp.run_refine_panel
        fp.refine_requested.connect(self.start_refinement)
        fp.pause_requested.connect(self._refine_pause)
        fp.resume_requested.connect(self._refine_resume)
        fp.stop_requested.connect(self._refine_stop)
        fp.estop_requested.connect(self._refine_estop)
        fp.restore_checkpoint_requested.connect(self.restore_refinement_checkpoint)
        rcp = rp.recon_panel
        rcp.reconstruct_requested.connect(self.start_reconstruction)
        rcp.cancel_requested.connect(self._recon_cancel)
        rcp.plan_candidates_requested.connect(self._plan_reconstruction_candidates)
        ip.focus_finding_requested.connect(self._on_focus_finding)

        rf = rp.refine_panel
        rf.inspect_requested.connect(self.start_refine_inspect)
        rf.approval_mode_changed.connect(self._on_refine_approval_mode_changed)
        rf.proposal_selected.connect(self._on_refine_proposal_selected)
        rf.preview_requested.connect(self.request_refine_preview)
        rf.accept_preview_requested.connect(self.accept_refine_preview)
        rf.reject_preview_requested.connect(self.reject_refine_preview)
        rf.retry_preview_requested.connect(self.retry_refine_preview)
        rf.compare_preview_mode_requested.connect(self._on_compare_preview_mode)
        rf.dismiss_finding_requested.connect(lambda ck: self._on_mark_refine_status(ck, "dismissed"))
        rf.mark_intentional_requested.connect(lambda ck: self._on_mark_refine_status(ck, "intentional"))
        rf.protect_region_requested.connect(self.open_protected_regions_dialog)
        rf.run_session_requested.connect(self.start_refine_session)
        rf.pause_session_requested.connect(self.pause_job)
        rf.resume_session_requested.connect(self.resume_job)
        rf.stop_session_requested.connect(self.stop_job)
        rf.recycle_worker_requested.connect(self.recycle_render_worker_now)
        rf.open_live_blender_requested.connect(self.open_refined_in_live_blender)
        rf.sync_blender_requested.connect(self.sync_refined_to_blender)
        rf.switch_blender_mode_requested.connect(self.switch_blender_mode)
        rf.pull_blender_edits_requested.connect(self.pull_blender_refined_edits)

        bp = self.bottom_panel
        bp.restore_checkpoint_requested.connect(self.restore_checkpoint)
        bp.compare_checkpoint_requested.connect(lambda chk: self.viewport_panel.set_compare_checkpoint(chk.preview_glb_path))
        bp.open_chk_live_requested.connect(self.open_checkpoint_in_live_blender)
        rt = bp.refine_timeline
        rt.restore_entry_requested.connect(self.restore_refine_checkpoint)
        rt.return_original_requested.connect(self.return_refine_to_original)
        rt.compare_entries_requested.connect(self.compare_refine_checkpoints)
        rt.save_version_requested.connect(self.save_refine_version_copy)

        self.library_page.load_in_viewport_requested.connect(self._preview_and_go_workspace)
        self.library_page.import_copy_requested.connect(self._import_copy_from_library)

        blp = self.blender_page
        blp.launch_live_requested.connect(lambda exe: self.launch_blender(BlenderMode.LIVE, exe))
        blp.launch_bg_requested.connect(lambda exe: self.launch_blender(BlenderMode.BACKGROUND, exe))
        blp.disconnect_requested.connect(self.disconnect_blender)
        blp.ping_requested.connect(self.ping_blender)
        blp.blender_path_changed.connect(self._on_blender_path_changed)

        self.settings_page.settings_saved.connect(self._on_settings_saved)
        self.diagnostics_page.blender_selftest_requested.connect(self.run_blender_selftest)

    def navigate_to(self, key: str) -> None:
        if key == "refine":
            self.stack.setCurrentIndex(self.page_indices["workspace"])
            self.right_panel.tabs.setCurrentWidget(self.right_panel.refine_panel)
            self.bottom_panel.tabs.setCurrentWidget(self.bottom_panel.refine_timeline)
            self._nav_buttons["refine"].setChecked(True)
            return
        if key not in self.page_indices:
            return
        self.stack.setCurrentIndex(self.page_indices[key])
        if key in self._nav_buttons:
            self._nav_buttons[key].setChecked(True)
        if key == "library":
            self.library_page.refresh()
        elif key == "queue":
            self.queue_page.refresh_jobs()
        elif key == "models":
            self.model_manager_page.refresh()
        elif key == "diagnostics":
            self.diagnostics_page.refresh()

    # --- Project Lifecycle ---
    def new_project(self) -> None:
        dlg = NewProjectDialog(str(self.settings.resolve_projects_dir()), self)
        if not dlg.exec():
            return
        try:
            proj = ProjectManager.create(
                parent_dir=Path(dlg.dir_edit.text().strip()),
                name=dlg.name_edit.text().strip(),
                asset_category=dlg.category_combo.currentData(),
                processing_mode=dlg.mode_combo.currentData(),
                description=dlg.desc_edit.text().strip(),
            )
            self._set_active_project(proj)
        except Exception as exc:
            self._show_error("Could Not Create Project", exc)

    def open_project(self) -> None:
        start = str(self.settings.resolve_projects_dir()) if Path(self.settings.resolve_projects_dir()).exists() else ""
        folder = QFileDialog.getExistingDirectory(self, "Open Forge3D Project Folder", start)
        if not folder:
            return
        try:
            proj = ProjectManager.open(Path(folder))
            self._set_active_project(proj)
        except Exception as exc:
            self._show_error("Could Not Open Project", exc)

    def save_project(self) -> None:
        if self.project is None:
            QMessageBox.information(self, "No Project Open", "Create or open a project first.")
            return
        try:
            self.project.save()
            self.statusBar().showMessage(f"Saved project '{self.project.metadata.name}'.", 3000)
        except Exception as exc:
            self._show_error("Save Failed", exc)

    def _run_bg_task(
        self,
        task_name: str,
        fn: Callable[[], Any],
        on_success: Callable[[Any], None] | None = None,
        on_error: Callable[[str, str], None] | None = None,
        busy_message: str = "",
    ) -> BackgroundTaskWorker:
        """Execute blocking IPC or heavy CPU work on a named QThread without stalling the GUI."""
        if busy_message:
            self.statusBar().showMessage(busy_message)
        worker = BackgroundTaskWorker(task_name, fn, parent=self)
        self._bg_tasks.append(worker)

        def _cleanup() -> None:
            if worker in self._bg_tasks:
                self._bg_tasks.remove(worker)
            worker.deleteLater()

        if on_success is not None:
            worker.task_succeeded.connect(on_success)
        if on_error is not None:
            worker.task_failed.connect(on_error)
        else:
            worker.task_failed.connect(
                lambda msg, tb, name=task_name: self._show_error(f"{name.replace('_', ' ').title()} Failed", RuntimeError(msg), tb)
            )
        worker.finished.connect(_cleanup)
        worker.start()
        return worker

    def _load_viewport_async(self, path: str | Path, frame_camera: bool = False) -> None:
        self.viewport_panel.viewport.load_model_async(
            path,
            frame_camera=frame_camera,
            on_error=lambda err: logger.warning("Async viewport load failed for %s: %s", path, err),
        )

    def recover_current_project(self) -> None:
        if self.project is None:
            QMessageBox.information(self, "No Project Open", "Open a project first to run recovery.")
            return
        proj = self.project
        report = scan_project_for_recovery(proj)
        if not report.has_recoverable_items:
            QMessageBox.information(self, "Project Healthy", "No interrupted jobs or unregistered candidates found.")
            return
        res = apply_project_recovery(proj, report)
        self._refresh_project_tables()
        if proj.metadata.active_model_rel_path:
            active_path = proj.root_dir / proj.metadata.active_model_rel_path
            if active_path.exists():
                self._load_viewport_async(active_path, frame_camera=True)
        QMessageBox.information(
            self,
            "Recovery Complete",
            f"Recovered {len(res['recovered_candidates'])} candidate(s) and reconciled "
            f"{len(res['updated_jobs'])} interrupted job(s).",
        )

    def _set_active_project(self, proj: ProjectManager) -> None:
        if self.project is not None:
            self.project.close()
        self.project = proj
        self.settings.add_recent_project(str(proj.root_dir))
        self.settings.save()
        self.control_bar.set_project_name(proj.metadata.name)
        self.left_panel.set_project(proj)
        self.viewport_panel.set_project(proj)
        self.right_panel.set_project(proj)
        self.library_page.set_project(proj)
        self.queue_page.set_project(proj)

        # Check for interrupted jobs or orphaned raw candidates on open/restart
        try:
            rep = scan_project_for_recovery(proj)
            if rep.has_recoverable_items:
                should_recover = self.auto_apply_recovery
                if not should_recover and os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen":
                    ans = QMessageBox.question(
                        self,
                        "Recover Interrupted Work?",
                        f"Forge3D detected recoverable state in '{proj.metadata.name}':\n\n"
                        f"{rep.summary_text()}\n\n"
                        "Recover and register completed candidate files now? (No files will be deleted.)",
                        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                        QMessageBox.StandardButton.Yes,
                    )
                    should_recover = ans == QMessageBox.StandardButton.Yes
                if should_recover:
                    apply_project_recovery(proj, rep)
                    self.statusBar().showMessage(f"Recovered project state: {rep.summary_text()}", 6000)
        except Exception as exc:
            logger.warning("Project recovery scan failed: %s", exc)

        self._refresh_project_tables()

        if proj.metadata.active_model_rel_path:
            active_path = proj.root_dir / proj.metadata.active_model_rel_path
            if active_path.exists() and active_path.suffix.lower() in {".glb", ".gltf", ".obj", ".stl"}:
                self._init_refine_session_for(active_path)
                target_load = self.refine_session.active_mesh_path or active_path
                self._load_viewport_async(target_load, frame_camera=True)
        self.navigate_to("workspace")
        self.statusBar().showMessage(f"Active project: {proj.root_dir}", 4000)

    def _init_refine_session_for(self, mesh_path: Path) -> None:
        if self.project is None:
            return
        try:
            self.refine_session.blender_executable = self.settings.blender_executable
            self.render_worker.configure(blender_executable=self.settings.blender_executable)
            self.refine_session.initialize_for_mesh(self.project, mesh_path)
            self._refresh_refine_ui()
        except Exception as exc:
            logger.warning("Could not initialize refine session for %s: %s", mesh_path, exc)

    def _refresh_refine_ui(self) -> None:
        rf = self.right_panel.refine_panel
        rf.set_approval_mode(self.refine_session.approval_mode)
        rf.set_proposals(self.refine_session.proposals)
        rf.set_preview(self.refine_session.active_preview)
        rf.update_worker_telemetry(self.render_worker.telemetry())
        is_orig = bool(
            self.refine_session.active_mesh_path
            and self.refine_session.original_mesh_path
            and self.refine_session.active_mesh_path.resolve() == self.refine_session.original_mesh_path.resolve()
        )
        if self.refine_session.active_preview is not None:
            rf.set_asset_badge("Preview (Isolated)", "#D29922")
        elif is_orig:
            rf.set_asset_badge("Original (Baseline)", "#5DA9E9")
        elif self.refine_session.active_mesh_path is not None:
            rf.set_asset_badge("Refined Checkpoint", "#34A87E")
        else:
            rf.set_asset_badge("No Asset", "#8A94A0")
        self.bottom_panel.refine_timeline.set_timeline(
            self.refine_session.timeline,
            active_id=self.refine_session.active_checkpoint_id,
            rejections=self.refine_session.rejections,
        )
        prot_boxes = [
            _blender_aabb_to_gltf(r.bounds_3d_blender[0], r.bounds_3d_blender[1])
            for r in self.refine_session.protected_regions
            if len(r.bounds_3d_blender) == 2
        ]
        defect_boxes = [
            (p.bounds_3d_gltf[0], p.bounds_3d_gltf[1])
            for p in self.refine_session.proposals
            if p.bounds_3d_gltf and len(p.bounds_3d_gltf) == 2 and p.user_status == "open"
        ]
        self.viewport_panel.viewport.set_region_overlays(
            protected_boxes=prot_boxes,
            defect_boxes=defect_boxes,
        )

    # --- Milestone 4D Interactive Refine Workspace Handlers ---
    def _on_expand_viewport(self, expanded: bool) -> None:
        if expanded:
            self._expand_saved_sizes = (self.h_splitter.sizes(), self.v_splitter.sizes())
            self.left_panel.setVisible(False)
            self.right_panel.setVisible(False)
            self.bottom_panel.setVisible(False)
            self.viewport_panel.expand_btn.setText("Restore")
        else:
            self.left_panel.setVisible(True)
            self.right_panel.setVisible(True)
            self.bottom_panel.setVisible(True)
            if self._expand_saved_sizes is not None:
                self.h_splitter.setSizes(self._expand_saved_sizes[0])
                self.v_splitter.setSizes(self._expand_saved_sizes[1])
            self.viewport_panel.expand_btn.setText("Expand")

    def _on_toggle_original_view(self, show_original: bool) -> None:
        if show_original and self.refine_session.original_mesh_path and self.refine_session.original_mesh_path.exists():
            self._load_viewport_async(self.refine_session.original_mesh_path, frame_camera=False)
            self.right_panel.refine_panel.set_asset_badge("Viewing Original", "#5DA9E9")
        elif self.refine_session.active_mesh_path and self.refine_session.active_mesh_path.exists():
            self._load_viewport_async(self.refine_session.active_mesh_path, frame_camera=False)
            self._refresh_refine_ui()

    def start_refine_inspect(self, skip_renders: bool = False) -> None:
        if self.project is None:
            QMessageBox.information(self, "No Project Open", "Create or open a project first.")
            return
        mesh = self.refine_session.active_mesh_path or self._current_active_mesh_path()
        if mesh is None:
            QMessageBox.information(self, "No Model Loaded", "Load or import a 3D model first.")
            return
        if self.refine_session.active_mesh_path is None:
            self._init_refine_session_for(mesh)
        if self._refine_worker and self._refine_worker.isRunning():
            QMessageBox.information(self, "Refine Busy", "A refinement task is already running.")
            return
        self.right_panel.refine_panel.set_running(True)
        self._refine_worker = RefinementSessionWorker(
            self.refine_session,
            "inspect",
            skip_renders=skip_renders,
            parent=self,
        )
        self._refine_worker.progress_updated.connect(self.right_panel.refine_panel.update_progress)
        self._refine_worker.proposals_ready.connect(self._on_refine_proposals_ready)
        self._refine_worker.state_changed.connect(self.control_bar.set_job_state)
        self._refine_worker.error_occurred.connect(lambda m: self._show_error("Refine Inspection Failed", RuntimeError(m)))
        self._refine_worker.session_finished.connect(lambda _r: self.right_panel.refine_panel.set_running(False))
        self._refine_worker.start()

    def _on_refine_proposals_ready(self, _items: list) -> None:
        self._refresh_refine_ui()
        self.statusBar().showMessage(
            f"Refine inspection complete: {len(self.refine_session.proposals)} finding(s).",
            5000,
        )

    def _on_refine_approval_mode_changed(self, mode: ApprovalMode) -> None:
        try:
            self.refine_session.set_approval_mode(mode)
            self._refresh_refine_ui()
            self.statusBar().showMessage(f"Approval mode set to: {mode.value}", 4000)
        except Exception as exc:
            self._show_error("Approval Mode Blocked", exc)

    def _on_refine_proposal_selected(self, item: ProposalViewItem) -> None:
        if item.bounds_3d_gltf and len(item.bounds_3d_gltf) == 2:
            self.viewport_panel.viewport.set_region_overlays(
                target_boxes=[(item.bounds_3d_gltf[0], item.bounds_3d_gltf[1])]
            )
            self.viewport_panel.viewport.focus_bounds(item.bounds_3d_gltf[0], item.bounds_3d_gltf[1])
        else:
            self.viewport_panel.viewport.set_region_overlays(target_boxes=[])

    def _on_mark_refine_status(self, cluster_key: str, status: str) -> None:
        self.refine_session.mark_finding_status(cluster_key, status)  # type: ignore[arg-type]
        self._refresh_refine_ui()

    def open_protected_regions_dialog(self, item: ProposalViewItem | None = None) -> None:
        default_bounds = None
        default_lbl = "Protected Area"
        if item is not None:
            default_lbl = f"Protect {item.region_label}"
            if item.bounds_3d_gltf and len(item.bounds_3d_gltf) == 2:
                default_bounds = _gltf_aabb_to_blender(item.bounds_3d_gltf[0], item.bounds_3d_gltf[1])
        dlg = ProtectedRegionDialog(
            self.refine_session.protected_regions,
            default_bounds=default_bounds,
            default_label=default_lbl,
            parent=self,
        )
        if dlg.exec():
            self.refine_session.protected_regions = dlg.regions
            self.refine_session._save_workspace_state()
            self._refresh_refine_ui()

    def request_refine_preview(self, proposal_id: str) -> None:
        item = next((p for p in self.refine_session.proposals if p.proposal_id == proposal_id), None)
        if item is None:
            return
        if item.is_ai_only:
            QMessageBox.information(self, "Advisory Only", "AI-only observations cannot authorize geometry edits.")
            return
        if item.stale:
            QMessageBox.warning(self, "Stale Proposal", "The mesh changed since inspection. Click Reinspect first.")
            return
        explicit = False
        note = ""
        if self.refine_session.approval_mode in (ApprovalMode.SUGGEST_ONLY, ApprovalMode.APPROVE_EACH) or item.risk_tier == "T2":
            dlg = RepairApprovalDialog(item, parent=self)
            if not dlg.exec():
                return
            explicit = True
            note = dlg.approval_note
        self._launch_refine_preview_worker(proposal_id, explicit, note)

    def _launch_refine_preview_worker(self, proposal_id: str, explicit: bool, note: str) -> None:
        if self._refine_worker and self._refine_worker.isRunning():
            return
        self.right_panel.refine_panel.set_running(True)
        self._refine_worker = RefinementSessionWorker(
            self.refine_session,
            "preview",
            proposal_id=proposal_id,
            explicit_human_approval=explicit,
            approval_note=note,
            parent=self,
        )
        self._refine_worker.preview_ready.connect(self._on_refine_preview_ready)
        self._refine_worker.state_changed.connect(self.control_bar.set_job_state)
        self._refine_worker.error_occurred.connect(lambda m: self._show_error("Preview Failed", RuntimeError(m)))
        self._refine_worker.session_finished.connect(lambda _r: self.right_panel.refine_panel.set_running(False))
        self._refine_worker.start()

    def _on_refine_preview_ready(self, preview: RepairPreviewResult) -> None:
        self._refresh_refine_ui()
        if preview.preview_glb_path and Path(preview.preview_glb_path).exists():
            vp = self.viewport_panel.viewport
            vp.set_compare_labels("BEFORE (Accepted)", "PREVIEW (Uncommitted)")
            vp.load_compare_model_async(
                preview.base_mesh_path,
                on_loaded=lambda _m: vp.load_model_async(
                    preview.preview_glb_path,
                    frame_camera=False,
                    on_loaded=lambda _m2: self.viewport_panel.set_direct_compare_mode("wipe"),
                ),
            )
        self.statusBar().showMessage(
            f"Preview ready ({preview.outcome.value}, can_accept={preview.can_accept}).",
            6000,
        )

    def _on_compare_preview_mode(self, mode: str) -> None:
        self.viewport_panel.set_direct_compare_mode(mode)

    def accept_refine_preview(self) -> None:
        try:
            entry = self.refine_session.accept_preview()
            self.viewport_panel.set_direct_compare_mode("none")
            self._load_viewport_async(entry.mesh_path, frame_camera=False)
            self._refresh_refine_ui()
            self.statusBar().showMessage(f"Accepted repair → checkpoint '{entry.label}'.", 5000)
        except Exception as exc:
            self._show_error("Accept Preview Blocked", exc)

    def reject_refine_preview(self) -> None:
        try:
            rej = self.refine_session.reject_preview(reason="user_rejected_preview")
            self.viewport_panel.set_direct_compare_mode("none")
            if self.refine_session.active_mesh_path:
                self._load_viewport_async(self.refine_session.active_mesh_path, frame_camera=False)
            self._refresh_refine_ui()
            self.statusBar().showMessage(f"Rejected preview ({rej.operation_name}); active mesh unchanged.", 5000)
        except Exception as exc:
            self._show_error("Reject Preview Failed", exc)

    def retry_refine_preview(self) -> None:
        prev = self.refine_session.active_preview
        if prev is None:
            return
        pid = prev.proposal_id
        self.refine_session.reject_preview(reason="user_requested_retry")
        self.request_refine_preview(pid)

    def restore_refine_checkpoint(self, entry_id: str) -> None:
        try:
            entry = self.refine_session.restore_checkpoint(entry_id)
            self.viewport_panel.set_direct_compare_mode("none")
            self._load_viewport_async(entry.mesh_path, frame_camera=False)
            self._refresh_refine_ui()
            self.statusBar().showMessage(f"Restored '{entry.label}' (later versions preserved).", 5000)
        except Exception as exc:
            self._show_error("Restore Checkpoint Failed", exc)

    def return_refine_to_original(self) -> None:
        try:
            entry = self.refine_session.return_to_original()
            self.viewport_panel.set_direct_compare_mode("none")
            self._load_viewport_async(entry.mesh_path, frame_camera=False)
            self._refresh_refine_ui()
            self.statusBar().showMessage("Returned to immutable original baseline.", 5000)
        except Exception as exc:
            self._show_error("Return to Original Failed", exc)

    def compare_refine_checkpoints(self, before_id: str, after_id: str) -> None:
        b = next((e for e in self.refine_session.timeline if e.id == before_id), None)
        a = next((e for e in self.refine_session.timeline if e.id == after_id), None)
        if b is None or a is None:
            return
        vp = self.viewport_panel.viewport
        vp.set_compare_labels(f"BEFORE ({b.label[:18]})", f"AFTER ({a.label[:18]})")
        vp.load_compare_model_async(
            b.mesh_path,
            on_loaded=lambda _m: vp.load_model_async(
                a.mesh_path,
                frame_camera=False,
                on_loaded=lambda _m2: self.viewport_panel.set_direct_compare_mode("wipe"),
            ),
        )

    def save_refine_version_copy(self) -> None:
        try:
            out = self.refine_session.save_version_copy(label="refined")
            self.left_panel.refresh_assets()
            QMessageBox.information(self, "Saved Refined Version", f"Saved separate versioned copy:\n{out}")
        except Exception as exc:
            self._show_error("Save Version Failed", exc)

    def start_refine_session(self, config: InteractiveSessionConfig) -> None:
        if self.project is None or self.refine_session.active_mesh_path is None:
            QMessageBox.information(self, "No Active Model", "Open a project with an active model first.")
            return
        if self._refine_worker and self._refine_worker.isRunning():
            return
        self.right_panel.refine_panel.set_running(True)
        self._refine_worker = RefinementSessionWorker(
            self.refine_session,
            "run_session",
            config=config,
            parent=self,
        )
        self._refine_worker.progress_updated.connect(self.right_panel.refine_panel.update_progress)
        self._refine_worker.proposals_ready.connect(self._on_refine_proposals_ready)
        self._refine_worker.state_changed.connect(self.control_bar.set_job_state)
        self._refine_worker.error_occurred.connect(lambda m: self._show_error("Refine Session Failed", RuntimeError(m)))
        self._refine_worker.session_finished.connect(lambda _r: (self.right_panel.refine_panel.set_running(False), self._refresh_refine_ui()))
        self._refine_worker.start()

    def recycle_render_worker_now(self) -> None:
        def _do():
            return self.render_worker.maybe_recycle_at_boundary(force=True, reason="manual_user_request")

        def _on_ok(ev) -> None:
            self.right_panel.refine_panel.update_worker_telemetry(self.render_worker.telemetry())
            msg = f"Recycled render worker (PID {ev['old_pid']})." if ev else "Render worker was already idle."
            self.statusBar().showMessage(msg, 4000)

        self._run_bg_task("recycle_render_worker", _do, on_success=_on_ok, busy_message="Recycling headless render worker…")

    def open_refined_in_live_blender(self) -> None:
        if self.project is None or self.refine_session.active_mesh_path is None:
            QMessageBox.information(self, "Unavailable", "Open a project and load a model first.")
            return
        exe = self.settings.blender_executable
        proj = self.project
        mesh_p = self.refine_session.active_mesh_path
        ckpt_id = self.refine_session.active_checkpoint_id

        def _do():
            return self.blender_sync.open_refined_in_live_blender(self.bridge, exe, proj, mesh_p, checkpoint_id=ckpt_id)

        def _on_ok(res: dict) -> None:
            self._update_blender_ui_state()
            self._handle_sync_result(res)

        self._run_bg_task("open_refined_live", _do, on_success=_on_ok, busy_message="Opening Forge3D_Refined in Live Blender…")

    def sync_refined_to_blender(self, force_overwrite: bool = False) -> None:
        if not self.bridge.is_connected or self.refine_session.active_mesh_path is None:
            QMessageBox.information(self, "Unavailable", "Connect Blender and load a model first.")
            return
        mesh_p = self.refine_session.active_mesh_path
        ckpt_id = self.refine_session.active_checkpoint_id

        self._run_bg_task(
            "sync_refined",
            lambda: self.blender_sync.push_refined_mesh(
                self.bridge,
                mesh_p,
                checkpoint_id=ckpt_id,
                force_overwrite_manual=force_overwrite,
            ),
            on_success=self._handle_sync_result,
            busy_message="Syncing Forge3D_Refined to Blender…",
        )

    def _handle_sync_result(self, res: dict) -> None:
        if res.get("conflict"):
            dlg = SyncConflictDialog(
                str(res.get("expected_fingerprint") or ""),
                str(res.get("blender_fingerprint") or ""),
                int(res.get("blender_vertex_count") or 0),
                parent=self,
            )
            dlg.exec()
            if dlg.choice == SyncConflictDialog.ACTION_PULL:
                self.pull_blender_refined_edits()
            elif dlg.choice == SyncConflictDialog.ACTION_OVERWRITE:
                self.sync_refined_to_blender(force_overwrite=True)
            return
        snap = self.blender_sync.check_status(self.bridge, active_mesh_sha256=self.refine_session.active_mesh_sha256)
        self.right_panel.refine_panel.update_sync_status(snap)
        self.statusBar().showMessage(snap.message, 5000)

    def pull_blender_refined_edits(self) -> None:
        if not self.bridge.is_connected or self.project is None:
            QMessageBox.information(self, "Unavailable", "Requires an open project and connected Blender session.")
            return
        proj = self.project

        def _on_ok(res: dict) -> None:
            entry = self.refine_session.register_manual_blender_pull(res["glb_path"], res.get("blend_path", ""))
            self._load_viewport_async(entry.mesh_path, frame_camera=False)
            self._refresh_refine_ui()
            self._refresh_project_tables()
            snap = self.blender_sync.check_status(self.bridge, active_mesh_sha256=self.refine_session.active_mesh_sha256)
            self.right_panel.refine_panel.update_sync_status(snap)
            self.statusBar().showMessage("Pulled manual Blender edits; old proposals marked stale.", 5000)

        self._run_bg_task(
            "pull_manual_edits",
            lambda: self.blender_sync.pull_manual_edits(self.bridge, proj),
            on_success=_on_ok,
            busy_message="Pulling manual edits from Forge3D_Refined…",
        )

    def _refresh_project_tables(self) -> None:
        if self.project is None:
            self.bottom_panel.set_operations([])
            self.bottom_panel.set_checkpoints([])
            return
        chks = self.project.db.list_checkpoints(limit=100)
        ops = self.project.db.list_operations(limit=150)
        self.bottom_panel.set_checkpoints(chks)
        self.bottom_panel.set_operations(ops)
        self.viewport_panel.refresh_checkpoints(chks)
        self.left_panel.refresh_assets()
        self.queue_page.refresh_jobs()
        self.right_panel.generation_panel.refresh_candidates()

    # --- Model Import / Export ---
    def import_model_dialog(self) -> None:
        start = str(self.settings.resolve_export_dir()) if Path(self.settings.resolve_export_dir()).exists() else ""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Import 3D Model",
            start,
            "3D Models (*.glb *.gltf *.obj *.stl);;All Files (*)",
        )
        if not path:
            return
        src = Path(path)
        try:
            load_path = self.project.import_mesh_copy(src) if self.project is not None else src
            self._load_viewport_async(load_path, frame_camera=True)
            if self.bridge.is_connected:
                self._run_bg_task(
                    "import_model_blender",
                    lambda lp=str(load_path): (
                        self.bridge.execute_tool("reset_scene"),
                        self.bridge.execute_tool("import_model", {"path": lp}),
                    ),
                    busy_message=f"Importing {load_path.name} into Blender…",
                )
            self.left_panel.refresh_assets()
            self.statusBar().showMessage(f"Imported model: {load_path.name}", 4000)
        except Exception as exc:
            self._show_error("Import Model Failed", exc)

    def _load_asset_path(self, path_str: str) -> None:
        p = Path(path_str)
        if p.suffix.lower() in {".glb", ".gltf", ".obj", ".stl"}:
            self._load_viewport_async(p, frame_camera=True)
        elif p.suffix.lower() == ".blend":
            self.open_checkpoint_in_live_blender(
                CheckpointRecord(label=p.stem, blend_path=str(p))
            )

    def _current_active_mesh_path(self) -> Path | None:
        vp_model = getattr(self.viewport_panel.viewport, "_model", None)
        if vp_model is not None and getattr(vp_model, "path", ""):
            p = Path(vp_model.path)
            if p.exists():
                return p
        if self.project is not None and self.project.metadata.active_model_rel_path:
            p = self.project.root_dir / self.project.metadata.active_model_rel_path
            if p.exists():
                return p
        return None

    def open_blender_studio_preview(self) -> None:
        from forge3d.inspection.renderer import render_studio_preview

        mesh_path = self._current_active_mesh_path()
        if mesh_path is None:
            QMessageBox.information(self, "No Model Loaded", "Load or generate a 3D model first.")
            return
        exe = self.settings.blender_executable
        if not exe or not Path(exe).exists():
            QMessageBox.warning(self, "Blender Not Found", "Configure Blender executable in Settings first.")
            return
        cache_root = (
            self.project.root_dir / "renders" / "inspection_cache"
            if self.project is not None
            else Path(os.environ.get("TEMP", ".")) / "forge3d_studio_preview"
        )
        preset = self.viewport_panel.lighting_combo.currentData()
        pass_name = "original_material" if preset == "original_material" else "clay"

        def _on_ok(res) -> None:
            self.statusBar().showMessage(
                f"Blender studio preview ready ({res.resolution}px, {'cached' if res.cache_hit else f'{res.duration_seconds:.1f}s'}).",
                5000,
            )
            dlg = BlenderStudioPreviewDialog(res, asset_name=mesh_path.name, parent=self)
            dlg.exec()

        self._run_bg_task(
            "blender_studio_preview",
            lambda: render_studio_preview(
                mesh_path=mesh_path,
                blender_executable=exe,
                cache_root=cache_root,
                resolution=512,
                pass_name=pass_name,
            ),
            on_success=_on_ok,
            busy_message=f"Rendering Blender EEVEE studio preview for {mesh_path.name}…",
        )

    # --- Phase 3 Inspection Workspace ---
    def start_inspection(self, mode: str, category: AssetCategory, resolution: int) -> None:
        mesh_path = self._current_active_mesh_path()
        if mesh_path is None:
            QMessageBox.information(self, "No Model Loaded", "Load or generate a 3D model first.")
            return
        if self._insp_worker and self._insp_worker.isRunning():
            QMessageBox.information(self, "Inspection Active", "An inspection job is already running.")
            return

        svc = ModelManagerService(self.settings.resolve_models_dir())
        vis_entry = svc.get_model(self.settings.default_vision_model)
        if vis_entry is not None and not vis_entry.installed:
            vis_entry = None
        if vis_entry is None:
            inst = svc.list_installed_vision_models(backend_id=self.vision_backend.backend_id)
            vis_entry = inst[0] if inst else None

        cache_root = (
            self.project.root_dir / "renders" / "inspection_cache"
            if self.project is not None
            else Path(os.environ.get("TEMP", ".")) / "forge3d_inspection_cache"
        )
        self.right_panel.inspection_panel.set_running(True)
        self._insp_worker = InspectionJobWorker(
            mesh_path=mesh_path,
            mode=mode,
            category=category,
            render_resolution=resolution,
            project=self.project,
            blender_executable=self.settings.blender_executable,
            cache_root=cache_root,
            vision_inspector=self.vision_inspector if vis_entry is not None else None,
            vision_model_entry=vis_entry,
            models_dir=self.settings.resolve_models_dir(),
            gpu_manager=self.gpu_manager,
            parent=self,
        )
        self._insp_worker.stage_changed.connect(self.right_panel.inspection_panel.update_stage)
        self._insp_worker.report_ready.connect(self._on_inspection_report_ready)
        self._insp_worker.job_failed.connect(self._on_inspection_failed)
        self._insp_worker.job_cancelled.connect(self._on_inspection_cancelled)
        self._insp_worker.start()

    def cancel_inspection(self) -> None:
        if self._sculpt_worker and self._sculpt_worker.isRunning():
            self._sculpt_worker.cancel()
            return
        if self._insp_worker and self._insp_worker.isRunning():
            self._insp_worker.cancel()

    # --- Phase 4 Autonomous Sculpt ---
    def start_sculpt_agent(self) -> None:
        """Launch the autonomous sculpt agent in a background Blender over the active mesh."""
        if self.project is None:
            QMessageBox.information(self, "No Project Open", "Create or open a project first.")
            return
        mesh_path = self._current_active_mesh_path()
        if mesh_path is None:
            QMessageBox.information(self, "No Model Loaded", "Load or generate a 3D model first.")
            return
        if self._sculpt_worker and self._sculpt_worker.isRunning():
            QMessageBox.information(self, "Sculpt Agent Active", "An autonomous sculpt run is already active.")
            return

        # Phase 3E → Phase 4 handoff: inject AI findings from the current inspection report so the
        # agent can target aesthetic defects (e.g. VLM-detected bulges) alongside geometry findings.
        vision_findings: list[InspectionFinding] = []
        panel = self.right_panel.inspection_panel
        report = panel.current_report()
        if report is not None:
            from forge3d.inspection.schemas import FindingSourceType, FindingStatus

            vision_findings = [
                f
                for f in report.findings
                if f.source_type is FindingSourceType.AI_VISUAL_INFERENCE
                and f.status not in (FindingStatus.DISMISSED, FindingStatus.RESOLVED)
            ]

        panel.set_sculpt_running(True)
        self._sculpt_worker = SculptAgentWorker(
            mesh_path,
            self.project,
            blender_executable=self.settings.blender_executable,
            vision_findings=vision_findings,
            parent=self,
        )
        worker = self._sculpt_worker
        worker.status.connect(self._on_sculpt_status)
        worker.succeeded.connect(self._on_sculpt_finished)
        worker.failed.connect(self._on_sculpt_failed)
        worker.start()

    def _on_sculpt_status(self, message: str) -> None:
        panel = self.right_panel.inspection_panel
        panel.status_lbl.setText(message)
        self.statusBar().showMessage(f"[Sculpt] {message}", 2000)

    def _on_sculpt_finished(self, result) -> None:
        self.right_panel.inspection_panel.set_sculpt_running(False)
        msg = (
            f"Autonomous sculpt finished ({result.stopped_reason}): "
            f"{len(result.iterations)} iteration(s), {result.accepted_count} accepted, "
            f"{result.reverted_count} reverted in {result.duration_seconds:.1f}s."
        )
        self.right_panel.inspection_panel.status_lbl.setText(msg)
        QMessageBox.information(
            self,
            "Autonomous Sculpt Complete",
            msg + "\n\nCorrected mesh: meshes/sculpt_agent_final.glb",
        )

    def _on_sculpt_failed(self, msg: str, tb: str) -> None:
        self.right_panel.inspection_panel.set_sculpt_running(False)
        self.right_panel.inspection_panel.status_lbl.setText(f"Sculpt agent failed: {msg}")
        QMessageBox.warning(self, "Autonomous Sculpt Failed", msg)

    # --- Milestone 4D Refinement Approval Workspace ---
    def start_refinement(self, approval_mode: str, max_steps: int, wall_seconds: float, deformation: bool) -> None:
        """Launch the refinement engine in the Refine tab with the selected approval mode."""
        if self.project is None:
            QMessageBox.information(self, "No Project Open", "Create or open a project first.")
            return
        mesh_path = self._current_active_mesh_path()
        if mesh_path is None:
            QMessageBox.information(self, "No Model Loaded", "Load or generate a 3D model first.")
            return
        if self._refine_run_worker and self._refine_run_worker.isRunning():
            QMessageBox.information(self, "Refinement Active", "A refinement run is already active.")
            return

        from forge3d.refinement.schemas import ApprovalMode

        panel = self.right_panel.run_refine_panel
        panel.set_running(True)
        self._refine_run_worker = RefinementWorker(
            mesh_path,
            self.project,
            blender_executable=self.settings.blender_executable,
            approval_mode=ApprovalMode(approval_mode),
            max_steps=max_steps,
            wall_seconds=wall_seconds,
            enable_deformation=deformation,
            parent=self,
        )
        worker = self._refine_run_worker
        worker.status.connect(self._on_refine_status)
        worker.succeeded.connect(self._on_refine_finished)
        worker.failed.connect(self._on_refine_failed)
        worker.start()

    def _on_refine_status(self, message: str) -> None:
        self.right_panel.run_refine_panel.append_status(message)
        self.statusBar().showMessage(f"[Refine] {message}", 2000)

    def _on_refine_finished(self, summary: dict) -> None:
        panel = self.right_panel.run_refine_panel
        panel.set_running(False)
        panel.set_summary(summary)
        msg = (
            f"Refinement finished ({summary.get('status')}): "
            f"{summary.get('accepted_steps', 0)}/{summary.get('total_steps', 0)} steps accepted."
        )
        panel.append_status(msg)
        QMessageBox.information(self, "Refinement Complete", msg)

    def _on_refine_failed(self, msg: str, tb: str) -> None:
        self.right_panel.run_refine_panel.set_running(False)
        self.right_panel.run_refine_panel.append_status(f"Refinement failed: {msg}")
        QMessageBox.warning(self, "Refinement Failed", msg)

    def _refine_pause(self) -> None:
        if self._refine_run_worker:
            self._refine_run_worker.pause()
            self.right_panel.run_refine_panel.set_paused(True)

    def _refine_resume(self) -> None:
        if self._refine_run_worker:
            self._refine_run_worker.resume()
            self.right_panel.run_refine_panel.set_paused(False)

    def _refine_stop(self) -> None:
        if self._refine_run_worker:
            self._refine_run_worker.stop()
            self.statusBar().showMessage("[Refine] Stop requested — rolling back at next check point.", 4000)

    def _refine_estop(self) -> None:
        if self._refine_run_worker:
            self._refine_run_worker.e_stop()
            self.statusBar().showMessage(
                "[Refine] Emergency stop — terminating Forge3D-owned Blender PIDs.", 4000
            )

    def restore_refinement_checkpoint(self, path: str) -> None:
        """One-click rollback: import a step checkpoint into the live session (or background Blender)."""
        if self.project is None:
            return
        from forge3d.core.models import CheckpointRecord

        record = CheckpointRecord(label="refine_restore", step_name="", blend_path=path)
        bridge = self.bridge if self.bridge.is_connected else None
        owns_bg = bridge is None

        def _restore() -> str:
            b = bridge
            if owns_bg:
                from forge3d.blender.bridge import BlenderBridge as BB

                b = BB()
                exe = self.settings.blender_executable or "/usr/bin/blender"
                b.launch_and_connect(exe, mode=BlenderMode.BACKGROUND, startup_timeout=30.0)
            try:
                if path.endswith(".glb"):
                    b.execute_tool("import_model", {"path": path}, timeout=120.0)
                else:
                    b.restore_checkpoint(record, self.project)
                out = self.project.root_dir / "meshes" / "refinement_restored.glb"
                b.execute_tool("export_glb", {"path": str(out), "apply_modifiers": True}, timeout=120.0)
                if owns_bg:
                    b.disconnect(graceful=True)
                return str(out)
            finally:
                pass

        self._run_bg_task(
            "restore-checkpoint",
            _restore,
            on_success=lambda out: (
                self.statusBar().showMessage(f"Restored checkpoint → {out}", 4000),
                self.right_panel.run_refine_panel.append_status(f"Checkpoint restored: {out}"),
            ),
            busy_message="Restoring refinement checkpoint…",
        )

    # --- Phase 4.5 Regional Reconstruction ---
    def start_reconstruction(self, options: dict) -> None:
        """Launch regional reconstruction from the Reconstruct tab with the selected model + options."""
        if self.project is None:
            QMessageBox.information(self, "No Project Open", "Create or open a project first.")
            return
        mesh_path = self._current_active_mesh_path()
        if mesh_path is None:
            QMessageBox.information(self, "No Model Loaded", "Load or generate a 3D model first.")
            return
        if self._recon_worker and self._recon_worker.isRunning():
            QMessageBox.information(self, "Reconstruction Active", "A reconstruction run is already active.")
            return

        panel = self.right_panel.recon_panel
        model_id = str(options.get("model_id", ""))
        entry = ModelManagerService(self.settings.resolve_models_dir()).get_model(model_id)
        if entry is None:
            QMessageBox.warning(self, "Unknown Model", f"Model '{model_id}' not found in catalog.")
            return

        candidates = panel.planned_candidates()
        report = self.right_panel.inspection_panel.current_report()
        if not candidates and report is None:
            QMessageBox.information(
                self,
                "No Candidates",
                "Run an inspection or press 'Plan Candidates from Inspection' to derive regional candidates.",
            )
            return

        panel.set_running(True)
        self._recon_worker = ReconstructionWorker(
            mesh_path,
            self.project,
            backend=self.ai_backend,
            model_entry=entry,
            models_dir=self.settings.resolve_models_dir(),
            blender_executable=self.settings.blender_executable,
            candidates=candidates or None,
            report=None if candidates else report,
            max_components=int(options.get("max_components", 8)),
            stitch=bool(options.get("stitch", True)),
            overlap_scale=float(options.get("overlap_scale", 1.08)),
            seed=int(options.get("seed", 42)),
            parent=self,
        )
        worker = self._recon_worker
        worker.status.connect(self._on_recon_status)
        worker.succeeded.connect(self._on_recon_finished)
        worker.failed.connect(self._on_recon_failed)
        worker.start()

    def _plan_reconstruction_candidates(self) -> None:
        """Derive reconstruction candidates from the current inspection report (off the main thread)."""
        if self.project is None:
            QMessageBox.information(self, "No Project Open", "Create or open a project first.")
            return
        report = self.right_panel.inspection_panel.current_report()
        if report is None:
            QMessageBox.information(
                self, "No Inspection", "Run an inspection first — candidates come from its flagged regions."
            )
            return

        def _plan() -> list:
            from forge3d.reconstruction.engine import plan_reconstruction_candidates

            return plan_reconstruction_candidates(self.project, report)

        self._run_bg_task(
            "plan_reconstruction_candidates",
            _plan,
            on_success=lambda cands: (
                self.right_panel.recon_panel.set_candidates(cands),
                self.statusBar().showMessage(f"Planned {len(cands)} reconstruction candidate(s).", 4000),
            ),
            busy_message="Planning regional reconstruction candidates…",
        )

    def _on_recon_status(self, message: str) -> None:
        self.right_panel.recon_panel.append_status(message)
        self.statusBar().showMessage(f"[Reconstruct] {message}", 2000)

    def _on_recon_finished(self, summary: dict) -> None:
        panel = self.right_panel.recon_panel
        panel.set_running(False)
        panel.set_summary(summary)
        stitched_path = str(summary.get("stitched_mesh_path") or "")
        msg = (
            f"Reconstruction finished ({summary.get('status')}): "
            f"{summary.get('stitched_components', 0)}/{summary.get('total_components', 0)} components stitched."
        )
        if stitched_path:
            msg += f"\nStitched mesh exported to:\n{Path(stitched_path).name}"
        panel.append_status(msg)
        QMessageBox.information(self, "Regional Reconstruction Complete", msg)

    def _on_recon_failed(self, msg: str, tb: str) -> None:
        self.right_panel.recon_panel.set_running(False)
        self.right_panel.recon_panel.append_status(f"Reconstruction failed: {msg}")
        QMessageBox.warning(self, "Regional Reconstruction Failed", msg)

    def _recon_cancel(self) -> None:
        if self._recon_worker and self._recon_worker.isRunning():
            self._recon_worker.cancel()
            self.statusBar().showMessage(
                "[Reconstruct] Cancel requested — halting after the current candidate.", 4000
            )

    def _on_inspection_report_ready(self, report: InspectionReport) -> None:
        self.right_panel.inspection_panel.set_running(False)
        self.right_panel.inspection_panel.set_report(report)
        self.statusBar().showMessage(
            f"Inspection finished: {len(report.findings)} finding(s) in {report.total_duration_seconds:.1f}s (VLM: {report.vision_status}).",
            6000,
        )

    def _on_inspection_failed(self, msg: str) -> None:
        self.right_panel.inspection_panel.set_running(False)
        self.right_panel.inspection_panel.status_lbl.setText(f"Failed: {msg}")
        QMessageBox.warning(self, "Inspection Failed", msg)

    def _on_inspection_cancelled(self, msg: str) -> None:
        self.right_panel.inspection_panel.set_running(False)
        self.right_panel.inspection_panel.status_lbl.setText(msg)

    def _on_focus_finding(self, finding: InspectionFinding) -> None:
        if finding.focus_bounds_gltf and len(finding.focus_bounds_gltf) == 2:
            self.viewport_panel.viewport.focus_bounds(
                finding.focus_bounds_gltf[0],
                finding.focus_bounds_gltf[1],
            )
        else:
            self.viewport_panel.viewport.set_highlight_bounds(None)

    def open_regional_inspection_dialog(self, report: InspectionReport) -> None:
        storage_root = (
            self.project.root_dir / "inspections" / report.report_id
            if self.project is not None
            else Path(os.environ.get("TEMP", ".")) / "forge3d_regional" / report.report_id
        )
        dlg = RegionalInspectionDialog(report, self.settings.blender_executable, storage_root, self)
        dlg.focus_region_requested.connect(
            lambda reg: (
                self.viewport_panel.viewport.focus_bounds(reg.bounds_3d_gltf[0], reg.bounds_3d_gltf[1])
                if reg.bounds_3d_gltf and len(reg.bounds_3d_gltf) == 2
                else None
            )
        )
        dlg.exec()
        if self.project is not None:
            save_inspection_report(report, project=self.project)
        self.right_panel.inspection_panel.set_report(report)

    def _preview_and_go_workspace(self, path_str: str) -> None:
        self._load_asset_path(path_str)
        self.navigate_to("workspace")

    def _import_copy_from_library(self, path_str: str) -> None:
        if self.project is None:
            QMessageBox.information(self, "No Project Open", "Create or open a project first.")
            return
        try:
            dest = self.project.import_mesh_copy(Path(path_str))
            self.left_panel.refresh_assets()
            if dest.suffix.lower() in {".glb", ".gltf", ".obj", ".stl"}:
                self._load_viewport_async(dest, frame_camera=True)
                self.navigate_to("workspace")
            self.statusBar().showMessage(f"Imported copy: {dest.name}", 4000)
        except Exception as exc:
            self._show_error("Import Copy Failed", exc)

    def export_glb(self) -> None:
        self._export_format(".glb", "export_glb")

    def export_blend(self) -> None:
        self._export_format(".blend", "export_blend")

    def _export_format(self, ext: str, tool_name: str) -> None:
        if not self.bridge.is_connected:
            QMessageBox.information(self, "Blender Not Connected", "Launch Blender before exporting.")
            return
        default_dir = self.settings.resolve_export_dir()
        if self.project is not None:
            base_name = self.project.metadata.name
            default_dir = default_dir if default_dir.exists() else self.project.exports_dir
        else:
            base_name = "forge3d_asset"
        suggested = resolve_safe_export_path(default_dir, base_name, ext)
        chosen, _ = QFileDialog.getSaveFileName(
            self,
            f"Export {ext.upper().lstrip('.')}",
            str(suggested),
            f"{ext.upper().lstrip('.')} Files (*{ext})",
        )
        if not chosen:
            return
        target = Path(chosen)
        if target.exists():
            # Respect explicit user choice or offer safe versioned name
            ans = QMessageBox.question(
                self,
                "File Already Exists",
                f"'{target.name}' already exists.\nChoose 'Yes' to save as a new versioned filename instead of overwriting?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Yes,
            )
            if ans == QMessageBox.StandardButton.Cancel:
                return
            if ans == QMessageBox.StandardButton.Yes:
                target = resolve_safe_export_path(target.parent, target.stem, ext)
        def _do_export() -> tuple[dict, dict]:
            res = self.bridge.execute_tool(tool_name, {"path": str(target)}, timeout=60.0)
            stats = self.bridge.execute_tool("inspect_mesh", timeout=30.0)
            return res, stats

        def _on_exported(payload: tuple[dict, dict]) -> None:
            res, stats = payload
            if self.project is not None:
                self.project.record_export(
                    ExportRecord(
                        export_format=ext.lstrip("."),
                        output_path=res.get("path", str(target)),
                        file_size_bytes=int(res.get("size_bytes", 0)),
                        vertex_count=int(stats.get("vertex_count", 0)),
                        face_count=int(stats.get("face_count", 0)),
                    )
                )
            self.statusBar().showMessage(f"Exported {target}", 5000)
            QMessageBox.information(self, "Export Complete", f"Successfully exported:\n{target}")

        self._run_bg_task(
            f"export_{ext.lstrip('.')}",
            _do_export,
            on_success=_on_exported,
            busy_message=f"Exporting {target.name}…",
        )

    # --- Blender Bridge Controls ---
    def launch_blender(
        self,
        mode: BlenderMode,
        exe_override: str = "",
        on_connected: Callable[[], None] | None = None,
    ) -> None:
        exe = exe_override or self.settings.blender_executable
        if not exe:
            installs = detect_blender_installations()
            if installs:
                exe = installs[0].executable
                self.settings.blender_executable = exe
                self.settings.save()
        if not exe or not Path(exe).exists():
            QMessageBox.warning(
                self,
                "Blender Not Found",
                "Could not locate blender.exe. Please configure it in Blender Connection or Settings.",
            )
            return

        def _on_ok(ping: dict) -> None:
            self._update_blender_ui_state()
            msg = f"Connected to Blender {ping.get('blender_version', '')} ({mode.value}, PID {ping.get('pid')})"
            self.blender_page.set_status(msg)
            self.statusBar().showMessage(msg, 5000)
            if on_connected is not None:
                on_connected()

        def _on_err(err: str, tb: str) -> None:
            self._update_blender_ui_state()
            self._show_error("Failed to Launch Blender", RuntimeError(err), tb)

        self._run_bg_task(
            f"launch_blender_{mode.value}",
            lambda e=exe, m=mode: self.bridge.launch_and_connect(e, mode=m, startup_timeout=30.0),
            on_success=_on_ok,
            on_error=_on_err,
            busy_message=f"Launching Blender ({mode.value})…",
        )

    def disconnect_blender(self) -> None:
        if self._worker and self._worker.isRunning():
            self._worker.cancel()

        def _on_done(_res) -> None:
            self._update_blender_ui_state()
            self.blender_page.set_status("Disconnected")
            self.statusBar().showMessage("Disconnected from Blender.", 3000)

        self._run_bg_task(
            "disconnect_blender",
            lambda: self.bridge.disconnect(graceful=True),
            on_success=_on_done,
            busy_message="Disconnecting Blender…",
        )

    def ping_blender(self) -> None:
        self._run_bg_task(
            "ping_blender",
            lambda: self.bridge.execute_tool("ping", timeout=10.0),
            on_success=lambda res: QMessageBox.information(
                self,
                "Blender Ping OK",
                f"Version: {res.get('blender_version')}\nPID: {res.get('pid')}\n"
                f"Mode: {'Background' if res.get('background') else 'Live GUI'}",
            ),
            busy_message="Pinging Blender bridge…",
        )

    def switch_blender_mode(self) -> None:
        if not self.bridge.is_connected:
            return
        if self.project is None:
            QMessageBox.information(self, "Project Required", "Open or create a project so a checkpoint can be saved before switching modes.")
            return
        target = BlenderMode.BACKGROUND if self.bridge.mode == BlenderMode.LIVE else BlenderMode.LIVE
        proj = self.project

        def _on_ok(ping: dict) -> None:
            self._update_blender_ui_state()
            self._refresh_project_tables()
            if proj.preview_glb_path.exists():
                self._load_viewport_async(proj.preview_glb_path, frame_camera=False)
            self.statusBar().showMessage(f"Switched to Blender {target.value} mode (PID {ping.get('pid')}).", 5000)

        def _on_err(err: str, tb: str) -> None:
            self._update_blender_ui_state()
            self._show_error("Mode Switch Failed", RuntimeError(err), tb)

        self._run_bg_task(
            "switch_blender_mode",
            lambda: self.bridge.switch_mode(target, proj, self.settings.blender_executable),
            on_success=_on_ok,
            on_error=_on_err,
            busy_message=f"Saving checkpoint & relaunching Blender in {target.value} mode…",
        )

    def sync_manual_edits(self) -> None:
        if not self.bridge.is_connected or self.project is None:
            QMessageBox.information(self, "Unavailable", "Requires an open project and connected Blender session.")
            return
        proj = self.project

        def _do_sync():
            chk = self.bridge.save_checkpoint(proj, label="manual_edit_sync", step_name="sync_manual_edits")
            res = self.bridge.execute_tool("export_glb", {"path": str(proj.preview_glb_path)}, timeout=60.0)
            return chk, res

        def _on_ok(payload) -> None:
            chk, res = payload
            if res.get("path") and Path(res["path"]).exists():
                self._load_viewport_async(res["path"], frame_camera=False)
            self._refresh_project_tables()
            self.statusBar().showMessage(f"Synced manual edits (checkpoint '{chk.label}').", 4000)

        self._run_bg_task("sync_manual_edits", _do_sync, on_success=_on_ok, busy_message="Syncing manual edits from Blender…")

    def run_blender_inspection(self) -> None:
        self._run_bg_task(
            "inspect_blender",
            lambda: self.bridge.execute_tool("inspect_mesh", timeout=30.0),
            on_success=lambda raw: (
                self.right_panel.update_mesh_stats(MeshStats.model_validate(raw)),
                self.statusBar().showMessage("Updated geometry inspection from Blender.", 3000),
            ),
            busy_message="Inspecting mesh in Blender…",
        )

    def run_quick_geometry_op(self, tool_name: str) -> None:
        if not self.bridge.is_connected or self.project is None:
            QMessageBox.information(self, "Unavailable", "Open a project and launch Blender first.")
            return
        proj = self.project

        def _do_op() -> Path:
            self.bridge.save_checkpoint(proj, label=f"pre_{tool_name}", step_name=tool_name)
            self.bridge.execute_tool(tool_name, {}, timeout=60.0)
            glb = proj.preview_glb_path
            self.bridge.execute_tool("export_glb", {"path": str(glb)}, timeout=60.0)
            return glb

        def _on_ok(glb: Path) -> None:
            if glb.exists():
                self._load_viewport_async(glb, frame_camera=False)
            self._refresh_project_tables()
            self.statusBar().showMessage(f"Executed {tool_name}.", 3000)

        self._run_bg_task(f"op_{tool_name}", _do_op, on_success=_on_ok, busy_message=f"Running {tool_name} in Blender…")

    # --- Progressive Medieval Potion Bottle Demo ---
    def run_potion_bottle_demo(self, auto_checkpoint: bool) -> None:
        if self.project is None:
            QMessageBox.information(self, "No Project Open", "Create or open a Forge3D project first.")
            return
        if not self.bridge.is_connected:
            mode = BlenderMode(self.settings.preferred_blender_mode)
            self.launch_blender(mode, on_connected=lambda: self.run_potion_bottle_demo(auto_checkpoint))
            return
        if self._worker and self._worker.isRunning():
            QMessageBox.information(self, "Job Active", "A Blender job is already running.")
            return

        self.right_panel.reset_potion_checklist()
        preview_glb = str(self.project.preview_glb_path)
        steps = [
            (
                label,
                "potion_step",
                {"step": num, "preview_glb_path": preview_glb, "reset_if_step_1": True},
            )
            for num, label in POTION_STEP_NAMES
        ]
        self._worker = ProgressiveJobWorker(
            bridge=self.bridge,
            project=self.project,
            title="Medieval Potion Bottle (8 Steps)",
            steps=steps,
            auto_checkpoint=auto_checkpoint,
            parent=self,
        )
        self._worker.progress_changed.connect(self.bottom_panel.update_job_progress)
        self._worker.step_completed.connect(self._on_potion_step_done)
        self._worker.checkpoint_created.connect(lambda _c: self._refresh_project_tables())
        self._worker.state_changed.connect(self.control_bar.set_job_state)
        self._worker.job_finished.connect(self._on_job_finished)
        self._worker.start()

    def _on_potion_step_done(self, idx: int, _tool: str, stats: dict, preview_glb: str) -> None:
        self.right_panel.mark_potion_step_done(idx)
        if preview_glb and Path(preview_glb).exists():
            self._load_viewport_async(preview_glb, frame_camera=(idx == 1))
        if stats:
            try:
                self.right_panel.update_mesh_stats(MeshStats.model_validate(stats))
            except Exception:
                pass
        if self.project is not None:
            self.project.metadata.active_model_rel_path = str(
                self.project.preview_glb_path.relative_to(self.project.root_dir)
            )
            self.project.save()
        self._refresh_project_tables()

    def _on_job_finished(self, success: bool, message: str) -> None:
        self.bottom_panel.set_job_summary(message, completed=success)
        self.statusBar().showMessage(message, 6000)
        self._refresh_project_tables()
        if success and self.project is not None:
            self.project.prune_checkpoints(self.settings.checkpoint_retention_count)
        if not success and "cancelled" not in message.lower():
            QMessageBox.warning(self, "Job Finished with Issues", message)

    # --- Local AI Generation (Phase 2) ---
    def _load_ai_model(self, model_id: str) -> None:
        svc = ModelManagerService(self.settings.resolve_models_dir())
        entry = svc.get_model(model_id)
        if entry is None:
            QMessageBox.warning(self, "Unknown Model", f"Model '{model_id}' not found in catalog.")
            return
        if entry.model_role == "vision":
            def _do_load_v() -> dict:
                ok, msg, _unl = self.gpu_manager.ensure_capacity_for("vision", entry.estimated_vram_gb * 1024.0)
                if not ok:
                    raise RuntimeError(msg)
                res = self.vision_backend.load_model(entry, self.settings.resolve_models_dir())
                self.gpu_manager.mark_loaded("vision", entry.model_id, backend_id=self.vision_backend.backend_id, estimated_vram_mb=entry.estimated_vram_gb * 1024.0)
                return res

            self._run_bg_task(
                f"load_vision_{model_id}",
                _do_load_v,
                on_success=lambda res: (
                    self.model_manager_page.refresh(),
                    self.statusBar().showMessage(f"Loaded vision model {entry.display_name} in {res.get('load_seconds', 0):.1f}s.", 6000),
                ),
                busy_message=f"Loading vision model {entry.display_name}…",
            )
            return

        def _on_ok(res: dict) -> None:
            self.gpu_manager.mark_loaded("generation", entry.model_id, backend_id=self.ai_backend.backend_id, estimated_vram_mb=entry.estimated_vram_gb * 1024.0, measured_vram_mb=float(res.get("vram_allocated_mb", 0.0)))
            self.model_manager_page.refresh()
            self.right_panel.generation_panel.refresh_models()
            msg = (
                f"Loaded {entry.display_name} in {res.get('load_seconds', 0):.1f}s "
                f"(VRAM alloc: {res.get('vram_allocated_mb', 0):.0f} MiB, free: {res.get('vram_free_mb', 0):.0f} MiB)."
            )
            logger.info(msg)
            self.statusBar().showMessage(msg, 6000)
            QMessageBox.information(self, "Model Loaded", msg)

        def _do_load_g() -> dict:
            ok, msg, _unl = self.gpu_manager.ensure_capacity_for("generation", entry.estimated_vram_gb * 1024.0)
            if not ok:
                raise RuntimeError(msg)
            return self.ai_backend.load_model(
                entry,
                self.settings.resolve_models_dir(),
                low_vram_offload=self.settings.low_vram_cpu_offload,
            )

        self._run_bg_task(
            f"load_model_{model_id}",
            _do_load_g,
            on_success=_on_ok,
            busy_message=f"Loading {entry.display_name} into VRAM…",
        )

    def _unload_ai_model(self) -> None:
        def _on_ok(res: dict) -> None:
            self.gpu_manager.mark_unloaded("generation")
            self.gpu_manager.mark_unloaded("vision")
            self.model_manager_page.refresh()
            self.right_panel.generation_panel.refresh_models()
            msg = f"Unloaded AI models (VRAM free: {res.get('vram_free_mb', 'n/a')} MiB)."
            logger.info(msg)
            self.statusBar().showMessage(msg, 5000)

        def _do_unload() -> dict:
            r = self.ai_backend.unload_model()
            self.vision_backend.unload_model()
            return r

        self._run_bg_task(
            "unload_ai_model",
            _do_unload,
            on_success=_on_ok,
            busy_message="Unloading AI models from VRAM…",
        )

    def start_ai_generation(self, params: GenerationParams) -> None:
        if self.project is None:
            QMessageBox.information(self, "No Project Open", "Create or open a project first.")
            return
        if self._gen_worker and self._gen_worker.isRunning():
            QMessageBox.information(self, "Generation Active", "An AI generation job is already running.")
            return
        svc = ModelManagerService(self.settings.resolve_models_dir())
        entry = svc.get_model(params.model_id)
        if entry is None or not entry.installed:
            QMessageBox.warning(self, "Model Not Installed", "Install the selected model in Model Manager first.")
            return

        self.right_panel.generation_panel.set_running(True)
        self.control_bar.set_job_state("running")
        self._gen_worker = GenerationJobWorker(
            backend=self.ai_backend,
            model_entry=entry,
            models_dir=self.settings.resolve_models_dir(),
            project=self.project,
            params=params,
            blender_bridge=self.bridge,
            blender_executable=self.settings.blender_executable,
            parent=self,
        )
        self._gen_worker.state_changed.connect(self._on_gen_state_changed)
        self._gen_worker.progress_updated.connect(self._on_gen_progress)
        self._gen_worker.candidate_ready.connect(self._on_gen_candidate_ready)
        self._gen_worker.blender_session_changed.connect(self._update_blender_ui_state)
        self._gen_worker.log_line.connect(lambda line: logger.info(line))
        self._gen_worker.finished_job.connect(self._on_gen_finished)
        self._gen_worker.start()

    def _on_gen_state_changed(self, state: str, message: str) -> None:
        self.right_panel.generation_panel.update_state(state, message)
        self.statusBar().showMessage(message, 4000)
        if state in ("running_inference", "extracting_geometry", "loading_model", "preparing_references"):
            self.control_bar.set_job_state("running")
        elif state in ("completed", "cancelled", "failed"):
            self.control_bar.set_job_state(state)

    def _on_gen_progress(
        self,
        step: int,
        total: int,
        indeterminate: bool,
        elapsed: float,
        vram_mb: float,
        peak_vram_mb: float,
    ) -> None:
        self.right_panel.generation_panel.update_progress(step, total, indeterminate, elapsed, vram_mb, peak_vram_mb)
        eta: float | None = None
        if not indeterminate and total > 0 and 0 < step < total and elapsed > 0.5:
            eta = (elapsed / step) * (total - step)
        elif not indeterminate and total > 0 and step >= total:
            eta = 0.0
        self.bottom_panel.update_job_progress(
            step,
            0 if indeterminate else total,
            self.right_panel.generation_panel.state_lbl.text(),
            elapsed,
            eta,
        )

    def _on_gen_candidate_ready(self, cand: CandidateResult) -> None:
        self._load_viewport_async(cand.raw_mesh_path, frame_camera=True)
        self._refresh_project_tables()

    def _on_gen_finished(self, result: GenerationJobResult) -> None:
        self.right_panel.generation_panel.set_running(False)
        self.right_panel.generation_panel.finish_progress(
            ok=result.ok,
            cancelled=result.cancelled,
            elapsed=result.elapsed_seconds,
            peak_vram_mb=result.peak_vram_mb,
        )
        self.bottom_panel.set_job_summary(result.message, completed=result.ok, elapsed=result.elapsed_seconds)
        self._update_blender_ui_state()
        self._refresh_project_tables()
        self.model_manager_page.refresh()
        self.right_panel.generation_panel.refresh_models()
        if result.ok:
            self.control_bar.set_job_state("completed")
            self.statusBar().showMessage(result.message, 8000)
            if result.warnings and os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen":
                QMessageBox.warning(
                    self,
                    "Generation Saved with Blender Warning",
                    "Your generated mesh was saved and loaded in Forge3D, "
                    "but a Blender post-import step encountered an error:\n\n"
                    + "\n".join(result.warnings),
                )
        elif result.cancelled:
            self.control_bar.set_job_state("cancelled")
            self.statusBar().showMessage(result.message, 6000)
        else:
            self.control_bar.set_job_state("failed")
            if os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen":
                QMessageBox.warning(self, "AI Generation Failed", result.message)

    def _compare_candidate_in_viewport(self, mesh_path: str) -> None:
        p = Path(mesh_path)
        if not p.exists():
            return
        self.viewport_panel.viewport.load_compare_model_async(
            p,
            on_loaded=lambda _m: (
                self.viewport_panel.viewport.set_compare_mode("split"),
                self.viewport_panel.compare_mode_combo.setCurrentIndex(2),
            ),
            on_error=lambda err: self._show_error("Compare Failed", RuntimeError(err)),
        )

    def _import_candidate_into_blender(self, mesh_path: str) -> None:
        if self.project is None:
            QMessageBox.information(self, "No Project", "Open a project first.")
            return
        if not self.bridge.is_connected:
            mode = BlenderMode(self.settings.preferred_blender_mode)
            self.launch_blender(mode, on_connected=lambda: self._import_candidate_into_blender(mesh_path))
            return
        proj = self.project

        def _do_import():
            self.bridge.execute_tool(
                "import_generated_asset",
                {
                    "path": mesh_path,
                    "collection_name": "Forge3D_Generated",
                    "assign_clay_material": True,
                },
                timeout=60.0,
            )
            return self.bridge.save_checkpoint(proj, label="ai_import", step_name=Path(mesh_path).stem)

        def _on_ok(chk: CheckpointRecord) -> None:
            self._refresh_project_tables()
            self.statusBar().showMessage(f"Imported into Forge3D_Generated & saved checkpoint '{chk.label}'.", 5000)

        self._run_bg_task("import_candidate_blender", _do_import, on_success=_on_ok, busy_message="Importing candidate into Blender…")

    def _create_cleaned_candidate_copy(self, rec: GenerationRecord) -> None:
        if self.project is None:
            return
        raw = Path(rec.raw_mesh_path)
        if not raw.exists():
            QMessageBox.warning(self, "Missing Mesh", f"Raw mesh not found:\n{raw}")
            return
        dest = self.project.source_meshes_dir / f"{raw.stem}_clean.glb"
        proj = self.project

        def _on_ok(report) -> None:
            rec.working_mesh_path = str(dest)
            rec.validation_json = report.model_dump_json()
            proj.record_generation(rec)
            self._load_viewport_async(dest, frame_camera=True)
            self._refresh_project_tables()
            QMessageBox.information(
                self,
                "Cleaned Working Copy Created",
                f"Original raw mesh preserved untouched:\n{raw.name}\n\n"
                f"Working copy saved:\n{dest.name}\n"
                f"Vertices: {report.vertex_count:,}  |  Triangles: {report.triangle_count:,}\n"
                f"Components: {report.disconnected_components}  |  Degenerate: {report.degenerate_face_count}",
            )

        self._run_bg_task(
            "create_cleaned_copy",
            lambda: create_optional_cleaned_copy(raw, dest),
            on_success=_on_ok,
            busy_message=f"Creating cleaned copy of {raw.name}…",
        )

    # --- Live Interruption Controls ---
    def pause_job(self) -> None:
        if self._refine_worker and self._refine_worker.isRunning():
            self._refine_worker.pause()
            self.statusBar().showMessage("Refine pause requested — pausing after current step.", 4000)
        if self._worker and self._worker.isRunning():
            self._worker.pause()
            self.statusBar().showMessage("Pause requested — pausing before next step.", 4000)

    def resume_job(self) -> None:
        if self._refine_worker and self._refine_worker.isRunning():
            self._refine_worker.resume()
            self.statusBar().showMessage("Resumed refinement session.", 4000)
        if self._worker and self._worker.isRunning():
            self._worker.resume()
            self.statusBar().showMessage("Resumed job execution.", 4000)

    def stop_job(self) -> None:
        if self._refine_worker and self._refine_worker.isRunning():
            self._refine_worker.cancel()
            self.statusBar().showMessage("Refine stop requested — halting at next safe boundary.", 4000)
        if self._gen_worker and self._gen_worker.isRunning():
            self._gen_worker.cancel()
            self.statusBar().showMessage("AI generation cancellation requested…", 4000)
        if self._worker and self._worker.isRunning():
            self._worker.cancel()
            self.statusBar().showMessage("Stop requested — halting at next safe opportunity.", 4000)
        if self._recon_worker and self._recon_worker.isRunning():
            self._recon_worker.cancel()
            self.statusBar().showMessage("Reconstruction cancel requested — halting after the current candidate.", 4000)

    def emergency_stop(self) -> None:
        if self._refine_worker and self._refine_worker.isRunning():
            self._refine_worker.cancel()
        if self._gen_worker and self._gen_worker.isRunning():
            self._gen_worker.cancel()
        if self._insp_worker and self._insp_worker.isRunning():
            self._insp_worker.cancel()
        if self._worker and self._worker.isRunning():
            self._worker.cancel()
        if self._recon_worker and self._recon_worker.isRunning():
            self._recon_worker.cancel()
        killed_bl = self.bridge.emergency_stop() + self.render_worker.emergency_stop()
        killed_ai = self.ai_backend.emergency_stop()
        killed_vis = self.vision_backend.emergency_stop()
        self.gpu_manager.mark_unloaded("generation")
        self.gpu_manager.mark_unloaded("vision")
        self._update_blender_ui_state()
        self.right_panel.generation_panel.set_running(False)
        self.right_panel.generation_panel.finish_progress(ok=False, cancelled=True)
        self.right_panel.inspection_panel.set_running(False)
        self.right_panel.refine_panel.set_running(False)
        self.right_panel.run_refine_panel.set_running(False)
        self.right_panel.recon_panel.set_running(False)
        self.right_panel.refine_panel.update_worker_telemetry(self.render_worker.telemetry())
        self.bottom_panel.set_job_summary("Cancelled by Emergency Stop.", completed=False)
        self.model_manager_page.refresh()
        self.right_panel.generation_panel.refresh_models()
        self.control_bar.set_job_state("cancelled")
        msg = (
            f"Emergency Stop terminated {killed_bl} Blender, {killed_ai} AI gen, and "
            f"{killed_vis} vision worker process(es). Last checkpoint preserved."
        )
        logger.warning(msg)
        self.statusBar().showMessage(msg, 6000)

    # --- Checkpoints ---
    def save_manual_checkpoint(self) -> None:
        if self.project is None or not self.bridge.is_connected:
            QMessageBox.information(self, "Unavailable", "Open a project and connect Blender first.")
            return
        proj = self.project
        self._run_bg_task(
            "save_checkpoint",
            lambda: self.bridge.save_checkpoint(proj, label="manual_checkpoint", step_name="manual"),
            on_success=lambda chk: (
                self._refresh_project_tables(),
                self.statusBar().showMessage(f"Saved checkpoint: {chk.label}", 4000),
            ),
            busy_message="Saving Blender checkpoint…",
        )

    def restore_selected_or_latest_checkpoint(self) -> None:
        if self.project is None:
            return
        chks = self.project.db.list_checkpoints(limit=1)
        if not chks:
            QMessageBox.information(self, "No Checkpoints", "No saved checkpoints exist for this project.")
            return
        self.restore_checkpoint(chks[0])

    def restore_checkpoint(self, chk: CheckpointRecord) -> None:
        if self.project is None or not self.bridge.is_connected:
            QMessageBox.information(self, "Unavailable", "Open a project and connect Blender first.")
            return
        proj = self.project

        def _on_ok(res: dict) -> None:
            glb = res.get("preview_glb_path")
            if glb and Path(glb).exists():
                self._load_viewport_async(glb, frame_camera=False)
            if res.get("stats"):
                self.right_panel.update_mesh_stats(MeshStats.model_validate(res["stats"]))
            self.statusBar().showMessage(f"Restored checkpoint '{chk.label}'.", 4000)

        self._run_bg_task(
            "restore_checkpoint",
            lambda: self.bridge.restore_checkpoint(chk, proj),
            on_success=_on_ok,
            busy_message=f"Restoring checkpoint '{chk.label}'…",
        )

    def open_checkpoint_in_live_blender(self, chk: CheckpointRecord) -> None:
        exe = self.settings.blender_executable
        if not exe or not Path(exe).exists():
            QMessageBox.warning(self, "Blender Not Found", "Configure Blender executable in Settings first.")
            return
        self._run_bg_task(
            "open_checkpoint_live",
            lambda: self.bridge.launch_and_connect(exe, mode=BlenderMode.LIVE, blend_file=Path(chk.blend_path)),
            on_success=lambda _p: (
                self._update_blender_ui_state(),
                self.statusBar().showMessage(f"Opened checkpoint '{chk.label}' in Live Blender.", 5000),
            ),
            busy_message=f"Opening '{chk.label}' in Live Blender…",
        )

    def run_blender_selftest(self) -> None:
        exe = self.settings.blender_executable
        if not exe or not Path(exe).exists():
            QMessageBox.warning(self, "Blender Not Found", "No Blender executable detected.")
            return

        def _do_test() -> tuple[dict, dict]:
            tmp_bridge = BlenderBridge()
            ping = tmp_bridge.launch_and_connect(exe, mode=BlenderMode.BACKGROUND, startup_timeout=30.0)
            stats = tmp_bridge.execute_tool("inspect_mesh", timeout=20.0)
            tmp_bridge.disconnect(graceful=True)
            return ping, stats

        def _on_ok(payload: tuple[dict, dict]) -> None:
            ping, stats = payload
            QMessageBox.information(
                self,
                "Blender Self-Test Passed",
                f"Version: {ping.get('blender_version')}\n"
                f"Mode: Background Headless IPC\n"
                f"Scene Objects: {stats.get('object_count')}\n"
                f"Shutdown: Clean",
            )

        self._run_bg_task("blender_selftest", _do_test, on_success=_on_ok, busy_message="Running Blender bridge self-test…")

    # --- Settings / Telemetry / Layout ---
    def _update_blender_ui_state(self) -> None:
        self.control_bar.set_blender_status(
            self.bridge.is_connected,
            self.bridge.mode.value if self.bridge.mode else None,
            self.bridge.owned_pid,
        )

    def _on_hardware_snapshot(self, snap: HardwareSnapshot) -> None:
        self.bottom_panel.update_hardware(snap)

    def _on_blender_path_changed(self, exe: str) -> None:
        self.settings.blender_executable = exe
        self.settings.save()

    def _on_settings_saved(self, new_settings: AppSettings) -> None:
        self.settings = new_settings
        self.ai_backend.worker_python = new_settings.resolve_ai_worker_python()
        self.bottom_panel.set_vram_budget(new_settings.gpu_vram_budget_mb)
        self.gpu_manager.budget_mb = float(new_settings.gpu_vram_budget_mb)
        self.gpu_manager.reserve_mb = float(new_settings.gpu_vram_reserve_mb)
        self.render_worker.configure(
            blender_executable=new_settings.blender_executable,
            max_rss_mb=float(new_settings.render_worker_max_rss_mb),
            max_jobs=int(new_settings.render_worker_max_jobs),
            idle_timeout_s=float(new_settings.render_worker_idle_timeout_s),
        )
        self.refine_session.blender_executable = new_settings.blender_executable
        self.right_panel.refine_panel.settings = new_settings
        self.right_panel.refine_panel.update_worker_telemetry(self.render_worker.telemetry())
        self.library_page.settings = new_settings
        self.model_manager_page.settings = new_settings
        self.model_manager_page.refresh()
        self.right_panel.generation_panel.settings = new_settings
        self.right_panel.generation_panel.refresh_models()
        self.blender_page.settings = new_settings

    def _restore_layout(self) -> None:
        if self.settings.window_geometry_b64:
            try:
                self.restoreGeometry(QByteArray(base64.b64decode(self.settings.window_geometry_b64)))
            except Exception:
                pass
        if self.settings.window_state_b64:
            try:
                self.restoreState(QByteArray(base64.b64decode(self.settings.window_state_b64)))
            except Exception:
                pass

    def reset_layout(self) -> None:
        self.left_panel.setVisible(True)
        self.right_panel.setVisible(True)
        self.bottom_panel.setVisible(True)
        self.h_splitter.setSizes([240, 720, 360])
        self.v_splitter.setSizes([600, 195])

    def _show_error(self, title: str, exc: Exception, tb_text: str = "") -> None:
        logger.error("%s: %s\n%s", title, exc, tb_text or traceback.format_exc())
        QMessageBox.critical(self, title, f"{exc}\n\nCheck Bottom Panel → Console Logs or Diagnostics for details.")

    def closeEvent(self, event) -> None:
        try:
            self.settings.window_geometry_b64 = base64.b64encode(bytes(self.saveGeometry())).decode("ascii")
            self.settings.window_state_b64 = base64.b64encode(bytes(self.saveState())).decode("ascii")
            self.settings.save()
        except Exception:
            pass

        self.watchdog.stop()

        if self._gen_worker and self._gen_worker.isRunning():
            self._gen_worker.cancel()
            self._gen_worker.wait(1500)

        if self._worker and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait(1500)

        for task in list(self._bg_tasks):
            if task.isRunning():
                task.wait(1000)

        self.viewport_panel.viewport.shutdown_async_loaders(timeout_ms=1500)

        if self._hw_monitor is not None:
            self._hw_monitor.stop()
            self._hw_monitor.wait(1500)

        if self._insp_worker and self._insp_worker.isRunning():
            self._insp_worker.cancel()
            self._insp_worker.wait(1500)

        if self._refine_worker and self._refine_worker.isRunning():
            self._refine_worker.cancel()
            self._refine_worker.wait(1500)

        if self._refine_run_worker and self._refine_run_worker.isRunning():
            self._refine_run_worker.stop()
            self._refine_run_worker.wait(1500)

        if self._recon_worker and self._recon_worker.isRunning():
            self._recon_worker.cancel()
            self._recon_worker.wait(1500)

        self.ai_backend.shutdown()
        self.vision_backend.shutdown()
        self.render_worker.shutdown()

        if self.bridge.is_connected:
            self.bridge.disconnect(graceful=True)

        if self.project is not None:
            self.project.close()

        get_ui_log_handler().unsubscribe(self._log_cb)
        event.accept()
