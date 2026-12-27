"""Application Settings page (paths, retention, GPU VRAM budget, Blender defaults)."""

from __future__ import annotations

import os

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from forge3d.config.settings import AppSettings


class SettingsPage(QWidget):
    settings_saved = Signal(object)

    def __init__(self, settings: AppSettings, parent=None) -> None:
        super().__init__(parent)
        self.settings = settings

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(12)

        title = QLabel("Application Settings")
        title.setObjectName("pageTitle")
        root.addWidget(title)

        form = QFormLayout()
        form.setSpacing(10)

        self.projects_dir = self._path_picker(settings.default_projects_dir)
        self.export_dir = self._path_picker(settings.default_export_dir)
        self.models_dir = self._path_picker(settings.models_dir)
        self.blender_exe = self._path_picker(settings.blender_executable, is_file=True)
        self.ai_worker_py = self._path_picker(settings.ai_worker_python, is_file=True)
        self.ai_worker_py[1].setPlaceholderText("Auto-detect D:\\Forge3D\\.venv-ai\\Scripts\\python.exe")

        self.chk_retention = QSpinBox()
        self.chk_retention.setRange(2, 200)
        self.chk_retention.setValue(settings.checkpoint_retention_count)

        self.vram_budget = QSpinBox()
        self.vram_budget.setRange(2048, 131072)
        self.vram_budget.setSingleStep(512)
        self.vram_budget.setSuffix(" MiB")
        self.vram_budget.setValue(settings.gpu_vram_budget_mb)

        self.vram_reserve = QSpinBox()
        self.vram_reserve.setRange(512, 16384)
        self.vram_reserve.setSingleStep(256)
        self.vram_reserve.setSuffix(" MiB")
        self.vram_reserve.setValue(settings.gpu_vram_reserve_mb)

        self.worker_max_rss = QSpinBox()
        self.worker_max_rss.setRange(512, 16384)
        self.worker_max_rss.setSingleStep(256)
        self.worker_max_rss.setSuffix(" MB")
        self.worker_max_rss.setValue(settings.render_worker_max_rss_mb)

        self.worker_max_jobs = QSpinBox()
        self.worker_max_jobs.setRange(4, 500)
        self.worker_max_jobs.setValue(settings.render_worker_max_jobs)

        self.vision_backend = QComboBox()
        self.vision_backend.addItem("llama.cpp CUDA GGUF (Recommended)", "llamacpp_local")
        self.vision_backend.addItem("Transformers .venv-vision (Alt)", "transformers_vision_local")
        vidx = self.vision_backend.findData(settings.vision_backend_type)
        if vidx >= 0:
            self.vision_backend.setCurrentIndex(vidx)

        self.llama_server_path = self._path_picker(settings.llama_server_path, is_file=True)
        if os.name == "nt":
            self.llama_server_path[1].setPlaceholderText(
                "Auto-detect H:\\Forge3D\\Models\\runtime\\llama_cpp_bin\\llama-server.exe"
            )
            server_label = "llama-server.exe:"
        else:
            self.llama_server_path[1].setPlaceholderText(
                "Auto-detect llama-server or unified 'llama' CLI on PATH (e.g. ~/.local/bin/llama)"
            )
            server_label = "llama-server / llama:"

        self.llama_server_url = QLineEdit(settings.llama_server_url)
        self.llama_server_url.setPlaceholderText("Attach mode: e.g. http://127.0.0.1:8081 (external llama-server)")

        self.llama_server_api_key = QLineEdit(settings.llama_server_api_key)
        self.llama_server_api_key.setPlaceholderText("API key for the external server (--api-key), if required")

        self.pref_mode = QComboBox()
        self.pref_mode.addItem("Background Headless", "background")
        self.pref_mode.addItem("Live GUI", "live")
        idx = self.pref_mode.findData(settings.preferred_blender_mode)
        if idx >= 0:
            self.pref_mode.setCurrentIndex(idx)

        self.auto_chk = QCheckBox("Automatically save checkpoints after each workflow step")
        self.auto_chk.setChecked(settings.auto_checkpoint_steps)
        self.auto_unload = QCheckBox("Automatically unload AI model weights from VRAM after generation")
        self.auto_unload.setChecked(settings.auto_unload_ai_model)
        self.low_vram_default = QCheckBox("Default to Low-VRAM CPU offload for AI generation")
        self.low_vram_default.setChecked(settings.low_vram_cpu_offload)

        form.addRow("Default Projects Dir:", self.projects_dir[0])
        form.addRow("Default Export Dir:", self.export_dir[0])
        form.addRow("Local AI Models Dir:", self.models_dir[0])
        form.addRow("AI Worker Python:", self.ai_worker_py[0])
        form.addRow("Blender Executable:", self.blender_exe[0])
        form.addRow("Checkpoint Retention:", self.chk_retention)
        form.addRow("GPU VRAM Budget:", self.vram_budget)
        form.addRow("GPU VRAM Reserve:", self.vram_reserve)
        form.addRow("Render Worker Max RSS:", self.worker_max_rss)
        form.addRow("Render Worker Max Jobs:", self.worker_max_jobs)
        form.addRow("Vision Backend:", self.vision_backend)
        form.addRow(server_label, self.llama_server_path[0])
        form.addRow("llama-server URL (attach):", self.llama_server_url)
        form.addRow("llama-server API key (attach):", self.llama_server_api_key)
        form.addRow("Preferred Blender Mode:", self.pref_mode)
        form.addRow("", self.auto_chk)
        form.addRow("", self.auto_unload)
        form.addRow("", self.low_vram_default)
        root.addLayout(form)

        save_btn = QPushButton("Save Settings")
        save_btn.setObjectName("primaryBtn")
        save_btn.setFixedWidth(150)
        save_btn.clicked.connect(self._save)
        root.addWidget(save_btn)
        root.addStretch(1)

    def _path_picker(self, initial: str, is_file: bool = False) -> tuple[QWidget, QLineEdit]:
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        edit = QLineEdit(initial)
        btn = QPushButton("Browse…")

        def _pick() -> None:
            if is_file:
                p, _ = QFileDialog.getOpenFileName(self, "Select File", edit.text())
            else:
                p = QFileDialog.getExistingDirectory(self, "Select Directory", edit.text())
            if p:
                edit.setText(p)

        btn.clicked.connect(_pick)
        h.addWidget(edit, 1)
        h.addWidget(btn)
        return w, edit

    def _save(self) -> None:
        self.settings.default_projects_dir = self.projects_dir[1].text().strip()
        self.settings.default_export_dir = self.export_dir[1].text().strip()
        self.settings.models_dir = self.models_dir[1].text().strip()
        self.settings.ai_worker_python = self.ai_worker_py[1].text().strip()
        self.settings.blender_executable = self.blender_exe[1].text().strip()
        self.settings.checkpoint_retention_count = self.chk_retention.value()
        self.settings.gpu_vram_budget_mb = self.vram_budget.value()
        self.settings.gpu_vram_reserve_mb = self.vram_reserve.value()
        self.settings.render_worker_max_rss_mb = self.worker_max_rss.value()
        self.settings.render_worker_max_jobs = self.worker_max_jobs.value()
        self.settings.vision_backend_type = self.vision_backend.currentData()
        self.settings.llama_server_path = self.llama_server_path[1].text().strip()
        self.settings.llama_server_url = self.llama_server_url.text().strip()
        self.settings.llama_server_api_key = self.llama_server_api_key.text().strip()
        self.settings.preferred_blender_mode = self.pref_mode.currentData()
        self.settings.auto_checkpoint_steps = self.auto_chk.isChecked()
        self.settings.auto_unload_ai_model = self.auto_unload.isChecked()
        self.settings.low_vram_cpu_offload = self.low_vram_default.isChecked()
        path = self.settings.save()
        self.settings_saved.emit(self.settings)
        QMessageBox.information(self, "Settings Saved", f"Settings saved atomically to:\n{path}")
