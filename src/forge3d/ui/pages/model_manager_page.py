"""Upgraded Model Manager page displaying full metadata, disk usage, license links, and install lifecycle."""

from __future__ import annotations

import os

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from forge3d.config.settings import AppSettings
from forge3d.generation.backends.base import GenerationBackendAdapter
from forge3d.models.catalog import LocalModelEntry
from forge3d.models.downloader import ModelDownloadWorker
from forge3d.models.manager import ModelManagerService
from forge3d.ui.theme import ACCENT_EMERALD, ACCENT_TEAL, ERR_CRIMSON, TEXT_MUTED, WARN_AMBER
from forge3d.ui.widgets.model_install_dialog import ModelInstallConfirmDialog


class ModelManagerPage(QWidget):
    models_updated = Signal()
    load_model_requested = Signal(str)
    unload_model_requested = Signal()

    def __init__(self, settings: AppSettings, backend: GenerationBackendAdapter | None = None, parent=None) -> None:
        super().__init__(parent)
        self.settings = settings
        self.backend = backend
        self._entries: list[LocalModelEntry] = []
        self._dl_worker: ModelDownloadWorker | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        hdr = QHBoxLayout()
        title = QLabel("Local AI Model Manager")
        title.setObjectName("pageTitle")
        hdr.addWidget(title)
        hdr.addStretch(1)
        self.ai_env_lbl = QLabel("")
        self.ai_env_lbl.setObjectName("secondary")
        hdr.addWidget(self.ai_env_lbl)
        refresh_b = QPushButton("Rescan Models Dir")
        refresh_b.clicked.connect(self.refresh)
        hdr.addWidget(refresh_b)
        root.addLayout(hdr)

        note = QLabel(
            "Model weights are stored locally under your configured Models Directory (no duplicate HF caches). "
            "Forge3D always shows exact file sizes, destination, free space, and license terms and asks for "
            "confirmation before downloading."
        )
        note.setObjectName("secondary")
        note.setWordWrap(True)
        root.addWidget(note)

        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels(
            ["Model", "Developer", "Version", "Views", "Download", "Disk Used", "Est. VRAM", "Status"]
        )
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(7, QHeaderView.ResizeMode.ResizeToContents)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.itemSelectionChanged.connect(self._on_select)
        root.addWidget(self.table, 1)

        # Detail Inspector Box
        det_grp = QGroupBox("Selected Model Details")
        dv = QVBoxLayout(det_grp)
        self.detail_lbl = QLabel("Select a model to inspect description, outputs, dependencies, license, and compatibility.")
        self.detail_lbl.setWordWrap(True)
        self.detail_lbl.setOpenExternalLinks(True)
        self.detail_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        dv.addWidget(self.detail_lbl)
        root.addWidget(det_grp)

        # Progress bar (shown during download / verification)
        self.dl_status_lbl = QLabel("")
        self.dl_status_lbl.setObjectName("muted")
        self.dl_status_lbl.setVisible(False)
        root.addWidget(self.dl_status_lbl)

        self.dl_progress = QProgressBar()
        self.dl_progress.setRange(0, 100)
        self.dl_progress.setVisible(False)
        root.addWidget(self.dl_progress)

        # Action Controls
        btns = QHBoxLayout()
        self.install_btn = QPushButton("Install / Download…")
        self.install_btn.setObjectName("primaryBtn")
        self.cancel_dl_btn = QPushButton("Cancel Download")
        self.cancel_dl_btn.setEnabled(False)
        self.resume_btn = QPushButton("Resume Download")
        self.verify_btn = QPushButton("Verify Installation")
        self.load_btn = QPushButton("Load Model")
        self.unload_btn = QPushButton("Unload Model")
        self.remove_btn = QPushButton("Remove Model")
        self.open_dir_btn = QPushButton("Open Model Dir")

        self.install_btn.clicked.connect(self._on_install)
        self.cancel_dl_btn.clicked.connect(self._on_cancel_download)
        self.resume_btn.clicked.connect(self._on_install)
        self.verify_btn.clicked.connect(self._on_verify)
        self.load_btn.clicked.connect(self._on_load)
        self.unload_btn.clicked.connect(self.unload_model_requested.emit)
        self.remove_btn.clicked.connect(self._on_remove)
        self.open_dir_btn.clicked.connect(self._on_open_dir)

        for b in (
            self.install_btn,
            self.cancel_dl_btn,
            self.resume_btn,
            self.verify_btn,
            self.load_btn,
            self.unload_btn,
            self.remove_btn,
            self.open_dir_btn,
        ):
            btns.addWidget(b)
        btns.addStretch(1)
        root.addLayout(btns)

        self.refresh()

    def _service(self) -> ModelManagerService:
        return ModelManagerService(self.settings.resolve_models_dir())

    def _selected_entry(self) -> LocalModelEntry | None:
        row = self.table.currentRow()
        if 0 <= row < len(self._entries):
            return self._entries[row]
        return None

    def refresh(self) -> None:
        ai_py = self.settings.resolve_ai_worker_python()
        if ai_py.exists():
            self.ai_env_lbl.setText(f"AI Worker: Ready ({ai_py.parent.parent.name})")
            self.ai_env_lbl.setStyleSheet(f"color: {ACCENT_EMERALD}; font-weight: 600;")
        else:
            self.ai_env_lbl.setText("AI Worker: .venv-ai not found (run scripts/setup_ai_venv.ps1)")
            self.ai_env_lbl.setStyleSheet(f"color: {WARN_AMBER}; font-weight: 600;")

        loaded_id = self.backend.loaded_model_id() if self.backend else ""
        self._entries = self._service().list_models(gpu_vram_gb=16.0)
        prev_row = self.table.currentRow()
        self.table.setRowCount(len(self._entries))

        status_labels = {
            "not_installed": ("Not installed", TEXT_MUTED),
            "partial_download": ("Partial (Resumable)", WARN_AMBER),
            "installed_unverified": ("Installed (Unverified)", WARN_AMBER),
            "installed_verified": ("Installed (Verified)", ACCENT_EMERALD),
        }

        for r, e in enumerate(self._entries):
            self.table.setItem(r, 0, QTableWidgetItem(e.display_name))
            self.table.setItem(r, 1, QTableWidgetItem(e.provider))
            self.table.setItem(r, 2, QTableWidgetItem(e.version))
            self.table.setItem(r, 3, QTableWidgetItem(", ".join(e.supported_views)))
            dl_txt = f"{e.estimated_download_gb:.2f} GiB" if e.files else f"~{e.estimated_download_gb:.1f} GB"
            self.table.setItem(r, 4, QTableWidgetItem(dl_txt))
            disk_txt = f"{e.disk_usage_gb:.2f} GiB" if e.disk_usage_gb > 0 else "—"
            self.table.setItem(r, 5, QTableWidgetItem(disk_txt))

            vram_item = QTableWidgetItem(f"~{e.estimated_vram_gb:.1f} GB")
            if "fits-vram" in e.tags:
                vram_item.setForeground(QColor(ACCENT_EMERALD))
            elif "tight-vram" in e.tags:
                vram_item.setForeground(QColor(WARN_AMBER))
            self.table.setItem(r, 6, vram_item)

            if loaded_id and e.model_id == loaded_id:
                st_txt, st_col = "Loaded in VRAM", ACCENT_TEAL
            elif not e.installable_in_current_phase:
                st_txt, st_col = e.phase_available, TEXT_MUTED
            else:
                st_txt, st_col = status_labels.get(e.install_status, (e.install_status, TEXT_MUTED))
            st_item = QTableWidgetItem(st_txt)
            st_item.setForeground(QColor(st_col))
            self.table.setItem(r, 7, st_item)

        if 0 <= prev_row < len(self._entries):
            self.table.selectRow(prev_row)
        elif self._entries:
            self.table.selectRow(0)
        self._update_buttons()

    def _on_select(self) -> None:
        e = self._selected_entry()
        if e is None:
            self._update_buttons()
            return
        deps = ", ".join(e.required_dependencies) if e.required_dependencies else "See repository"
        outs = ", ".join(e.output_types)
        src_link = f"<a style='color:#35B3A4;' href='{e.source_url or e.repository}'>{e.source_url or e.repository}</a>"
        hf_link = f" | <a style='color:#35B3A4;' href='{e.hf_repo_url}'>HuggingFace</a>" if e.hf_repo_url else ""
        lic_link = (
            f"<a style='color:#35B3A4;' href='{e.license_url}'>{e.license_name}</a>"
            if e.license_url
            else e.license_name
        )
        self.detail_lbl.setText(
            f"<b>{e.display_name}</b> ({e.version}) — {e.description}<br>"
            f"<b>Outputs:</b> {outs} &nbsp;|&nbsp; <b>Compatibility:</b> {e.windows_compatibility}<br>"
            f"<b>Dependencies:</b> {deps}<br>"
            f"<b>License:</b> {lic_link} — {e.license_notes}<br>"
            f"<b>Source:</b> {src_link}{hf_link}<br>"
            f"<b>Notes:</b> {e.notes}"
        )
        self._update_buttons()

    def _update_buttons(self) -> None:
        e = self._selected_entry()
        downloading = self._dl_worker is not None and self._dl_worker.isRunning()
        loaded_id = self.backend.loaded_model_id() if self.backend else ""

        self.cancel_dl_btn.setEnabled(downloading)
        if e is None or downloading:
            for b in (self.install_btn, self.resume_btn, self.verify_btn, self.load_btn, self.remove_btn):
                b.setEnabled(False)
            self.unload_btn.setEnabled(bool(loaded_id) and not downloading)
            self.open_dir_btn.setEnabled(e is not None)
            return

        can_install = e.installable_in_current_phase and not e.installed
        self.install_btn.setEnabled(can_install and e.install_status != "partial_download")
        self.resume_btn.setEnabled(e.installable_in_current_phase and e.install_status == "partial_download")
        self.verify_btn.setEnabled(e.installable_in_current_phase and e.installed)
        self.load_btn.setEnabled(
            e.installable_in_current_phase and e.installed and e.model_role != "runtime" and loaded_id != e.model_id
        )
        self.unload_btn.setEnabled(bool(loaded_id))
        self.remove_btn.setEnabled(e.install_status != "not_installed" and e.installable_in_current_phase)
        self.open_dir_btn.setEnabled(True)

    def _on_install(self) -> None:
        e = self._selected_entry()
        if e is None or not e.installable_in_current_phase:
            return
        svc = self._service()
        plan = svc.build_download_plan(e.model_id)
        dlg = ModelInstallConfirmDialog(plan, self)
        if not dlg.exec():
            return

        self.dl_status_lbl.setText(f"Starting download for {e.display_name}…")
        self.dl_status_lbl.setVisible(True)
        self.dl_progress.setValue(0)
        self.dl_progress.setVisible(True)

        self._dl_worker = ModelDownloadWorker(e, self.settings.resolve_models_dir(), parent=self)
        self._dl_worker.progress_changed.connect(self._on_dl_progress)
        self._dl_worker.finished_result.connect(self._on_dl_finished)
        self._dl_worker.start()
        self._update_buttons()

    def _on_cancel_download(self) -> None:
        if self._dl_worker and self._dl_worker.isRunning():
            self._dl_worker.cancel()
            self.dl_status_lbl.setText("Cancelling download (partial file preserved for Resume)…")

    def _on_dl_progress(self, msg: str, done: int, total: int) -> None:
        pct = int(round((done / total) * 100)) if total > 0 else 0
        self.dl_progress.setValue(max(0, min(100, pct)))
        self.dl_status_lbl.setText(f"{msg} — {done / (1024**3):.2f} / {total / (1024**3):.2f} GiB ({pct}%)")

    def _on_dl_finished(self, ok: bool, cancelled: bool, message: str) -> None:
        self.dl_status_lbl.setText(message)
        if ok:
            self.dl_progress.setValue(100)
            self.dl_status_lbl.setStyleSheet(f"color: {ACCENT_EMERALD};")
            QMessageBox.information(self, "Model Installed & Verified", message)
        elif cancelled:
            self.dl_status_lbl.setStyleSheet(f"color: {WARN_AMBER};")
        else:
            self.dl_status_lbl.setStyleSheet(f"color: {ERR_CRIMSON};")
            QMessageBox.warning(self, "Model Download Failed", message)
        self.refresh()
        self.models_updated.emit()

    def _on_verify(self) -> None:
        from forge3d.ui.async_tasks import BackgroundTaskWorker

        e = self._selected_entry()
        if e is None:
            return
        if getattr(self, "_verify_worker", None) is not None and self._verify_worker.isRunning():
            return
        self.verify_btn.setEnabled(False)
        self.dl_status_lbl.setVisible(True)
        self.dl_status_lbl.setStyleSheet("")
        self.dl_status_lbl.setText(f"Verifying SHA-256 & header for {e.display_name}…")

        svc = self._service()
        worker = BackgroundTaskWorker(
            f"verify_{e.model_id}",
            lambda mid=e.model_id: svc.verify_model(mid),
            parent=self,
        )
        self._verify_worker = worker

        def _ok(res) -> None:
            self.dl_status_lbl.setText(res.message)
            if res.ok:
                self.dl_status_lbl.setStyleSheet(f"color: {ACCENT_EMERALD};")
                QMessageBox.information(self, "Verification Passed", f"{e.display_name}:\n{res.message}")
            else:
                self.dl_status_lbl.setStyleSheet(f"color: {ERR_CRIMSON};")
                QMessageBox.warning(self, "Verification Failed", f"{e.display_name}:\n{res.message}")
            self.refresh()
            self.models_updated.emit()

        def _err(msg: str, _tb: str) -> None:
            self.dl_status_lbl.setText(f"Verification error: {msg}")
            self.dl_status_lbl.setStyleSheet(f"color: {ERR_CRIMSON};")
            QMessageBox.warning(self, "Verification Error", msg)
            self.refresh()

        worker.task_succeeded.connect(_ok)
        worker.task_failed.connect(_err)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _on_load(self) -> None:
        e = self._selected_entry()
        if e is not None:
            self.load_model_requested.emit(e.model_id)

    def _on_remove(self) -> None:
        e = self._selected_entry()
        if e is None:
            return
        ans = QMessageBox.question(
            self,
            "Remove Model Files",
            f"Delete all local files for '{e.display_name}' from:\n{e.model_dir(self.settings.resolve_models_dir())}?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        if self.backend and self.backend.is_model_loaded(e.model_id):
            self.unload_model_requested.emit()
        self._service().remove_model(e.model_id)
        self.refresh()
        self.models_updated.emit()

    def _on_open_dir(self) -> None:
        e = self._selected_entry()
        target = e.model_dir(self.settings.resolve_models_dir()) if e else self.settings.resolve_models_dir()
        target.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(str(target))  # type: ignore[attr-defined]
        else:
            QDesktopServices.openUrl(f"file://{target}")
