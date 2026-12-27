"""Bottom Dock Panel: Job Progress, Operation History, Checkpoints, Console Logs, and Hardware/VRAM."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from forge3d.config.logging_setup import get_ui_log_handler
from forge3d.core.models import CheckpointRecord, HardwareSnapshot, OperationRecord
from forge3d.ui.theme import ACCENT_EMERALD, ACCENT_TEAL, ERR_CRIMSON, TEXT_SECONDARY, WARN_AMBER
from forge3d.ui.widgets.refinement_timeline_widget import RefinementTimelineWidget


class BottomPanel(QFrame):
    """Collapsible bottom dock for telemetry, checkpoints, jobs, and structured logs."""

    restore_checkpoint_requested = Signal(object)   # CheckpointRecord
    compare_checkpoint_requested = Signal(object)   # CheckpointRecord
    open_chk_live_requested = Signal(object)        # CheckpointRecord

    def __init__(self, vram_budget_mb: int = 14500, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("panel")
        self.setMinimumHeight(140)
        self._vram_budget_mb = vram_budget_mb
        self._checkpoints: list[CheckpointRecord] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 4, 6, 4)

        self.tabs = QTabWidget()
        self.refine_timeline = RefinementTimelineWidget()
        self.tabs.addTab(self._build_jobs_tab(), "Jobs && History")
        self.tabs.addTab(self._build_checkpoints_tab(), "Checkpoints")
        self.tabs.addTab(self._build_console_tab(), "Console Logs")
        self.tabs.addTab(self._build_hardware_tab(), "Hardware && VRAM")
        self.tabs.addTab(self.refine_timeline, "Refine History")
        root.addWidget(self.tabs)

        # Replay recent log entries into console
        for ts, lvl, msg in get_ui_log_handler().recent_entries()[-200:]:
            self.append_log(ts, lvl, msg)

    def _build_jobs_tab(self) -> QWidget:
        w = QWidget()
        w.setObjectName("tabPage")
        v = QVBoxLayout(w)
        v.setContentsMargins(6, 6, 6, 4)
        v.setSpacing(5)

        top = QHBoxLayout()
        self.job_label = QLabel("No active job")
        self.job_label.setStyleSheet("font-weight: 600;")
        top.addWidget(self.job_label, 1)
        self.time_label = QLabel("Elapsed: 0.0s  |  ETA: —")
        self.time_label.setObjectName("muted")
        top.addWidget(self.time_label)
        v.addLayout(top)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        v.addWidget(self.progress)

        self.ops_table = QTableWidget(0, 4)
        self.ops_table.setHorizontalHeaderLabels(["Time", "Tool", "Status", "Summary"])
        self.ops_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.ops_table.verticalHeader().setVisible(False)
        self.ops_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.ops_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.ops_table.setAlternatingRowColors(True)
        v.addWidget(self.ops_table, 1)
        return w

    def _build_checkpoints_tab(self) -> QWidget:
        w = QWidget()
        w.setObjectName("tabPage")
        v = QVBoxLayout(w)
        v.setContentsMargins(6, 6, 6, 4)

        self.chk_table = QTableWidget(0, 4)
        self.chk_table.setHorizontalHeaderLabels(["Label", "Step", "Verts / Faces", "Created"])
        self.chk_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.chk_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.chk_table.verticalHeader().setVisible(False)
        self.chk_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.chk_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.chk_table.setAlternatingRowColors(True)
        v.addWidget(self.chk_table, 1)

        btns = QHBoxLayout()
        restore_b = QPushButton("Restore Selected")
        compare_b = QPushButton("Compare as 'Before'")
        open_live_b = QPushButton("Open in Live Blender")
        restore_b.clicked.connect(lambda: self._emit_selected_chk(self.restore_checkpoint_requested))
        compare_b.clicked.connect(lambda: self._emit_selected_chk(self.compare_checkpoint_requested))
        open_live_b.clicked.connect(lambda: self._emit_selected_chk(self.open_chk_live_requested))
        btns.addWidget(restore_b)
        btns.addWidget(compare_b)
        btns.addWidget(open_live_b)
        btns.addStretch(1)
        v.addLayout(btns)
        return w

    def _build_console_tab(self) -> QWidget:
        w = QWidget()
        w.setObjectName("tabPage")
        v = QVBoxLayout(w)
        v.setContentsMargins(4, 4, 4, 4)
        self.console = QPlainTextEdit()
        self.console.setReadOnly(True)
        self.console.setMaximumBlockCount(1500)
        font = QFont("Consolas", 8.5)
        self.console.setFont(font)
        v.addWidget(self.console, 1)
        clear_btn = QPushButton("Clear Console")
        clear_btn.setFixedWidth(110)
        clear_btn.clicked.connect(self.console.clear)
        v.addWidget(clear_btn, alignment=Qt.AlignmentFlag.AlignRight)
        return w

    def _build_hardware_tab(self) -> QWidget:
        w = QWidget()
        w.setObjectName("tabPage")
        v = QVBoxLayout(w)
        v.setContentsMargins(10, 10, 10, 8)
        v.setSpacing(8)

        self.gpu_title = QLabel("GPU: Probing…")
        self.gpu_title.setStyleSheet("font-weight: 600;")
        v.addWidget(self.gpu_title)

        row_vram = QHBoxLayout()
        row_vram.addWidget(QLabel("VRAM:"), 0)
        self.vram_bar = QProgressBar()
        self.vram_bar.setRange(0, 100)
        row_vram.addWidget(self.vram_bar, 1)
        self.vram_lbl = QLabel("— / — MiB")
        self.vram_lbl.setMinimumWidth(190)
        row_vram.addWidget(self.vram_lbl)
        v.addLayout(row_vram)

        row_cpu = QHBoxLayout()
        row_cpu.addWidget(QLabel("CPU:  "), 0)
        self.cpu_bar = QProgressBar()
        self.cpu_bar.setRange(0, 100)
        row_cpu.addWidget(self.cpu_bar, 1)
        self.cpu_lbl = QLabel("— %")
        self.cpu_lbl.setMinimumWidth(190)
        row_cpu.addWidget(self.cpu_lbl)
        v.addLayout(row_cpu)

        row_ram = QHBoxLayout()
        row_ram.addWidget(QLabel("RAM:  "), 0)
        self.ram_bar = QProgressBar()
        self.ram_bar.setRange(0, 100)
        row_ram.addWidget(self.ram_bar, 1)
        self.ram_lbl = QLabel("— / — GB")
        self.ram_lbl.setMinimumWidth(190)
        row_ram.addWidget(self.ram_lbl)
        v.addLayout(row_ram)

        self.budget_lbl = QLabel(f"Configured GPU VRAM Budget: {self._vram_budget_mb:,} MiB")
        self.budget_lbl.setObjectName("muted")
        v.addWidget(self.budget_lbl)
        v.addStretch(1)
        return w

    def _emit_selected_chk(self, sig) -> None:
        row = self.chk_table.currentRow()
        if 0 <= row < len(self._checkpoints):
            sig.emit(self._checkpoints[row])

    # --- Update API ---
    def update_job_progress(self, done: int, total: int, label: str, elapsed: float, eta: float | None) -> None:
        if total <= 0:
            self.progress.setRange(0, 0)
            self.job_label.setText(label)
        else:
            self.progress.setRange(0, 100)
            pct = int(round((done / total) * 100))
            self.progress.setValue(max(0, min(100, pct)))
            self.job_label.setText(f"[{done}/{total}] {label}")
        eta_txt = f"{eta:.1f}s" if eta is not None else "estimating…"
        self.time_label.setText(f"Elapsed: {elapsed:.1f}s  |  ETA: {eta_txt}")

    def set_job_summary(self, text: str, completed: bool | None = None, elapsed: float | None = None) -> None:
        self.job_label.setText(text)
        if completed is True:
            self.progress.setRange(0, 100)
            self.progress.setValue(100)
            el_txt = f"{elapsed:.1f}s" if elapsed is not None else self.time_label.text().split("|")[0].replace("Elapsed:", "").strip()
            self.time_label.setText(f"Elapsed: {el_txt}  |  Done")
        elif completed is False:
            self.progress.setRange(0, 100)
            self.progress.setValue(0)
            el_txt = f"{elapsed:.1f}s" if elapsed is not None else self.time_label.text().split("|")[0].replace("Elapsed:", "").strip()
            state_lbl = "Cancelled" if "cancel" in text.lower() else "Failed"
            self.time_label.setText(f"Elapsed: {el_txt}  |  {state_lbl}")

    def set_operations(self, ops: list[OperationRecord]) -> None:
        self.ops_table.setRowCount(len(ops))
        for r, op in enumerate(ops):
            ts = op.created_at[11:19] if len(op.created_at) >= 19 else op.created_at
            self.ops_table.setItem(r, 0, QTableWidgetItem(ts))
            self.ops_table.setItem(r, 1, QTableWidgetItem(op.tool_name))
            st_item = QTableWidgetItem(op.status)
            if op.status == "ok":
                st_item.setForeground(QColor(ACCENT_EMERALD))
            elif op.status == "error":
                st_item.setForeground(QColor(ERR_CRIMSON))
            elif op.status == "cancelled":
                st_item.setForeground(QColor(WARN_AMBER))
            self.ops_table.setItem(r, 2, st_item)
            dur = f" [{op.duration_ms:.0f} ms]" if op.duration_ms > 0 else ""
            self.ops_table.setItem(r, 3, QTableWidgetItem(f"{op.summary}{dur}"))

    def set_checkpoints(self, checkpoints: list[CheckpointRecord]) -> None:
        self._checkpoints = list(checkpoints)
        self.chk_table.setRowCount(len(checkpoints))
        for r, chk in enumerate(checkpoints):
            ts = chk.created_at[11:19] if len(chk.created_at) >= 19 else chk.created_at
            self.chk_table.setItem(r, 0, QTableWidgetItem(chk.label))
            self.chk_table.setItem(r, 1, QTableWidgetItem(chk.step_name or "—"))
            self.chk_table.setItem(r, 2, QTableWidgetItem(f"{chk.vertex_count:,} / {chk.face_count:,}"))
            self.chk_table.setItem(r, 3, QTableWidgetItem(ts))

    def append_log(self, ts: str, level: str, message: str) -> None:
        color = {
            "INFO": TEXT_SECONDARY,
            "WARNING": WARN_AMBER,
            "ERROR": ERR_CRIMSON,
            "CRITICAL": "#FF6B6B",
            "DEBUG": "#6C7682",
        }.get(level, TEXT_SECONDARY)
        cursor = self.console.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        fmt = QTextCharFormat()
        fmt.setForeground(QColor(color))
        cursor.insertText(f"[{ts}] [{level:<7}] {message}\n", fmt)
        self.console.setTextCursor(cursor)
        self.console.ensureCursorVisible()

    def set_vram_budget(self, budget_mb: int) -> None:
        self._vram_budget_mb = budget_mb
        self.budget_lbl.setText(f"Configured GPU VRAM Budget: {budget_mb:,} MiB")

    def update_hardware(self, snap: HardwareSnapshot) -> None:
        self.cpu_bar.setValue(int(round(snap.cpu_percent)))
        self.cpu_lbl.setText(f"{snap.cpu_percent:.1f}% CPU")
        self.ram_bar.setValue(int(round(snap.ram_percent)))
        self.ram_lbl.setText(f"{snap.ram_used_gb:.1f} / {snap.ram_total_gb:.1f} GB ({snap.ram_percent:.0f}%)")
        if snap.gpu_available and snap.vram_total_mb > 0:
            temp = f"  |  {snap.gpu_temp_c:.0f}°C" if snap.gpu_temp_c is not None else ""
            self.gpu_title.setText(f"GPU: {snap.gpu_name}  |  Util: {snap.gpu_util_percent:.0f}%{temp}")
            pct = int(round((snap.vram_used_mb / snap.vram_total_mb) * 100))
            self.vram_bar.setValue(pct)
            self.vram_lbl.setText(f"{snap.vram_used_mb:.0f} / {snap.vram_total_mb:.0f} MiB ({snap.vram_free_mb:.0f} free)")
            if snap.vram_used_mb > self._vram_budget_mb:
                self.vram_bar.setStyleSheet(f"QProgressBar::chunk {{ background-color: {ERR_CRIMSON}; }}")
            else:
                self.vram_bar.setStyleSheet(f"QProgressBar::chunk {{ background-color: {ACCENT_TEAL}; }}")
        else:
            self.gpu_title.setText("GPU: NVIDIA telemetry unavailable")
            self.vram_bar.setValue(0)
            self.vram_lbl.setText("n/a")
