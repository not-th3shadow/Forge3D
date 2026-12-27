"""Persistent branching refinement checkpoint timeline & rejection history widget."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from forge3d.refinement.session import RejectionEntry, TimelineEntry
from forge3d.ui.theme import ACCENT_EMERALD, ACCENT_TEAL, ERR_CRIMSON, TEXT_MUTED, WARN_AMBER


def _format_metrics_delta(entry: TimelineEntry) -> str:
    if entry.is_original:
        return "Baseline"
    mb, ma = entry.metrics_before or {}, entry.metrics_after or {}
    parts: list[str] = []
    if "degenerate_triangles" in mb and "degenerate_triangles" in ma:
        db, da = int(mb["degenerate_triangles"]), int(ma["degenerate_triangles"])
        if db != da:
            parts.append(f"deg {db}→{da}")
    if "duplicate_vertices" in mb and "duplicate_vertices" in ma:
        vb, va = int(mb["duplicate_vertices"]), int(ma["duplicate_vertices"])
        if vb != va:
            parts.append(f"dup {vb}→{va}")
    if "mean_iou" in mb and "mean_iou" in ma:
        ib, ia = float(mb["mean_iou"]), float(ma["mean_iou"])
        if abs(ia - ib) >= 0.001:
            parts.append(f"IoU {ib:.3f}→{ia:.3f}")
    if not parts and ma:
        parts.append(f"{int(ma.get('vertex_count', 0)):,}v")
    return " · ".join(parts) if parts else "—"


class RejectionHistoryDialog(QDialog):
    """Displays previously rejected or rolled-back repair proposals and their reasons."""

    def __init__(self, rejections: list[RejectionEntry], parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Rejected & Rolled-Back Proposals")
        self.resize(740, 360)
        root = QVBoxLayout(self)

        lbl = QLabel(
            f"{len(rejections)} rejected or rolled-back proposal attempt(s). "
            "Rejected attempts never modified the active accepted checkpoint."
        )
        lbl.setObjectName("muted")
        lbl.setWordWrap(True)
        root.addWidget(lbl)

        table = QTableWidget(len(rejections), 5)
        table.setHorizontalHeaderLabels(["Time", "Defect", "Operation", "Outcome", "Reason"])
        table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        table.setAlternatingRowColors(True)

        for r, rej in enumerate(rejections):
            ts = rej.created_at[11:19] if len(rej.created_at) >= 19 else rej.created_at
            table.setItem(r, 0, QTableWidgetItem(ts))
            table.setItem(r, 1, QTableWidgetItem(rej.defect_class))
            table.setItem(r, 2, QTableWidgetItem(f"{rej.operation_name} ({rej.risk_tier})"))
            st = QTableWidgetItem(rej.outcome)
            st.setForeground(QColor(ERR_CRIMSON if rej.outcome in ("rejected", "rolled_back") else WARN_AMBER))
            table.setItem(r, 3, st)
            table.setItem(r, 4, QTableWidgetItem(rej.reason))

        root.addWidget(table, 1)
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btns.rejected.connect(self.reject)
        root.addWidget(btns)


class RefinementTimelineWidget(QWidget):
    """Bottom-dock branching timeline for restoring, comparing, and saving refined versions."""

    restore_entry_requested = Signal(str)           # entry_id
    return_original_requested = Signal()
    compare_entries_requested = Signal(str, str)    # before_id, after_id
    save_version_requested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("tabPage")
        self._entries: list[TimelineEntry] = []
        self._rejections: list[RejectionEntry] = []
        self._active_id: str = ""

        v = QVBoxLayout(self)
        v.setContentsMargins(6, 6, 6, 4)
        v.setSpacing(5)

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["State", "Version / Operation", "Target", "Outcome", "Metrics Delta", "Approval", "Time"]
        )
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.ExtendedSelection)
        self.table.setAlternatingRowColors(True)
        v.addWidget(self.table, 1)

        btns = QHBoxLayout()
        btns.setSpacing(5)
        self.restore_btn = QPushButton("Restore Checkpoint")
        self.orig_btn = QPushButton("Return to Original")
        self.compare_btn = QPushButton("Compare Selected")
        self.save_ver_btn = QPushButton("Save as Version…")
        self.save_ver_btn.setObjectName("primaryBtn")
        self.rej_btn = QPushButton("Rejection History (0)")

        self.restore_btn.clicked.connect(self._on_restore)
        self.orig_btn.clicked.connect(self.return_original_requested.emit)
        self.compare_btn.clicked.connect(self._on_compare)
        self.save_ver_btn.clicked.connect(self.save_version_requested.emit)
        self.rej_btn.clicked.connect(self._on_show_rejections)

        for b in (self.restore_btn, self.orig_btn, self.compare_btn, self.save_ver_btn, self.rej_btn):
            btns.addWidget(b)
        btns.addStretch(1)
        v.addLayout(btns)

    def set_timeline(
        self,
        entries: list[TimelineEntry],
        active_id: str = "",
        rejections: list[RejectionEntry] | None = None,
    ) -> None:
        self._entries = list(entries)
        self._active_id = active_id
        if rejections is not None:
            self._rejections = list(rejections)
        self.rej_btn.setText(f"Rejection History ({len(self._rejections)})")

        id_to_idx = {e.id: i for i, e in enumerate(self._entries)}
        self.table.setRowCount(len(self._entries))
        for r, e in enumerate(self._entries):
            is_act = e.id == self._active_id
            state_txt = "● ACTIVE" if is_act else ("◆ ORIG" if e.is_original else "○")
            st_item = QTableWidgetItem(state_txt)
            st_item.setForeground(QColor(ACCENT_TEAL if is_act else (ACCENT_EMERALD if e.is_original else TEXT_MUTED)))
            self.table.setItem(r, 0, st_item)

            branch = ""
            if e.parent_id and e.parent_id in id_to_idx and id_to_idx[e.parent_id] != r - 1:
                branch = f" [from v{id_to_idx[e.parent_id]:02d}]"
            self.table.setItem(r, 1, QTableWidgetItem(f"{e.label}{branch}"))
            self.table.setItem(r, 2, QTableWidgetItem(e.target_region or "Global"))

            out_item = QTableWidgetItem(e.outcome)
            if e.outcome == "fully_repaired":
                out_item.setForeground(QColor(ACCENT_EMERALD))
            elif e.outcome == "improved_but_incomplete":
                out_item.setForeground(QColor(WARN_AMBER))
            elif e.outcome in ("rejected", "rolled_back"):
                out_item.setForeground(QColor(ERR_CRIMSON))
            self.table.setItem(r, 3, out_item)
            self.table.setItem(r, 4, QTableWidgetItem(_format_metrics_delta(e)))
            self.table.setItem(r, 5, QTableWidgetItem(e.approval_source or "—"))
            ts = e.created_at[11:19] if len(e.created_at) >= 19 else e.created_at
            self.table.setItem(r, 6, QTableWidgetItem(ts))

        if not self._entries:
            self.restore_btn.setEnabled(False)
            self.orig_btn.setEnabled(False)
            self.compare_btn.setEnabled(False)
            self.save_ver_btn.setEnabled(False)
        else:
            self.restore_btn.setEnabled(True)
            self.orig_btn.setEnabled(True)
            self.compare_btn.setEnabled(len(self._entries) >= 2)
            self.save_ver_btn.setEnabled(True)

    def _on_restore(self) -> None:
        row = self.table.currentRow()
        if 0 <= row < len(self._entries):
            self.restore_entry_requested.emit(self._entries[row].id)

    def _on_compare(self) -> None:
        rows = sorted({idx.row() for idx in self.table.selectedIndexes()})
        if len(rows) >= 2:
            self.compare_entries_requested.emit(self._entries[rows[0]].id, self._entries[rows[-1]].id)
        elif len(rows) == 1 and self._entries:
            # Compare selected against active (or original if selected IS active)
            sel = self._entries[rows[0]]
            other = next((e for e in self._entries if e.id != sel.id and e.id == self._active_id), None)
            if other is None:
                other = next((e for e in self._entries if e.id != sel.id), None)
            if other is not None:
                self.compare_entries_requested.emit(sel.id, other.id)
        elif len(self._entries) >= 2:
            self.compare_entries_requested.emit(self._entries[0].id, self._entries[-1].id)
        else:
            QMessageBox.information(self, "Compare Checkpoints", "At least two checkpoints are needed to compare.")

    def _on_show_rejections(self) -> None:
        dlg = RejectionHistoryDialog(self._rejections, self)
        dlg.exec()
