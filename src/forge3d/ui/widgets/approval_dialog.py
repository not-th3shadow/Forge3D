"""Human-supervision dialogs for Milestone 4D: Repair Approval, Protected Regions & Sync Conflict."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
)

from forge3d.core.models import new_id
from forge3d.refinement.schemas import ProtectedRegionSpec
from forge3d.refinement.session import ProposalViewItem
from forge3d.ui.theme import ACCENT_TEAL, ERR_CRIMSON, WARN_AMBER


class RepairApprovalDialog(QDialog):
    """Explicit operation-specific approval dialog for T2 / Approve-Each repair previews."""

    def __init__(self, item: ProposalViewItem, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Approve Repair Preview — {item.risk_tier or 'T?'}")
        self.setMinimumWidth(460)
        self.item = item

        root = QVBoxLayout(self)
        root.setSpacing(10)

        hdr = QLabel(f"{item.title}  ({item.risk_tier or 'Advisory'})")
        hdr.setStyleSheet("font-size: 11pt; font-weight: 700;")
        hdr.setWordWrap(True)
        root.addWidget(hdr)

        form = QFormLayout()
        form.setSpacing(6)
        form.addRow("Region:", QLabel(item.region_label))
        form.addRow("Evidence:", QLabel(f"{item.source_label} · {item.evidence_quality}"))
        form.addRow("Localization:", QLabel(item.localization_class))
        form.addRow("Operation:", QLabel(f"{item.operation_label} ({item.operation_name})"))
        form.addRow("Expected Gain:", self._wrap(item.expected_improvement))
        form.addRow("Protected:", self._wrap(item.protected_summary))
        root.addLayout(form)

        if item.risk_tier == "T2":
            warn = QLabel(
                "This is a T2 shape-modifying operation. It runs in an isolated working copy first "
                "for preview only. Accepting or rejecting stays separate, and mandatory mesh integrity, "
                "protected-region, and rollback safeguards can NEVER be bypassed."
            )
            warn.setWordWrap(True)
            warn.setStyleSheet(
                f"background-color: #2B2416; border: 1px solid {WARN_AMBER}; border-radius: 4px; "
                "padding: 7px 9px; color: #F2CC7B; font-size: 8.3pt;"
            )
            root.addWidget(warn)

        self.note_edit = QLineEdit()
        self.note_edit.setPlaceholderText("Optional approval note (recorded in checkpoint history)…")
        root.addWidget(self.note_edit)

        self.confirm_chk = QCheckBox(
            f"I authorize generating an isolated preview for '{item.operation_name}' on {item.region_label}."
        )
        self.confirm_chk.setChecked(item.risk_tier != "T2")
        self.confirm_chk.toggled.connect(self._sync_btn)
        root.addWidget(self.confirm_chk)

        btns = QDialogButtonBox()
        self.ok_btn = btns.addButton("Generate Preview", QDialogButtonBox.ButtonRole.AcceptRole)
        self.ok_btn.setObjectName("primaryBtn")
        btns.addButton(QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        root.addWidget(btns)
        self._sync_btn(self.confirm_chk.isChecked())

    @staticmethod
    def _wrap(text: str) -> QLabel:
        l = QLabel(text)
        l.setWordWrap(True)
        return l

    def _sync_btn(self, checked: bool) -> None:
        self.ok_btn.setEnabled(checked)

    @property
    def approval_note(self) -> str:
        return self.note_edit.text().strip()


class ProtectedRegionDialog(QDialog):
    """Manage user-locked 3D protected bounding regions for refinement operations."""

    def __init__(
        self,
        regions: list[ProtectedRegionSpec],
        default_bounds: tuple[list[float], list[float]] | None = None,
        default_label: str = "Protected Area",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Protected Regions")
        self.setMinimumWidth(480)
        self.regions: list[ProtectedRegionSpec] = [r.model_copy(deep=True) for r in regions]

        root = QVBoxLayout(self)
        root.setSpacing(8)

        info = QLabel(
            "Protected regions are locked during deformation and boolean repair checks. "
            "If a candidate shifts locked geometry past tolerance, it is automatically rejected."
        )
        info.setWordWrap(True)
        info.setObjectName("muted")
        root.addWidget(info)

        self.list_widget = QListWidget()
        self.list_widget.setMinimumHeight(110)
        root.addWidget(self.list_widget)

        rem_btn = QPushButton("Remove Selected Region")
        rem_btn.clicked.connect(self._remove_selected)
        root.addWidget(rem_btn, alignment=Qt.AlignmentFlag.AlignLeft)

        form = QFormLayout()
        self.label_edit = QLineEdit(default_label)
        self.reason_edit = QLineEdit("User-locked feature")
        form.addRow("Label:", self.label_edit)
        form.addRow("Reason:", self.reason_edit)

        bmin = default_bounds[0] if default_bounds else [-0.15, -0.15, -0.15]
        bmax = default_bounds[1] if default_bounds else [0.15, 0.15, 0.15]
        self.min_spins = [self._spin(bmin[i]) for i in range(3)]
        self.max_spins = [self._spin(bmax[i]) for i in range(3)]

        rmin = QHBoxLayout()
        for ax, sp in zip(("X", "Y", "Z"), self.min_spins):
            rmin.addWidget(QLabel(ax))
            rmin.addWidget(sp)
        rmax = QHBoxLayout()
        for ax, sp in zip(("X", "Y", "Z"), self.max_spins):
            rmax.addWidget(QLabel(ax))
            rmax.addWidget(sp)
        form.addRow("Min (Blender):", rmin)
        form.addRow("Max (Blender):", rmax)
        root.addLayout(form)

        add_btn = QPushButton("+ Add Protected Region")
        add_btn.setObjectName("primaryBtn")
        add_btn.clicked.connect(self._add_region)
        root.addWidget(add_btn)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        root.addWidget(btns)

        self._refresh_list()

    @staticmethod
    def _spin(val: float) -> QDoubleSpinBox:
        sp = QDoubleSpinBox()
        sp.setRange(-100.0, 100.0)
        sp.setDecimals(3)
        sp.setSingleStep(0.02)
        sp.setValue(float(val))
        return sp

    def _refresh_list(self) -> None:
        self.list_widget.clear()
        for r in self.regions:
            b0, b1 = r.bounds_3d_blender
            item = QListWidgetItem(
                f"{r.label} — [{b0[0]:.2f},{b0[1]:.2f},{b0[2]:.2f}] → [{b1[0]:.2f},{b1[1]:.2f},{b1[2]:.2f}] ({r.reason})"
            )
            item.setData(Qt.ItemDataRole.UserRole, r.region_id)
            self.list_widget.addItem(item)

    def _add_region(self) -> None:
        lbl = self.label_edit.text().strip() or "Protected Region"
        bmin = [min(self.min_spins[i].value(), self.max_spins[i].value()) for i in range(3)]
        bmax = [max(self.min_spins[i].value(), self.max_spins[i].value()) for i in range(3)]
        self.regions.append(
            ProtectedRegionSpec(
                region_id=new_id("lock"),
                label=lbl,
                bounds_3d_blender=[bmin, bmax],
                reason=self.reason_edit.text().strip() or "user_lock",
                hard_lock=True,
            )
        )
        self._refresh_list()

    def _remove_selected(self) -> None:
        row = self.list_widget.currentRow()
        if 0 <= row < len(self.regions):
            self.regions.pop(row)
            self._refresh_list()


class SyncConflictDialog(QDialog):
    """Explicit 3-way resolution dialog when manual Blender edits conflict with Forge3D sync."""

    ACTION_CANCEL = "cancel"
    ACTION_PULL = "pull"
    ACTION_OVERWRITE = "overwrite"

    def __init__(self, expected_fp: str, blender_fp: str, blender_verts: int, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Blender Sync Conflict Detected")
        self.setMinimumWidth(460)
        self.choice = self.ACTION_CANCEL

        root = QVBoxLayout(self)
        root.setSpacing(10)

        banner = QLabel(
            "Forge3D detected manual modifications inside the Blender 'Forge3D_Refined' collection. "
            "Your Blender edits were NOT overwritten."
        )
        banner.setWordWrap(True)
        banner.setStyleSheet(
            f"background-color: #2B2416; border: 1px solid {WARN_AMBER}; border-radius: 4px; "
            "padding: 8px 10px; color: #F2CC7B;"
        )
        root.addWidget(banner)

        meta = QLabel(
            f"Last synced fingerprint: {expected_fp[:12]}…\n"
            f"Current Blender fingerprint: {blender_fp[:12]}… ({blender_verts:,} verts)"
        )
        meta.setObjectName("muted")
        root.addWidget(meta)

        pull_btn = QPushButton("Pull Manual Edits into Forge3D (Recommended)")
        pull_btn.setObjectName("primaryBtn")
        pull_btn.clicked.connect(lambda: self._choose(self.ACTION_PULL))
        root.addWidget(pull_btn)

        ow_btn = QPushButton("Overwrite Forge3D_Refined with Forge3D Mesh")
        ow_btn.setStyleSheet(f"border-color: {ERR_CRIMSON}; color: #F4A3A3;")
        ow_btn.clicked.connect(lambda: self._choose(self.ACTION_OVERWRITE))
        root.addWidget(ow_btn)

        cancel_btn = QPushButton("Cancel (Keep Both Unchanged)")
        cancel_btn.clicked.connect(lambda: self._choose(self.ACTION_CANCEL))
        root.addWidget(cancel_btn)

        tip = QLabel("Tip: Pulling saves a new checkpoint and marks old proposals stale for reinspection.")
        tip.setWordWrap(True)
        tip.setStyleSheet(f"color: {ACCENT_TEAL}; font-size: 8pt;")
        root.addWidget(tip)

    def _choose(self, action: str) -> None:
        self.choice = action
        self.accept()
