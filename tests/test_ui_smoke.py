"""Offscreen PySide6 smoke test for Forge3D MainWindow, pages, project, and references."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from PIL import Image

from forge3d.config.settings import AppSettings
from forge3d.core.models import ReferenceSlotType
from forge3d.project.manager import ProjectManager
from forge3d.references.processor import import_reference_file
from forge3d.ui.main_window import MainWindow


@pytest.mark.ui
def test_main_window_smoke(qtbot, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("FORGE3D_CONFIG_DIR", str(tmp_path / "cfg"))
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    settings = AppSettings(
        default_projects_dir=str(tmp_path / "Projects"),
        default_export_dir=str(tmp_path / "Exports"),
        models_dir=str(tmp_path / "Models"),
    )
    win = MainWindow(settings=settings, start_monitor=False)
    qtbot.addWidget(win)

    # Create a temp project & reference image
    proj = ProjectManager.create(tmp_path / "Projects", "UISmokeAsset")
    ref_img = tmp_path / "front.png"
    Image.new("RGB", (128, 128), (40, 120, 100)).save(ref_img)
    import_reference_file(proj, ReferenceSlotType.FRONT, ref_img)

    win._set_active_project(proj)
    assert win.control_bar.project_lbl.text() == "UISmokeAsset"

    # Visit all navigation pages
    for key in ("workspace", "library", "queue", "models", "blender", "settings", "diagnostics"):
        win.navigate_to(key)
        assert win.stack.currentIndex() == win.page_indices[key]

    assert "Forge3D Environment Diagnostics" in win.diagnostics_page.report_edit.toPlainText()
    assert win.model_manager_page.table.rowCount() >= 6
    assert win.blender_page.tools_table.rowCount() >= 18

    # Phase 4 sculpt wiring: panel button + signals, worker cancel plumbing
    ip = win.right_panel.inspection_panel
    assert ip.sculpt_btn.text() == "Autonomous Sculpt (Phase 4)"
    assert ip.current_report() is None
    assert win._sculpt_worker is None
    ip.set_sculpt_running(True)
    assert not ip.sculpt_btn.isEnabled()
    assert ip.cancel_btn.isEnabled()
    ip.set_sculpt_running(False)
    assert ip.sculpt_btn.isEnabled()

    from forge3d.ui.sculpt_worker import SculptAgentWorker

    worker = SculptAgentWorker(Path("/tmp/m.glb"), proj)
    assert not worker._cancel.is_set()
    worker.cancel()
    assert worker._cancel.is_set()

    win.close()
