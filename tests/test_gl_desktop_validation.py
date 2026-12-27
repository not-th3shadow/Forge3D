"""Regression & real-GPU desktop validation tests for OpenGL 3.3 Core viewport and dark theme UI."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import pytest
import trimesh
from PIL import Image, ImageDraw
from PySide6.QtCore import Qt
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import QApplication

from forge3d.app import configure_gl_surface_format
from forge3d.blender.bridge import BlenderBridge, POTION_STEP_NAMES
from forge3d.blender.detector import detect_blender_installations
from forge3d.config.settings import AppSettings
from forge3d.core.models import BlenderMode, ReferenceSlotType
from forge3d.project.manager import ProjectManager
from forge3d.references.processor import import_reference_file
from forge3d.refinement.schemas import ApprovalMode
from forge3d.refinement.sync import RefinementSessionSync
from forge3d.ui.main_window import MainWindow
from forge3d.ui.refinement_worker import RefinementWorker
from forge3d.ui.theme import apply_theme, build_dark_palette


def test_dark_palette_and_qss_rules() -> None:
    palette = build_dark_palette()
    # Ensure window/base/button surfaces are genuinely dark (low luminance)
    for role in (QPalette.ColorRole.Window, QPalette.ColorRole.Base, QPalette.ColorRole.Button):
        col = palette.color(QPalette.ColorGroup.Active, role)
        assert col.lightness() < 60, f"Expected dark color for {role}, got {col.name()}"
    text_col = palette.color(QPalette.ColorGroup.Active, QPalette.ColorRole.Text)
    assert text_col.lightness() > 180


def test_no_legacy_gl_begin_end_in_viewport() -> None:
    src = Path(__file__).resolve().parents[1] / "src" / "forge3d" / "viewport" / "gl_viewport.py"
    code = src.read_text(encoding="utf-8")
    assert "glBegin" not in code
    assert "glEnd" not in code
    assert "glMatrixMode" not in code
    assert "glVertexPointer" not in code
    assert "#version 330 core" in code


@pytest.mark.ui
def test_real_desktop_opengl_and_ui_validation(tmp_path: Path, monkeypatch) -> None:
    """Validate visible desktop MainWindow, real OpenGL 3.3 Core context, shading, compare, and Potion Bottle."""
    if os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen":
        pytest.skip("Requires real desktop display / GPU OpenGL context (run without QT_QPA_PLATFORM=offscreen).")

    monkeypatch.setenv("FORGE3D_CONFIG_DIR", str(tmp_path / "cfg"))
    configure_gl_surface_format()
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    apply_theme(app)

    settings = AppSettings(
        default_projects_dir=str(tmp_path / "Projects"),
        default_export_dir=str(tmp_path / "Exports"),
        models_dir=str(tmp_path / "Models"),
    )
    win = MainWindow(settings=settings, start_monitor=False)
    win.resize(1480, 900)
    win.show()
    app.processEvents()

    vp = win.viewport_panel.viewport
    scratch_dir = os.environ.get("FORGE3D_SCRATCH_DIR", "")

    def _pump(rounds: int = 4) -> None:
        for _ in range(rounds):
            vp.repaint()
            app.processEvents()

    def _save_shot(name: str) -> None:
        if scratch_dir:
            out_dir = Path(scratch_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            win.grab().save(str(out_dir / name), "PNG")

    try:
        # 1. OpenGL 3.3 Core startup & empty viewport (grid + axes)
        _pump(6)
        assert vp.gl_ready is True
        assert vp.last_gl_error == 0, f"OpenGL error on startup: {vp.last_gl_error}"
        assert "3.3" in vp.gl_version or "4." in vp.gl_version
        assert not win.left_panel.ref_scroll.horizontalScrollBar().isVisible()
        assert win.viewport_panel.ortho_btn.text() == "Persp"
        assert win.bottom_panel.tabs.tabText(0) == "Jobs && History"
        assert win.bottom_panel.tabs.tabText(3) == "Hardware && VRAM"
        _save_shot("phase1_1_empty_desktop.png")

        # 2. Resizing & responsive reference grid (zero horizontal scrollbar)
        for w, h in ((1180, 760), (1024, 680), (1480, 900)):
            win.resize(w, h)
            _pump(3)
            assert vp.last_gl_error == 0
            assert not win.left_panel.ref_scroll.horizontalScrollBar().isVisible()

        # 3. Orbit, pan, zoom, shading modes, projection, and view presets
        vp.camera.orbit(45, 20)
        vp.camera.pan(20, -10)
        vp.camera.zoom(1.5)
        for mode in ("solid", "wireframe", "material"):
            vp.set_shading_mode(mode)  # type: ignore[arg-type]
            _pump(2)
            assert vp.last_gl_error == 0
        for ortho in (True, False):
            vp.set_orthographic(ortho)
            _pump(2)
            assert vp.last_gl_error == 0
        for preset in ("front", "back", "left", "right", "top", "three_quarter"):
            vp.set_view_preset(preset)
            _pump(2)
            assert vp.last_gl_error == 0

        # 4. Real Blender 5.2 Potion Bottle + Checkpoint Comparison + Reference Overlay
        installs = detect_blender_installations()
        assert installs, "Blender required for real desktop potion bottle validation."
        proj = ProjectManager.create(tmp_path / "Projects", "DesktopValidation")
        ref_path = tmp_path / "ref_front.png"
        img = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        draw.ellipse((78, 86, 178, 224), outline=(53, 179, 164, 255), width=4)
        draw.rectangle((112, 34, 144, 92), outline=(53, 179, 164, 255), width=4)
        img.save(ref_path)
        import_reference_file(proj, ReferenceSlotType.FRONT, ref_path)
        win._set_active_project(proj)

        bridge = BlenderBridge()
        try:
            bridge.launch_and_connect(installs[0].executable, mode=BlenderMode.BACKGROUND, startup_timeout=30.0)
            chk2 = None
            for step_num, label in POTION_STEP_NAMES:
                bridge.execute_tool(
                    "potion_step",
                    {"step": step_num, "preview_glb_path": str(proj.preview_glb_path), "reset_if_step_1": True},
                )
                if step_num == 2:
                    chk2 = bridge.save_checkpoint(proj, "step_02_glass_flask", step_name=label)
            bridge.save_checkpoint(proj, "step_08_complete", step_name="complete")
        finally:
            bridge.disconnect(graceful=True)

        assert chk2 is not None
        win._refresh_project_tables()
        vp.load_model(proj.preview_glb_path, frame_camera=True)
        vp.set_view_preset("three_quarter")
        vp.set_shading_mode("material")
        _pump(6)
        assert vp.last_gl_error == 0
        _save_shot("phase1_1_potion_material.png")

        # Wireframe & Solid checks
        vp.set_shading_mode("wireframe")
        _pump(3)
        assert vp.last_gl_error == 0
        vp.set_shading_mode("solid")
        _pump(3)
        assert vp.last_gl_error == 0

        # Reference overlay + Split comparison
        vp.set_shading_mode("material")
        win.viewport_panel.ref_combo.setCurrentIndex(1)
        win.viewport_panel.set_compare_checkpoint(chk2.preview_glb_path)
        _pump(5)
        assert vp.last_gl_error == 0
        _save_shot("phase1_1_compare_split_overlay.png")

        # Ghost comparison
        win.viewport_panel.compare_mode_combo.setCurrentIndex(1)
        _pump(4)
        assert vp.last_gl_error == 0
    finally:
        win.close()
        app.processEvents()


@pytest.mark.ui
def test_real_desktop_refinement_workspace_validation(tmp_path: Path, monkeypatch) -> None:
    """Milestone 4D acceptance on a real GPU desktop.

    Covers the four 4D criteria from PHASE4_ARCHITECTURE.md:
    1. Real-GPU desktop validation — RefinementWorker runs with ``max_stall_ms < 250`` and 0 GL errors.
    2. Live sync + manual artist edits never overwritten — fingerprint-based detection via
       ``RefinementSessionSync`` against a real Blender session.
    3. Live ↔ Background mode switching preserves refinement checkpoints (DB records + blend files).
    4. Emergency Stop terminates only Forge3D-owned PIDs cleanly (unregistered sentinel survives).
    """
    if os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen":
        pytest.skip("Requires real desktop display / GPU OpenGL context (run without QT_QPA_PLATFORM=offscreen).")

    monkeypatch.setenv("FORGE3D_CONFIG_DIR", str(tmp_path / "cfg"))
    configure_gl_surface_format()
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    apply_theme(app)

    settings = AppSettings(
        default_projects_dir=str(tmp_path / "Projects"),
        default_export_dir=str(tmp_path / "Exports"),
        models_dir=str(tmp_path / "Models"),
    )
    win = MainWindow(settings=settings, start_monitor=False)
    win.resize(1480, 900)
    win.show()
    app.processEvents()

    vp = win.viewport_panel.viewport
    scratch_dir = os.environ.get("FORGE3D_SCRATCH_DIR", "")

    def _pump(rounds: int = 4) -> None:
        for _ in range(rounds):
            vp.repaint()
            app.processEvents()

    def _save_shot(name: str) -> None:
        if scratch_dir:
            out_dir = Path(scratch_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            win.grab().save(str(out_dir / name), "PNG")

    installs = detect_blender_installations()
    assert installs, "Blender required for real desktop refinement workspace validation."
    blender_exe = installs[0].executable

    # Project + active mesh (clean box — suggest_only must complete without actionable defects)
    proj = ProjectManager.create(tmp_path / "Projects", "RefineWorkspace")
    box_path = tmp_path / "box.glb"
    trimesh.creation.box(extents=(1.0, 1.0, 1.0)).export(str(box_path), file_type="glb")
    win._set_active_project(proj)
    _pump(4)
    assert vp.last_gl_error == 0

    try:
        # --- Criterion 1: worker run on real desktop with stall + GL-error governance -------------
        payloads: list[dict] = []
        failures: list[tuple[str, str]] = []
        worker = RefinementWorker(
            box_path,
            proj,
            blender_executable=blender_exe,
            approval_mode=ApprovalMode.SUGGEST_ONLY,
            max_steps=4,
            wall_seconds=180.0,
            parent=win,
        )
        worker.succeeded.connect(lambda p: payloads.append(p))
        worker.failed.connect(lambda m, tb: failures.append((m, tb)))
        worker.start()

        max_stall_ms = 0.0
        deadline = time.monotonic() + 180.0
        last = time.monotonic()
        while worker.isRunning() and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
            now = time.monotonic()
            max_stall_ms = max(max_stall_ms, (now - last) * 1000.0)
            last = now
        _pump(4)

        assert not failures, f"RefinementWorker failed: {failures[0][0]}"
        assert payloads, "RefinementWorker emitted no summary"
        payload = payloads[0]
        assert payload["status"] == "suggest_only_complete", payload["status"]
        assert max_stall_ms < 250.0, f"Main-thread stall {max_stall_ms:.1f} ms >= 250 ms during refinement"
        assert vp.last_gl_error == 0, f"GL error during refinement: {vp.last_gl_error}"
        _save_shot("phase4d_refine_workspace.png")

        final_mesh = Path(payload["final_mesh_path"])
        assert final_mesh.exists(), "Engine accepted GLB missing after run"

        # --- Criterion 2: Live sync + manual artist edits never overwritten -----------------------
        bridge = BlenderBridge()
        bridge.launch_and_connect(blender_exe, mode=BlenderMode.BACKGROUND, startup_timeout=30.0)
        try:
            sync = RefinementSessionSync(bridge)
            result = sync.sync_after_run(final_mesh)
            assert result.get("fingerprint"), "sync_after_run returned no fingerprint"

            refined = bridge.find_refined_objects()
            assert "Forge3D_Refined" in refined.get("names", []), refined

            # Clean session matches the engine baseline — no false-positive manual edit
            sync.accept(final_mesh, fingerprint=result["fingerprint"])
            assert not sync.manual_edits_detected()

            # Artist edits the mesh by hand (imports extra geometry) — detection must fire
            bridge.execute_tool("import_model", {"path": str(box_path)}, timeout=60.0)
            assert sync.manual_edits_detected(), "Manual artist edit was not detected"

            # Re-sync replaces (never accumulates) and clears the manual-edit flag
            result2 = sync.sync_after_run(final_mesh)
            assert result2.get("fingerprint")
            assert not sync.manual_edits_detected()
            fp_objects = bridge.fingerprint_mesh().get("per_object", {})
            assert len(fp_objects) == 1, f"Expected exactly one mesh object after re-sync, got {fp_objects}"

            # --- Criterion 3: Live ↔ Background mode switching preserves checkpoints ---------------
            rec = bridge.save_checkpoint(proj, "pre_mode_switch_4d", step_name="mode_switch")
            chk_blend = Path(rec.blend_path)
            assert chk_blend.exists()
            db_ids_before = {r.id for r in proj.db.list_checkpoints(limit=1000)}

            bridge.switch_mode(BlenderMode.LIVE, proj, blender_executable=blender_exe)
            app.processEvents()
            assert bridge.is_connected
            ids_live = {r.id for r in proj.db.list_checkpoints(limit=1000)}
            assert db_ids_before <= ids_live, "Checkpoint records lost across Background→Live switch"
            assert chk_blend.exists(), "Checkpoint blend file lost across Background→Live switch"

            bridge.switch_mode(BlenderMode.BACKGROUND, proj, blender_executable=blender_exe)
            app.processEvents()
            assert bridge.is_connected
            ids_back = {r.id for r in proj.db.list_checkpoints(limit=1000)}
            assert db_ids_before <= ids_back, "Checkpoint records lost across Live→Background switch"
            assert chk_blend.exists(), "Checkpoint blend file lost across Live→Background switch"

            # --- Criterion 4: E-Stop kills only Forge3D-owned PIDs ----------------------------------
            sentinel = subprocess.Popen(["sleep", "60"])  # stands in for the user's interactive session
            try:
                from forge3d.refinement.governance import RefinementGovernor

                gov = RefinementGovernor()
                owned_pid = bridge.owned_pid
                assert owned_pid, "Bridge process exposed no owned PID"
                killed = gov.e_stop(bridge=bridge)
                assert owned_pid in killed
                # The sentinel (unregistered) must survive the emergency stop untouched
                time.sleep(0.5)
                assert sentinel.poll() is None, "E-Stop killed an unowned (user-session) PID"
            finally:
                sentinel.kill()
                sentinel.wait(timeout=5)

            bridge.disconnect(graceful=True)
        finally:
            if bridge.is_connected:
                bridge.disconnect(graceful=True)

        assert vp.last_gl_error == 0, f"GL error across refinement workspace: {vp.last_gl_error}"
    finally:
        win.close()
        app.processEvents()
