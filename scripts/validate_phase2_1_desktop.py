"""Real visible desktop regression validation for Phase 2.1 using Treasure Chest references.

Tests through the actual PySide6 MainWindow + OpenGL 3.3 Core RTX 4070 Ti SUPER viewport:
  A. Open & display recovered H:\\Forge3D\\Projects\\Treasure Chest Test (247k verts)
  B. Balanced + Viewport Only (real Chest_*.png refs)
  C. Balanced + Live Blender + Checkpoint (exact original freeze workflow)
  D. High + Live Blender + Checkpoint (back-to-back follow-up generation in same session)
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

import psutil
from PySide6.QtWidgets import QApplication

from forge3d.config.logging_setup import configure_logging
from forge3d.config.settings import AppSettings
from forge3d.core.models import (
    AssetCategory,
    BackgroundIsolationMode,
    GenerationQualityPreset,
    ReferenceSlotType,
)
from forge3d.generation.schemas import GenerationParams
from forge3d.project.manager import ProjectManager
from forge3d.references.processor import import_reference_file
from forge3d.ui.main_window import MainWindow
from forge3d.ui.theme import apply_theme
from forge3d.app import configure_gl_surface_format

SCRATCH = Path(r"C:\Users\Dylan\.gemini\antigravity\brain\13926658-f22a-4b2e-a36e-0a201288701d\scratch")
RECOVERED_PROJ = Path(r"H:\Forge3D\Projects\Treasure Chest Test")
VAL_PARENT = Path(r"H:\Forge3D\Projects")
VAL_NAME = "Phase2_1_TreasureChest_Validation"


def _pump_until(app: QApplication, win: MainWindow, predicate, timeout_s: float = 300.0, orbit_viewport: bool = True) -> None:
    deadline = time.monotonic() + timeout_s
    last_orbit = 0.0
    while time.monotonic() < deadline:
        app.processEvents()
        now = time.monotonic()
        if orbit_viewport and (now - last_orbit) >= 0.20:
            win.viewport_panel.viewport.camera.orbit(3.5, 0.0)
            win.viewport_panel.viewport.update()
            last_orbit = now
        if predicate():
            return
        time.sleep(0.015)
    raise TimeoutError(f"Timed out after {timeout_s:.1f}s waiting for condition.")


def _run_stage_generation(app: QApplication, win: MainWindow, params: GenerationParams, label: str, timeout_s: float = 360.0) -> dict:
    win.watchdog.reset_metrics()
    done_box = {"res": None}
    t0 = time.monotonic()

    win.start_ai_generation(params)
    assert win._gen_worker is not None
    win._gen_worker.finished_job.connect(lambda r: done_box.__setitem__("res", r))

    _pump_until(app, win, lambda: done_box["res"] is not None, timeout_s=timeout_s, orbit_viewport=True)
    # Give async viewport loader & GL upload time to settle while pumping events
    expected_glb = Path(done_box["res"].candidates[0].raw_mesh_path) if (done_box["res"] and done_box["res"].candidates) else None
    if expected_glb is not None:
        _pump_until(
            app,
            win,
            lambda: win.viewport_panel.viewport._model is not None
            and Path(win.viewport_panel.viewport._model.path).resolve() == expected_glb.resolve()
            and not win.viewport_panel.viewport._model_dirty,
            timeout_s=30.0,
            orbit_viewport=True,
        )
    for _ in range(8):
        app.processEvents()
        win.viewport_panel.viewport.repaint()
        time.sleep(0.02)

    elapsed = round(time.monotonic() - t0, 2)
    wd = win.watchdog.snapshot()
    res = done_box["res"]
    c0 = res.candidates[0]
    vp = win.viewport_panel.viewport
    stage_info = {
        "stage": label,
        "ok": res.ok,
        "warnings": res.warnings,
        "wall_seconds": elapsed,
        "load_seconds": c0.load_seconds,
        "inference_seconds": c0.inference_seconds,
        "mesh_extraction_seconds": c0.mesh_extraction_seconds,
        "total_generation_seconds": c0.duration_seconds,
        "peak_vram_mb": c0.peak_vram_mb,
        "vertex_count": c0.validation.vertex_count,
        "triangle_count": c0.validation.triangle_count,
        "viewport_verts": vp.current_stats.vertex_count if vp.current_stats else 0,
        "last_gl_error": vp.last_gl_error,
        "blender_connected": win.bridge.is_connected,
        "blender_mode": win.bridge.mode.value if win.bridge.mode else None,
        "blender_badge": win.control_bar.blender_pill.text(),
        "job_state_text": win.control_bar.job_pill.text(),
        "max_stall_ms": wd["max_stall_ms"],
        "stalls_over_250ms": wd["stalls_over_250ms"],
        "freeze_dump_count": wd["freeze_dump_count"],
        "raw_mesh_path": c0.raw_mesh_path,
    }
    print(f"\n[{label}] {json.dumps(stage_info, indent=2)}", flush=True)
    assert res.ok is True, f"{label} failed: {res.message}"
    assert not res.warnings, f"{label} had unexpected warnings: {res.warnings}"
    assert vp.last_gl_error == 0, f"{label} GL error: {vp.last_gl_error}"
    assert wd["freeze_dump_count"] == 0, f"{label} triggered GUI freeze dump!"
    return stage_info


def main() -> int:
    # Ensure visible desktop Qt + OpenGL 3.3 Core
    os.environ.pop("QT_QPA_PLATFORM", None)
    configure_logging()
    configure_gl_surface_format()
    app = QApplication.instance() or QApplication(sys.argv)
    apply_theme(app)

    import tempfile
    SCRATCH.mkdir(parents=True, exist_ok=True)
    host_settings = AppSettings.load()
    _cfg_tmp = tempfile.TemporaryDirectory(prefix="forge3d_p21_cfg_")
    os.environ["FORGE3D_CONFIG_DIR"] = _cfg_tmp.name
    settings = host_settings.model_copy(update={"auto_unload_ai_model": False, "low_vram_cpu_offload": False})

    win = MainWindow(settings=settings, start_monitor=True)
    win.auto_apply_recovery = True
    win.resize(1480, 900)
    win.show()
    for _ in range(8):
        app.processEvents()
        time.sleep(0.03)

    report: dict = {"stages": []}
    ai_pid_seen: int | None = None
    bl_pid_seen: int | None = None

    try:
        # --- STAGE A: Open & inspect recovered Treasure Chest Test ---
        win.watchdog.reset_metrics()
        rec_proj = ProjectManager.open(RECOVERED_PROJ)
        win._set_active_project(rec_proj)
        _pump_until(
            app,
            win,
            lambda: win.viewport_panel.viewport.current_stats is not None
            and win.viewport_panel.viewport.current_stats.vertex_count == 247094
            and not win.viewport_panel.viewport._model_dirty,
            timeout_s=20.0,
        )
        for _ in range(6):
            app.processEvents()
            win.viewport_panel.viewport.repaint()
            time.sleep(0.02)
        win.grab().save(str(SCRATCH / "phase2_1_recovered_chest.png"), "PNG")
        wd_a = win.watchdog.snapshot()
        stage_a = {
            "stage": "A_open_recovered_treasure_chest",
            "viewport_verts": win.viewport_panel.viewport.current_stats.vertex_count,
            "viewport_tris": win.viewport_panel.viewport.current_stats.triangle_count,
            "last_gl_error": win.viewport_panel.viewport.last_gl_error,
            "max_stall_ms": wd_a["max_stall_ms"],
            "stalls_over_250ms": wd_a["stalls_over_250ms"],
            "freeze_dump_count": wd_a["freeze_dump_count"],
        }
        print(f"\n[A_open_recovered_treasure_chest] {json.dumps(stage_a, indent=2)}", flush=True)
        assert stage_a["last_gl_error"] == 0
        assert stage_a["freeze_dump_count"] == 0
        report["stages"].append(stage_a)

        # --- Prepare clean validation project with the 4 real Treasure Chest references ---
        val_dir = VAL_PARENT / VAL_NAME
        if val_dir.exists():
            shutil.rmtree(val_dir)
        val_proj = ProjectManager.create(VAL_PARENT, VAL_NAME, asset_category=AssetCategory.PROP)
        for ref in rec_proj.metadata.references:
            orig_file = RECOVERED_PROJ / ref.original_rel_path
            if orig_file.exists():
                import_reference_file(val_proj, ref.slot, orig_file)
        win._set_active_project(val_proj)
        _pump_until(app, win, lambda: len(win.project.metadata.references) == 4, timeout_s=5.0)

        # --- STAGE B: Balanced + Viewport Only ---
        params_b = GenerationParams(
            backend_id="hy3dgen_local",
            model_id="hunyuan3d-2mv",
            asset_category=AssetCategory.PROP,
            input_mode="multiview",
            quality_preset=GenerationQualityPreset.BALANCED,
            seed=42,
            candidate_count=1,
            num_inference_steps=30,
            guidance_scale=5.0,
            octree_resolution=256,
            num_chunks=10000,
            background_mode=BackgroundIsolationMode.PRESERVE_ALPHA,
            border_ratio=0.15,
            low_vram_offload=False,
            auto_unload_model=False,
            blender_target="viewport_only",
        )
        info_b = _run_stage_generation(app, win, params_b, "B_balanced_viewport_only")
        ai_pid_seen = win.ai_backend.owned_pid
        assert info_b["blender_connected"] is False
        assert "Completed" in info_b["job_state_text"]
        report["stages"].append(info_b)

        # --- STAGE C: Balanced + Live Blender + Checkpoint (exact original freeze scenario!) ---
        params_c = params_b.model_copy(update={"blender_target": "live_blender"})
        info_c = _run_stage_generation(app, win, params_c, "C_balanced_live_blender")
        bl_pid_seen = win.bridge.owned_pid
        assert info_c["blender_connected"] is True
        assert info_c["blender_mode"] == "live"
        assert "Live" in info_c["blender_badge"], f"Badge stale: {info_c['blender_badge']}"
        assert "Completed" in info_c["job_state_text"]

        # Verify no factory startup Cube inside Live Blender checkpoint!
        bl_stats_c = win.bridge.execute_tool("inspect_mesh")
        info_c["blender_objects_after"] = bl_stats_c["object_names"]
        info_c["blender_object_count_after"] = bl_stats_c["object_count"]
        info_c["blender_verts_after"] = bl_stats_c["vertex_count"]
        assert "Cube" not in bl_stats_c["object_names"], f"Startup Cube leaked: {bl_stats_c['object_names']}"
        assert bl_stats_c["object_count"] == 1
        win.grab().save(str(SCRATCH / "phase2_1_balanced_live.png"), "PNG")
        report["stages"].append(info_c)

        # --- STAGE D: High + Live Blender + Checkpoint (back-to-back in same session!) ---
        params_d = params_b.model_copy(
            update={
                "quality_preset": GenerationQualityPreset.HIGH,
                "num_inference_steps": 50,
                "guidance_scale": 5.5,
                "octree_resolution": 380,
                "num_chunks": 20000,
                "blender_target": "live_blender",
            }
        )
        info_d = _run_stage_generation(app, win, params_d, "D_high_live_blender")
        assert info_d["blender_connected"] is True
        assert info_d["blender_mode"] == "live"
        assert "Live" in info_d["blender_badge"]
        assert "Completed" in info_d["job_state_text"]
        bl_stats_d = win.bridge.execute_tool("inspect_mesh")
        info_d["blender_objects_after"] = bl_stats_d["object_names"]
        info_d["blender_object_count_after"] = bl_stats_d["object_count"]
        assert bl_stats_d["object_count"] == 2, f"Previous object not preserved! {bl_stats_d['object_names']}"
        win.grab().save(str(SCRATCH / "phase2_1_high_live.png"), "PNG")
        report["stages"].append(info_d)

        # Verify DiagnosticsPage renders watchdog metrics cleanly
        win.navigate_to("diagnostics")
        app.processEvents()
        diag_txt = win.diagnostics_page.report_edit.toPlainText()
        assert "GUI RESPONSIVENESS WATCHDOG" in diag_txt
        win.navigate_to("workspace")
        app.processEvents()

        # Check final clean close with zero orphaned owned processes
        win.close()
        app.processEvents()
        time.sleep(0.5)
        report["ai_pid_alive_after_close"] = bool(ai_pid_seen and psutil.pid_exists(ai_pid_seen))
        report["bl_pid_alive_after_close"] = bool(bl_pid_seen and psutil.pid_exists(bl_pid_seen))
        assert not report["ai_pid_alive_after_close"], f"AI worker PID {ai_pid_seen} orphaned!"
        assert not report["bl_pid_alive_after_close"], f"Blender PID {bl_pid_seen} orphaned!"

        out_json = SCRATCH / "phase2_1_responsiveness_results.json"
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nALL_PHASE2_1_DESKTOP_CHECKS_PASSED -> {out_json}", flush=True)
        return 0
    finally:
        try:
            win.close()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
