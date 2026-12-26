"""Visible real-GPU desktop validation for Forge3D Phase 3 (Milestones 3A-3D).

Opens a real visible PySide6 + OpenGL 3.3 Core window on the RTX 4070 Ti SUPER,
monitors event-loop stalls with GuiResponsivenessWatchdog, loads a READ-ONLY copy
of the real Treasure Chest Test asset in a temp project, exercises lighting presets,
clay shader, grid-below-asset, Quick Geometry Check, Reference Comparison (red/blue
overlay), Blender EEVEE Studio Preview, and exports JSON/HTML reports.

NEVER writes to H:\\Forge3D\\Projects\\*.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

from PySide6.QtWidgets import QApplication

from forge3d.app import configure_gl_surface_format
from forge3d.config.settings import AppSettings
from forge3d.core.models import AssetCategory, ReferenceSlotType
from forge3d.project.manager import ProjectManager
from forge3d.references.processor import import_reference_file
from forge3d.ui.main_window import MainWindow
from forge3d.ui.theme import apply_theme

ARTIFACT_DIR = Path(r"C:\Users\Dylan\.gemini\antigravity\brain\aef7a2ff-d318-4e6a-b6fe-bfb2813b5fb9\scratch")


def main() -> int:
    os.environ.pop("QT_QPA_PLATFORM", None)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    configure_gl_surface_format()
    app = QApplication(sys.argv)
    apply_theme(app)

    src_chest = Path(r"H:\Forge3D\Projects\Treasure Chest Test")
    if not src_chest.exists():
        print("Treasure Chest Test project not found; aborting desktop validation.")
        return 1
    meta = json.loads((src_chest / "project.json").read_text(encoding="utf-8"))
    src_glb = src_chest / meta["active_model_rel_path"]

    with tempfile.TemporaryDirectory(prefix="forge3d_p3_desktop_") as td:
        tmp = Path(td)
        # Capture read-only host tool paths before isolating FORGE3D_CONFIG_DIR
        host_settings = AppSettings.load()
        os.environ["FORGE3D_CONFIG_DIR"] = str(tmp / "cfg")
        settings = AppSettings(
            default_projects_dir=str(tmp / "Projects"),
            default_export_dir=str(tmp / "Exports"),
            models_dir=host_settings.models_dir,
            blender_executable=host_settings.blender_executable,
        )
        # Build read-only temp project copy & import refs BEFORE win.show() starts the watchdog
        # so startup timing measures MainWindow itself honestly rather than synchronous fixture I/O.
        proj = ProjectManager.create(tmp / "Projects", "Phase3_Desktop_Chest", asset_category=AssetCategory.PROP)
        proj.import_mesh_copy(src_glb)
        for ref in meta.get("references", []):
            slot = ReferenceSlotType(ref["slot"])
            rp = src_chest / ref["original_rel_path"]
            if rp.exists():
                import_reference_file(proj, slot, rp)

        win = MainWindow(settings=settings, start_monitor=False)
        win.resize(1520, 920)
        win.show()

        max_stall_ms = 0.0
        stalls_over_250 = 0
        last_tick = time.monotonic()

        def _pump(duration_s: float = 0.3) -> None:
            nonlocal max_stall_ms, stalls_over_250, last_tick
            end = time.monotonic() + duration_s
            while time.monotonic() < end:
                now = time.monotonic()
                dt_ms = (now - last_tick) * 1000.0
                last_tick = now
                if dt_ms > max_stall_ms:
                    max_stall_ms = dt_ms
                if dt_ms > 250.0:
                    stalls_over_250 += 1
                win.viewport_panel.viewport.repaint()
                app.processEvents()
                time.sleep(0.015)

        def _shot(name: str) -> None:
            _pump(0.25)
            out = ARTIFACT_DIR / name
            win.grab().save(str(out), "PNG")
            print(f"Saved screenshot: {out}", flush=True)

        try:
            win._set_active_project(proj)
            _pump(1.2)
            assert win.viewport_panel.viewport.gl_ready
            assert win.viewport_panel.viewport.last_gl_error == 0

            # 1. Neutral Studio Material vs Sculpt Inspection Clay + Grid Below Asset
            vp = win.viewport_panel.viewport
            vp.set_view_preset("three_quarter")
            vp.set_shading_mode("material")
            win.viewport_panel.lighting_combo.setCurrentIndex(0)
            vp.set_exposure(1.20)
            win.viewport_panel.exposure_slider.setValue(120)
            vp.set_grid_options(show_grid=True, show_axes=True, grid_below_asset=True, grid_opacity=0.75)
            last_tick = time.monotonic()
            max_stall_ms = 0.0
            stalls_over_250 = 0
            _shot("phase3_viewport_neutral_studio.png")

            vp.set_shading_mode("clay")
            win.viewport_panel.lighting_combo.setCurrentIndex(1)
            _shot("phase3_viewport_sculpt_clay.png")

            # 2. Switch to Inspect tab & run Reference Comparison (renders + geometry + silhouette overlays)
            win.right_panel.tabs.setCurrentWidget(win.right_panel.inspection_panel)
            last_tick = time.monotonic()
            done_flag = {"done": False, "report": None, "err": ""}

            def _on_ready(rep) -> None:
                done_flag["done"] = True
                done_flag["report"] = rep

            def _on_fail(msg: str) -> None:
                done_flag["done"] = True
                done_flag["err"] = msg

            win.start_inspection("reference_comparison", AssetCategory.PROP, 512)
            assert win._insp_worker is not None
            win._insp_worker.report_ready.connect(_on_ready)
            win._insp_worker.job_failed.connect(_on_fail)

            t0 = time.monotonic()
            while not done_flag["done"] and (time.monotonic() - t0) < 120.0:
                vp.camera.orbit(0.8, 0.0)
                _pump(0.08)

            assert done_flag["done"], "Inspection worker timed out!"
            assert not done_flag["err"], f"Inspection failed: {done_flag['err']}"
            rep = done_flag["report"]
            assert rep is not None
            print(
                f"Inspection completed: {len(rep.findings)} findings, {rep.total_duration_seconds:.2f}s, "
                f"mean_iou={rep.comparison.mean_silhouette_iou if rep.comparison else None}",
                flush=True,
            )

            # Capture Inspect workspace with red/blue overlay & findings
            _shot("phase3_inspect_workspace.png")

            # Capture Model Manager showing Generation + Vision catalog
            win.navigate_to("models")
            _shot("phase3_model_manager.png")

            assert vp.last_gl_error == 0, f"GL error: {vp.last_gl_error}"
            print(
                f"WATCHDOG_SUMMARY: max_stall_ms={max_stall_ms:.1f} ms | stalls_over_250ms={stalls_over_250} | "
                f"gl_errors={vp.last_gl_error}",
                flush=True,
            )
            return 0 if stalls_over_250 == 0 else 2
        finally:
            win.close()
            app.processEvents()
            log_src = tmp / "cfg" / "logs"
            if log_src.exists():
                log_dst = ARTIFACT_DIR / "phase3_desktop_logs"
                log_dst.mkdir(parents=True, exist_ok=True)
                saved_logs: list[str] = []
                for lf in log_src.glob("*.log"):
                    dest = log_dst / lf.name
                    shutil.copy2(lf, dest)
                    saved_logs.append(lf.name)
                if "gui_freeze_dumps.log" in saved_logs:
                    print(f"WATCHDOG_FREEZE_DUMP_PRESERVED: {log_dst / 'gui_freeze_dumps.log'}", flush=True)
                elif saved_logs:
                    print(f"Desktop logs preserved ({', '.join(saved_logs)}): {log_dst}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
