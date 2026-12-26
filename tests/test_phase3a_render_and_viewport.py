"""Milestone 3A tests: standardized 10-angle Blender inspection renders, caching, and viewport/UI upgrades."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from forge3d.blender.bridge import BlenderBridge
from forge3d.blender.detector import detect_blender_installations
from forge3d.core.models import BlenderMode
from forge3d.inspection.renderer import (
    InspectionRenderConfig,
    STANDARD_VIEWS,
    compute_render_cache_key,
    render_inspection_for_mesh,
    render_region_closeup_for_mesh,
)
from forge3d.tools.registry import build_default_tool_registry
from forge3d.viewport.gl_viewport import LIGHTING_PRESET_IDS


def test_inspection_tools_registered_in_allowlist() -> None:
    reg = build_default_tool_registry()
    t1 = reg.get("render_inspection_suite")
    t2 = reg.get("render_region_closeup")
    assert t1 is not None and t1.implemented_in_phase1
    assert t2 is not None and t2.implemented_in_phase1
    validated = reg.validate_call(
        "render_inspection_suite",
        {"output_dir": "C:/tmp/out", "resolution": 1024, "camera_type": "ORTHO"},
    )
    assert validated["resolution"] == 1024
    with pytest.raises(ValueError):
        reg.validate_call("render_inspection_suite", {"output_dir": "C:/tmp/out", "resolution": 333})


def test_lighting_presets_and_no_legacy_gl() -> None:
    assert set(LIGHTING_PRESET_IDS.keys()) == {
        "neutral_studio",
        "sculpt_inspection",
        "soft_studio",
        "high_contrast",
        "original_material",
    }
    src = Path(__file__).resolve().parents[1] / "src" / "forge3d" / "viewport" / "gl_viewport.py"
    code = src.read_text(encoding="utf-8")
    assert "glBegin" not in code
    assert "glEnd" not in code
    assert "u_lighting_preset" in code
    assert "u_exposure" in code
    assert "u_opacity" in code


def test_render_cache_invalidates_outdated_pipeline_version(tmp_path: Path) -> None:
    from forge3d.inspection.renderer import _cache_complete

    out = tmp_path / "old_cache"
    out.mkdir()
    clay = out / "front_clay.png"
    clay.write_bytes(b"png")
    old_meta = {
        "pipeline_version": 2,
        "views": ["front"],
        "passes": ["clay"],
        "files": {"front": {"clay": str(clay)}},
    }
    (out / "cameras.json").write_text(json.dumps(old_meta), encoding="utf-8")
    assert _cache_complete(out, ["front"], ["clay"]) is False

    old_meta["pipeline_version"] = 3
    (out / "cameras.json").write_text(json.dumps(old_meta), encoding="utf-8")
    assert _cache_complete(out, ["front"], ["clay"]) is True


@pytest.mark.blender
def test_standardized_blender_inspection_suite_and_cache(tmp_path: Path) -> None:
    installs = detect_blender_installations()
    if not installs:
        pytest.skip("Blender not installed")
    exe = installs[0].executable

    # Create asymmetric test asset via bridge, export GLB, verify nondestructive inspection render
    bridge = BlenderBridge()
    glb_path = tmp_path / "asym_test.glb"
    try:
        bridge.launch_and_connect(exe, mode=BlenderMode.BACKGROUND, startup_timeout=30.0)
        bridge.execute_tool("create_asymmetric_test_asset")
        before_stats = bridge.execute_tool("inspect_mesh")
        bridge.execute_tool("export_glb", {"path": str(glb_path)})

        # Nondestructive in-session render test
        in_session_dir = tmp_path / "in_session_renders"
        res_sess = bridge.execute_tool(
            "render_inspection_suite",
            {
                "output_dir": str(in_session_dir),
                "views": list(STANDARD_VIEWS),
                "passes": ["clay", "silhouette", "depth", "normal"],
                "resolution": 512,
                "camera_type": "ORTHO",
            },
            timeout=180.0,
        )
        after_stats = bridge.execute_tool("inspect_mesh")
        # Scene objects, counts, and materials MUST remain untouched
        assert before_stats["object_count"] == after_stats["object_count"]
        assert before_stats["vertex_count"] == after_stats["vertex_count"]
        assert before_stats["material_names"] == after_stats["material_names"]
        assert len(res_sess["views"]) == 10
        assert (in_session_dir / "cameras.json").exists()
        for v in STANDARD_VIEWS:
            for p in ("clay", "silhouette", "depth", "normal"):
                fp = Path(res_sess["files"][v][p])
                assert fp.exists() and fp.stat().st_size > 100
        # Verify front/back/left/right are distinct (left=+X green cannon, right=-X amber shield)
        def _arr(v: str, p: str) -> np.ndarray:
            return np.asarray(Image.open(res_sess["files"][v][p]), dtype=np.float32)

        front_sil = _arr("front", "silhouette")[..., 0] > 127
        left_sil = _arr("left", "silhouette")[..., 0] > 127
        right_sil = _arr("right", "silhouette")[..., 0] > 127
        assert front_sil.sum() > 500
        assert not np.array_equal(left_sil, right_sil)
        # Depth pass should be non-trivial 16-bit grayscale with foreground brighter than background (0)
        depth_front = np.asarray(Image.open(res_sess["files"]["front"]["depth"]))
        assert depth_front.max() > 1000
        assert depth_front.min() == 0
    finally:
        bridge.disconnect(graceful=True)

    # Isolated subprocess render + cache hit + invalidation
    cache_root = tmp_path / "cache"
    cfg = InspectionRenderConfig(
        views=["front", "left", "right"],
        passes=["clay", "silhouette", "depth"],
        resolution=512,
    )
    r1 = render_inspection_for_mesh(glb_path, exe, cache_root, config=cfg)
    assert not r1.cache_hit
    r2 = render_inspection_for_mesh(glb_path, exe, cache_root, config=cfg)
    assert r2.cache_hit
    assert r2.cache_key == r1.cache_key

    # Changing config invalidates cache key
    cfg2 = InspectionRenderConfig(
        views=["front", "left", "right"],
        passes=["clay", "silhouette", "depth", "normal"],
        resolution=512,
    )
    assert compute_render_cache_key(glb_path, cfg) != compute_render_cache_key(glb_path, cfg2)

    # Regional close-up render
    r_close = render_region_closeup_for_mesh(
        glb_path,
        exe,
        cache_root,
        region_id="left_cannon",
        bbox_min_blender=[0.18, -0.15, 0.45],
        bbox_max_blender=[0.90, 0.15, 0.75],
        views=["front"],
        passes=["clay", "depth"],
        resolution=512,
    )
    assert r_close.get_pass("front", "clay") is not None
    cam_data = json.loads(r_close.cameras_json_path.read_text(encoding="utf-8"))
    assert "region_bbox_min_blender" in cam_data


@pytest.mark.ui
def test_progress_bar_reset_on_finish(qtbot) -> None:
    from forge3d.ui.widgets.bottom_panel import BottomPanel
    from forge3d.ui.widgets.generation_panel import GenerationPanel

    gp = GenerationPanel(settings=None) if False else None
    from forge3d.config.settings import AppSettings

    gp = GenerationPanel(AppSettings())
    qtbot.addWidget(gp)
    gp.update_progress(0, 0, True, 12.4, 5200.0, 5800.0)
    assert gp.gen_progress.minimum() == 0 and gp.gen_progress.maximum() == 0
    gp.finish_progress(ok=True, cancelled=False, elapsed=25.6, peak_vram_mb=5820.0)
    assert gp.gen_progress.maximum() == 100
    assert gp.gen_progress.value() == 100
    assert "25.6s" in gp.telemetry_lbl.text()

    bp = BottomPanel()
    qtbot.addWidget(bp)
    bp.update_job_progress(0, 0, "Extracting…", 10.0, None)
    assert bp.progress.maximum() == 0
    assert "estimating" in bp.time_label.text()
    bp.set_job_summary("Completed", completed=True, elapsed=25.6)
    assert bp.progress.maximum() == 100
    assert bp.progress.value() == 100
    assert "estimating" not in bp.time_label.text()
    assert "25.6s" in bp.time_label.text()
