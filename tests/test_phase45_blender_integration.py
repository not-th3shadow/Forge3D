"""Tier 2 — Real Blender integration tests for Phase 4.5 ``stitch_component``."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import trimesh

from forge3d.blender.bridge import BlenderBridge
from forge3d.blender.detector import detect_blender_installations
from forge3d.core.models import BlenderMode


def _blender_exe() -> str:
    installs = detect_blender_installations()
    if not installs:
        pytest.skip("Blender 5.2+ not installed on this host.")
    return installs[0].executable


def _write_box_glb(path: Path, center: tuple[float, float, float], extents: tuple[float, float, float]) -> Path:
    m = trimesh.creation.box(extents=extents)
    m.apply_translation(center)
    path.parent.mkdir(parents=True, exist_ok=True)
    m.export(str(path), file_type="glb")
    return path


@pytest.mark.blender
def test_stitch_component_union_overlapping_and_cleanup(tmp_path: Path) -> None:
    exe = _blender_exe()
    bridge = BlenderBridge()
    bridge.launch_and_connect(exe, mode=BlenderMode.BACKGROUND)
    try:
        # --- Overlapping component: union merges into one connected solid ---------------
        bridge.execute_tool("reset_scene", {})
        bridge.execute_tool(
            "create_primitive", {"kind": "cube", "name": "PrimaryCube", "size": 1.0, "location": [0.0, 0.0, 0.5]}
        )
        # glTF Y-up frame: blender position = (x, -z, y) → center (0, 0.9, 0) lands at z=0.9.
        comp_glb = _write_box_glb(tmp_path / "comp_overlap.glb", center=(0.0, 0.9, 0.0), extents=(0.4, 0.4, 0.4))
        res = bridge.execute_tool(
            "stitch_component",
            {
                "component_glb_path": str(comp_glb),
                "scale": [1.0, 1.0, 1.0],
                "offset": [0.0, 0.0, 0.0],
                "object_label": "tail_bump",
            },
        )
        assert res["object_name"] == "PrimaryCube"
        assert res["component_objects"][0].startswith("Forge3D_Component_tail_bump")
        names = res["stats"]["object_names"]
        assert not any(n.startswith("Forge3D_Component_") for n in names), names
        assert res["stats"]["disconnected_components"] == 1
        # Union of two overlapping cubes must produce more vertices than the bare cube.
        assert res["stats"]["vertex_count"] > 8

        # --- Detached component: scale/offset transform lands it away, two components -----
        bridge.execute_tool("reset_scene", {})
        bridge.execute_tool(
            "create_primitive", {"kind": "cube", "name": "PrimaryCube", "size": 1.0, "location": [0.0, 0.0, 0.5]}
        )
        comp_glb2 = _write_box_glb(tmp_path / "comp_detached.glb", center=(0.0, 0.0, 0.0), extents=(1.0, 1.0, 1.0))
        res2 = bridge.execute_tool(
            "stitch_component",
            {
                "component_glb_path": str(comp_glb2),
                "scale": [0.5, 0.5, 0.5],
                "offset": [2.0, 0.0, 0.0],
                "object_label": "detached_wing",
            },
        )
        assert res2["object_name"] == "PrimaryCube"
        assert res2["scale_applied"] == [0.5, 0.5, 0.5]
        assert res2["offset_applied"] == [2.0, 0.0, 0.0]
        # Component bounds: unit box scaled 0.5 then offset +2 on X → x in [1.75, 2.25].
        cmin, cmax = res2["component_bounds_min"], res2["component_bounds_max"]
        assert abs(cmin[0] - 1.75) < 1e-3 and abs(cmax[0] - 2.25) < 1e-3
        assert res2["stats"]["disconnected_components"] == 2

        # --- Target auto-selection: largest non-component mesh wins ----------------------
        bridge.execute_tool("reset_scene", {})
        bridge.execute_tool(
            "create_primitive", {"kind": "cube", "name": "DecoyCube", "size": 0.3, "location": [3.0, 0.0, 0.15]}
        )
        bridge.execute_tool(
            "create_primitive", {"kind": "cube", "name": "PrimaryCube", "size": 1.0, "location": [0.0, 0.0, 0.5]}
        )
        comp_glb3 = _write_box_glb(tmp_path / "comp_small.glb", center=(0.0, 0.0, 0.9), extents=(0.3, 0.3, 0.3))
        res3 = bridge.execute_tool(
            "stitch_component",
            {"component_glb_path": str(comp_glb3), "object_label": "auto_target"},
        )
        assert res3["object_name"] == "PrimaryCube"

        # --- Multi-object component GLB joins into one object before union ----------------
        bridge.execute_tool("reset_scene", {})
        bridge.execute_tool(
            "create_primitive", {"kind": "cube", "name": "PrimaryCube", "size": 1.0, "location": [0.0, 0.0, 0.5]}
        )
        # Two disjoint boxes in ONE mesh → one imported object; join path exercised when the
        # glTF importer splits it into multiple objects or keeps a single one either way.
        combined = trimesh.util.concatenate(
            [
                trimesh.creation.box(extents=(0.25, 0.25, 0.25)),
                trimesh.creation.box(extents=(0.25, 0.25, 0.25)),
            ]
        )
        v = combined.vertices
        # glTF Y-up: blender z comes from gltf y → lift both boxes to blender z=0.9, spread on X.
        v[:8] += [-0.3, 0.9, 0.0]
        v[8:] += [0.3, 0.9, 0.0]
        comp_glb4 = tmp_path / "comp_multi.glb"
        combined.export(str(comp_glb4), file_type="glb")
        res4 = bridge.execute_tool(
            "stitch_component",
            {"component_glb_path": str(comp_glb4), "object_label": "multi"},
        )
        assert res4["object_name"] == "PrimaryCube"
        names4 = res4["stats"]["object_names"]
        assert not any(n.startswith("Forge3D_Component_") for n in names4), names4

        # --- Missing file raises ------------------------------------------------------------
        with pytest.raises(Exception):
            bridge.execute_tool(
                "stitch_component",
                {"component_glb_path": str(tmp_path / "missing.glb"), "object_label": "nope"},
            )
    finally:
        try:
            bridge.execute_tool("shutdown", {})
        except Exception:
            pass
        bridge.disconnect()


@pytest.mark.blender
def test_stitch_component_registry_handler_parity() -> None:
    """Every registry-active tool must have an addon TOOL_HANDLERS entry (source scan, no bpy)."""
    from forge3d.tools.registry import build_default_tool_registry

    reg = build_default_tool_registry()
    src = Path("blender_addon/forge3d_bridge/tool_executor.py").read_text()
    tree = ast.parse(src)
    handlers: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    handlers.add(k.value)
    active = [t.name for t in reg.list_tools() if getattr(t, "implemented_in_phase1", False)]
    missing = [name for name in active if name not in handlers]
    assert not missing, f"Registry-active tools without addon handlers: {missing}"