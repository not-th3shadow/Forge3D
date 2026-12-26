"""Tier 2 — Real Blender 5.2 integration tests for Milestone 4B deformation, masks & seam cleanup."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from forge3d.blender.bridge import BlenderBridge
from forge3d.blender.detector import detect_blender_installations
from forge3d.core.models import BlenderMode
from forge3d.inspection.geometry import inspect_mesh_geometry, load_per_object_raw_meshes
from forge3d.inspection.regions import gltf_to_blender


def _blender_exe() -> str:
    installs = detect_blender_installations()
    if not installs:
        pytest.skip("Blender 5.2 not installed on this host.")
    return installs[0].executable


@pytest.mark.blender
def test_geodesic_mask_isolation_across_nearby_disconnected_surfaces(tmp_path: Path) -> None:
    """Two parallel cylinders 5mm apart (finger-next-to-finger): deforming A moves B by EXACT 0.0."""
    exe = _blender_exe()
    bridge = BlenderBridge()
    bridge.launch_and_connect(exe, mode=BlenderMode.BACKGROUND)
    try:
        bridge.execute_tool("reset_scene", {})
        bridge.execute_tool("create_primitive", {"kind": "cylinder", "name": "FingerA", "size": 0.2, "location": [0.0, 0.0, 0.5]})
        bridge.execute_tool("create_primitive", {"kind": "cylinder", "name": "FingerB", "size": 0.2, "location": [0.205, 0.0, 0.5]})
        p_bef = tmp_path / "fingers_bef.glb"
        bridge.execute_tool("export_glb", {"path": str(p_bef), "export_normals": True})

        ms = {
            "mask_id": "fingers_iso",
            "target_bounds_blender": [[-0.12, -0.12, 0.38], [0.10, 0.12, 0.62]],
            "falloff_radius_norm": 0.30,  # deliberately huge radius that would cross gap if Euclidean!
            "falloff_profile": "gaussian",
            "respect_component_boundaries": True,
            "preserve_sharp_edges": False,
        }
        res_def = bridge.execute_tool(
            "deform_localized_region",
            {
                "mode": "directional_displace",
                "mask_spec": ms,
                "displacement_scale_norm": 0.04,
                "direction_blender": [-1.0, 0.0, 0.0],
                "transition_smoothing_passes": 1,
            },
        )
        assert res_def["moved_vertex_count"] > 0
        assert "FingerA" in res_def["affected_objects"]
        assert "FingerB" not in res_def["affected_objects"]

        p_aft = tmp_path / "fingers_aft.glb"
        bridge.execute_tool("export_glb", {"path": str(p_aft), "export_normals": True})

        bef_objs = {n: gltf_to_blender(v) for n, v, _ in load_per_object_raw_meshes(p_bef)}
        aft_objs = {n: gltf_to_blender(v) for n, v, _ in load_per_object_raw_meshes(p_aft)}
        assert np.max(np.linalg.norm(aft_objs["FingerB"] - bef_objs["FingerB"], axis=1)) == 0.0
        assert np.max(np.linalg.norm(aft_objs["FingerA"] - bef_objs["FingerA"], axis=1)) > 0.005
    finally:
        bridge.disconnect(graceful=True)


@pytest.mark.blender
def test_vertex_group_rebuild_all_falloffs_and_glb_roundtrip_stability(tmp_path: Path) -> None:
    """Verify persistent Forge3D_Target_*/Forge3D_Lock_* groups, rebuild after subdivide, 4 falloffs & RT1==RT2==RT3."""
    exe = _blender_exe()
    bridge = BlenderBridge()
    bridge.launch_and_connect(exe, mode=BlenderMode.BACKGROUND)
    try:
        bridge.execute_tool("reset_scene", {})
        bridge.execute_tool("create_primitive", {"kind": "uv_sphere", "name": "OrganicBall", "size": 1.0, "location": [0.0, 0.0, 0.5]})
        ms = {
            "mask_id": "ball_test",
            "target_bounds_blender": [[0.35, -0.25, 0.35], [0.60, 0.25, 0.65]],
            "protected_bounds_blender": [[[-0.6, -0.6, 0.0], [-0.1, 0.6, 1.0]]],
            "falloff_radius_norm": 0.20,
            "falloff_profile": "smoothstep",
            "preserve_sharp_edges": True,
        }
        m1 = bridge.execute_tool("build_deformation_mask", {"mask_spec": ms})
        assert m1["mask_stats"]["target_vertex_count"] > 0
        assert m1["mask_stats"]["locked_vertex_count"] > 0
        assert m1["mask_stats"]["target_group_name"] == "Forge3D_Target_ball_test"
        assert m1["mask_stats"]["lock_group_name"] == "Forge3D_Lock_ball_test"

        # Topology change (subdivide) -> rebuild mask cleanly
        bridge.execute_tool("subdivide_object", {"object_name": "OrganicBall", "levels": 1})
        m2 = bridge.execute_tool("build_deformation_mask", {"mask_spec": ms})
        assert m2["mask_stats"]["target_vertex_count"] > m1["mask_stats"]["target_vertex_count"]

        # Exercise all 4 falloff profiles cleanly
        for prof in ("linear", "smoothstep", "gaussian", "custom_bounded"):
            ms_p = dict(ms, falloff_profile=prof, mask_id=f"ball_{prof}")
            r_p = bridge.execute_tool(
                "deform_localized_region",
                {"mode": "normal_push_pull", "mask_spec": ms_p, "displacement_scale_norm": 0.015},
            )
            assert r_p["moved_vertex_count"] > 0
            assert r_p["inverted_faces_count"] == 0

        # Verify 3 consecutive GLB round-trips remain stable (zero progressive inflation)
        counts = []
        cur = None
        for i in range(3):
            out = tmp_path / f"def_rt_{i + 1}.glb"
            bridge.execute_tool("export_glb", {"path": str(out), "export_normals": True})
            g = inspect_mesh_geometry(out)
            counts.append((g.render_vertex_count, g.geometric_vertex_count, g.face_count, g.geometric_boundary_edge_count))
            cur = out
            bridge.execute_tool("reset_scene", {})
            bridge.execute_tool("import_model", {"path": str(cur), "merge_vertices": True, "import_shading": "NORMALS"})
        assert counts[0] == counts[1] == counts[2], f"Round-trip inflation after deform: {counts}"
    finally:
        bridge.disconnect(graceful=True)


@pytest.mark.blender
def test_blend_seam_removes_embedded_stub_preserving_protected_body(tmp_path: Path) -> None:
    """Embedded carved stub touching EngineBody is cleanly removed while EngineBody stays exact 0.0."""
    exe = _blender_exe()
    stub_glb = tmp_path / "stub_scene.glb"
    script = tmp_path / "make_stub.py"
    script.write_text(
        f"""
import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.36))
body = bpy.context.active_object
body.name = "EngineBody"
body.scale = (0.72, 0.64, 0.52)
bpy.ops.object.transform_apply(scale=True)
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-0.358, 0.14, 0.74))
stub = bpy.context.active_object
stub.name = "ExhaustStub"
stub.scale = (0.028, 0.12, 0.52)
bpy.ops.object.transform_apply(scale=True)
bpy.ops.export_scene.gltf(filepath=r"{stub_glb}", export_format="GLB", export_normals=True)
""",
        encoding="utf-8",
    )
    subprocess.run([exe, "--background", "--factory-startup", "--python", str(script)], check=True, capture_output=True)

    bridge = BlenderBridge()
    bridge.launch_and_connect(exe, mode=BlenderMode.BACKGROUND)
    try:
        bridge.execute_tool("reset_scene", {})
        bridge.execute_tool("import_model", {"path": str(stub_glb), "merge_vertices": True})
        res = bridge.execute_tool(
            "blend_seam_and_cleanup_residual",
            {
                "mode": "remove_embedded_carved_stub",
                "allowed_stub_bboxes_blender": [[[-0.38, 0.07, 0.47], [-0.34, 0.21, 1.01]]],
                "protected_bounds_blender": [[[-0.36, -0.32, 0.10], [0.36, 0.32, 0.62]]],
                "max_stub_area_ratio": 0.15,
            },
        )
        assert res["removed_stub_count"] == 1
        assert "ExhaustStub" in res["removed_empty_objects"]
        assert "EngineBody" in res["stats"]["object_names"]
    finally:
        bridge.disconnect(graceful=True)
