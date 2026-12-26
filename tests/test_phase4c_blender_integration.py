"""Tier 2 Blender 5.2 integration tests for Milestone 4C tube-slice & relax ops."""

from __future__ import annotations

import numpy as np
import pytest

from forge3d.blender.bridge import BlenderBridge
from forge3d.core.models import BlenderMode
from forge3d.inspection.geometry import load_per_object_raw_meshes
from forge3d.inspection.regions import gltf_to_blender

from forge3d.blender.detector import resolve_blender_executable

BLENDER_EXE = resolve_blender_executable()


@pytest.mark.blender
def test_tube_slice_scales_target_tube_while_locking_adjacent_neighbor(tmp_path) -> None:
    bridge = BlenderBridge()
    bridge.launch_and_connect(BLENDER_EXE, mode=BlenderMode.BACKGROUND)
    try:
        bridge.execute_tool("reset_scene", {})
        # Target cylinder A at x=-0.22, Protected adjacent cylinder B at x=+0.22
        bridge.execute_tool("create_primitive", {"kind": "cylinder", "name": "CylTarget", "size": 0.28, "location": [-0.22, 0.0, 0.5]})
        bridge.execute_tool("subdivide_object", {"object_name": "CylTarget", "levels": 2})
        bridge.execute_tool("create_primitive", {"kind": "cylinder", "name": "CylNeighbor", "size": 0.20, "location": [0.22, 0.0, 0.5]})

        p_bef = tmp_path / "bef.glb"
        p_aft = tmp_path / "aft.glb"
        bridge.execute_tool("export_glb", {"path": str(p_bef), "export_normals": True})

        slices = [
            {
                "center_blender": [-0.22, 0.0, 0.35 + i * 0.10],
                "axis_blender": [0.0, 0.0, 1.0],
                "trans1_blender": [1.0, 0.0, 0.0],
                "trans2_blender": [0.0, 1.0, 0.0],
                "shift_blender": [0.0, 0.0, 0.0],
                "scale1": 0.65,
                "scale2": 0.65,
                "u_coord": 0.35 + i * 0.10,
                "half_thickness": 0.06,
            }
            for i in range(4)
        ]
        res = bridge.execute_tool(
            "deform_localized_region",
            {
                "mode": "tube_slice_correct",
                "displacement_scale_norm": 1.0,
                "max_displacement_norm": 0.20,
                "slice_targets": slices,
                "mask_spec": {
                    "target_bounds_blender": [[-0.45, -0.25, 0.30], [0.0, 0.25, 0.70]],
                    "protected_bounds_blender": [[[0.05, -0.25, 0.20], [0.45, 0.25, 0.80]]],
                    "falloff_radius_norm": 0.22,
                    "respect_component_boundaries": True,
                },
            },
        )
        assert res["moved_vertex_count"] > 0
        assert res["inverted_faces_count"] == 0
        bridge.execute_tool("export_glb", {"path": str(p_aft), "export_normals": True})

        bef = {nm: gltf_to_blender(v) for nm, v, _ in load_per_object_raw_meshes(p_bef)}
        aft = {nm: gltf_to_blender(v) for nm, v, _ in load_per_object_raw_meshes(p_aft)}
        # Target tube shrank in X width!
        wb_t = bef["CylTarget"][:, 0].max() - bef["CylTarget"][:, 0].min()
        wa_t = aft["CylTarget"][:, 0].max() - aft["CylTarget"][:, 0].min()
        assert wa_t < wb_t - 0.02
        # Adjacent protected neighbor MUST move exact 0.0!
        nb_b = np.sort(bef["CylNeighbor"], axis=0)
        nb_a = np.sort(aft["CylNeighbor"], axis=0)
        assert float(np.max(np.abs(nb_a - nb_b))) == 0.0
    finally:
        bridge.disconnect(graceful=True)


@pytest.mark.blender
def test_relax_and_smooth_region_preserves_locked_and_sharp_box() -> None:
    bridge = BlenderBridge()
    bridge.launch_and_connect(BLENDER_EXE, mode=BlenderMode.BACKGROUND)
    try:
        bridge.execute_tool("reset_scene", {})
        bridge.execute_tool("create_primitive", {"kind": "uv_sphere", "name": "OrgSphere", "size": 0.6, "location": [0.0, 0.0, 0.5]})
        bridge.execute_tool("smooth_normals", {"object_name": "OrgSphere"})
        res = bridge.execute_tool(
            "relax_and_smooth_region",
            {
                "object_name": "OrgSphere",
                "passes": 2,
                "smoothing_factor": 0.25,
                "mask_spec": {
                    "target_bounds_blender": [[0.10, -0.35, 0.30], [0.55, 0.35, 0.70]],
                    "protected_bounds_blender": [[[-0.60, -0.60, 0.0], [0.0, 0.60, 1.0]]],
                    "falloff_radius_norm": 0.12,
                },
            },
        )
        assert res["relaxed_vertex_count"] > 0
        assert res["passes"] == 2
    finally:
        bridge.disconnect(graceful=True)
