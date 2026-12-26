"""Tier 2 — Real Blender 5.2 integration & rollback tests for Milestone 4A."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from forge3d.blender.bridge import BlenderBridge
from forge3d.blender.detector import detect_blender_installations
from forge3d.core.models import BlenderMode
from forge3d.inspection.geometry import inspect_mesh_geometry
from forge3d.refinement.sandbox import WorkingCopySandbox, compute_file_sha256
from forge3d.refinement.schemas import (
    DefectCluster,
    EvidenceQuality,
    EvidenceTier,
    LocalizationAccuracyClass,
    OperationRiskTier,
    ProtectedRegionSpec,
    RepairProposal,
    TransactionState,
)
from forge3d.refinement.transaction import RepairTransaction


def _blender_exe() -> str:
    installs = detect_blender_installations()
    if not installs:
        pytest.skip("Blender 5.2 not installed on this host.")
    return installs[0].executable


@pytest.mark.blender
def test_blender_repair_ops_attribute_and_safety_guards(tmp_path: Path) -> None:
    exe = _blender_exe()
    bridge = BlenderBridge()
    bridge.launch_and_connect(exe, mode=BlenderMode.BACKGROUND)
    try:
        # 1. clean_degenerate_geometry + remove_doubles_safe preserving two touching closed cubes
        bridge.execute_tool("reset_scene", {})
        bridge.execute_tool("create_primitive", {"kind": "cube", "name": "ShellA", "size": 1.0, "location": [0.0, 0.0, 0.5]})
        bridge.execute_tool("create_primitive", {"kind": "cube", "name": "ShellB", "size": 1.0, "location": [1.0, 0.0, 0.5]})
        res_rd = bridge.execute_tool(
            "remove_doubles_safe",
            {"preserve_separate_closed_components": True, "preserve_uv_seams": True, "preserve_material_boundaries": True},
        )
        assert res_rd["stats"]["disconnected_components"] == 2

        # 2. boolean_carve_region refuses cutter overlapping protected_bounds_blender
        with pytest.raises(Exception, match="protected"):
            bridge.execute_tool(
                "boolean_carve_region",
                {
                    "cutter_kind": "box",
                    "center_blender": [0.0, 0.0, 0.5],
                    "extents_blender": [0.4, 0.4, 0.4],
                    "protected_bounds_blender": [[[-0.5, -0.5, 0.0], [0.5, 0.5, 1.0]]],
                },
            )

        # 3. Valid box carve removes volume cleanly without leaving temp cutter object
        res_bc = bridge.execute_tool(
            "boolean_carve_region",
            {
                "object_name": "ShellA",
                "cutter_kind": "box",
                "center_blender": [0.0, 0.0, 0.5],
                "extents_blender": [0.4, 2.0, 0.4],
                "solver": "EXACT",
            },
        )
        assert "ShellA" in res_bc["affected_objects"]
        assert "_Forge3D_TempCutter" not in res_bc["stats"]["object_names"]

        # 4. fill_small_holes refuses to cap an intentional open cup
        from forge3d.refinement.fixtures import generate_validation_fixtures

        fix = generate_validation_fixtures(
            tmp_path / "fix",
            exe,
            names=["neg_intentional_open_shell", "neg_intentional_small_accessories", "synthetic_mesh_integrity"],
        )
        bridge.execute_tool("reset_scene", {})
        bridge.execute_tool("import_model", {"path": str(fix["neg_intentional_open_shell"] / "candidate.glb")})
        res_cup = bridge.execute_tool("fill_small_holes", {"require_predominantly_closed": True, "max_boundary_edge_ratio": 0.15})
        assert res_cup["loops_filled"] == 0

        # 5. recalculate_normals skips open thin shell safely
        res_nrm_skip = bridge.execute_tool("recalculate_normals", {"skip_open_thin_shells": True})
        assert len(res_nrm_skip["skipped_objects"]) >= 1

        # 6. remove_small_floaters_guarded preserves symmetric small studs
        bridge.execute_tool("reset_scene", {})
        bridge.execute_tool("import_model", {"path": str(fix["neg_intentional_small_accessories"] / "candidate.glb")})
        res_sym = bridge.execute_tool("remove_small_floaters_guarded", {"preserve_symmetric_pairs": True})
        assert res_sym["removed_component_count"] == 0

        # 7. synthetic_mesh_integrity exercises clean_degenerate, recalculate_normals, fill_small_holes & floater removal
        bridge.execute_tool("reset_scene", {})
        bridge.execute_tool("import_model", {"path": str(fix["synthetic_mesh_integrity"] / "candidate.glb")})
        res_deg = bridge.execute_tool("clean_degenerate_geometry", {})
        assert res_deg["after_degenerate"] == 0
        res_nrm = bridge.execute_tool("recalculate_normals", {"skip_open_thin_shells": False})
        assert res_nrm["after_inconsistent_edges"] <= res_nrm["before_inconsistent_edges"]
        res_hole = bridge.execute_tool("fill_small_holes", {"max_sides": 16, "max_hole_area_ratio": 0.02})
        assert res_hole["loops_filled"] >= 1
        res_flt = bridge.execute_tool("remove_small_floaters_guarded", {"preserve_symmetric_pairs": True})
        assert res_flt["removed_component_count"] >= 1
        # Intentional companion must remain intact
        assert any("Companion" in nm for nm in res_flt["stats"]["object_names"])
    finally:
        bridge.disconnect(graceful=True)


@pytest.mark.blender
def test_transaction_auto_rollback_on_bad_repair_cancel_and_crash(tmp_path: Path) -> None:
    exe = _blender_exe()
    bridge = BlenderBridge()
    bridge.launch_and_connect(exe, mode=BlenderMode.BACKGROUND)
    try:
        # Build clean cube GLB
        bridge.execute_tool("reset_scene", {})
        bridge.execute_tool("create_primitive", {"kind": "cube", "name": "Cube", "size": 1.0, "location": [0.0, 0.0, 0.5]})
        orig = tmp_path / "orig.glb"
        bridge.execute_tool("export_glb", {"path": str(orig)})
        orig_sha = compute_file_sha256(orig)
        orig_geo = inspect_mesh_geometry(orig)

        sb = WorkingCopySandbox(work_root=tmp_path / "work", run_id="rrun_rb", original_mesh_path=orig)
        cluster = DefectCluster(
            cluster_id="cls_1",
            defect_class="degenerate_triangles",
            evidence_tier=EvidenceTier.TIER_1_VERIFIED,
            evidence_quality=EvidenceQuality.MEASURED_EXACT,
            localization_class=LocalizationAccuracyClass.EXACT_INDICES,
        )

        # A) No-op repair (0 degenerates -> no improvement) must auto-rollback
        tx_noop = RepairTransaction(
            bridge=bridge,
            blender_executable=exe,
            sandbox=sb,
            run_id="rrun_rb",
            step_index=1,
            cluster=cluster,
            proposal=RepairProposal(
                cluster_id="cls_1",
                defect_class="degenerate_triangles",
                operation_name="clean_degenerate_geometry",
                risk_tier=OperationRiskTier.T0,
            ),
            attempt_number=1,
            before_geo=orig_geo,
            original_geo=orig_geo,
            skip_post_render=True,
        )
        s1, v1 = tx_noop.execute()
        assert s1.tx_state == TransactionState.ROLLED_BACK
        assert s1.verdict == "rejected"
        assert v1 is not None and not v1.accepted
        assert compute_file_sha256(orig) == orig_sha

        # B) Pre-cancelled transaction must auto-rollback cleanly
        ev = threading.Event()
        ev.set()
        tx_cancel = RepairTransaction(
            bridge=bridge,
            blender_executable=exe,
            sandbox=sb,
            run_id="rrun_rb",
            step_index=2,
            cluster=cluster,
            proposal=RepairProposal(
                cluster_id="cls_1",
                defect_class="degenerate_triangles",
                operation_name="clean_degenerate_geometry",
                risk_tier=OperationRiskTier.T0,
            ),
            attempt_number=2,
            before_geo=orig_geo,
            original_geo=orig_geo,
            cancel_event=ev,
            skip_post_render=True,
        )
        s2, _ = tx_cancel.execute()
        assert s2.tx_state == TransactionState.ROLLED_BACK
        assert s2.verdict == "cancelled"

        # C) Simulated Blender crash mid-transaction recovers & relaunches bridge cleanly
        def _kill_blender() -> None:
            bridge.emergency_stop()

        tx_crash = RepairTransaction(
            bridge=bridge,
            blender_executable=exe,
            sandbox=sb,
            run_id="rrun_rb",
            step_index=3,
            cluster=cluster,
            proposal=RepairProposal(
                cluster_id="cls_1",
                defect_class="degenerate_triangles",
                operation_name="clean_degenerate_geometry",
                risk_tier=OperationRiskTier.T0,
            ),
            attempt_number=3,
            before_geo=orig_geo,
            original_geo=orig_geo,
            inject_failure_fn=_kill_blender,
            skip_post_render=True,
        )
        s3, _ = tx_crash.execute()
        assert s3.tx_state == TransactionState.ROLLED_BACK
        assert s3.verdict == "error"
        assert bridge.is_connected
        assert compute_file_sha256(orig) == orig_sha
        assert compute_file_sha256(sb.accepted_glb_path) == orig_sha
    finally:
        bridge.disconnect(graceful=True)


@pytest.mark.blender
def test_glb_roundtrip_stability_preserves_normals_uvs_and_materials(tmp_path: Path) -> None:
    """3 consecutive GLB round-trips on a mixed smooth/sharp, UV-mapped, 2-material cube stay stable."""
    import json
    import subprocess

    exe = _blender_exe()
    base_glb = tmp_path / "mixed_cube.glb"
    script = tmp_path / "make_mixed_cube.py"
    script.write_text(
        f"""
import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.5))
obj = bpy.context.active_object
m1 = bpy.data.materials.new("MatA")
m2 = bpy.data.materials.new("MatB")
obj.data.materials.append(m1)
obj.data.materials.append(m2)
for i, p in enumerate(obj.data.polygons):
    p.use_smooth = (i < 3)
    p.material_index = 0 if i < 3 else 1
obj.data.update()
bpy.ops.export_scene.gltf(filepath=r"{base_glb}", export_format="GLB", export_normals=True, export_texcoords=True, export_materials="EXPORT")
""",
        encoding="utf-8",
    )
    subprocess.run([exe, "--background", "--factory-startup", "--python", str(script)], check=True, capture_output=True)

    counts: list[tuple[int, int, int, int]] = []
    cur = base_glb
    bridge = BlenderBridge()
    bridge.launch_and_connect(exe, mode=BlenderMode.BACKGROUND)
    try:
        for i in range(3):
            bridge.execute_tool("reset_scene", {})
            bridge.execute_tool("import_model", {"path": str(cur), "merge_vertices": True, "import_shading": "NORMALS"})
            nxt = tmp_path / f"rt_{i + 1}.glb"
            bridge.execute_tool("export_glb", {"path": str(nxt), "apply_modifiers": True, "export_normals": True})
            g = inspect_mesh_geometry(nxt)
            counts.append((g.render_vertex_count, g.geometric_vertex_count, g.face_count, g.geometric_boundary_edge_count))
            assert g.has_vertex_normals_attr is True
            assert g.has_uv_attr is True
            cur = nxt
        # Zero progressive inflation across RT1 -> RT2 -> RT3
        assert counts[0] == counts[1] == counts[2], f"Round-trip drift detected: {counts}"
    finally:
        bridge.disconnect(graceful=True)


@pytest.mark.blender
def test_clean_degenerate_geometry_never_punches_boundary_holes(tmp_path: Path) -> None:
    """Manifold-safe degenerate collapse must drop degenerate triangles to 0 with 0 new boundary edges."""
    from forge3d.refinement.fixtures import generate_validation_fixtures

    exe = _blender_exe()
    fix = generate_validation_fixtures(tmp_path / "fix", exe, names=["synthetic_mesh_integrity"])
    src = fix["synthetic_mesh_integrity"] / "candidate.glb"
    g_before = inspect_mesh_geometry(src)

    bridge = BlenderBridge()
    bridge.launch_and_connect(exe, mode=BlenderMode.BACKGROUND)
    try:
        bridge.execute_tool("reset_scene", {})
        bridge.execute_tool("import_model", {"path": str(src), "merge_vertices": True, "import_shading": "NORMALS"})
        res = bridge.execute_tool("clean_degenerate_geometry", {})
        assert res["after_degenerate"] == 0
        assert res["after_boundary_edges"] <= res["before_boundary_edges"]
        out_glb = tmp_path / "cleaned.glb"
        bridge.execute_tool("export_glb", {"path": str(out_glb), "export_normals": bool(g_before.has_vertex_normals_attr)})
        g_after = inspect_mesh_geometry(out_glb)
        assert g_after.degenerate_triangle_count == 0
        assert g_after.geometric_boundary_edge_count <= g_before.geometric_boundary_edge_count
    finally:
        bridge.disconnect(graceful=True)


@pytest.mark.blender
def test_fixed_normalization_freezes_camera_matrices_identically(tmp_path: Path) -> None:
    """After-edit render with fixed_normalization must reproduce bit-identical camera matrices."""
    import json
    from forge3d.inspection.renderer import InspectionRenderConfig, render_inspection_for_mesh
    from forge3d.refinement.transaction import build_fixed_normalization

    exe = _blender_exe()
    bridge = BlenderBridge()
    bridge.launch_and_connect(exe, mode=BlenderMode.BACKGROUND)
    try:
        bridge.execute_tool("reset_scene", {})
        bridge.execute_tool("create_primitive", {"kind": "cube", "name": "Small", "size": 1.0, "location": [0, 0, 0.5]})
        p1 = tmp_path / "small.glb"
        bridge.execute_tool("export_glb", {"path": str(p1)})

        bridge.execute_tool("create_primitive", {"kind": "cube", "name": "Wide", "size": 2.0, "location": [2.0, 0, 1.0]})
        p2 = tmp_path / "wide.glb"
        bridge.execute_tool("export_glb", {"path": str(p2)})
    finally:
        bridge.disconnect(graceful=True)

    r1 = render_inspection_for_mesh(
        p1, exe, tmp_path / "c1",
        config=InspectionRenderConfig(views=["front", "front_left_3q"], passes=["clay", "silhouette"], resolution=512),
    )
    fn = build_fixed_normalization(r1)
    assert fn is not None
    r2 = render_inspection_for_mesh(
        p2, exe, tmp_path / "c2",
        config=InspectionRenderConfig(
            views=["front", "front_left_3q"],
            passes=["clay", "silhouette"],
            resolution=512,
            fixed_normalization=fn,
        ),
    )
    assert r1.normalization["scale"] == r2.normalization["scale"]
    assert r1.normalization["offset"] == r2.normalization["offset"]
    for vw in ("front", "front_left_3q"):
        assert r1.cameras[vw]["view_matrix"] == r2.cameras[vw]["view_matrix"]
        assert r1.cameras[vw]["projection_matrix"] == r2.cameras[vw]["projection_matrix"]
        assert r1.cameras[vw]["ortho_scale"] == r2.cameras[vw]["ortho_scale"]
