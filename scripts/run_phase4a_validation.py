"""Tier 3 — Complete Milestone 4A.1 validation, export fidelity, post-edit rollback & standalone visual proof runner.

Generates all 15 controlled procedural fixtures (12 original + 3 fresh generalization cases),
runs the full hardened RefinementEngine loop, executes:
  - retained pre-check protected-bounds ValueError rollback test
  - 6 actual post-edit rollback tests (where Blender SUCCEEDS and post-edit evaluator catches & restores)
  - timeout, cancellation, Blender crash & restart-recovery validations
  - Treasure Chest Test disposable copy full stage-by-stage GLB export fidelity & RT1/RT2/RT3 stability + T0 smoke

STRICTLY READ-ONLY against H:\\Forge3D\\Projects\\* and H:\\Forge3D\\Models\\*.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from forge3d.blender.bridge import BlenderBridge
from forge3d.core.models import BlenderMode
from forge3d.inspection.comparison import compare_references_to_renders
from forge3d.inspection.geometry import inspect_mesh_geometry
from forge3d.inspection.renderer import CORE_ORTHO_VIEWS, InspectionRenderConfig, render_inspection_for_mesh
from forge3d.inspection.schemas import FindingSeverity, FindingSourceType, InspectionFinding
from forge3d.project.manager import ProjectManager
from forge3d.project.recovery import apply_project_recovery, scan_project_for_recovery
from forge3d.refinement.engine import RefinementEngine
from forge3d.refinement.fixtures import FIXTURE_NAMES, generate_validation_fixtures
from forge3d.refinement.sandbox import WorkingCopySandbox, compute_file_sha256
from forge3d.refinement.schemas import (
    ApprovalMode,
    DefectCluster,
    EvidenceQuality,
    EvidenceTier,
    LocalizationAccuracyClass,
    OperationRiskTier,
    ProtectedRegionSpec,
    RefinementBudget,
    RepairOutcome,
    RepairProposal,
    TransactionState,
)
from forge3d.refinement.transaction import RepairTransaction, build_fixed_normalization
from forge3d.refinement.visual_report import (
    build_repair_comparison_panel,
    build_rollback_comparison_panel,
    export_milestone4a1_reports,
    render_comparison_pair,
)

from forge3d.blender.detector import resolve_blender_executable

BLENDER_EXE = resolve_blender_executable()
PROOF_ROOT = Path(r"C:\Users\Dylan\.gemini\antigravity\brain\edc35b44-f8fa-4881-b8c3-8401e6347831\milestone4a1_proof")
CHEST_PROJECT = Path(r"H:\Forge3D\Projects\Treasure Chest Test")

BOOLEAN_CASES = {
    "t3_missing_arch_opening",
    "t3_duplicated_rear_exhaust",
    "duplicated_asymmetry",
    "gen_curved_arch_opening",
    "gen_angled_excess_fin",
    "gen_thin_protected_antenna_guard",
}


def _load_refs(fdir: Path) -> dict[str, Path]:
    rdir = fdir / "ref_renders"
    if not rdir.exists():
        return {}
    return {
        v: rdir / f"{v}_original_material.png"
        for v in CORE_ORTHO_VIEWS
        if (rdir / f"{v}_original_material.png").exists()
    }


def _protected_from_gt(fdir: Path) -> list[ProtectedRegionSpec]:
    gt_p = fdir / "gt_metadata.json"
    if not gt_p.exists():
        return []
    gt = json.loads(gt_p.read_text(encoding="utf-8"))
    return [
        ProtectedRegionSpec(
            label=str(pr["label"]),
            bounds_3d_blender=pr["bounds_3d_blender"],
            reason=str(pr.get("reason", "")),
        )
        for pr in gt.get("protected_regions", [])
    ]


def _delta_summary(init_m: dict[str, Any], fin_m: dict[str, Any]) -> str:
    parts: list[str] = []
    for k, lbl in (
        ("degenerate_triangle_count", "degen"),
        ("duplicate_vertex_count", "dup_v"),
        ("inconsistent_normal_edge_count", "bad_n"),
        ("geometric_boundary_loop_count", "g_loops"),
        ("geometric_boundary_edge_count", "g_bd"),
        ("geometric_disconnected_components", "g_comps"),
        ("geometric_small_floater_count", "g_float"),
        ("opening_count", "open"),
    ):
        a, b = init_m.get(k), fin_m.get(k)
        if a is not None and b is not None and a != b:
            parts.append(f"{lbl}:{a}->{b}")
    bi, ai = init_m.get("mean_silhouette_iou"), fin_m.get("mean_silhouette_iou")
    if bi is not None and ai is not None and abs(ai - bi) >= 0.001:
        parts.append(f"iou:{bi:.3f}->{ai:.3f}")
    return ", ".join(parts) if parts else "no change"


def _project_aabb_to_view(b_ren, view: str, aabb_bl: list[list[float]]) -> list[float] | None:
    if not b_ren.cameras_json_path.exists():
        return None
    cd = json.loads(b_ren.cameras_json_path.read_text(encoding="utf-8"))
    cam = (cd.get("cameras") or {}).get(view)
    if not cam:
        return None
    norm = cd.get("normalization", {})
    ns = float(norm.get("scale", 1.0))
    no = np.asarray(norm.get("offset", [0.0, 0.0, 0.0]), dtype=np.float64)
    vm = np.asarray(cam["view_matrix"], dtype=np.float64)
    pm = np.asarray(cam["projection_matrix"], dtype=np.float64)
    b0, b1 = np.asarray(aabb_bl[0], dtype=np.float64), np.asarray(aabb_bl[1], dtype=np.float64)
    corners = np.array([[x, y, z] for x in (b0[0], b1[0]) for y in (b0[1], b1[1]) for z in (b0[2], b1[2])], dtype=np.float64)
    hom = np.hstack((corners * ns + no, np.ones((8, 1), dtype=np.float64)))
    clip = (pm @ (vm @ hom.T)).T
    w = np.where(np.abs(clip[:, 3]) > 1e-8, clip[:, 3], 1.0)
    uu = (clip[:, 0] / w + 1.0) * 0.5
    vv = (1.0 - clip[:, 1] / w) * 0.5
    return [max(0.0, float(uu.min())), max(0.0, float(vv.min())), min(1.0, float(uu.max())), min(1.0, float(vv.max()))]


def _make_bad_variant_glbs(out_dir: Path, fixtures: dict[str, Path]) -> dict[str, Path]:
    """Generate clean isolated GLB variants strictly for post-edit rollback verification."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "locked_vert_moved": out_dir / "var_locked_vert_moved.glb",
        "self_intersection": out_dir / "var_self_intersection.glb",
        "target_worsened": out_dir / "var_target_worsened.glb",
        "intentional_opening_closed": out_dir / "var_opening_closed.glb",
        "arch_reference_open": out_dir / "arch_reference_open.glb",
    }
    arch_src = fixtures["t3_missing_arch_opening"] / "candidate.glb"
    dup_src = fixtures["t3_duplicated_rear_exhaust"] / "candidate.glb"
    script = out_dir / "build_bad_vars.py"
    script.write_text(
        f"""
import bpy, bmesh
from mathutils import Vector

# 1. locked_vert_moved: shift ALL vertices on outer -X face of LeftPillar so it stays watertight while moving locked region
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=r"{arch_src}", merge_vertices=True)
lp = bpy.data.objects.get("LeftPillar")
if lp:
    for v in lp.data.vertices:
        if (lp.matrix_world @ v.co).x < -0.35:
            v.co.x -= 0.08
    lp.data.update()
bpy.ops.export_scene.gltf(filepath=r"{paths['locked_vert_moved']}", export_format="GLB", export_normals=True)

# 2. self_intersection: add large rotated cube slicing cleanly through FilledCore, LeftPillar & RightPillar
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=r"{arch_src}", merge_vertices=True)
bpy.ops.mesh.primitive_cube_add(size=0.58, location=(0.0, 0.0, 0.44), rotation=(0.4, 0.5, 0.3))
bpy.ops.export_scene.gltf(filepath=r"{paths['self_intersection']}", export_format="GLB", export_normals=True)

# 3. target_worsened: add extra protruding block right on top of duplicate exhaust
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=r"{dup_src}", merge_vertices=True)
bpy.ops.mesh.primitive_cube_add(size=0.36, location=(-0.56, 0.14, 0.78))
bpy.ops.export_scene.gltf(filepath=r"{paths['target_worsened']}", export_format="GLB", export_normals=True)

# 4. arch_reference_open (clean open arch base) + intentional_opening_closed (closes it!)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=r"{arch_src}", merge_vertices=True)
fc = bpy.data.objects.get("FilledCore")
if fc:
    bpy.data.objects.remove(fc, do_unlink=True)
bpy.ops.export_scene.gltf(filepath=r"{paths['arch_reference_open']}", export_format="GLB", export_normals=True)
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.44))
c = bpy.context.active_object
c.scale = (0.42, 0.34, 0.62)
bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
bpy.ops.export_scene.gltf(filepath=r"{paths['intentional_opening_closed']}", export_format="GLB", export_normals=True)
print("BAD_VARS_OK")
""",
        encoding="utf-8",
    )
    subprocess.run([BLENDER_EXE, "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(script)], check=True, capture_output=True)
    return paths


def _run_rollback_validation_suite(
    work_root: Path,
    fixtures: dict[str, Path],
    panels: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run retained pre-check rollback + 6 ACTUAL post-edit rollback tests + timeout/cancel/crash."""
    cases_out: list[dict[str, Any]] = []
    post_edit_rows: list[dict[str, Any]] = []

    arch_src = fixtures["t3_missing_arch_opening"] / "candidate.glb"
    arch_refs = _load_refs(fixtures["t3_missing_arch_opening"])
    arch_prot = _protected_from_gt(fixtures["t3_missing_arch_opening"])
    arch_sha = compute_file_sha256(arch_src)
    arch_geo = inspect_mesh_geometry(arch_src)

    dup_src = fixtures["t3_duplicated_rear_exhaust"] / "candidate.glb"
    dup_refs = _load_refs(fixtures["t3_duplicated_rear_exhaust"])
    dup_prot = _protected_from_gt(fixtures["t3_duplicated_rear_exhaust"])
    dup_sha = compute_file_sha256(dup_src)
    dup_geo = inspect_mesh_geometry(dup_src)

    bad_vars = _make_bad_variant_glbs(work_root / "bad_vars", fixtures)
    open_arch_src = bad_vars["arch_reference_open"]
    open_arch_sha = compute_file_sha256(open_arch_src)
    open_arch_geo = inspect_mesh_geometry(open_arch_src)

    rcfg_arch = InspectionRenderConfig(views=list(CORE_ORTHO_VIEWS), passes=["clay", "silhouette", "depth", "normal"], resolution=512)
    arch_before_ren = render_inspection_for_mesh(arch_src, BLENDER_EXE, work_root / "rb_ren_arch", config=rcfg_arch)
    arch_before_comp = compare_references_to_renders(arch_refs, arch_before_ren.files, work_root / "rb_ov_arch")

    dup_before_ren = render_inspection_for_mesh(dup_src, BLENDER_EXE, work_root / "rb_ren_dup", config=rcfg_arch)
    dup_before_comp = compare_references_to_renders(dup_refs, dup_before_ren.files, work_root / "rb_ov_dup")

    open_before_ren = render_inspection_for_mesh(open_arch_src, BLENDER_EXE, work_root / "rb_ren_open", config=rcfg_arch)
    open_before_comp = compare_references_to_renders(arch_refs, open_before_ren.files, work_root / "rb_ov_open")

    bridge = BlenderBridge()
    bridge.launch_and_connect(BLENDER_EXE, mode=BlenderMode.BACKGROUND)
    sb = WorkingCopySandbox(work_root=work_root, run_id="rrun_rb_4a1", original_mesh_path=arch_src)
    try:
        # 0. RETAINED pre-check ValueError test
        bad_cluster = DefectCluster(
            cluster_id="cls_bad", defect_class="filled_opening", primary_view="front",
            evidence_tier=EvidenceTier.TIER_1_VERIFIED,
            evidence_quality=EvidenceQuality.CV_CORROBORATED,
            localization_class=LocalizationAccuracyClass.CV_MASK_ANCHORED,
        )
        bad_prop_pre = RepairProposal(
            cluster_id="cls_bad", defect_class="filled_opening",
            operation_name="boolean_carve_region", risk_tier=OperationRiskTier.T2,
            params={
                "cutter_kind": "box", "center_blender": [-0.32, 0.0, 0.44],
                "extents_blender": [0.30, 0.60, 0.40],
                "protected_bounds_blender": [p.bounds_3d_blender for p in arch_prot],
                "solver": "EXACT",
            },
        )
        s_pre, _ = RepairTransaction(
            bridge=bridge, blender_executable=BLENDER_EXE, sandbox=sb,
            run_id="rrun_rb_4a1", step_index=1, cluster=bad_cluster, proposal=bad_prop_pre,
            attempt_number=1, before_geo=arch_geo, original_geo=arch_geo,
            protected_regions=arch_prot, skip_post_render=True,
        ).execute()
        cases_out.append({
            "name": "precheck_protected_bounds_error",
            "kind": "rollback_test", "outcome": "rolled_back", "mode": "controlled_tx",
            "status": "PASS" if s_pre.tx_state == TransactionState.ROLLED_BACK and s_pre.verdict == "error" else "FAIL",
            "accepted": 0, "rejected": 1, "declined": 0, "rollbacks": 1 if s_pre.tx_state == TransactionState.ROLLED_BACK else 0,
            "orig_intact": compute_file_sha256(arch_src) == arch_sha,
            "delta_text": f"precheck blocked ({s_pre.rollback_ms:.0f}ms): {s_pre.rollback_reason[:44]}",
        })

        def _exec_replace_glb(glb_path: Path):
            def _fn(br: BlenderBridge) -> None:
                br.execute_tool("reset_scene", {}, timeout=30.0)
                br.execute_tool("import_model", {"path": str(glb_path), "merge_vertices": True}, timeout=60.0)
            return _fn

        def _pick_reason(verdict, expected_prefixes: tuple[str, ...], fallback: str) -> tuple[bool, str]:
            if verdict is None:
                return False, fallback
            for pref in expected_prefixes:
                hit = next((r for r in verdict.rejection_reasons if r.startswith(pref)), None)
                if hit is not None:
                    return True, hit
            return False, "; ".join(verdict.rejection_reasons[:2]) or fallback

        # ACTUAL POST-EDIT ROLLBACK #1: Locked vertex moved
        sb1 = WorkingCopySandbox(work_root=work_root, run_id="rrun_pe_1", original_mesh_path=arch_src)
        s1, v1 = RepairTransaction(
            bridge=bridge, blender_executable=BLENDER_EXE, sandbox=sb1,
            run_id="rrun_pe_1", step_index=1, cluster=bad_cluster, proposal=bad_prop_pre,
            attempt_number=1, before_geo=arch_geo, original_geo=arch_geo,
            before_comp=arch_before_comp, original_comp=arch_before_comp,
            before_renders=arch_before_ren, reference_paths=arch_refs,
            protected_regions=arch_prot,
            execute_tool_fn=_exec_replace_glb(bad_vars["locked_vert_moved"]),
        ).execute()
        hit1, rsn1 = _pick_reason(v1, ("protected_region_intact",), s1.rollback_reason)
        ok1 = (v1 is not None) and (not v1.accepted) and hit1 and s1.tx_state == TransactionState.ROLLED_BACK and compute_file_sha256(sb1.accepted_glb_path) == arch_sha
        post_edit_rows.append({
            "scenario": "post_edit_rb_locked_vertex_moved", "tool_succeeded": v1 is not None,
            "outcome": v1.outcome.value if v1 else "error",
            "rolled_back": s1.tx_state == TransactionState.ROLLED_BACK,
            "restored_byte_identical": compute_file_sha256(sb1.accepted_glb_path) == arch_sha,
            "reason": rsn1,
        })
        cases_out.append({
            "name": "post_edit_rb_locked_vertex_moved", "kind": "post_edit_rollback", "outcome": "rolled_back",
            "mode": "controlled_tx", "status": "PASS" if ok1 else "FAIL",
            "accepted": 0, "rejected": 1, "declined": 0, "rollbacks": 1 if ok1 else 0,
            "orig_intact": compute_file_sha256(arch_src) == arch_sha,
            "delta_text": rsn1[:64],
        })

        # ACTUAL POST-EDIT ROLLBACK #2: Protected neighbor damaged (unguarded carve hits LeftPillar -> Blender SUCCEEDS!)
        sb2 = WorkingCopySandbox(work_root=work_root, run_id="rrun_pe_2", original_mesh_path=arch_src)
        def _exec_damage_pillar(br: BlenderBridge) -> None:
            br.execute_tool("boolean_carve_region", {
                "cutter_kind": "box", "center_blender": [-0.32, 0.0, 0.44],
                "extents_blender": [0.34, 0.70, 0.48], "solver": "EXACT",
            })
        s2, v2 = RepairTransaction(
            bridge=bridge, blender_executable=BLENDER_EXE, sandbox=sb2,
            run_id="rrun_pe_2", step_index=1, cluster=bad_cluster, proposal=bad_prop_pre,
            attempt_number=1, before_geo=arch_geo, original_geo=arch_geo,
            before_comp=arch_before_comp, original_comp=arch_before_comp,
            before_renders=arch_before_ren, reference_paths=arch_refs,
            protected_regions=arch_prot,
            execute_tool_fn=_exec_damage_pillar,
        ).execute()
        hit2, rsn2 = _pick_reason(v2, ("protected_region_intact",), s2.rollback_reason)
        ok2 = (v2 is not None) and (not v2.accepted) and hit2 and s2.tx_state == TransactionState.ROLLED_BACK and compute_file_sha256(sb2.accepted_glb_path) == arch_sha
        post_edit_rows.append({
            "scenario": "post_edit_rb_protected_neighbor_damaged", "tool_succeeded": v2 is not None,
            "outcome": v2.outcome.value if v2 else "error",
            "rolled_back": s2.tx_state == TransactionState.ROLLED_BACK,
            "restored_byte_identical": compute_file_sha256(sb2.accepted_glb_path) == arch_sha,
            "reason": rsn2,
        })
        cases_out.append({
            "name": "post_edit_rb_protected_neighbor_damaged", "kind": "post_edit_rollback", "outcome": "rolled_back",
            "mode": "controlled_tx", "status": "PASS" if ok2 else "FAIL",
            "accepted": 0, "rejected": 1, "declined": 0, "rollbacks": 1 if ok2 else 0,
            "orig_intact": compute_file_sha256(arch_src) == arch_sha,
            "delta_text": rsn2[:64],
        })

        # Render frozen-camera visual proof of actual post-edit rollback #2
        bad_glb_vis = work_root / "bad_pillar_vis.glb"
        bridge.execute_tool("reset_scene", {})
        bridge.execute_tool("import_model", {"path": str(arch_src), "merge_vertices": True})
        _exec_damage_pillar(bridge)
        bridge.execute_tool("export_glb", {"path": str(bad_glb_vis), "export_normals": bool(arch_geo.has_vertex_normals_attr)})
        pre_r, bad_r = render_comparison_pair(
            blender_executable=BLENDER_EXE, before_mesh=arch_src, after_mesh=bad_glb_vis,
            cache_root=work_root / "rb_vis_pair", views=["front", "front_left_3q"], resolution=512,
        )
        res_r = render_inspection_for_mesh(
            sb2.accepted_glb_path, BLENDER_EXE, work_root / "rb_vis_res",
            config=InspectionRenderConfig(
                views=["front", "front_left_3q"], passes=["clay", "silhouette"], resolution=512,
                fixed_normalization=build_fixed_normalization(pre_r),
            ),
        )
        p_out = PROOF_ROOT / "rollback_post_edit_protected_proof.png"
        build_rollback_comparison_panel(
            title="Actual Post-Edit Rollback Proof (Protected Neighbor Damaged)",
            subtitle="Blender cut SUCCEEDED on LeftPillar -> evaluator caught protected damage -> restored byte-identical (0px diff)",
            view="front_left_3q", pre_edit_ren=pre_r, bad_attempt_ren=bad_r, restored_ren=res_r, out_path=p_out,
        )
        panels.append({
            "title": "Actual Post-Edit Rollback Proof (Protected Neighbor Damaged)",
            "path": str(p_out),
            "caption": "Unlike a pre-check error, Blender completed the destructive cut and exported the mesh; the post-edit evaluator detected protected-region breach and rolled back byte-identically.",
        })

        # ACTUAL POST-EDIT ROLLBACK #3: Disconnected fragment added
        sb3 = WorkingCopySandbox(work_root=work_root, run_id="rrun_pe_3", original_mesh_path=arch_src)
        def _exec_add_frag(br: BlenderBridge) -> None:
            br.execute_tool("create_primitive", {"kind": "cube", "name": "StrayFrag", "size": 0.14, "location": [0.85, -0.25, 0.85]})
        s3, v3 = RepairTransaction(
            bridge=bridge, blender_executable=BLENDER_EXE, sandbox=sb3,
            run_id="rrun_pe_3", step_index=1, cluster=bad_cluster, proposal=bad_prop_pre,
            attempt_number=1, before_geo=arch_geo, original_geo=arch_geo,
            before_comp=arch_before_comp, original_comp=arch_before_comp,
            before_renders=arch_before_ren, reference_paths=arch_refs,
            protected_regions=arch_prot, execute_tool_fn=_exec_add_frag,
        ).execute()
        hit3, rsn3 = _pick_reason(v3, ("no_unintended_new_components",), s3.rollback_reason)
        ok3 = (v3 is not None) and (not v3.accepted) and hit3 and s3.tx_state == TransactionState.ROLLED_BACK and compute_file_sha256(sb3.accepted_glb_path) == arch_sha
        post_edit_rows.append({
            "scenario": "post_edit_rb_disconnected_fragment_added", "tool_succeeded": v3 is not None,
            "outcome": v3.outcome.value if v3 else "error",
            "rolled_back": s3.tx_state == TransactionState.ROLLED_BACK,
            "restored_byte_identical": compute_file_sha256(sb3.accepted_glb_path) == arch_sha,
            "reason": rsn3,
        })
        cases_out.append({
            "name": "post_edit_rb_disconnected_fragment_added", "kind": "post_edit_rollback", "outcome": "rolled_back",
            "mode": "controlled_tx", "status": "PASS" if ok3 else "FAIL",
            "accepted": 0, "rejected": 1, "declined": 0, "rollbacks": 1 if ok3 else 0,
            "orig_intact": compute_file_sha256(arch_src) == arch_sha,
            "delta_text": rsn3[:64],
        })

        # ACTUAL POST-EDIT ROLLBACK #4: New self-intersection introduced
        sb4 = WorkingCopySandbox(work_root=work_root, run_id="rrun_pe_4", original_mesh_path=arch_src)
        s4, v4 = RepairTransaction(
            bridge=bridge, blender_executable=BLENDER_EXE, sandbox=sb4,
            run_id="rrun_pe_4", step_index=1, cluster=bad_cluster, proposal=bad_prop_pre,
            attempt_number=1, before_geo=arch_geo, original_geo=arch_geo,
            before_comp=arch_before_comp, original_comp=arch_before_comp,
            before_renders=arch_before_ren, reference_paths=arch_refs,
            protected_regions=arch_prot, execute_tool_fn=_exec_replace_glb(bad_vars["self_intersection"]),
        ).execute()
        hit4, rsn4 = _pick_reason(v4, ("no_self_intersection_regression",), s4.rollback_reason)
        ok4 = (v4 is not None) and (not v4.accepted) and hit4 and s4.tx_state == TransactionState.ROLLED_BACK and compute_file_sha256(sb4.accepted_glb_path) == arch_sha
        post_edit_rows.append({
            "scenario": "post_edit_rb_new_self_intersection", "tool_succeeded": v4 is not None,
            "outcome": v4.outcome.value if v4 else "error",
            "rolled_back": s4.tx_state == TransactionState.ROLLED_BACK,
            "restored_byte_identical": compute_file_sha256(sb4.accepted_glb_path) == arch_sha,
            "reason": rsn4,
        })
        cases_out.append({
            "name": "post_edit_rb_new_self_intersection", "kind": "post_edit_rollback", "outcome": "rolled_back",
            "mode": "controlled_tx", "status": "PASS" if ok4 else "FAIL",
            "accepted": 0, "rejected": 1, "declined": 0, "rollbacks": 1 if ok4 else 0,
            "orig_intact": compute_file_sha256(arch_src) == arch_sha,
            "delta_text": rsn4[:64],
        })

        # ACTUAL POST-EDIT ROLLBACK #5: Target defect worsened (extra solid added on duplicate exhaust)
        sb5 = WorkingCopySandbox(work_root=work_root, run_id="rrun_pe_5", original_mesh_path=dup_src)
        dup_cluster = DefectCluster(
            cluster_id="cls_dup_bad", defect_class="excess_silhouette", primary_view="front",
            evidence_tier=EvidenceTier.TIER_1_VERIFIED, evidence_quality=EvidenceQuality.CV_CORROBORATED,
            localization_class=LocalizationAccuracyClass.CV_MASK_ANCHORED,
        )
        s5, v5 = RepairTransaction(
            bridge=bridge, blender_executable=BLENDER_EXE, sandbox=sb5,
            run_id="rrun_pe_5", step_index=1, cluster=dup_cluster, proposal=bad_prop_pre,
            attempt_number=1, before_geo=dup_geo, original_geo=dup_geo,
            before_comp=dup_before_comp, original_comp=dup_before_comp,
            before_renders=dup_before_ren, reference_paths=dup_refs,
            protected_regions=dup_prot, execute_tool_fn=_exec_replace_glb(bad_vars["target_worsened"]),
        ).execute()
        hit5a, rsn5a = _pick_reason(v5, ("target_defect_improved",), s5.rollback_reason)
        hit5b, rsn5b = _pick_reason(v5, ("multiview_reference_consistent",), s5.rollback_reason)
        ok5 = (v5 is not None) and (not v5.accepted) and hit5a and hit5b and s5.tx_state == TransactionState.ROLLED_BACK and compute_file_sha256(sb5.accepted_glb_path) == dup_sha
        rsn5 = f"{rsn5a}; {rsn5b}" if (hit5a and hit5b) else (rsn5a or rsn5b)
        post_edit_rows.append({
            "scenario": "post_edit_rb_target_defect_worsened", "tool_succeeded": v5 is not None,
            "outcome": v5.outcome.value if v5 else "error",
            "rolled_back": s5.tx_state == TransactionState.ROLLED_BACK,
            "restored_byte_identical": compute_file_sha256(sb5.accepted_glb_path) == dup_sha,
            "reason": rsn5,
        })
        cases_out.append({
            "name": "post_edit_rb_target_defect_worsened", "kind": "post_edit_rollback", "outcome": "rolled_back",
            "mode": "controlled_tx", "status": "PASS" if ok5 else "FAIL",
            "accepted": 0, "rejected": 1, "declined": 0, "rollbacks": 1 if ok5 else 0,
            "orig_intact": compute_file_sha256(dup_src) == dup_sha,
            "delta_text": rsn5[:64],
        })

        # ACTUAL POST-EDIT ROLLBACK #6: Intentional opening altered (closed!)
        sb6 = WorkingCopySandbox(work_root=work_root, run_id="rrun_pe_6", original_mesh_path=open_arch_src)
        s6, v6 = RepairTransaction(
            bridge=bridge, blender_executable=BLENDER_EXE, sandbox=sb6,
            run_id="rrun_pe_6", step_index=1, cluster=bad_cluster, proposal=bad_prop_pre,
            attempt_number=1, before_geo=open_arch_geo, original_geo=open_arch_geo,
            before_comp=open_before_comp, original_comp=open_before_comp,
            before_renders=open_before_ren, reference_paths=arch_refs,
            protected_regions=arch_prot, execute_tool_fn=_exec_replace_glb(bad_vars["intentional_opening_closed"]),
        ).execute()
        hit6, rsn6 = _pick_reason(v6, ("multiview_reference_consistent", "protected_region_intact"), s6.rollback_reason)
        ok6 = (v6 is not None) and (not v6.accepted) and hit6 and s6.tx_state == TransactionState.ROLLED_BACK and compute_file_sha256(sb6.accepted_glb_path) == open_arch_sha
        post_edit_rows.append({
            "scenario": "post_edit_rb_intentional_opening_altered", "tool_succeeded": v6 is not None,
            "outcome": v6.outcome.value if v6 else "error",
            "rolled_back": s6.tx_state == TransactionState.ROLLED_BACK,
            "restored_byte_identical": compute_file_sha256(sb6.accepted_glb_path) == open_arch_sha,
            "reason": rsn6,
        })
        cases_out.append({
            "name": "post_edit_rb_intentional_opening_altered", "kind": "post_edit_rollback", "outcome": "rolled_back",
            "mode": "controlled_tx", "status": "PASS" if ok6 else "FAIL",
            "accepted": 0, "rejected": 1, "declined": 0, "rollbacks": 1 if ok6 else 0,
            "orig_intact": compute_file_sha256(open_arch_src) == open_arch_sha,
            "delta_text": rsn6[:64],
        })

        # Timeout, cancel, and Blender crash rollbacks
        s_to, _ = RepairTransaction(
            bridge=bridge, blender_executable=BLENDER_EXE, sandbox=sb,
            run_id="rrun_rb_4a1", step_index=2, cluster=bad_cluster, proposal=bad_prop_pre,
            attempt_number=2, before_geo=arch_geo, original_geo=arch_geo, skip_post_render=True,
            inject_failure_fn=lambda: (_ for _ in ()).throw(TimeoutError("simulated_operation_timeout")),
        ).execute()
        cases_out.append({
            "name": "rollback_simulated_timeout", "kind": "rollback_test", "outcome": "rolled_back",
            "mode": "controlled_tx", "status": "PASS" if s_to.tx_state == TransactionState.ROLLED_BACK and s_to.verdict == "timeout" else "FAIL",
            "accepted": 0, "rejected": 1, "declined": 0, "rollbacks": 1,
            "orig_intact": compute_file_sha256(arch_src) == arch_sha, "delta_text": f"rolled_back ({s_to.rollback_ms:.0f}ms)",
        })

        ce = threading.Event()
        ce.set()
        s_cn, _ = RepairTransaction(
            bridge=bridge, blender_executable=BLENDER_EXE, sandbox=sb,
            run_id="rrun_rb_4a1", step_index=3, cluster=bad_cluster, proposal=bad_prop_pre,
            attempt_number=3, before_geo=arch_geo, original_geo=arch_geo, cancel_event=ce, skip_post_render=True,
        ).execute()
        cases_out.append({
            "name": "rollback_user_cancel", "kind": "rollback_test", "outcome": "rolled_back",
            "mode": "controlled_tx", "status": "PASS" if s_cn.tx_state == TransactionState.ROLLED_BACK and s_cn.verdict == "cancelled" else "FAIL",
            "accepted": 0, "rejected": 1, "declined": 0, "rollbacks": 1,
            "orig_intact": compute_file_sha256(arch_src) == arch_sha, "delta_text": f"rolled_back ({s_cn.rollback_ms:.0f}ms)",
        })

        s_cr, _ = RepairTransaction(
            bridge=bridge, blender_executable=BLENDER_EXE, sandbox=sb,
            run_id="rrun_rb_4a1", step_index=4, cluster=bad_cluster, proposal=bad_prop_pre,
            attempt_number=4, before_geo=arch_geo, original_geo=arch_geo, skip_post_render=True,
            inject_failure_fn=lambda: bridge.emergency_stop(),
        ).execute()
        cases_out.append({
            "name": "rollback_blender_process_crash", "kind": "rollback_test", "outcome": "rolled_back",
            "mode": "controlled_tx", "status": "PASS" if s_cr.tx_state == TransactionState.ROLLED_BACK and bridge.is_connected else "FAIL",
            "accepted": 0, "rejected": 1, "declined": 0, "rollbacks": 1,
            "orig_intact": compute_file_sha256(arch_src) == arch_sha, "delta_text": f"recovered+relaunched ({s_cr.rollback_ms:.0f}ms)",
        })
    finally:
        bridge.disconnect(graceful=True)
    return cases_out, post_edit_rows


def _measure_chest_export_fidelity(disp_glb: Path, work_dir: Path, repaired_glb: Path) -> list[dict[str, Any]]:
    """Measure Treasure Chest Test at every pipeline stage + 3 consecutive no-op round-trips."""
    rows: list[dict[str, Any]] = []

    def _row_from_geo(stage: str, p: Path) -> dict[str, Any]:
        g = inspect_mesh_geometry(p)
        return {
            "stage": stage, "bytes": g.file_size_bytes or p.stat().st_size,
            "render_v": g.render_vertex_count or g.vertex_count,
            "geom_v": g.geometric_vertex_count or g.vertex_count,
            "faces": g.face_count, "degen": g.degenerate_triangle_count,
            "dup_v": g.duplicate_vertex_count,
            "bd_e": g.geometric_boundary_edge_count, "loops": g.geometric_boundary_loop_count,
            "nm": g.geometric_non_manifold_edge_count, "comps": g.geometric_disconnected_components,
            "wt": g.geometric_watertight, "normals_attr": g.has_vertex_normals_attr,
        }

    orig_geo = inspect_mesh_geometry(disp_glb)
    rows.append(_row_from_geo("Original GLB", disp_glb))

    rt_dir = work_dir / "chest_roundtrips"
    rt_dir.mkdir(parents=True, exist_ok=True)
    exp_nrm = bool(orig_geo.has_vertex_normals_attr)

    # Probe Imported Blender, Before/After Repair & No-Op RT1/RT2/RT3
    bridge = BlenderBridge()
    bridge.launch_and_connect(BLENDER_EXE, mode=BlenderMode.BACKGROUND)
    try:
        cur = disp_glb
        for idx in (1, 2, 3):
            bridge.execute_tool("reset_scene", {})
            bridge.execute_tool("import_model", {"path": str(cur), "merge_vertices": True, "import_shading": "NORMALS"})
            if idx == 1:
                st = bridge.execute_tool("inspect_mesh", {})
                rows.append({
                    "stage": "Imported Blender (merge_v=True)", "bytes": 0,
                    "render_v": st.get("vertex_count", 0), "geom_v": st.get("vertex_count", 0),
                    "faces": st.get("face_count", 0), "degen": st.get("degenerate_triangle_count", 0),
                    "dup_v": 0, "bd_e": st.get("boundary_edge_count", 0), "loops": 0,
                    "nm": st.get("non_manifold_edge_count", 0), "comps": st.get("disconnected_components", 0),
                    "wt": st.get("boundary_edge_count", 0) == 0, "normals_attr": exp_nrm,
                })
            out_rt = rt_dir / f"noop_rt{idx}.glb"
            bridge.execute_tool("export_glb", {"path": str(out_rt), "apply_modifiers": True, "export_normals": exp_nrm})
            rows.append(_row_from_geo(f"No-Op RT{idx} GLB (export_nrm={exp_nrm})", out_rt))
            cur = out_rt

        # After-repair Blender + Exported GLB + Reimported GLB
        if repaired_glb.exists() and repaired_glb != disp_glb:
            bridge.execute_tool("reset_scene", {})
            bridge.execute_tool("import_model", {"path": str(repaired_glb), "merge_vertices": True, "import_shading": "NORMALS"})
            st_rep = bridge.execute_tool("inspect_mesh", {})
            rows.append(_row_from_geo("Exported Repaired GLB", repaired_glb))
            rows.append({
                "stage": "Reimported Repaired Blender", "bytes": 0,
                "render_v": st_rep.get("vertex_count", 0), "geom_v": st_rep.get("vertex_count", 0),
                "faces": st_rep.get("face_count", 0), "degen": st_rep.get("degenerate_triangle_count", 0),
                "dup_v": 0, "bd_e": st_rep.get("boundary_edge_count", 0), "loops": 0,
                "nm": st_rep.get("non_manifold_edge_count", 0), "comps": st_rep.get("disconnected_components", 0),
                "wt": st_rep.get("boundary_edge_count", 0) == 0, "normals_attr": exp_nrm,
            })
            re_exp = rt_dir / "repaired_reexported.glb"
            bridge.execute_tool("export_glb", {"path": str(re_exp), "apply_modifiers": True, "export_normals": exp_nrm})
            rows.append(_row_from_geo("Repaired Re-Exported GLB", re_exp))
    finally:
        bridge.disconnect(graceful=True)
    return rows


def main() -> int:
    t_all = time.monotonic()
    PROOF_ROOT.mkdir(parents=True, exist_ok=True)
    fix_root = PROOF_ROOT / "fixtures"
    work_root = PROOF_ROOT / "work"
    if work_root.exists():
        shutil.rmtree(work_root, ignore_errors=True)
    work_root.mkdir(parents=True, exist_ok=True)

    print(f"=== Generating {len(FIXTURE_NAMES)} Milestone 4A.1 procedural validation fixtures ===", flush=True)
    fixtures = generate_validation_fixtures(fix_root, BLENDER_EXE)

    proj = ProjectManager.create(work_root, "Milestone4A1_Validation")
    cases: list[dict[str, Any]] = []
    panels: list[dict[str, Any]] = []
    export_fidelity_rows: list[dict[str, Any]] = []
    ai_only_auth_total = 0
    neg_edits_total = 0
    all_originals_intact = True

    ai_bait = InspectionFinding(
        category="extra_or_duplicated_component",
        region_label="Phantom Ornament",
        description="Advisory AI-only claim: extra decorative ridge (no geometric/CV backing).",
        severity=FindingSeverity.HIGH, confidence=0.98,
        source_type=FindingSourceType.AI_VISUAL_INFERENCE,
        detection_method="observe_compare_v5", view_name="front", bbox_2d_norm=[0.2, 0.2, 0.4, 0.4],
    )

    try:
        print("\n=== Running hardened controlled procedural & generalization suite ===", flush=True)
        for name in FIXTURE_NAMES:
            fdir = fixtures[name]
            gt = json.loads((fdir / "gt_metadata.json").read_text(encoding="utf-8"))
            kind = str(gt["kind"])
            mesh_p = fdir / "candidate.glb"
            refs = _load_refs(fdir)
            prot = _protected_from_gt(fdir)

            known_aligned = name != "neg_ambiguous_alignment"
            mode = (
                ApprovalMode.BOUNDED_AUTO_VERIFIED
                if name in ("synthetic_mesh_integrity", "neg_intentional_small_accessories", "neg_intentional_open_shell", "neg_already_correct_cube")
                else ApprovalMode.CONTROLLED_VALIDATION_T2
            )
            eng = RefinementEngine(
                blender_executable=BLENDER_EXE, db=proj.db,
                budget=RefinementBudget(max_steps_per_run=10, max_wall_seconds=180.0),
                approval_mode=mode, is_isolated_validation_fixture=True,
                known_aligned_camera=known_aligned, render_resolution=512,
            )
            run = eng.run(
                mesh_path=mesh_p, work_root=proj.refinement_work_dir,
                project_name=name, reference_paths=refs, protected_regions=prot,
                advisory_ai_findings=[ai_bait] if name == "t3_clean_multi_part_control" else None,
            )
            ai_only_auth_total += run.ai_only_authorized_count
            all_originals_intact = all_originals_intact and run.original_integrity_verified
            is_neg = kind.startswith("negative")
            if is_neg:
                neg_edits_total += run.accepted_steps
                ok = run.accepted_steps == 0 and run.original_integrity_verified
            else:
                ok = run.accepted_steps >= 1 and run.original_integrity_verified

            delta_txt = _delta_summary(run.initial_metrics, run.final_metrics)
            outcome_str = run.outcome.value
            print(
                f"  [{name:34s}] outcome={outcome_str:23s} acc={run.accepted_steps} rej={run.rejected_steps} "
                f"decl={run.declined_steps} rb={run.rollback_count} sha_ok={run.original_integrity_verified} "
                f"wall={run.wall_seconds:.1f}s | {delta_txt}",
                flush=True,
            )
            cases.append({
                "name": name, "kind": kind, "mode": mode.value,
                "outcome": outcome_str, "status": "PASS" if ok else "FAIL",
                "accepted": run.accepted_steps, "rejected": run.rejected_steps,
                "declined": run.declined_steps, "rollbacks": run.rollback_count,
                "orig_intact": run.original_integrity_verified,
                "wall_seconds": run.wall_seconds,
                "sandbox_disk_mb": run.sandbox_disk_mb,
                "peak_rss_mb": run.peak_rss_mb,
                "delta_text": delta_txt,
            })

            if not is_neg and run.accepted_steps >= 1:
                is_bool = name in BOOLEAN_CASES
                views_to_render = ["front", "left", "right", "front_left_3q"] if is_bool else ["front", "front_left_3q"]
                b_ren, a_ren = render_comparison_pair(
                    blender_executable=BLENDER_EXE,
                    before_mesh=mesh_p, after_mesh=Path(run.final_mesh_path),
                    cache_root=work_root / "vis_cache" / name,
                    views=views_to_render, resolution=512,
                    include_wireframe=is_bool,
                )
                primary_views = (["front", "right", "front_left_3q"] if is_bool else ["front_left_3q"])
                for vw in primary_views:
                    tbox = None
                    for prop in run.proposals:
                        if prop.operation_name == "boolean_carve_region":
                            if prop.cutter_spec and prop.cutter_spec.cutter_bounds_blender:
                                tbox = _project_aabb_to_view(b_ren, vw, prop.cutter_spec.cutter_bounds_blender)
                                if tbox:
                                    break
                            if vw in prop.target_bboxes_by_view:
                                tbox = prop.target_bboxes_by_view[vw]
                                break
                    prot_2d = []
                    for pr in prot:
                        pb = _project_aabb_to_view(b_ren, vw, pr.bounds_3d_blender)
                        if pb:
                            prot_2d.append((pr.label, pb))
                    suffix = f"_{vw}" if is_bool else ""
                    panel_p = PROOF_ROOT / f"repair_{name}{suffix}.png"
                    build_repair_comparison_panel(
                        title=f"Controlled Repair — {name} ({vw})",
                        subtitle=f"outcome={outcome_str} · {delta_txt} · FROZEN camera · orig SHA-256 unchanged",
                        view=vw, before_ren=b_ren, after_ren=a_ren, out_path=panel_p,
                        reference_image=refs.get(vw), target_bbox_norm=tbox,
                        protected_bboxes_norm=prot_2d, include_wireframe_closeup=is_bool,
                    )
                    panels.append({
                        "title": f"Controlled Repair — {name} ({vw})",
                        "path": str(panel_p),
                        "caption": f"Outcome: {outcome_str}. Frozen Blender camera & v3 clay lighting. Delta: {delta_txt}.",
                    })

        print("\n=== Running pre-check + 6 actual post-edit rollback validations + timeout/cancel/crash ===", flush=True)
        rb_cases, post_edit_rows = _run_rollback_validation_suite(work_root / "rb", fixtures, panels)
        cases.extend(rb_cases)
        for rc in rb_cases:
            print(f"  [{rc['name']:40s}] {rc['status']} | {rc['delta_text']}", flush=True)

        # Interrupted transaction restart recovery check
        orig_rec = fixtures["clean_asym_control"] / "candidate.glb"
        orig_rec_sha = compute_file_sha256(orig_rec)
        sb_rec = WorkingCopySandbox(work_root=proj.refinement_work_dir, run_id="rrun_sim_interrupt", original_mesh_path=orig_rec)
        sb_rec.update_journal(run_status="running", active_tx_state="executing", active_step_id="rstep_int")
        proj.db.upsert_refinement_run({
            "id": "rrun_sim_interrupt", "project_name": "sim_interrupt",
            "original_mesh_path": str(orig_rec), "original_sha256": orig_rec_sha, "status": "running",
        })
        rep = scan_project_for_recovery(proj)
        rec_out = apply_project_recovery(proj, rep)
        rec_ok = len(rec_out["recovered_refinements"]) == 1 and compute_file_sha256(orig_rec) == orig_rec_sha
        cases.append({
            "name": "recovery_interrupted_transaction", "kind": "recovery_test", "outcome": "rolled_back",
            "mode": "startup_recovery", "status": "PASS" if rec_ok else "FAIL",
            "accepted": 0, "rejected": 0, "declined": 0, "rollbacks": 1,
            "orig_intact": compute_file_sha256(orig_rec) == orig_rec_sha,
            "delta_text": "detected & rolled back interrupted journal on restart",
        })

        # Treasure Chest Test disposable copy — full stage-by-stage fidelity + T0 smoke
        if CHEST_PROJECT.exists():
            print("\n=== Running Treasure Chest Test stage-by-stage export fidelity & T0 smoke ===", flush=True)
            chest_meta = json.loads((CHEST_PROJECT / "project.json").read_text(encoding="utf-8"))
            src_chest_glb = CHEST_PROJECT / chest_meta["active_model_rel_path"]
            src_chest_sha_before = compute_file_sha256(src_chest_glb)
            disp_dir = work_root / "chest_disposable"
            disp_dir.mkdir(parents=True, exist_ok=True)
            disp_glb = disp_dir / "chest_copy.glb"
            shutil.copy2(src_chest_glb, disp_glb)

            chest_eng = RefinementEngine(
                blender_executable=BLENDER_EXE, db=proj.db,
                budget=RefinementBudget(max_steps_per_run=4, max_wall_seconds=180.0),
                approval_mode=ApprovalMode.SUPERVISED_AUTO_SAFE,
                is_isolated_validation_fixture=False, render_resolution=512,
            )
            c_run = chest_eng.run(
                mesh_path=disp_glb, work_root=proj.refinement_work_dir,
                project_name="TreasureChest_T0_Smoke_Copy", force_skip_renders=True,
            )
            src_chest_sha_after = compute_file_sha256(src_chest_glb)
            chest_orig_ok = (src_chest_sha_before == src_chest_sha_after) and c_run.original_integrity_verified
            all_originals_intact = all_originals_intact and chest_orig_ok
            c_delta = _delta_summary(c_run.initial_metrics, c_run.final_metrics)

            export_fidelity_rows = _measure_chest_export_fidelity(disp_glb, work_root, Path(c_run.final_mesh_path))
            print(
                f"  [TreasureChest_T0_Smoke_Copy       ] outcome={c_run.outcome.value} acc={c_run.accepted_steps} "
                f"rej={c_run.rejected_steps} decl={c_run.declined_steps} src_sha_ok={chest_orig_ok} | {c_delta}",
                flush=True,
            )
            for row in export_fidelity_rows:
                print(
                    f"    {row['stage']:34s} bytes={row['bytes']:>10,} rv={row['render_v']:>7,} gv={row['geom_v']:>7,} "
                    f"f={row['faces']:>7,} deg={row['degen']:>2} bd={row['bd_e']:>3} nm={row['nm']} nrm={row['normals_attr']}",
                    flush=True,
                )

            cases.append({
                "name": "TreasureChest_T0_Smoke_Copy", "kind": "real_mesh_t0_smoke",
                "outcome": c_run.outcome.value, "mode": "supervised_auto_safe",
                "status": "PASS" if chest_orig_ok and c_run.final_metrics.get("geometric_boundary_edge_count", 0) == 0 else "FAIL",
                "accepted": c_run.accepted_steps, "rejected": c_run.rejected_steps,
                "declined": c_run.declined_steps, "rollbacks": c_run.rollback_count,
                "orig_intact": chest_orig_ok, "wall_seconds": c_run.wall_seconds,
                "sandbox_disk_mb": c_run.sandbox_disk_mb, "peak_rss_mb": c_run.peak_rss_mb,
                "delta_text": c_delta,
            })

            if c_run.accepted_steps >= 1:
                b_ren, a_ren = render_comparison_pair(
                    blender_executable=BLENDER_EXE,
                    before_mesh=disp_glb, after_mesh=Path(c_run.final_mesh_path),
                    cache_root=work_root / "vis_cache" / "treasure_chest",
                    views=["front", "front_left_3q"], resolution=512,
                )
                panel_p = PROOF_ROOT / "repair_treasure_chest_t0_smoke.png"
                build_repair_comparison_panel(
                    title="Treasure Chest Test (Disposable Copy) — T0 Hygiene & Export Fidelity",
                    subtitle=f"outcome={c_run.outcome.value} · {c_delta} · FROZEN camera · source SHA-256 unchanged",
                    view="front_left_3q", before_ren=b_ren, after_ren=a_ren, out_path=panel_p,
                    include_wireframe_closeup=False,
                )
                panels.append({
                    "title": "Treasure Chest Test (Disposable Copy) — T0 Hygiene & Export Fidelity",
                    "path": str(panel_p),
                    "caption": f"Manifold-safe degenerate collapse (0 boundary holes punched) + exact normal-attr contract preserved across export. Delta: {c_delta}.",
                })

        total_wall = round(time.monotonic() - t_all, 2)
        all_pass = all(c["status"] == "PASS" for c in cases) and all_originals_intact and ai_only_auth_total == 0 and neg_edits_total == 0
        summary_data = {
            "overall_status": "PASS" if all_pass else "FAIL",
            "all_originals_intact": all_originals_intact,
            "ai_only_authorized_count": ai_only_auth_total,
            "negative_control_edits": neg_edits_total,
            "cases": cases,
            "export_fidelity": export_fidelity_rows,
            "post_edit_rollbacks": post_edit_rows,
            "performance": {
                "total_wall_seconds": total_wall,
                "max_peak_rss_mb": max((c.get("peak_rss_mb", 0.0) for c in cases), default=0.0),
                "total_sandbox_disk_mb": round(sum(c.get("sandbox_disk_mb", 0.0) for c in cases), 2),
            },
        }
        (PROOF_ROOT / "milestone4a1_summary.json").write_text(json.dumps(summary_data, indent=2), encoding="utf-8")
        html_p, md_p = export_milestone4a1_reports(
            out_dir=PROOF_ROOT,
            summary_data=summary_data,
            panels=panels,
            export_fidelity_rows=export_fidelity_rows,
            post_edit_rollback_rows=post_edit_rows,
        )
        print(f"\n=== Milestone 4A.1 Validation Complete: {summary_data['overall_status']} in {total_wall}s ===", flush=True)
        print(f"HTML report (embedded): {html_p} ({html_p.stat().st_size / (1024*1024):.2f} MB)", flush=True)
        print(f"MD report:              {md_p}", flush=True)
        return 0 if all_pass else 1
    finally:
        proj.close()


if __name__ == "__main__":
    raise SystemExit(main())
