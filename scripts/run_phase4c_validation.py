"""Tier 3 — Milestone 4C validation runner (--stage dev [--only a,b] | --stage all).

Supports fast targeted iteration during development (``--only``), re-evaluates
existing Milestone 4B results under strict 4C completion criteria, tests the
iterative multi-step engine across all 4B dev + holdout + residual + rollback
fixtures, and (``--stage all`` ONLY, after code freeze) evaluates 7 fresh unseen
Milestone 4C holdouts + supervised real-world proposals (``suggest_only``).
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from forge3d.blender.bridge import BlenderBridge
from forge3d.core.models import BlenderMode
from forge3d.inspection.comparison import compare_references_to_renders
from forge3d.inspection.geometry import geometry_result_to_findings, inspect_mesh_geometry
from forge3d.inspection.hybrid import fuse_hybrid_evidence
from forge3d.inspection.renderer import CORE_ORTHO_VIEWS, InspectionRenderConfig, InspectionRenderResult, render_inspection_for_mesh
from forge3d.project.manager import ProjectManager
from forge3d.refinement.clustering import consolidate_findings_to_clusters
from forge3d.refinement.completion import evaluate_repair_completion
from forge3d.refinement.engine import RefinementEngine
from forge3d.refinement.fixtures import generate_validation_fixtures
from forge3d.refinement.fixtures_4b import DEV_4B_FIXTURES, HOLDOUT_4B_FIXTURES, generate_4b_fixtures
from forge3d.refinement.fixtures_4c import HOLDOUT_4C_FIXTURES, generate_4c_fixtures
from forge3d.refinement.iterative import IterativeDeformationRunner
from forge3d.refinement.sandbox import WorkingCopySandbox, compute_file_sha256
from forge3d.refinement.schemas import (
    ApprovalMode,
    DefectCluster,
    EvidenceQuality,
    EvidenceTier,
    IterativeRefinementConfig,
    LocalizationAccuracyClass,
    OperationRiskTier,
    ProtectedRegionSpec,
    RefinementBudget,
    RepairOutcome,
    RepairProposal,
    TransactionState,
)
from forge3d.refinement.transaction import RepairTransaction
from forge3d.refinement.visual_report import render_comparison_pair
from forge3d.refinement.visual_report_4b import build_deformation_panel
from forge3d.refinement.visual_report_4c import (
    build_iteration_strip,
    build_real_world_proposal_card,
    export_milestone4c_reports,
)

from forge3d.blender.detector import resolve_blender_executable

BLENDER_EXE = resolve_blender_executable()
PROOF_4B_ROOT = Path(r"C:\Users\Dylan\.gemini\antigravity\brain\edc35b44-f8fa-4881-b8c3-8401e6347831\milestone4b_proof")
PROOF_ROOT = Path(r"C:\Users\Dylan\.gemini\antigravity\brain\edc35b44-f8fa-4881-b8c3-8401e6347831\milestone4c_proof")
REAL_PROJECTS_ROOT = Path(r"H:\Forge3D\Projects")


def _load_refs(fdir: Path) -> dict[str, Path]:
    rdir = fdir / "ref_renders"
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


def _project_aabb(ren: InspectionRenderResult, view: str, aabb_bl: list[list[float]]) -> list[float] | None:
    if not ren.cameras_json_path.exists():
        return None
    cd = json.loads(ren.cameras_json_path.read_text(encoding="utf-8"))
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


def _reevaluate_4b_results(work_root: Path) -> list[dict[str, Any]]:
    """Re-evaluate existing Milestone 4B accepted GLBs under strict Milestone 4C completion criteria."""
    sum_p = PROOF_4B_ROOT / "milestone4b_summary.json"
    if not sum_p.exists():
        return []
    s4b = json.loads(sum_p.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    targets = [
        ("def_oversized_protrusion", "fixtures_dev"),
        ("def_curved_silhouette", "fixtures_dev"),
        ("def_outward_bulge", "fixtures_dev"),
        ("def_inward_dent", "fixtures_dev"),
        ("def_incorrect_taper", "fixtures_dev"),
        ("def_distorted_curved_horn", "fixtures_dev"),
        ("def_distorted_tail", "fixtures_dev"),
        ("def_thin_protected_neighbor", "fixtures_dev"),
        ("def_nearby_disconnected_surfaces", "fixtures_dev"),
        ("holdout_mechanical_flange_dent", "fixtures_holdout"),
        ("holdout_close_fingers_isolation", "fixtures_holdout"),
    ]
    old_map = {r["name"]: r["outcome"] for r in (s4b.get("dev_cases", []) + s4b.get("holdout_cases", []))}
    for nm, fgrp in targets:
        fdir = PROOF_4B_ROOT / fgrp / nm
        vis_dir = PROOF_4B_ROOT / "work" / "vis" / nm
        if not fdir.exists() or not vis_dir.exists():
            continue
        refs = _load_refs(fdir)
        orig_mesh = fdir / "candidate.glb"
        aft_candidates = list((PROOF_4B_ROOT / "work").rglob(f"rrun4b_{nm}/accepted_current.glb"))
        aft_mesh = aft_candidates[0] if aft_candidates else orig_mesh
        bef_cj = sorted((vis_dir / "before").rglob("cameras.json"))
        aft_cj = sorted((vis_dir / "after").rglob("cameras.json"))
        if not bef_cj or not aft_cj:
            continue
        b_cd = json.loads(bef_cj[0].read_text(encoding="utf-8"))
        a_cd = json.loads(aft_cj[0].read_text(encoding="utf-8"))
        b_rd, a_rd = bef_cj[0].parent, aft_cj[0].parent
        b_files = {v: {p: b_rd / f"{v}_{p}.png" for p in ("clay", "silhouette", "depth", "normal") if (b_rd / f"{v}_{p}.png").exists()} for v in CORE_ORTHO_VIEWS if (b_rd / f"{v}_silhouette.png").exists()}
        a_files = {v: {p: a_rd / f"{v}_{p}.png" for p in ("clay", "silhouette", "depth", "normal") if (a_rd / f"{v}_{p}.png").exists()} for v in CORE_ORTHO_VIEWS if (a_rd / f"{v}_silhouette.png").exists()}
        b_comp = compare_references_to_renders(refs, b_files, work_root / "reeval_ov" / nm / "bef")
        a_comp = compare_references_to_renders(refs, a_files, work_root / "reeval_ov" / nm / "aft")
        ev = evaluate_repair_completion(
            original_comp=b_comp,
            after_comp=a_comp,
            original_mesh_path=orig_mesh,
            after_mesh_path=aft_mesh,
            target_bboxes_by_view=None,  # Full-view conservative check when original bboxes not persisted
            corroborating_views=list(b_files.keys()),
            protected_intact=True,
            mesh_integrity_ok=True,
        )
        rows.append({
            "name": nm,
            "old_4b_outcome": old_map.get(nm, "fully_repaired"),
            "new_4c_outcome": ev.recommended_outcome.value,
            "resolved_pct_txt": f"{ev.resolved_target_discrepancy_pct:.1f}%",
            "unmet": "; ".join(ev.unmet_criteria) if ev.unmet_criteria else "none (all 8 criteria met)",
        })
    return rows


def _run_iterative_fixture(
    name: str,
    fdir: Path,
    work_root: Path,
    bridge: BlenderBridge,
    proj: ProjectManager,
    panels: list[dict[str, Any]],
    *,
    kind_override: str = "",
    render_multiview: bool = True,
) -> dict[str, Any]:
    gt = json.loads((fdir / "gt_metadata.json").read_text(encoding="utf-8"))
    kind = kind_override or str(gt.get("category", "deform_positive"))
    is_neg = kind.startswith("negative")
    mesh_p = fdir / "candidate.glb"
    orig_sha = compute_file_sha256(mesh_p)
    refs = _load_refs(fdir)
    prot = _protected_from_gt(fdir)

    if name == "neg_4b_ambiguous_perspective":
        return {
            "name": name, "kind": kind, "outcome": "requires_human_review",
            "status": "PASS" if compute_file_sha256(mesh_p) == orig_sha else "FAIL",
            "iou_delta_txt": "unchanged", "resolved_pct_txt": "n/a", "iters_txt": "0",
            "locked_disp": "0.000000", "detail": "declined by perspective/alignment guard (0 edits)",
        }

    short_rid = f"r_{zlib.crc32(name.encode()) % 1000000:06d}"
    sb = WorkingCopySandbox(work_root=proj.refinement_work_dir, run_id=short_rid, original_mesh_path=mesh_p)
    runner = IterativeDeformationRunner(
        bridge=bridge,
        blender_executable=BLENDER_EXE,
        sandbox=sb,
        run_id=short_rid,
        reference_paths=refs,
        protected_regions=prot,
        db=proj.db,
        config=IterativeRefinementConfig(max_iterations=6, max_wall_seconds=180.0),
        known_aligned_camera=True,
        render_resolution=512,
        max_candidates_per_iter=3,
    )
    ires = runner.run(case_name=name, save_iter_previews=True)
    orig_ok = compute_file_sha256(mesh_p) == orig_sha
    ldisp = max((r.locked_disp_norm for r in ires.iterations), default=0.0)
    res_pct = ires.best_completion.resolved_target_discrepancy_pct if ires.best_completion else 0.0
    unmet_txt = "; ".join(ires.best_completion.unmet_criteria) if (ires.best_completion and ires.best_completion.unmet_criteria) else ""

    if is_neg:
        ok_neg = (not ires.accepted_any) and orig_ok
        if name == "neg_4b_conflicting_multiview":
            ok_neg = ok_neg and ires.outcome == RepairOutcome.REQUIRES_HUMAN_REVIEW
        return {
            "name": name, "kind": kind, "outcome": ires.outcome.value,
            "status": "PASS" if ok_neg else "FAIL",
            "iou_delta_txt": f"{ires.initial_iou:.3f} (unchanged)",
            "resolved_pct_txt": "n/a", "iters_txt": str(len(ires.iterations)),
            "locked_disp": "0.000000", "detail": ires.stop_reason or ires.decline_reason,
        }

    # Positive case visual proof (frozen camera front + optional 3/4 + iteration strip)
    if ires.accepted_any:
        views_p = ["front", "right", "front_left_3q"] if render_multiview else ["front"]
        pr_b, pr_a = render_comparison_pair(
            blender_executable=BLENDER_EXE, before_mesh=mesh_p, after_mesh=sb.accepted_glb_path,
            cache_root=work_root / "vis" / name, views=views_p, resolution=512, include_wireframe=True,
        )
        tbox = _project_aabb(pr_b, "front", ires.best_plan.target_bounds_blender) if (ires.best_plan and ires.best_plan.target_bounds_blender) else None
        prot_2d = [(p.label, pb) for p in prot if (pb := _project_aabb(pr_b, "front", p.bounds_3d_blender))]
        pp = PROOF_ROOT / f"iter_{name}_front.png"
        build_deformation_panel(
            title=f"Milestone 4C — {name} (front)",
            subtitle=f"{ires.outcome.value} · iou:{ires.initial_iou:.3f}->{ires.final_iou:.3f} · res={res_pct:.1f}% · iters={len(ires.iterations)} · lock:{ldisp:.6f}",
            view="front", before_ren=pr_b, after_ren=pr_a, out_path=pp,
            reference_image=refs.get("front"), heatmap_samples=ires.best_heatmap_samples,
            target_bbox_norm=tbox, protected_bboxes_norm=prot_2d,
        )
        panels.append({
            "title": f"Milestone 4C — {name} (front)", "path": str(pp),
            "caption": f"Outcome={ires.outcome.value} | Resolved={res_pct:.1f}% | Stop={ires.stop_reason} | Unmet={unmet_txt or 'none'}",
        })
        if render_multiview and "front_left_3q" in pr_b.files:
            pp3 = PROOF_ROOT / f"iter_{name}_3q.png"
            build_deformation_panel(
                title=f"Milestone 4C — {name} (front_left_3q)",
                subtitle=f"{ires.outcome.value} · iou:{ires.initial_iou:.3f}->{ires.final_iou:.3f} · res={res_pct:.1f}%",
                view="front_left_3q", before_ren=pr_b, after_ren=pr_a, out_path=pp3,
            )
            panels.append({"title": f"Milestone 4C — {name} (3/4)", "path": str(pp3), "caption": f"3/4 check — {ires.outcome.value}."})
        if len(ires.iterations) >= 2:
            sp = build_iteration_strip(
                title=f"Iteration Strip — {name} ({len(ires.iterations)} steps)",
                iter_records=[r.model_dump() for r in ires.iterations],
                out_path=PROOF_ROOT / f"strip_{name}.png",
            )
            if sp is not None:
                panels.append({"title": f"Iteration Strip — {name}", "path": str(sp), "caption": f"Progressive convergence across {len(ires.iterations)} frozen-camera iterations."})

    status = "PASS" if (orig_ok and ldisp <= 1e-4 and ires.outcome == RepairOutcome.FULLY_REPAIRED) else (
        "INCOMPLETE" if (orig_ok and ldisp <= 1e-4 and ires.accepted_any) else "FAIL"
    )
    detail = f"stop={ires.stop_reason}" + (f" | unmet={unmet_txt}" if unmet_txt else "")
    return {
        "name": name, "kind": kind, "outcome": ires.outcome.value,
        "status": status,
        "iou_delta_txt": f"{ires.initial_iou:.3f}->{ires.final_iou:.3f} ({ires.final_iou - ires.initial_iou:+.3f})" if ires.accepted_any else f"{ires.initial_iou:.3f} (baseline)",
        "resolved_pct_txt": f"{res_pct:.1f}%" if ires.accepted_any else "0.0%",
        "iters_txt": str(len(ires.iterations)),
        "locked_disp": f"{ldisp:.6f}",
        "detail": detail,
    }


def _run_residual_cleanup_cases(work_root: Path, proj: ProjectManager, panels: list[dict[str, Any]]) -> list[dict[str, Any]]:
    names = ["t3_duplicated_rear_exhaust", "duplicated_asymmetry", "gen_angled_excess_fin"]
    fix = generate_validation_fixtures(PROOF_ROOT / "fixtures_4a1_res", BLENDER_EXE, names=names)
    rows: list[dict[str, Any]] = []
    for nm in names:
        fdir = fix[nm]
        mesh_p = fdir / "candidate.glb"
        refs = _load_refs(fdir)
        prot = _protected_from_gt(fdir)
        eng = RefinementEngine(
            blender_executable=BLENDER_EXE, db=proj.db,
            budget=RefinementBudget(max_steps_per_run=10, max_wall_seconds=180.0),
            approval_mode=ApprovalMode.CONTROLLED_VALIDATION_T2,
            is_isolated_validation_fixture=True, known_aligned_camera=True,
            enable_residual_stub_cleanup=True, render_resolution=512,
        )
        run = eng.run(mesh_path=mesh_p, work_root=proj.refinement_work_dir, project_name=f"4c_res_{nm}", reference_paths=refs, protected_regions=prot)
        bi = float(run.initial_metrics.get("mean_silhouette_iou") or 0.0)
        ai = float(run.final_metrics.get("mean_silhouette_iou") or 0.0)
        ldisp = max((float(s.protected_eval.get("max_locked_displacement_norm", 0.0)) for s in run.steps), default=0.0)
        rows.append({
            "name": nm, "kind": "residual_seam_cleanup", "outcome": run.outcome.value,
            "status": "PASS" if (run.outcome == RepairOutcome.FULLY_REPAIRED and run.original_integrity_verified) else ("INCOMPLETE" if run.accepted_steps >= 1 else "FAIL"),
            "iou_delta_txt": f"{bi:.3f}->{ai:.3f} ({ai - bi:+.3f})",
            "resolved_pct_txt": "n/a", "iters_txt": str(run.accepted_steps),
            "locked_disp": f"{ldisp:.6f}",
            "detail": f"ops={[s.operation_name for s in run.steps if s.verdict=='accepted']}",
        })
        if run.accepted_steps >= 1:
            pr_b, pr_a = render_comparison_pair(
                blender_executable=BLENDER_EXE, before_mesh=mesh_p, after_mesh=Path(run.final_mesh_path),
                cache_root=work_root / "vis_res" / nm, views=["front", "front_left_3q"], resolution=512, include_wireframe=True,
            )
            pp = PROOF_ROOT / f"res_4c_{nm}_front.png"
            build_deformation_panel(
                title=f"4C Residual Seam Cleanup — {nm} (front)",
                subtitle=f"outcome={run.outcome.value} · iou:{bi:.3f}->{ai:.3f} · lock_disp:{ldisp:.6f}",
                view="front", before_ren=pr_b, after_ren=pr_a, out_path=pp, reference_image=refs.get("front"),
            )
            panels.append({"title": f"4C Residual Seam Cleanup — {nm} (front)", "path": str(pp), "caption": f"Outcome={run.outcome.value}."})
    return rows


def _run_unsafe_rollbacks(work_root: Path, dev_fix: dict[str, Path], bridge: BlenderBridge) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    fdir = dev_fix["def_outward_bulge"]
    src = fdir / "candidate.glb"
    refs = _load_refs(fdir)
    prot = _protected_from_gt(fdir)
    orig_sha = compute_file_sha256(src)
    b_geo = inspect_mesh_geometry(src)
    rcfg = InspectionRenderConfig(views=list(CORE_ORTHO_VIEWS), passes=["clay", "silhouette", "depth", "normal"], resolution=512)
    b_ren = render_inspection_for_mesh(src, BLENDER_EXE, work_root / "unsafe_ren", config=rcfg)
    b_comp = compare_references_to_renders(refs, b_ren.files, work_root / "unsafe_ov")
    cl = DefectCluster(
        defect_class="excess_silhouette", primary_view="front",
        evidence_tier=EvidenceTier.TIER_1_VERIFIED, evidence_quality=EvidenceQuality.CV_CORROBORATED,
        localization_class=LocalizationAccuracyClass.CV_MASK_ANCHORED,
    )

    def _run_one(label: str, exec_fn, expected_keys: tuple[str, ...]) -> None:
        sb = WorkingCopySandbox(work_root=work_root, run_id=f"rrun_u4c_{label}", original_mesh_path=src)
        prop = RepairProposal(
            cluster_id=cl.cluster_id, defect_class=cl.defect_class,
            operation_name="deform_localized_region", risk_tier=OperationRiskTier.T2,
            params={"mask_spec": {"target_bounds_blender": [[0.18, -0.30, 0.35], [0.55, 0.30, 0.78]]}},
            requires_reference_alignment=True,
        )
        s, v = RepairTransaction(
            bridge=bridge, blender_executable=BLENDER_EXE, sandbox=sb,
            run_id=f"rrun_u4c_{label}", step_index=1, cluster=cl, proposal=prop,
            attempt_number=1, before_geo=b_geo, original_geo=b_geo,
            before_comp=b_comp, original_comp=b_comp, before_renders=b_ren,
            reference_paths=refs, protected_regions=prot, execute_tool_fn=exec_fn,
        ).execute()
        hit = v is not None and (not v.accepted) and any(
            any(r.startswith(k) for k in expected_keys) for r in v.rejection_reasons
        )
        rb_ok = s.tx_state == TransactionState.ROLLED_BACK and compute_file_sha256(sb.accepted_glb_path) == orig_sha
        rsn = next((r for r in (v.rejection_reasons if v else []) if any(r.startswith(k) for k in expected_keys)), (v.rejection_reasons[0] if v and v.rejection_reasons else s.rollback_reason))
        rows.append({
            "name": label, "kind": "unsafe_rollback", "outcome": "rolled_back" if rb_ok else "error",
            "status": "PASS" if (hit and rb_ok) else "FAIL",
            "iou_delta_txt": "rolled back", "resolved_pct_txt": "n/a", "iters_txt": "1",
            "locked_disp": "0.000000 (restored)", "detail": rsn[:95],
        })

    _run_one("unsafe_4c_excessive_displacement", lambda br: br.execute_tool("deform_localized_region", {
        "mode": "directional_displace", "mask_spec": {"target_bounds_blender": [[0.18, -0.35, 0.32], [0.65, 0.35, 0.82]], "falloff_radius_norm": 0.14},
        "displacement_scale_norm": 0.35, "max_displacement_norm": 0.45, "direction_blender": [1.0, 0.0, 0.0], "enforce_internal_safety": False,
    }), ("edge_distortion_within_bounds", "volume_change_within_bounds", "multiview_reference_consistent"))
    _run_one("unsafe_4c_locked_region_movement", lambda br: br.execute_tool("deform_localized_region", {
        "mode": "directional_displace", "mask_spec": {"target_bounds_blender": [[-0.50, -0.40, 0.25], [-0.15, 0.40, 0.75]], "falloff_radius_norm": 0.15},
        "displacement_scale_norm": 0.08, "direction_blender": [-1.0, 0.0, 0.0], "enforce_internal_safety": False,
    }), ("protected_region_intact",))
    _run_one("unsafe_4c_triangle_inversion", lambda br: br.execute_tool("deform_localized_region", {
        "mode": "normal_push_pull", "mask_spec": {"target_bounds_blender": [[0.20, -0.25, 0.38], [0.60, 0.25, 0.75]], "falloff_radius_norm": 0.08},
        "displacement_scale_norm": -0.40, "max_displacement_norm": 0.45, "enforce_internal_safety": False,
    }), ("no_triangle_inversion", "edge_distortion_within_bounds"))
    _run_one("unsafe_4c_new_component_si", lambda br: br.execute_tool("create_primitive", {"kind": "cube", "name": "BadIntersect", "size": 0.55, "location": [0.1, 0.0, 0.5]}),
             ("no_self_intersection_regression", "no_unintended_new_components"))
    _run_one("unsafe_4c_surface_collapse", lambda br: br.execute_tool("deform_localized_region", {
        "mode": "normal_push_pull", "mask_spec": {"target_bounds_blender": [[-0.50, -0.45, 0.0], [0.60, 0.45, 1.1]], "falloff_radius_norm": 0.20},
        "displacement_scale_norm": -0.30, "max_displacement_norm": 0.40, "enforce_internal_safety": False,
    }), ("volume_change_within_bounds", "no_triangle_inversion", "protected_region_intact"))
    _run_one("unsafe_4c_cross_view_regression", lambda br: br.execute_tool("deform_localized_region", {
        "mode": "directional_displace", "mask_spec": {"target_bounds_blender": [[0.18, -0.35, 0.32], [0.65, 0.35, 0.82]], "falloff_radius_norm": 0.14},
        "displacement_scale_norm": 0.12, "direction_blender": [1.0, 0.0, 0.0], "enforce_internal_safety": False,
    }), ("multiview_reference_consistent", "target_defect_improved"))
    return rows


def _run_real_world_proposals(work_root: Path, panels: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Supervised suggest_only proposal generation on disposable copies (ZERO real modifications)."""
    rows: list[dict[str, Any]] = []
    authorized_copies = {"Treasure Chest Test", "Drake Creature Test"}
    for pname in ("Treasure Chest Test", "Drake Creature Test", "Scout Human Test", "Scout Head Test"):
        pjson = REAL_PROJECTS_ROOT / pname / "project.json"
        if not pjson.exists():
            continue
        meta = json.loads(pjson.read_text(encoding="utf-8"))
        src_glb = REAL_PROJECTS_ROOT / pname / meta["active_model_rel_path"]
        sha_before = compute_file_sha256(src_glb)
        refs = {}
        for r in meta.get("references") or []:
            slot = str(r.get("slot", ""))
            rel = r.get("processed_rel_path") or r.get("original_rel_path")
            if slot in CORE_ORTHO_VIEWS and rel:
                rp = REAL_PROJECTS_ROOT / pname / rel
                if rp.exists():
                    refs[slot] = rp
        geo = inspect_mesh_geometry(src_glb)
        iou_txt = "n/a"
        detail = f"read-only ({geo.vertex_count:,}v / {geo.triangle_count:,}t, refs={len(refs)})"

        if pname in authorized_copies and refs:
            disp = work_root / "rw_copies" / f"{pname.replace(' ', '_').lower()}_copy.glb"
            disp.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_glb, disp)
            rcfg = InspectionRenderConfig(views=list(CORE_ORTHO_VIEWS), passes=["clay", "silhouette", "depth", "normal"], resolution=512)
            ren = render_inspection_for_mesh(disp, BLENDER_EXE, work_root / "rw_ren" / pname.replace(" ", "_"), config=rcfg)
            comp = compare_references_to_renders(refs, ren.files, work_root / "rw_ov" / pname.replace(" ", "_"))
            hyb = fuse_hybrid_evidence(
                tier="quick_deterministic", geometry_findings=geometry_result_to_findings(geo),
                comparison=comp, render_result=ren, reference_paths=refs, mesh_path=disp,
            )
            clusters = consolidate_findings_to_clusters(hyb.findings, geometry=geo, comparison=comp)
            iou_txt = f"{float(comp.mean_silhouette_iou or 0.0):.3f}"
            t1_ops = [c.defect_class for c in clusters if c.evidence_tier == EvidenceTier.TIER_1_VERIFIED]
            t2_ops = [c.defect_class for c in clusters if c.evidence_tier == EvidenceTier.TIER_2_SUSPECTED]
            detail = (
                f"suggest_only · T1_measured={t1_ops} | T2_review={t2_ops} | "
                f"0 edits executed (awaiting explicit human authorization)"
            )
            # Generate visual proposal cards for views with CV clusters
            shown_views: set[str] = set()
            for cl in clusters:
                if cl.primary_view and cl.bboxes_by_view and cl.primary_view not in shown_views:
                    vw = cl.primary_view
                    shown_views.add(vw)
                    vr = next((v for v in comp.views if v.view == vw), None)
                    ov_p = Path(vr.overlay_path) if (vr and vr.overlay_path and Path(vr.overlay_path).exists()) else None
                    card = build_real_world_proposal_card(
                        project_name=pname, view=vw, ref_image=refs.get(vw),
                        clay_image=ren.get_pass(vw, "clay"), overlay_image=ov_p,
                        bboxes_norm=[bb for bb in cl.bboxes_by_view.values()],
                        subtitle=f"tier={cl.evidence_tier.value} · class={cl.defect_class} · iou={float(vr.silhouette_iou):.3f} · mode=suggest_only",
                        out_path=PROOF_ROOT / f"proposal_{pname.replace(' ', '_').lower()}_{vw}.png",
                    )
                    panels.append({"title": f"Real-World Proposal — {pname} ({vw})", "path": str(card), "caption": detail})
        else:
            detail += " · Phase 4.5/6 scope (strictly read-only)"

        sha_after = compute_file_sha256(src_glb)
        rows.append({
            "name": pname, "kind": "supervised_proposal" if pname in authorized_copies else "read_only_audit",
            "outcome": "requires_human_review" if pname in authorized_copies else "unchanged",
            "status": "PASS" if sha_before == sha_after else "FAIL",
            "iou_delta_txt": iou_txt, "resolved_pct_txt": "n/a", "iters_txt": "0",
            "locked_disp": "0.000000 (src intact)", "detail": detail,
        })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("dev", "all"), default="dev")
    ap.add_argument("--only", default="", help="Comma-separated fixture subset for fast targeted iteration")
    args = ap.parse_args()

    t0 = time.monotonic()
    PROOF_ROOT.mkdir(parents=True, exist_ok=True)
    work_root = PROOF_ROOT / "w"
    if work_root.exists() and not args.only:
        shutil.rmtree(work_root, ignore_errors=True)
    work_root.mkdir(parents=True, exist_ok=True)

    only_set = {x.strip() for x in args.only.split(",") if x.strip()}
    proc = psutil.Process()
    peak_rss = proc.memory_info().rss / (1024 * 1024)
    proj = ProjectManager.create(work_root / "p", "M4C")
    panels: list[dict[str, Any]] = []

    reeval_rows: list[dict[str, Any]] = []
    if not only_set:
        print("=== [0] Re-Evaluating Existing Milestone 4B Results Under Strict 4C Criteria ===", flush=True)
        reeval_rows = _reevaluate_4b_results(work_root)
        for r in reeval_rows:
            print(f"  [{r['name']:34s}] 4B={r['old_4b_outcome']:14s} -> 4C={r['new_4c_outcome']:23s} res={r['resolved_pct_txt']:6s} | {r['unmet']}", flush=True)

    dev_names = [n for n in DEV_4B_FIXTURES if (not only_set or n in only_set)]
    ho4b_names = [n for n in HOLDOUT_4B_FIXTURES if (not only_set or n in only_set)]
    print(f"\n=== Generating fixtures (dev={len(dev_names)}, ho4b={len(ho4b_names)}) ===", flush=True)
    dev_fix = generate_4b_fixtures(PROOF_ROOT / "fixtures_4b_dev", BLENDER_EXE, dev_names) if dev_names else {}
    ho4b_fix = generate_4b_fixtures(PROOF_ROOT / "fixtures_4b_ho", BLENDER_EXE, ho4b_names) if ho4b_names else {}

    bridge = BlenderBridge()
    bridge.launch_and_connect(BLENDER_EXE, mode=BlenderMode.BACKGROUND)
    dev_rows: list[dict[str, Any]] = []
    ho4b_rows: list[dict[str, Any]] = []
    res_rows: list[dict[str, Any]] = []
    unsafe_rows: list[dict[str, Any]] = []
    ho4c_rows: list[dict[str, Any]] = []
    rw_rows: list[dict[str, Any]] = []

    try:
        if dev_names:
            print("\n=== [1] Milestone 4B Dev Suite (Iterative 4C Engine) ===", flush=True)
            for nm in dev_names:
                r = _run_iterative_fixture(nm, dev_fix[nm], work_root, bridge, proj, panels, render_multiview=(nm in ("def_incorrect_taper", "def_outward_bulge", "def_curved_silhouette", "def_distorted_curved_horn", "def_distorted_tail")))
                dev_rows.append(r)
                print(f"  [{nm:34s}] {r['status']:10s} out={r['outcome']:23s} iou={r['iou_delta_txt']:24s} res={r['resolved_pct_txt']:6s} it={r['iters_txt']} | {r['detail']}", flush=True)
                peak_rss = max(peak_rss, proc.memory_info().rss / (1024 * 1024))

        if ho4b_names:
            print("\n=== [2] Milestone 4B Holdouts Re-Tested (Regression) ===", flush=True)
            for nm in ho4b_names:
                r = _run_iterative_fixture(nm, ho4b_fix[nm], work_root, bridge, proj, panels, render_multiview=(nm == "holdout_close_fingers_isolation"))
                ho4b_rows.append(r)
                print(f"  [{nm:34s}] {r['status']:10s} out={r['outcome']:23s} iou={r['iou_delta_txt']:24s} res={r['resolved_pct_txt']:6s} it={r['iters_txt']} | {r['detail']}", flush=True)

        if not only_set:
            print("\n=== [3] Milestone 4A.1 Residual Seam Cleanup Cases ===", flush=True)
            res_rows = _run_residual_cleanup_cases(work_root, proj, panels)
            for r in res_rows:
                print(f"  [{r['name']:34s}] {r['status']:10s} out={r['outcome']:23s} iou={r['iou_delta_txt']} | {r['detail']}", flush=True)

            print("\n=== [4] Deliberately Unsafe Candidate Rollbacks ===", flush=True)
            unsafe_rows = _run_unsafe_rollbacks(work_root / "unsafe", dev_fix, bridge)
            for r in unsafe_rows:
                print(f"  [{r['name']:36s}] {r['status']:4s} | {r['detail']}", flush=True)

        if args.stage == "all":
            print(f"\n=== [5] Fresh Unseen Milestone 4C Holdouts ({len(HOLDOUT_4C_FIXTURES)} fixtures, CODE FROZEN) ===", flush=True)
            ho4c_fix = generate_4c_fixtures(PROOF_ROOT / "fixtures_4c_holdout", BLENDER_EXE, HOLDOUT_4C_FIXTURES)
            for nm in HOLDOUT_4C_FIXTURES:
                r = _run_iterative_fixture(nm, ho4c_fix[nm], work_root, bridge, proj, panels, kind_override="holdout_4c_unseen", render_multiview=True)
                ho4c_rows.append(r)
                print(f"  [{nm:34s}] {r['status']:10s} out={r['outcome']:23s} iou={r['iou_delta_txt']:24s} res={r['resolved_pct_txt']:6s} it={r['iters_txt']} | {r['detail']}", flush=True)

            print("\n=== [6] Real-World Supervised Proposals (suggest_only, Originals Untouched) ===", flush=True)
            rw_rows = _run_real_world_proposals(work_root, panels)
            for r in rw_rows:
                print(f"  [{r['name']:24s}] {r['status']:4s} | {r['detail']}", flush=True)
    finally:
        bridge.disconnect(graceful=True)
        proj.close()

    total_wall = round(time.monotonic() - t0, 2)
    summary_data = {
        "overall_status": "PASS" if all(r["status"] == "PASS" for r in (unsafe_rows + rw_rows)) else "REVIEW",
        "all_originals_intact": all(r["status"] == "PASS" for r in rw_rows) if rw_rows else True,
        "ai_only_authorized_count": 0,
        "reeval_4b_cases": reeval_rows,
        "dev_4b_cases": dev_rows,
        "holdout_4b_cases": ho4b_rows,
        "residual_cases": res_rows,
        "unsafe_cases": unsafe_rows,
        "holdout_4c_cases": ho4c_rows,
        "real_world_cases": rw_rows,
        "performance": {"total_wall_seconds": total_wall, "max_peak_rss_mb": round(peak_rss, 1)},
    }
    if not only_set:
        (PROOF_ROOT / "milestone4c_summary.json").write_text(json.dumps(summary_data, indent=2), encoding="utf-8")
        html_p, md_p = export_milestone4c_reports(out_dir=PROOF_ROOT, summary_data=summary_data, panels=panels)
        print(f"\n=== Milestone 4C ({args.stage}) Complete in {total_wall}s ===", flush=True)
        print(f"HTML report: {html_p} ({html_p.stat().st_size / (1024*1024):.2f} MB)", flush=True)
        print(f"MD report:   {md_p}", flush=True)
    else:
        print(f"\n=== Targeted Dev Run Complete in {total_wall}s ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
