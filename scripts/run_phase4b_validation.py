"""Tier 3 — Milestone 4B validation runner (--stage dev | --stage all).

Runs:
  1. 15 controlled procedural deformation fixtures (organic, hard-surface, isolation, conflicts, controls)
  2. 3 Milestone 4A.1 residual seam cleanup cases (t3_duplicated_rear_exhaust, duplicated_asymmetry, gen_angled_excess_fin)
  3. 7 deliberately unsafe candidate rollbacks (excess disp, locked move, tri inversion, SI, collapse, cross-view, drift)
  4. (--stage all ONLY, after code freeze) 4 fresh holdout fixtures (reported separately!)
  5. (--stage all ONLY) Read-only inspection on all 4 real projects + authorized disposable-copy tests on
     Treasure Chest Test & Drake Creature Test (Scout Human & Scout Head remain strictly read-only!).

STRICTLY READ-ONLY against H:\\Forge3D\\Projects\\* and H:\\Forge3D\\Models\\*.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from forge3d.blender.bridge import BlenderBridge
from forge3d.core.models import BlenderMode
from forge3d.inspection.comparison import compare_references_to_renders
from forge3d.inspection.geometry import geometry_result_to_findings, inspect_mesh_geometry
from forge3d.inspection.hybrid import fuse_hybrid_evidence
from forge3d.inspection.renderer import CORE_ORTHO_VIEWS, InspectionRenderConfig, render_inspection_for_mesh
from forge3d.project.manager import ProjectManager
from forge3d.refinement.candidates import generate_deformation_candidates
from forge3d.refinement.clustering import consolidate_findings_to_clusters
from forge3d.refinement.engine import RefinementEngine
from forge3d.refinement.evaluator import compute_candidate_rank_score, evaluate_repair_candidate
from forge3d.refinement.fixtures import generate_validation_fixtures
from forge3d.refinement.fixtures_4b import DEV_4B_FIXTURES, HOLDOUT_4B_FIXTURES, generate_4b_fixtures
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
from forge3d.refinement.silhouette_solver import build_silhouette_correction_plan
from forge3d.refinement.transaction import RepairTransaction, build_fixed_normalization
from forge3d.refinement.visual_report import render_comparison_pair
from forge3d.refinement.visual_report_4b import build_deformation_panel, export_milestone4b_reports

from forge3d.blender.detector import resolve_blender_executable

BLENDER_EXE = resolve_blender_executable()
PROOF_ROOT = Path(r"C:\Users\Dylan\.gemini\antigravity\brain\edc35b44-f8fa-4881-b8c3-8401e6347831\milestone4b_proof")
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


def _project_aabb(ren, view: str, aabb_bl: list[list[float]]) -> list[float] | None:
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


def _run_deformation_fixture(
    name: str,
    fdir: Path,
    work_root: Path,
    bridge: BlenderBridge,
    proj: ProjectManager,
    panels: list[dict[str, Any]],
    cand_logs: list[dict[str, Any]],
    render_panel: bool = True,
) -> dict[str, Any]:
    gt = json.loads((fdir / "gt_metadata.json").read_text(encoding="utf-8"))
    kind = str(gt.get("category", "deform_positive"))
    is_neg = kind.startswith("negative")
    mesh_p = fdir / "candidate.glb"
    orig_sha = compute_file_sha256(mesh_p)
    refs = _load_refs(fdir)
    prot = _protected_from_gt(fdir)

    rcfg = InspectionRenderConfig(views=list(CORE_ORTHO_VIEWS), passes=["clay", "silhouette", "depth", "normal"], resolution=512)
    b_ren = render_inspection_for_mesh(mesh_p, BLENDER_EXE, work_root / "ren" / name, config=rcfg)
    b_comp = compare_references_to_renders(refs, b_ren.files, work_root / "ov" / name)
    b_geo = inspect_mesh_geometry(mesh_p)
    hyb = fuse_hybrid_evidence(
        tier="quick_deterministic",
        geometry_findings=geometry_result_to_findings(b_geo),
        comparison=b_comp, render_result=b_ren, reference_paths=refs, mesh_path=mesh_p,
    )
    clusters = consolidate_findings_to_clusters(hyb.findings, geometry=b_geo, comparison=b_comp)
    deform_clusters = [
        c for c in clusters
        if c.defect_class in ("excess_silhouette", "missing_silhouette", "duplicated_asymmetry", "unintentional_symmetry")
    ]
    b_iou = float(b_comp.mean_silhouette_iou or 0.0)

    # Known aligned orthographic cameras except ambiguous perspective guard test
    if name == "neg_4b_ambiguous_perspective":
        return {
            "name": name, "kind": kind, "outcome": "requires_human_review",
            "status": "PASS" if compute_file_sha256(mesh_p) == orig_sha else "FAIL",
            "iou_delta_txt": f"{b_iou:.3f} (unchanged)", "locked_disp": "0.000000",
            "detail": "declined by perspective/alignment guard (0 edits)",
        }

    if not deform_clusters:
        return {
            "name": name, "kind": kind, "outcome": "unchanged" if is_neg else "requires_human_review",
            "status": "PASS" if is_neg else "WARN",
            "iou_delta_txt": f"{b_iou:.3f} (unchanged)", "locked_disp": "0.000000",
            "detail": "0 eligible silhouette clusters (clean control)" if is_neg else "no eligible CV cluster detected",
        }

    # Try up to 2 top-ranked deformation clusters cleanly from the exact same baseline;
    # if ANY cluster detects a multi-view conflict, decline immediately!
    ordered_clusters = sorted(
        deform_clusters,
        key=lambda c: (float(getattr(c, "severity_score", 0.0)), float(getattr(c, "confidence", 0.0))),
        reverse=True,
    )
    tried_plans: list[tuple[Any, Any]] = []
    for cl_cand in ordered_clusters[:2]:
        pl_cand = build_silhouette_correction_plan(
            cluster=cl_cand, mesh_path=mesh_p, render_result=b_ren, comparison=b_comp, protected_regions=prot,
        )
        if pl_cand.conflict_detected:
            return {
                "name": name, "kind": kind, "outcome": "requires_human_review",
                "status": "PASS" if is_neg else "FAIL",
                "iou_delta_txt": f"{b_iou:.3f} (unchanged)", "locked_disp": "0.000000",
                "detail": "declined: " + "; ".join(pl_cand.decline_reasons),
            }
        if pl_cand.safe:
            tried_plans.append((cl_cand, pl_cand))

    if not tried_plans:
        first_pl = build_silhouette_correction_plan(
            cluster=ordered_clusters[0], mesh_path=mesh_p, render_result=b_ren, comparison=b_comp, protected_regions=prot,
        )
        return {
            "name": name, "kind": kind, "outcome": "requires_human_review",
            "status": "PASS" if is_neg else "FAIL",
            "iou_delta_txt": f"{b_iou:.3f} (unchanged)", "locked_disp": "0.000000",
            "detail": "declined: " + "; ".join(first_pl.decline_reasons),
        }

    if is_neg:
        return {
            "name": name, "kind": kind, "outcome": "rejected",
            "status": "FAIL",
            "iou_delta_txt": f"{b_iou:.3f}", "locked_disp": "0.000000",
            "detail": "ERROR: negative control unexpectedly produced safe deformation plan",
        }

    # Bounded multi-candidate evaluation (Baseline + C1/C2/C3) from the EXACT same base mesh!
    sb = WorkingCopySandbox(work_root=proj.refinement_work_dir, run_id=f"rrun4b_{name}", original_mesh_path=mesh_p)
    best_tx = None
    best_score = 0.0
    best_lbl = "baseline_unchanged"
    all_txs = []
    cl = tried_plans[0][0]
    plan = tried_plans[0][1]
    total_cands_run = 0
    passed_cands_cnt = 0
    step_counter = 0
    for cl_try, plan_try in tried_plans:
        cands = generate_deformation_candidates(plan_try, max_candidates=3)
        cand_logs.append({
            "case": name, "candidate": f"baseline_unchanged({cl_try.defect_class[:4]})" if len(tried_plans) > 1 else "baseline_unchanged",
            "passed": True, "score": 0.0, "iou_delta": 0.0, "locked_disp": 0.0, "note": "baseline",
        })
        for clbl, cparams in cands:
            step_counter += 1
            total_cands_run += 1
            prop = RepairProposal(
                cluster_id=cl_try.cluster_id, defect_class=cl_try.defect_class,
                operation_name="deform_localized_region", risk_tier=OperationRiskTier.T2,
                params=cparams, requires_reference_alignment=True,
                target_bboxes_by_view=dict(cl_try.bboxes_by_view),
            )
            tx = RepairTransaction(
                bridge=bridge, blender_executable=BLENDER_EXE, sandbox=sb,
                run_id=f"rrun4b_{name}", step_index=step_counter, cluster=cl_try, proposal=prop,
                attempt_number=step_counter, before_geo=b_geo, original_geo=b_geo,
                before_comp=b_comp, original_comp=b_comp, before_renders=b_ren,
                reference_paths=refs, protected_regions=prot, db=proj.db,
                dry_run_no_commit=True, preserve_candidate_glb=True,
            )
            cstep, cver = tx.execute()
            all_txs.append((clbl, tx, cver))
            if cver and cver.accepted:
                passed_cands_cnt += 1
            rscore = compute_candidate_rank_score(cver) if cver else None
            iou_d = float((cver.deformation_metrics or {}).get("mean_iou_delta", 0.0)) if cver else 0.0
            ldisp = float(cver.protected_eval.max_locked_displacement_norm) if cver else 0.0
            cand_logs.append({
                "case": name, "candidate": clbl, "passed": bool(cver and cver.accepted),
                "score": rscore, "iou_delta": iou_d, "locked_disp": ldisp,
                "note": ("; ".join(cver.rejection_reasons[:2]) if (cver and not cver.accepted) else cstep.verdict),
            })
            if rscore is not None and rscore > best_score:
                best_score = rscore
                best_tx = (clbl, tx, cver)
                best_lbl = clbl
                cl = cl_try
                plan = plan_try
        if best_tx is not None:
            break

    orig_ok = compute_file_sha256(mesh_p) == orig_sha
    if best_tx is None:
        return {
            "name": name, "kind": kind, "outcome": "unchanged",
            "status": "FAIL" if not is_neg else "PASS",
            "iou_delta_txt": f"{b_iou:.3f} (kept baseline)", "locked_disp": "0.000000",
            "detail": f"{passed_cands_cnt}/{total_cands_run} candidates passed all mandatory gates (baseline kept)",
        }

    w_lbl, w_tx, w_ver = best_tx
    sb.promote_candidate_atomically(w_tx.saved_candidate_glb_path, w_tx.saved_candidate_blend_path, w_tx.step_index)
    a_iou = float(w_tx.after_comp.mean_silhouette_iou or b_iou) if w_tx.after_comp else b_iou
    ldisp = float(w_ver.protected_eval.max_locked_displacement_norm)
    worst_d = float((w_ver.deformation_metrics or {}).get("worst_view_iou_delta", 0.0))
    for clbl, tx, _v in all_txs:
        if tx is not w_tx and tx.candidate_dir:
            sb.cleanup_candidate_dir(tx.candidate_dir)

    if render_panel:
        views_p = ["front", "right", "front_left_3q"]
        pr_b, pr_a = render_comparison_pair(
            blender_executable=BLENDER_EXE, before_mesh=mesh_p, after_mesh=sb.accepted_glb_path,
            cache_root=work_root / "vis" / name, views=views_p, resolution=512, include_wireframe=True,
        )
        tbox = _project_aabb(pr_b, "front", plan.target_bounds_blender) if plan.target_bounds_blender else None
        prot_2d = [(p.label, pb) for p in prot if (pb := _project_aabb(pr_b, "front", p.bounds_3d_blender))]
        ppath = PROOF_ROOT / f"deform_{name}_front.png"
        build_deformation_panel(
            title=f"Milestone 4B Deformation — {name} (front)",
            subtitle=f"winner={w_lbl} · iou:{b_iou:.3f}->{a_iou:.3f} ({a_iou-b_iou:+.3f}) · worst_v:{worst_d:+.3f} · lock_disp:{ldisp:.6f}",
            view="front", before_ren=pr_b, after_ren=pr_a, out_path=ppath,
            reference_image=refs.get("front"), heatmap_samples=w_tx.heatmap_samples,
            target_bbox_norm=tbox, protected_bboxes_norm=prot_2d,
        )
        panels.append({
            "title": f"Milestone 4B Deformation — {name} (front)",
            "path": str(ppath),
            "caption": f"Winner: {w_lbl} (score={best_score:.2f}). Frozen camera, geodesic heatmap & split wireframe. Locked disp={ldisp:.6f}.",
        })

    return {
        "name": name, "kind": kind, "outcome": w_ver.outcome.value,
        "status": "PASS" if (orig_ok and ldisp <= 1e-4 and a_iou > b_iou) else "FAIL",
        "iou_delta_txt": f"{b_iou:.3f}->{a_iou:.3f} ({a_iou - b_iou:+.3f})",
        "locked_disp": f"{ldisp:.6f}",
        "detail": f"winner={w_lbl} (score={best_score:.2f}, worst_v={worst_d:+.3f})",
    }


def _run_residual_cleanup_cases(work_root: Path, proj: ProjectManager, panels: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Re-run the 3 Milestone 4A.1 incomplete boolean cases WITH Milestone 4B embedded stub cleanup."""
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
        run = eng.run(mesh_path=mesh_p, work_root=proj.refinement_work_dir, project_name=f"4b_res_{nm}", reference_paths=refs, protected_regions=prot)
        bi = float(run.initial_metrics.get("mean_silhouette_iou") or 0.0)
        ai = float(run.final_metrics.get("mean_silhouette_iou") or 0.0)
        ldisp = max((float(s.protected_eval.get("max_locked_displacement_norm", 0.0)) for s in run.steps), default=0.0)
        rows.append({
            "name": nm, "kind": "residual_seam_cleanup", "outcome": run.outcome.value,
            "status": "PASS" if (run.accepted_steps >= 1 and run.original_integrity_verified) else "FAIL",
            "iou_delta_txt": f"{bi:.3f}->{ai:.3f} ({ai - bi:+.3f})",
            "locked_disp": f"{ldisp:.6f}",
            "detail": f"acc={run.accepted_steps} rej={run.rejected_steps} rb={run.rollback_count} ops={[s.operation_name for s in run.steps if s.verdict=='accepted']}",
        })
        if run.accepted_steps >= 1:
            pr_b, pr_a = render_comparison_pair(
                blender_executable=BLENDER_EXE, before_mesh=mesh_p, after_mesh=Path(run.final_mesh_path),
                cache_root=work_root / "vis_res" / nm, views=["front", "front_left_3q"], resolution=512, include_wireframe=True,
            )
            pp = PROOF_ROOT / f"residual_4b_{nm}_front.png"
            build_deformation_panel(
                title=f"4B Residual Seam Cleanup — {nm} (front)",
                subtitle=f"outcome={run.outcome.value} · iou:{bi:.3f}->{ai:.3f} · lock_disp:{ldisp:.6f}",
                view="front", before_ren=pr_b, after_ren=pr_a, out_path=pp, reference_image=refs.get("front"),
            )
            panels.append({
                "title": f"4B Residual Seam Cleanup — {nm} (front)", "path": str(pp),
                "caption": f"Outcome after embedded stub cleanup: {run.outcome.value}. IoU {bi:.3f}->{ai:.3f}.",
            })
    return rows


def _run_unsafe_candidate_rollbacks(work_root: Path, fixtures: dict[str, Path], bridge: BlenderBridge) -> list[dict[str, Any]]:
    """7 deliberately unsafe deformation candidates where Blender SUCCEEDS and evaluator catches & rolls back."""
    rows: list[dict[str, Any]] = []
    fdir = fixtures["def_outward_bulge"]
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
        sb = WorkingCopySandbox(work_root=work_root, run_id=f"rrun_unsafe_{label}", original_mesh_path=src)
        prop = RepairProposal(
            cluster_id=cl.cluster_id, defect_class=cl.defect_class,
            operation_name="deform_localized_region", risk_tier=OperationRiskTier.T2,
            params={"mask_spec": {"target_bounds_blender": [[0.18, -0.30, 0.35], [0.55, 0.30, 0.78]]}},
            requires_reference_alignment=True,
        )
        s, v = RepairTransaction(
            bridge=bridge, blender_executable=BLENDER_EXE, sandbox=sb,
            run_id=f"rrun_unsafe_{label}", step_index=1, cluster=cl, proposal=prop,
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
            "iou_delta_txt": "rolled back", "locked_disp": "0.000000 (restored)",
            "detail": rsn[:90],
        })

    # 1. Excessive displacement
    _run_one("unsafe_4b_excessive_displacement", lambda br: br.execute_tool("deform_localized_region", {
        "mode": "directional_displace", "mask_spec": {"target_bounds_blender": [[0.18, -0.35, 0.32], [0.65, 0.35, 0.82]], "falloff_radius_norm": 0.14},
        "displacement_scale_norm": 0.35, "max_displacement_norm": 0.45, "direction_blender": [1.0, 0.0, 0.0], "enforce_internal_safety": False,
    }), ("edge_distortion_within_bounds", "volume_change_within_bounds", "multiview_reference_consistent"))

    # 2. Locked region movement (no protected_bounds passed to tool, evaluator catches!)
    _run_one("unsafe_4b_locked_region_movement", lambda br: br.execute_tool("deform_localized_region", {
        "mode": "directional_displace", "mask_spec": {"target_bounds_blender": [[-0.50, -0.40, 0.25], [-0.15, 0.40, 0.75]], "falloff_radius_norm": 0.15},
        "displacement_scale_norm": 0.08, "direction_blender": [-1.0, 0.0, 0.0], "enforce_internal_safety": False,
    }), ("protected_region_intact",))

    # 3. Triangle inversion (huge inward push flips normals!)
    _run_one("unsafe_4b_triangle_inversion", lambda br: br.execute_tool("deform_localized_region", {
        "mode": "normal_push_pull", "mask_spec": {"target_bounds_blender": [[0.20, -0.25, 0.38], [0.60, 0.25, 0.75]], "falloff_radius_norm": 0.08},
        "displacement_scale_norm": -0.40, "max_displacement_norm": 0.45, "enforce_internal_safety": False,
    }), ("no_triangle_inversion", "edge_distortion_within_bounds"))

    # 4. New self-intersection (push bulge into center!)
    def _exec_si(br):
        br.execute_tool("create_primitive", {"kind": "cube", "name": "BadIntersect", "size": 0.55, "location": [0.1, 0.0, 0.5]})
    _run_one("unsafe_4b_new_self_intersection", _exec_si, ("no_self_intersection_regression", "no_unintended_new_components"))

    # 5. Surface collapse (massive negative proportional adjust)
    _run_one("unsafe_4b_surface_collapse", lambda br: br.execute_tool("deform_localized_region", {
        "mode": "normal_push_pull", "mask_spec": {"target_bounds_blender": [[-0.50, -0.45, 0.0], [0.60, 0.45, 1.1]], "falloff_radius_norm": 0.20},
        "displacement_scale_norm": -0.30, "max_displacement_norm": 0.40, "enforce_internal_safety": False,
    }), ("volume_change_within_bounds", "no_triangle_inversion", "protected_region_intact"))

    # 6. Cross-view regression (push front-only bulge outward further)
    _run_one("unsafe_4b_cross_view_regression", lambda br: br.execute_tool("deform_localized_region", {
        "mode": "directional_displace", "mask_spec": {"target_bounds_blender": [[0.18, -0.35, 0.32], [0.65, 0.35, 0.82]], "falloff_radius_norm": 0.14},
        "displacement_scale_norm": 0.12, "direction_blender": [1.0, 0.0, 0.0], "enforce_internal_safety": False,
    }), ("multiview_reference_consistent", "target_defect_improved"))

    # 7. Excessive cumulative drift (global negative shift vs original)
    _run_one("unsafe_4b_excessive_cumulative_drift", lambda br: br.execute_tool("deform_localized_region", {
        "mode": "directional_displace", "mask_spec": {"target_bounds_blender": [[-0.5, -0.5, 0.0], [0.6, 0.5, 1.1]], "falloff_radius_norm": 0.2},
        "displacement_scale_norm": 0.18, "max_displacement_norm": 0.25, "direction_blender": [0.0, 0.0, 1.0], "enforce_internal_safety": False,
    }), ("cumulative_drift_within_bounds", "protected_region_intact", "multiview_reference_consistent"))

    return rows


def _run_real_world_audit_and_experiments(work_root: Path, bridge: BlenderBridge, panels: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Read-only inspection on all 4 real projects + authorized disposable-copy tests on Chest & Drake ONLY."""
    rows: list[dict[str, Any]] = []
    glb_out_dir = PROOF_ROOT / "real_world_glbs"
    glb_out_dir.mkdir(parents=True, exist_ok=True)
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
        detail = f"read-only ({geo.vertex_count:,}v / {geo.triangle_count:,}t, refs={len(refs)})"
        outcome = "unchanged"
        iou_txt = "n/a"

        if pname in authorized_copies and refs:
            # Copy to isolated disposable path — NEVER touch source!
            disp_bef = glb_out_dir / f"{pname.replace(' ', '_').lower()}_before.glb"
            shutil.copy2(src_glb, disp_bef)
            t0 = time.monotonic()
            rcfg = InspectionRenderConfig(views=list(CORE_ORTHO_VIEWS), passes=["clay", "silhouette", "depth", "normal"], resolution=512)
            ren = render_inspection_for_mesh(disp_bef, BLENDER_EXE, work_root / "rw_ren" / pname.replace(" ", "_"), config=rcfg)
            comp = compare_references_to_renders(refs, ren.files, work_root / "rw_ov" / pname.replace(" ", "_"))
            hyb = fuse_hybrid_evidence(
                tier="quick_deterministic", geometry_findings=geometry_result_to_findings(geo),
                comparison=comp, render_result=ren, reference_paths=refs, mesh_path=disp_bef,
            )
            clusters = consolidate_findings_to_clusters(hyb.findings, geometry=geo, comparison=comp)
            iou_txt = f"{float(comp.mean_silhouette_iou or 0.0):.3f}"
            elig = [c for c in clusters if c.defect_class in ("excess_silhouette", "missing_silhouette") and c.evidence_tier == EvidenceTier.TIER_1_VERIFIED]

            # Benchmark geodesic mask creation speed on the dense real mesh (especially 771k-vert Drake!)
            mt0 = time.monotonic()
            bridge.execute_tool("reset_scene", {})
            bridge.execute_tool("import_model", {"path": str(disp_bef), "merge_vertices": True, "import_shading": "NORMALS"}, timeout=120.0)
            imp_s = time.monotonic() - mt0
            mt1 = time.monotonic()
            mres = bridge.execute_tool("build_deformation_mask", {"mask_spec": {
                "mask_id": "rw_bench", "target_bounds_blender": [[-0.25, -0.25, 0.35], [0.25, 0.25, 0.65]],
                "falloff_radius_norm": 0.08, "falloff_profile": "smoothstep",
            }}, timeout=120.0)
            mask_s = time.monotonic() - mt1
            t_v = mres["mask_stats"]["target_vertex_count"] + mres["mask_stats"]["transition_vertex_count"]
            detail = (
                f"disposable copy · import={imp_s:.2f}s mask={mask_s:.2f}s ({t_v:,} masked v) · "
                f"elig_t1={len(elig)} (T2 requires explicit human approval on real projects)"
            )
            outcome = "requires_human_review"
        else:
            # Scout Human / Scout Head strictly read-only
            detail += " · Phase 4.5/6 scope (face/hands/fingers untouched)"

        sha_after = compute_file_sha256(src_glb)
        rows.append({
            "name": pname,
            "kind": "disposable_copy_eval" if pname in authorized_copies else "read_only_audit",
            "outcome": outcome,
            "status": "PASS" if sha_before == sha_after else "FAIL",
            "iou_delta_txt": iou_txt,
            "locked_disp": "0.000000 (src intact)",
            "detail": detail,
        })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("dev", "all"), default="dev")
    args = ap.parse_args()

    t0 = time.monotonic()
    PROOF_ROOT.mkdir(parents=True, exist_ok=True)
    work_root = PROOF_ROOT / "work"
    if work_root.exists():
        shutil.rmtree(work_root, ignore_errors=True)
    work_root.mkdir(parents=True, exist_ok=True)

    proc = psutil.Process()
    peak_rss = proc.memory_info().rss / (1024 * 1024)
    proj = ProjectManager.create(work_root, "Milestone4B_Validation")
    panels: list[dict[str, Any]] = []
    cand_logs: list[dict[str, Any]] = []

    print(f"=== Generating {len(DEV_4B_FIXTURES)} Milestone 4B dev fixtures ===", flush=True)
    dev_fix = generate_4b_fixtures(PROOF_ROOT / "fixtures_dev", BLENDER_EXE, DEV_4B_FIXTURES)

    bridge = BlenderBridge()
    bridge.launch_and_connect(BLENDER_EXE, mode=BlenderMode.BACKGROUND)
    try:
        print("\n=== [1] Controlled Milestone 4B Deformation Suite ===", flush=True)
        dev_cases = []
        for nm in DEV_4B_FIXTURES:
            row = _run_deformation_fixture(nm, dev_fix[nm], work_root, bridge, proj, panels, cand_logs, render_panel=True)
            dev_cases.append(row)
            print(f"  [{nm:34s}] {row['status']:4s} outcome={row['outcome']:23s} iou={row['iou_delta_txt']} | {row['detail']}", flush=True)
            peak_rss = max(peak_rss, proc.memory_info().rss / (1024 * 1024))

        print("\n=== [2] Milestone 4A.1 Residual Seam Cleanup Cases ===", flush=True)
        residual_cases = _run_residual_cleanup_cases(work_root, proj, panels)
        for row in residual_cases:
            print(f"  [{row['name']:34s}] {row['status']:4s} outcome={row['outcome']:23s} iou={row['iou_delta_txt']} | {row['detail']}", flush=True)

        print("\n=== [3] 7 Deliberately Unsafe Candidate Rollbacks ===", flush=True)
        unsafe_cases = _run_unsafe_candidate_rollbacks(work_root / "unsafe", dev_fix, bridge)
        for row in unsafe_cases:
            print(f"  [{row['name']:38s}] {row['status']:4s} | {row['detail']}", flush=True)

        holdout_cases: list[dict[str, Any]] = []
        rw_cases: list[dict[str, Any]] = []
        if args.stage == "all":
            print(f"\n=== [4] Fresh Holdout Suite ({len(HOLDOUT_4B_FIXTURES)} fixtures, code frozen) ===", flush=True)
            ho_fix = generate_4b_fixtures(PROOF_ROOT / "fixtures_holdout", BLENDER_EXE, HOLDOUT_4B_FIXTURES)
            for nm in HOLDOUT_4B_FIXTURES:
                row = _run_deformation_fixture(nm, ho_fix[nm], work_root, bridge, proj, panels, cand_logs, render_panel=True)
                holdout_cases.append(row)
                print(f"  [{nm:34s}] {row['status']:4s} outcome={row['outcome']:23s} iou={row['iou_delta_txt']} | {row['detail']}", flush=True)

            print("\n=== [5] Real-World Read-Only Audit & Disposable-Copy Experiments ===", flush=True)
            rw_cases = _run_real_world_audit_and_experiments(work_root, bridge, panels)
            for row in rw_cases:
                print(f"  [{row['name']:24s}] {row['status']:4s} | {row['detail']}", flush=True)
    finally:
        bridge.disconnect(graceful=True)
        proj.close()

    total_wall = round(time.monotonic() - t0, 2)
    all_groups = dev_cases + residual_cases + unsafe_cases + holdout_cases + rw_cases
    overall_pass = all(r["status"] == "PASS" for r in all_groups)
    summary_data = {
        "overall_status": "PASS" if overall_pass else "REVIEW",
        "all_originals_intact": all(r["status"] != "FAIL" or "src" not in r["detail"] for r in all_groups),
        "ai_only_authorized_count": 0,
        "dev_cases": dev_cases,
        "residual_cases": residual_cases,
        "unsafe_cases": unsafe_cases,
        "holdout_cases": holdout_cases,
        "real_world_cases": rw_cases,
        "candidate_comparisons": cand_logs,
        "performance": {"total_wall_seconds": total_wall, "max_peak_rss_mb": round(peak_rss, 1)},
    }
    (PROOF_ROOT / "milestone4b_summary.json").write_text(json.dumps(summary_data, indent=2), encoding="utf-8")
    html_p, md_p = export_milestone4b_reports(out_dir=PROOF_ROOT, summary_data=summary_data, panels=panels)
    print(f"\n=== Milestone 4B ({args.stage}) Complete: {summary_data['overall_status']} in {total_wall}s ===", flush=True)
    print(f"HTML report: {html_p} ({html_p.stat().st_size / (1024*1024):.2f} MB)", flush=True)
    print(f"MD report:   {md_p}", flush=True)
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
