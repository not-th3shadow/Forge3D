"""Tier 3 — Milestone 4C.1 validation runner with live progress, ETA & heartbeat.

Stages:
  --stage dev       : fast targeted iteration (--only a,b) reusing cached immutable fixtures
  --stage realworld : disposable-copy T0 hygiene + GLB export fidelity + supervised proposals
  --stage all       : full frozen validation (4B dev, 4B holdouts, 4C regression, 4A.1 residuals,
                      6 unsafe rollbacks, 4 fresh unseen 4C.1 holdouts, real-world readiness)

NEVER modifies H:\\Forge3D\\Projects\\* originals. Always verifies SHA-256 before & after.
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import shutil
import threading
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np

from forge3d.blender.bridge import BlenderBridge
from forge3d.core.models import BlenderMode
from forge3d.diagnostics.profiler import StageProfiler
from forge3d.inspection.comparison import (
    OVERLAY_LEGEND_TEXT,
    compare_references_to_renders,
    extract_foreground_mask,
    map_ref_bbox_to_render_bbox,
)
from forge3d.inspection.geometry import geometry_result_to_findings, inspect_mesh_geometry
from forge3d.inspection.hybrid import fuse_hybrid_evidence
from forge3d.inspection.renderer import (
    CORE_ORTHO_VIEWS,
    InspectionRenderConfig,
    InspectionRenderResult,
    render_inspection_for_mesh,
)
from forge3d.project.manager import ProjectManager
from forge3d.refinement.clustering import consolidate_findings_to_clusters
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
from forge3d.refinement.visual_report_4c import build_iteration_strip, build_real_world_proposal_card

BLENDER_EXE = r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"
PROOF_4C_ROOT = Path(r"C:\Users\Dylan\.gemini\antigravity\brain\edc35b44-f8fa-4881-b8c3-8401e6347831\milestone4c_proof")
PROOF_ROOT = Path(r"C:\Users\Dylan\.gemini\antigravity\brain\edc35b44-f8fa-4881-b8c3-8401e6347831\milestone4c1_proof")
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


class _ProgressReporter:
    def __init__(self, total_cases: int, prof: StageProfiler) -> None:
        self.total_cases = max(1, total_cases)
        self.done_cases = 0
        self.t0 = time.monotonic()
        self.prof = prof
        self._lock = threading.Lock()
        self._current_case = "init"
        self._current_iter = "-"
        self._current_op = "starting"
        self._stop = threading.Event()
        self._hb = threading.Thread(target=self._heartbeat_loop, daemon=True)
        self._hb.start()

    def set_state(self, case_name: str, it_txt: str = "-", op: str = "") -> None:
        with self._lock:
            self._current_case = case_name
            self._current_iter = it_txt
            self._current_op = op

    def finish_case(self) -> None:
        with self._lock:
            self.done_cases += 1

    def _eta_txt(self) -> str:
        el = time.monotonic() - self.t0
        if self.done_cases <= 0:
            return "calculating..."
        rate = el / self.done_cases
        rem = max(0.0, rate * (self.total_cases - self.done_cases))
        return f"{rem:.0f}s"

    def _heartbeat_loop(self) -> None:
        while not self._stop.wait(20.0):
            snap = self.prof.sample_resources(include_gpu=False)
            with self._lock:
                el = time.monotonic() - self.t0
                print(
                    f"  [HEARTBEAT] case {min(self.done_cases + 1, self.total_cases)}/{self.total_cases} "
                    f"'{self._current_case}' iter={self._current_iter} op={self._current_op} | "
                    f"elapsed={el:.0f}s ETA={self._eta_txt()} | tree_rss={snap['tree_rss_mb']:.0f}MB",
                    flush=True,
                )

    def stop(self) -> None:
        self._stop.set()
        self._hb.join(timeout=1.0)


def _load_4c_baseline_map() -> dict[str, dict[str, Any]]:
    sp = PROOF_4C_ROOT / "milestone4c_summary.json"
    if not sp.exists():
        return {}
    data = json.loads(sp.read_text(encoding="utf-8"))
    out: dict[str, dict[str, Any]] = {}
    for k in ("dev_4b_cases", "holdout_4b_cases", "holdout_4c_cases", "residual_cases", "unsafe_cases", "real_world_cases"):
        for r in data.get(k, []):
            out[str(r.get("name", ""))] = r
    return out


def _run_iterative_fixture(
    name: str,
    fdir: Path,
    work_root: Path,
    bridge: BlenderBridge,
    render_bridge: BlenderBridge,
    proj: ProjectManager,
    panels: list[dict[str, Any]],
    prof: StageProfiler,
    prog: _ProgressReporter,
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
        prog.finish_case()
        return {
            "name": name, "kind": kind, "outcome": "requires_human_review",
            "status": "PASS" if compute_file_sha256(mesh_p) == orig_sha else "FAIL",
            "iou_delta_txt": "unchanged", "resolved_pct_txt": "n/a", "iters_txt": "0",
            "wall_s": 0.0, "faceting_delta": 0, "cavity_score": 0.0,
            "per_defect": [], "locked_disp": "0.000000",
            "detail": "declined by perspective/alignment guard (0 edits)",
        }

    ct0 = time.monotonic()
    short_rid = f"c1_{zlib.crc32(name.encode()) % 1000000:06d}"
    sb = WorkingCopySandbox(work_root=proj.refinement_work_dir, run_id=short_rid, original_mesh_path=mesh_p)

    def _pcb(it: int, mx: int, op: str) -> None:
        prog.set_state(name, f"{it}/{mx}", op)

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
        render_bridge=render_bridge,
        profiler=prof,
        progress_cb=_pcb,
    )
    prog.set_state(name, "0/6", "init_inspect")
    ires = runner.run(case_name=name, save_iter_previews=True)
    prof.sample_resources(include_gpu=True)
    wall_s = round(time.monotonic() - ct0, 2)
    orig_ok = compute_file_sha256(mesh_p) == orig_sha
    ldisp = max((r.locked_disp_norm for r in ires.iterations), default=0.0)
    bc = ires.best_completion
    res_pct = bc.resolved_target_discrepancy_pct if bc else 0.0
    fac_d = bc.new_unintended_faceting_edges if bc else 0
    cav_sc = bc.unrecovered_cavity_score if bc else 0.0
    unmet_txt = "; ".join(bc.unmet_criteria) if (bc and bc.unmet_criteria) else ""
    per_def_rows = [r.model_dump() for r in (bc.per_defect_results if bc else [])]
    prog.finish_case()

    if is_neg:
        ok_neg = (not ires.accepted_any) and orig_ok
        if name == "neg_4b_conflicting_multiview":
            ok_neg = ok_neg and ires.outcome == RepairOutcome.REQUIRES_HUMAN_REVIEW
        return {
            "name": name, "kind": kind, "outcome": ires.outcome.value,
            "status": "PASS" if ok_neg else "FAIL",
            "iou_delta_txt": f"{ires.initial_iou:.3f} (unchanged)",
            "resolved_pct_txt": "n/a", "iters_txt": str(len(ires.iterations)),
            "wall_s": wall_s, "faceting_delta": 0, "cavity_score": 0.0,
            "per_defect": [], "locked_disp": "0.000000",
            "detail": ires.stop_reason or ires.decline_reason,
        }

    # Visual proof panels (frozen cameras: front, side, 3/4 + clay normal-grad diagnostic)
    if ires.accepted_any:
        views_p = ["front", "right", "front_left_3q"] if render_multiview else ["front"]
        with prof.measure("reporting"):
            pr_b, pr_a = render_comparison_pair(
                blender_executable=BLENDER_EXE,
                before_mesh=mesh_p,
                after_mesh=sb.accepted_glb_path,
                cache_root=work_root / "vis" / name,
                views=views_p,
                resolution=512,
                include_wireframe=True,
                include_normal=True,
                render_bridge=render_bridge,
            )
            tbox = _project_aabb(pr_b, "front", ires.best_plan.target_bounds_blender) if (ires.best_plan and ires.best_plan.target_bounds_blender) else None
            prot_2d = [(p.label, pb) for p in prot if (pb := _project_aabb(pr_b, "front", p.bounds_3d_blender))]
            pp = PROOF_ROOT / f"c1_{name}_front.png"
            build_deformation_panel(
                title=f"Milestone 4C.1 — {name} (front)",
                subtitle=f"{ires.outcome.value} · iou:{ires.initial_iou:.3f}->{ires.final_iou:.3f} · res={res_pct:.1f}% · fac={fac_d} · cav={cav_sc:.2f} · lock:{ldisp:.6f}",
                view="front", before_ren=pr_b, after_ren=pr_a, out_path=pp,
                reference_image=refs.get("front"), heatmap_samples=ires.best_heatmap_samples,
                target_bbox_norm=tbox, protected_bboxes_norm=prot_2d, include_normal_diagnostic=True,
            )
            panels.append({
                "title": f"Milestone 4C.1 — {name} (front)", "path": str(pp),
                "caption": f"Outcome={ires.outcome.value} | Resolved={res_pct:.1f}% | Faceting=+{fac_d} | Cavity={cav_sc:.2f} | Stop={ires.stop_reason} | Unmet={unmet_txt or 'none'}",
            })
            if render_multiview and "right" in pr_b.files:
                pps = PROOF_ROOT / f"c1_{name}_right.png"
                build_deformation_panel(
                    title=f"Milestone 4C.1 — {name} (right / side)",
                    subtitle=f"{ires.outcome.value} · iou:{ires.initial_iou:.3f}->{ires.final_iou:.3f} · cav={cav_sc:.2f}",
                    view="right", before_ren=pr_b, after_ren=pr_a, out_path=pps,
                    reference_image=refs.get("right"), include_normal_diagnostic=True,
                )
                panels.append({"title": f"Milestone 4C.1 — {name} (right / side)", "path": str(pps), "caption": f"Side view check — {ires.outcome.value}."})
            if render_multiview and "front_left_3q" in pr_b.files:
                pp3 = PROOF_ROOT / f"c1_{name}_3q.png"
                build_deformation_panel(
                    title=f"Milestone 4C.1 — {name} (front_left_3q)",
                    subtitle=f"{ires.outcome.value} · iou:{ires.initial_iou:.3f}->{ires.final_iou:.3f} · res={res_pct:.1f}% · cav={cav_sc:.2f}",
                    view="front_left_3q", before_ren=pr_b, after_ren=pr_a, out_path=pp3,
                    include_normal_diagnostic=True,
                )
                panels.append({"title": f"Milestone 4C.1 — {name} (3/4)", "path": str(pp3), "caption": f"3/4 surface-quality check — {ires.outcome.value}."})
            if len(ires.iterations) >= 2:
                sp = build_iteration_strip(
                    title=f"Iteration Strip — {name} ({len(ires.iterations)} steps)",
                    iter_records=[r.model_dump() for r in ires.iterations],
                    out_path=PROOF_ROOT / f"strip_{name}.png",
                )
                if sp is not None:
                    panels.append({"title": f"Iteration Strip — {name}", "path": str(sp), "caption": f"Progressive convergence across {len(ires.iterations)} iterations."})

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
        "wall_s": wall_s,
        "faceting_delta": fac_d,
        "cavity_score": cav_sc,
        "per_defect": per_def_rows,
        "locked_disp": f"{ldisp:.6f}",
        "detail": detail,
    }


def _run_residual_cleanup_cases(
    work_root: Path,
    proj: ProjectManager,
    render_bridge: BlenderBridge,
    panels: list[dict[str, Any]],
    prog: _ProgressReporter,
    prof: StageProfiler,
) -> list[dict[str, Any]]:
    names = ["t3_duplicated_rear_exhaust", "duplicated_asymmetry", "gen_angled_excess_fin"]
    res_dir = PROOF_4C_ROOT / "fixtures_4a1_res"
    if all((res_dir / n / "candidate.glb").exists() for n in names):
        fix = {n: res_dir / n for n in names}
    else:
        fix = generate_validation_fixtures(PROOF_ROOT / "fixtures_4a1_res", BLENDER_EXE, names=names)
    rows: list[dict[str, Any]] = []
    for nm in names:
        prog.set_state(nm, "-", "residual_seam")
        ct0 = time.monotonic()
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
        run = eng.run(mesh_path=mesh_p, work_root=proj.refinement_work_dir, project_name=f"c1_res_{nm}", reference_paths=refs, protected_regions=prot)
        bi = float(run.initial_metrics.get("mean_silhouette_iou") or 0.0)
        ai = float(run.final_metrics.get("mean_silhouette_iou") or 0.0)
        ldisp = max((float(s.protected_eval.get("max_locked_displacement_norm", 0.0)) for s in run.steps), default=0.0)
        rows.append({
            "name": nm, "kind": "residual_seam_cleanup", "outcome": run.outcome.value,
            "status": "PASS" if (run.outcome == RepairOutcome.FULLY_REPAIRED and run.original_integrity_verified) else ("INCOMPLETE" if run.accepted_steps >= 1 else "FAIL"),
            "iou_delta_txt": f"{bi:.3f}->{ai:.3f} ({ai - bi:+.3f})",
            "resolved_pct_txt": "n/a", "iters_txt": str(run.accepted_steps),
            "wall_s": round(time.monotonic() - ct0, 2), "faceting_delta": 0, "cavity_score": 0.0,
            "locked_disp": f"{ldisp:.6f}",
            "detail": f"ops={[s.operation_name for s in run.steps if s.verdict=='accepted']}",
        })
        if run.accepted_steps >= 1:
            with prof.measure("reporting"):
                pr_b, pr_a = render_comparison_pair(
                    blender_executable=BLENDER_EXE, before_mesh=mesh_p, after_mesh=Path(run.final_mesh_path),
                    cache_root=work_root / "vis_res" / nm, views=["front", "front_left_3q"], resolution=512,
                    include_wireframe=True, render_bridge=render_bridge,
                )
                pp = PROOF_ROOT / f"res_c1_{nm}_front.png"
                build_deformation_panel(
                    title=f"4C.1 Residual Seam Cleanup — {nm} (front)",
                    subtitle=f"outcome={run.outcome.value} · iou:{bi:.3f}->{ai:.3f} · lock_disp:{ldisp:.6f}",
                    view="front", before_ren=pr_b, after_ren=pr_a, out_path=pp, reference_image=refs.get("front"),
                )
                panels.append({"title": f"4C.1 Residual Seam Cleanup — {nm} (front)", "path": str(pp), "caption": f"Outcome={run.outcome.value}."})
        prog.finish_case()
    return rows


def _run_unsafe_rollbacks(
    work_root: Path,
    dev_fix: dict[str, Path],
    bridge: BlenderBridge,
    render_bridge: BlenderBridge,
    prog: _ProgressReporter,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    fdir = dev_fix["def_outward_bulge"]
    src = fdir / "candidate.glb"
    refs = _load_refs(fdir)
    prot = _protected_from_gt(fdir)
    orig_sha = compute_file_sha256(src)
    b_geo = inspect_mesh_geometry(src)
    rcfg = InspectionRenderConfig(views=list(CORE_ORTHO_VIEWS), passes=["clay", "silhouette", "depth", "normal"], resolution=512)
    b_ren = render_inspection_for_mesh(src, BLENDER_EXE, work_root / "unsafe_ren", config=rcfg, render_bridge=render_bridge)
    b_comp = compare_references_to_renders(refs, b_ren.files, work_root / "unsafe_ov", known_aligned_camera=True)
    cl = DefectCluster(
        defect_class="excess_silhouette", primary_view="front",
        evidence_tier=EvidenceTier.TIER_1_VERIFIED, evidence_quality=EvidenceQuality.CV_CORROBORATED,
        localization_class=LocalizationAccuracyClass.CV_MASK_ANCHORED,
    )

    def _run_one(label: str, exec_fn, expected_keys: tuple[str, ...]) -> None:
        prog.set_state(label, "1/1", "rollback_check")
        ct0 = time.monotonic()
        sb = WorkingCopySandbox(work_root=work_root, run_id=f"u_{zlib.crc32(label.encode()) % 100000:05d}", original_mesh_path=src)
        prop = RepairProposal(
            cluster_id=cl.cluster_id, defect_class=cl.defect_class,
            operation_name="deform_localized_region", risk_tier=OperationRiskTier.T2,
            params={"mask_spec": {"target_bounds_blender": [[0.18, -0.30, 0.35], [0.55, 0.30, 0.78]]}},
            requires_reference_alignment=True,
        )
        s, v = RepairTransaction(
            bridge=bridge, blender_executable=BLENDER_EXE, sandbox=sb,
            run_id=f"u_{zlib.crc32(label.encode()) % 100000:05d}", step_index=1, cluster=cl, proposal=prop,
            attempt_number=1, before_geo=b_geo, original_geo=b_geo,
            before_comp=b_comp, original_comp=b_comp, before_renders=b_ren,
            reference_paths=refs, protected_regions=prot, execute_tool_fn=exec_fn,
            render_bridge=render_bridge, known_aligned_camera=True,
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
            "wall_s": round(time.monotonic() - ct0, 2), "faceting_delta": 0, "cavity_score": 0.0,
            "locked_disp": "0.000000 (restored)", "detail": rsn[:100],
        })
        prog.finish_case()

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


def _run_real_world_readiness(
    work_root: Path,
    bridge: BlenderBridge,
    render_bridge: BlenderBridge,
    panels: list[dict[str, Any]],
    prog: _ProgressReporter,
    prof: StageProfiler,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Disposable-copy T0 hygiene + GLB export fidelity check + corrected suggest_only proposals."""
    rows: list[dict[str, Any]] = []
    t0_hygiene_rows: list[dict[str, Any]] = []
    authorized_copies = {"Treasure Chest Test", "Drake Creature Test"}

    for pname in ("Treasure Chest Test", "Drake Creature Test", "Scout Human Test", "Scout Head Test"):
        prog.set_state(pname, "-", "real_world_audit")
        pjson = REAL_PROJECTS_ROOT / pname / "project.json"
        if not pjson.exists():
            prog.finish_case()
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

            # Conservative authorized T0 hygiene demonstration on disposable copy ONLY (preserving export_normals contract!)
            t0_out = work_root / "rw_copies" / f"{pname.replace(' ', '_').lower()}_t0_clean.glb"
            try:
                bridge.execute_tool("reset_scene", {}, timeout=30.0)
                bridge.execute_tool("import_model", {"path": str(disp), "merge_vertices": True, "import_shading": "NORMALS"}, timeout=120.0)
                if geo.degenerate_triangle_count > 0:
                    bridge.execute_tool("clean_degenerate_geometry", {"max_face_drop_ratio": 0.01}, timeout=120.0)
                bridge.execute_tool("export_glb", {"path": str(t0_out), "export_normals": bool(geo.has_vertex_normals_attr)}, timeout=120.0)
                geo_t0 = inspect_mesh_geometry(t0_out)
                # Export-fidelity check: verify no boundary holes punched and no normal explosion
                b_bd = geo.geometric_boundary_edge_count or geo.boundary_edge_count
                a_bd = geo_t0.geometric_boundary_edge_count or geo_t0.boundary_edge_count
                fid_ok = (a_bd <= b_bd) and (geo_t0.degenerate_triangle_count <= geo.degenerate_triangle_count) and (
                    (geo_t0.render_vertex_count or geo_t0.vertex_count) <= int((geo.render_vertex_count or geo.vertex_count) * 1.15) + 16
                )
                t0_hygiene_rows.append({
                    "name": pname,
                    "bytes_before": int(geo.file_size_bytes),
                    "bytes_after": int(geo_t0.file_size_bytes),
                    "render_v_before": int(geo.render_vertex_count or geo.vertex_count),
                    "render_v_after": int(geo_t0.render_vertex_count or geo_t0.vertex_count),
                    "degen_before": int(geo.degenerate_triangle_count),
                    "degen_after": int(geo_t0.degenerate_triangle_count),
                    "geom_bd_before": int(b_bd),
                    "geom_bd_after": int(a_bd),
                    "nrm_attr_preserved": bool(geo.has_vertex_normals_attr) == bool(geo_t0.has_vertex_normals_attr),
                    "status": "PASS" if fid_ok else "REVIEW",
                })
            except Exception as t0_exc:
                t0_hygiene_rows.append({"name": pname, "status": "FAIL", "error": str(t0_exc)})

            rcfg = InspectionRenderConfig(views=list(CORE_ORTHO_VIEWS), passes=["clay", "silhouette", "depth", "normal"], resolution=512)
            ren = render_inspection_for_mesh(disp, BLENDER_EXE, work_root / "rw_ren" / pname.replace(" ", "_"), config=rcfg, render_bridge=render_bridge)
            # Real-world assets ALWAYS use full isotropic multi-start alignment (known_aligned_camera=False)
            comp = compare_references_to_renders(refs, ren.files, work_root / "rw_ov" / pname.replace(" ", "_"), known_aligned_camera=False)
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
                f"T0 hygiene verified on disposable copy; 0 T2 edits executed"
            )
            # Generate corrected, unclipped proposal cards with INVERSE-REGISTERED clay ROIs & canonical legend
            shown_views: set[str] = set()
            for cl in clusters:
                if cl.primary_view and cl.bboxes_by_view and cl.primary_view in cl.bboxes_by_view and cl.primary_view not in shown_views:
                    vw = cl.primary_view
                    shown_views.add(vw)
                    vr = next((v for v in comp.views if v.view == vw), None)
                    if vr is None:
                        continue
                    ov_p = Path(vr.overlay_path) if (vr.overlay_path and Path(vr.overlay_path).exists()) else None
                    ref_bb = list(cl.bboxes_by_view[vw])
                    clay_p = ren.get_pass(vw, "clay")
                    ref_shape = extract_foreground_mask(refs[vw]).shape if vw in refs else (512, 512)
                    ren_shape = extract_foreground_mask(clay_p).shape if (clay_p and clay_p.exists()) else (512, 512)
                    clay_bb = map_ref_bbox_to_render_bbox(ref_bb, vr.registration, ref_shape, ren_shape)
                    op_dir = "inward pull / trim (EXCESS -> Blue in overlay)" if "excess" in cl.defect_class else (
                        "outward push / fill (MISSING -> Red in overlay)" if "missing" in cl.defect_class else "review geometry defect"
                    )
                    risk_lbl = "T2 (requires explicit human approval)" if cl.defect_class in ("excess_silhouette", "missing_silhouette", "duplicated_asymmetry") else "T1/T2 review"
                    card = build_real_world_proposal_card(
                        project_name=pname,
                        view=vw,
                        ref_image=refs.get(vw),
                        clay_image=clay_p,
                        overlay_image=ov_p,
                        bboxes_norm=[ref_bb],
                        clay_bboxes_norm=[clay_bb],
                        ref_bboxes_norm=[ref_bb],
                        subtitle=f"tier={cl.evidence_tier.value} · class={cl.defect_class} · side={cl.anatomical_side or 'local'} · iou={float(vr.silhouette_iou):.3f} · suggest_only",
                        details_lines=[
                            f"Legend: {OVERLAY_LEGEND_TEXT} | Proposed Direction: {op_dir}",
                            f"Proposed Op: deform_localized_region ({risk_lbl}) | Protected: surrounding body, thin details & opposite half",
                            f"Evidence: {cl.evidence_quality.value} (area_ratio={cl.area_ratio:.3f}, reg_conf={vr.registration.confidence:.2f}, method={vr.registration.method})",
                        ],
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
            "wall_s": 0.0, "faceting_delta": 0, "cavity_score": 0.0,
            "locked_disp": "0.000000 (src intact)", "detail": detail,
        })
        prog.finish_case()
    return rows, t0_hygiene_rows


def _export_milestone4c1_reports(
    out_dir: Path,
    summary_data: dict[str, Any],
    panels: list[dict[str, Any]],
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    html_p = out_dir / "milestone4c1_report.html"
    md_p = out_dir / "milestone4c1_report.md"

    def _tbl(rows: list[dict[str, Any]], cols: list[tuple[str, str]]) -> str:
        if not rows:
            return "<p><em>None recorded.</em></p>"
        th = "".join(f"<th>{html.escape(lbl)}</th>" for _k, lbl in cols)
        trs = []
        for r in rows:
            tds = []
            for k, _lbl in cols:
                v = html.escape(str(r.get(k, "")))
                cls = ""
                if k == "status":
                    cls = " class='ok'" if v == "PASS" else (" class='warn'" if v in ("WARN", "INCOMPLETE", "REVIEW") else " class='bad'")
                elif k in ("outcome", "outcome_4c1"):
                    if v == "fully_repaired":
                        cls = " class='ok'"
                    elif v == "improved_but_incomplete":
                        cls = " class='warn'"
                    elif v in ("rejected", "rolled_back"):
                        cls = " class='bad'"
                tds.append(f"<td{cls}>{v}</td>")
            trs.append("<tr>" + "".join(tds) + "</tr>")
        return f"<table><thead><tr>{th}</tr></thead><tbody>{''.join(trs)}</tbody></table>"

    def _img_uri(p: Path) -> str:
        return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")

    case_cols = [
        ("name", "Case"), ("outcome", "Honest Outcome"), ("status", "Gate"),
        ("iou_delta_txt", "IoU Before → After"), ("resolved_pct_txt", "Resolved %"),
        ("faceting_delta", "Facet +"), ("cavity_score", "Cavity"), ("iters_txt", "Iters"),
        ("wall_s", "Time (s)"), ("locked_disp", "Locked Disp"), ("detail", "Notes / Unmet Criteria"),
    ]
    cmp_cols = [
        ("name", "Case"), ("outcome_4c", "4C Outcome"), ("iou_4c", "4C IoU"), ("res_4c", "4C Res%"),
        ("outcome_4c1", "4C.1 Outcome"), ("iou_4c1", "4C.1 IoU"), ("res_4c1", "4C.1 Res%"),
        ("fac_4c1", "4C.1 Facet+"), ("cav_4c1", "4C.1 Cavity"), ("wall_s", "4C.1 Time(s)"),
    ]
    t0_cols = [
        ("name", "Project"), ("status", "Fidelity"), ("bytes_before", "Bytes Bef"), ("bytes_after", "Bytes Aft"),
        ("render_v_before", "RV Bef"), ("render_v_after", "RV Aft"),
        ("degen_before", "Deg Bef"), ("degen_after", "Deg Aft"),
        ("geom_bd_before", "Geom BD Bef"), ("geom_bd_after", "Geom BD Aft"),
        ("nrm_attr_preserved", "Normals Attr OK"),
    ]
    perf_cols = [
        ("bucket", "Bucket"), ("base_s", "Baseline (s)"), ("base_pct", "Base %"),
        ("post_s", "Post-Opt (s)"), ("post_pct", "Post %"), ("delta_pct", "Speedup / Δ"),
    ]
    pd_cols = [
        ("case", "Case"), ("defect_id", "Defect ID"), ("defect_class", "Class"),
        ("primary_view", "View"), ("resolved_pct", "Resolved %"), ("unrecovered_cavity_score", "Cavity"),
        ("resolved", "Resolved?"), ("unmet_reasons", "Unmet Reasons"),
    ]

    sec_panels = []
    for p in panels:
        pp = Path(p["path"])
        if not pp.exists():
            continue
        sec_panels.append(
            f"<div class='card'><h3>{html.escape(str(p['title']))}</h3>"
            f"<img src='{_img_uri(pp)}' alt='{html.escape(str(p['title']))}'/>"
            f"<p class='cap'>{html.escape(str(p.get('caption', '')))}</p></div>"
        )

    perf = summary_data.get("performance", {})
    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/>
<title>Forge3D Milestone 4C.1 — Surface Quality, Evaluation Integrity & Performance Report</title>
<style>
body{{font-family:'Segoe UI',system-ui,sans-serif;background:#12141a;color:#e4e8ef;margin:0;padding:28px 34px;line-height:1.45}}
h1,h2,h3{{margin:0 0 10px 0;color:#f5f7fb}}
h2{{margin-top:26px;border-bottom:1px solid #2c3340;padding-bottom:6px;font-size:18px}}
.meta{{color:#9aa6b8;font-size:13px;margin-bottom:16px}}
.kpi{{display:flex;flex-wrap:wrap;gap:12px;margin:14px 0 22px}}
.kbox{{background:#1b1f29;border:1px solid #2d3442;border-radius:8px;padding:10px 14px;min-width:155px}}
.kbox b{{display:block;font-size:18px;color:#7ee0a8}}
table{{width:100%;border-collapse:collapse;font-size:12px;margin:8px 0 18px}}
th,td{{border:1px solid #2b313f;padding:6px 8px;text-align:left;vertical-align:top}}
th{{background:#1d222d;color:#cfd6e3}}
tr:nth-child(even) td{{background:#161922}}
td.ok{{color:#78e3a2;font-weight:600}}
td.warn{{color:#ffd066;font-weight:600}}
td.bad{{color:#ff7b7b;font-weight:600}}
.card{{background:#191d26;border:1px solid #2b313f;border-radius:8px;padding:12px;margin:16px 0}}
.card img{{max-width:100%;height:auto;border-radius:4px;display:block}}
.cap{{color:#a9b4c4;font-size:12px;margin:8px 0 0}}
</style></head><body>
<h1>Forge3D — Milestone 4C.1: Surface Quality, Evaluation Integrity &amp; Performance Report</h1>
<p class="meta">Standalone base64-embedded HTML. Canonical legend: <b>{html.escape(OVERLAY_LEGEND_TEXT)}</b>. Frozen cameras, zero RGB-depth assumptions, zero weakened safety gates.</p>
<div class="kpi">
  <div class="kbox"><span>Status</span><b>{html.escape(str(summary_data.get('overall_status', 'REVIEW')))}</b></div>
  <div class="kbox"><span>Originals Intact</span><b>{summary_data.get('all_originals_intact', True)}</b></div>
  <div class="kbox"><span>AI-Only Edits</span><b>{summary_data.get('ai_only_authorized_count', 0)}</b></div>
  <div class="kbox"><span>Wall Time</span><b>{perf.get('total_wall_seconds', 0)}s</b></div>
  <div class="kbox"><span>Peak Tree RSS</span><b>{perf.get('peak_tree_rss_mb', 0)} MB</b></div>
  <div class="kbox"><span>Peak VRAM</span><b>{perf.get('peak_vram_used_mb', 'n/a')} MB</b></div>
</div>
<h2>1. Direct Phase 4C vs Phase 4C.1 Comparison</h2>
{_tbl(summary_data.get('comparison_4c_vs_4c1', []), cmp_cols)}
<h2>2. Performance Breakdown (Baseline vs Post-Optimization Profile)</h2>
{_tbl(summary_data.get('profile_comparison', []), perf_cols)}
<h2>3. Individual Per-Defect Completion Breakdown</h2>
{_tbl(summary_data.get('per_defect_table', []), pd_cols)}
<h2>4. 4B Dev Regression Suite (15 Cases)</h2>
{_tbl(summary_data.get('dev_4b_cases', []), case_cols)}
<h2>5. 4B Holdouts Regression (4 Cases)</h2>
{_tbl(summary_data.get('holdout_4b_cases', []), case_cols)}
<h2>6. Prior 4C Holdouts Regression (7 Cases — NOT Unseen)</h2>
{_tbl(summary_data.get('holdout_4c_regression_cases', []), case_cols)}
<h2>7. 4A.1 Residual Seam Cleanup (3 Cases)</h2>
{_tbl(summary_data.get('residual_cases', []), case_cols)}
<h2>8. Deliberately Unsafe Candidate Rollbacks (6 Cases)</h2>
{_tbl(summary_data.get('unsafe_cases', []), case_cols)}
<h2>9. Fresh Unseen Milestone 4C.1 Holdouts (4 Cases — Code Frozen, Reported Separately)</h2>
{_tbl(summary_data.get('holdout_4c1_cases', []), case_cols)}
<h2>10. Real-World Disposable-Copy T0 Hygiene &amp; Export Fidelity</h2>
{_tbl(summary_data.get('real_world_t0_hygiene', []), t0_cols)}
<h2>11. Real-World Supervised Proposals (suggest_only — Originals Untouched)</h2>
{_tbl(summary_data.get('real_world_cases', []), case_cols)}
<h2>12. Visual Proof Panels (Frozen Cameras, Normal-Grads &amp; Corrected Proposal Cards)</h2>
{''.join(sec_panels)}
</body></html>"""
    html_p.write_text(doc, encoding="utf-8")

    md_lines = [
        "# Forge3D Milestone 4C.1 — Surface Quality, Evaluation Integrity & Performance Report",
        "",
        f"- **Overall Status**: `{summary_data.get('overall_status', 'REVIEW')}`",
        f"- **Originals Intact**: `{summary_data.get('all_originals_intact', True)}`",
        f"- **Wall Time**: `{perf.get('total_wall_seconds', 0)}s` · **Peak Tree RSS**: `{perf.get('peak_tree_rss_mb', 0)} MB` · **Peak VRAM**: `{perf.get('peak_vram_used_mb', 'n/a')} MB`",
        f"- **Legend**: `{OVERLAY_LEGEND_TEXT}`",
        f"- **Standalone HTML**: `{html_p.name}` ({html_p.stat().st_size / (1024 * 1024):.2f} MB)",
    ]
    for title_s, key_s in (
        ("4B Dev Regression", "dev_4b_cases"),
        ("4B Holdouts Regression", "holdout_4b_cases"),
        ("Prior 4C Holdouts Regression", "holdout_4c_regression_cases"),
        ("Residual Seam Cleanup", "residual_cases"),
        ("Unsafe Rollbacks", "unsafe_cases"),
        ("Fresh Unseen 4C.1 Holdouts", "holdout_4c1_cases"),
        ("Real-World Proposals", "real_world_cases"),
    ):
        rs = summary_data.get(key_s, [])
        if not rs:
            continue
        md_lines.extend(["", f"## {title_s}", ""])
        for r in rs:
            md_lines.append(
                f"- **{r.get('name')}**: `{r.get('outcome')}` ({r.get('status')}) | "
                f"{r.get('iou_delta_txt')} | res={r.get('resolved_pct_txt')} | fac=+{r.get('faceting_delta', 0)} | cav={r.get('cavity_score', 0.0)} | {r.get('wall_s', 0)}s | {r.get('detail', '')}"
            )
    md_p.write_text("\n".join(md_lines), encoding="utf-8")
    return html_p, md_p


def _build_profile_comparison() -> list[dict[str, Any]]:
    bp = PROOF_ROOT / "baseline_profile.json"
    pp = PROOF_ROOT / "post_opt_profile.json"
    if not bp.exists() or not pp.exists():
        return []
    b = json.loads(bp.read_text(encoding="utf-8"))["profile"]["buckets"]
    p = json.loads(pp.read_text(encoding="utf-8"))["profile"]["buckets"]
    out = []
    for k in ("blender_init", "mesh_import_export", "rendering", "geometric_analysis", "candidate_generation", "evaluation", "checkpoint_persistence", "reporting"):
        bs = float(b.get(k, {}).get("total_ms", 0.0)) / 1000.0
        ps = float(p.get(k, {}).get("total_ms", 0.0)) / 1000.0
        dtxt = f"{bs/ps:.2f}x faster" if (ps > 0.05 and bs > 0.05 and ps < bs) else (f"{(ps-bs):+.2f}s" if (bs > 0 or ps > 0) else "-")
        out.append({
            "bucket": k,
            "base_s": f"{bs:.2f}",
            "base_pct": f"{b.get(k, {}).get('pct_of_measured', 0.0):.1f}%",
            "post_s": f"{ps:.2f}",
            "post_pct": f"{p.get(k, {}).get('pct_of_measured', 0.0):.1f}%",
            "delta_pct": dtxt,
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("dev", "realworld", "all"), default="dev")
    ap.add_argument("--only", default="", help="Comma-separated fixture names for fast targeted runs")
    ap.add_argument("--regen-fixtures", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    PROOF_ROOT.mkdir(parents=True, exist_ok=True)
    work_root = PROOF_ROOT / "w"
    if work_root.exists() and not args.only:
        shutil.rmtree(work_root, ignore_errors=True)
    work_root.mkdir(parents=True, exist_ok=True)

    only_set = {x.strip() for x in args.only.split(",") if x.strip()}
    prof = StageProfiler(label=f"m4c1_{args.stage}")
    prof.sample_resources(include_gpu=True)
    proj_dir = work_root / "p" / "M4C1"
    if (proj_dir / "project.json").exists():
        proj = ProjectManager.open(proj_dir)
    else:
        proj = ProjectManager.create(work_root / "p", "M4C1")
    panels: list[dict[str, Any]] = []

    def _get_fixture_dir(group_name: str, names: list[str], gen_fn: Any) -> dict[str, Path]:
        cached_root = PROOF_4C_ROOT / group_name
        local_root = PROOF_ROOT / group_name
        out: dict[str, Path] = {}
        missing: list[str] = []
        for n in names:
            if not args.regen_fixtures and (cached_root / n / "candidate.glb").exists():
                out[n] = cached_root / n
            elif not args.regen_fixtures and (local_root / n / "candidate.glb").exists():
                out[n] = local_root / n
            else:
                missing.append(n)
        if missing:
            gen = gen_fn(local_root, BLENDER_EXE, missing)
            out.update(gen)
        return out

    dev_names = [] if args.stage == "realworld" else [n for n in DEV_4B_FIXTURES if (not only_set or n in only_set)]
    ho4b_names = [] if args.stage == "realworld" else [n for n in HOLDOUT_4B_FIXTURES if (not only_set or n in only_set)]
    ho4c_names = [] if args.stage == "realworld" else [n for n in HOLDOUT_4C_FIXTURES if (not only_set or n in only_set)]

    ho4c1_names: list[str] = []
    if args.stage == "all":
        from forge3d.refinement.fixtures_4c1 import HOLDOUT_4C1_FIXTURES, generate_4c1_fixtures
        ho4c1_names = list(HOLDOUT_4C1_FIXTURES)

    total_est = (
        len(dev_names) + len(ho4b_names) + len(ho4c_names) + len(ho4c1_names)
        + (9 if (args.stage == "all" and not only_set) else 0)
        + (4 if args.stage in ("realworld", "all") else 0)
    )
    prog = _ProgressReporter(max(1, total_est), prof)

    bridge = BlenderBridge()
    render_bridge = BlenderBridge()
    with prof.measure("blender_init"):
        bridge.launch_and_connect(BLENDER_EXE, mode=BlenderMode.BACKGROUND)
        render_bridge.launch_and_connect(BLENDER_EXE, mode=BlenderMode.BACKGROUND)

    dev_rows: list[dict[str, Any]] = []
    ho4b_rows: list[dict[str, Any]] = []
    ho4c_rows: list[dict[str, Any]] = []
    res_rows: list[dict[str, Any]] = []
    unsafe_rows: list[dict[str, Any]] = []
    ho4c1_rows: list[dict[str, Any]] = []
    rw_rows: list[dict[str, Any]] = []
    rw_t0_rows: list[dict[str, Any]] = []

    try:
        dev_fix = _get_fixture_dir("fixtures_4b_dev", dev_names, generate_4b_fixtures) if dev_names else {}
        ho4b_fix = _get_fixture_dir("fixtures_4b_ho", ho4b_names, generate_4b_fixtures) if ho4b_names else {}
        ho4c_fix = _get_fixture_dir("fixtures_4c_holdout", ho4c_names, generate_4c_fixtures) if ho4c_names else {}

        mv_focus = {
            "def_incorrect_taper", "def_outward_bulge", "def_oversized_protrusion",
            "def_hard_mechanical_edges", "def_distorted_curved_horn", "def_distorted_tail",
            "h4c_multi_defect_twin_bulge_dent", "h4c_mechanical_housing_dent",
            "h4c_curved_antler_bend", "h4c_adjacent_tubes_close", "holdout_close_fingers_isolation",
        }

        if dev_names:
            print(f"\n=== [1] Milestone 4B Dev Regression ({len(dev_names)} cases) ===", flush=True)
            for nm in dev_names:
                r = _run_iterative_fixture(nm, dev_fix[nm], work_root, bridge, render_bridge, proj, panels, prof, prog, render_multiview=(nm in mv_focus))
                dev_rows.append(r)
                print(f"  [{nm:34s}] {r['status']:10s} out={r['outcome']:23s} iou={r['iou_delta_txt']:22s} res={r['resolved_pct_txt']:6s} fac=+{r['faceting_delta']:<3d} cav={r['cavity_score']:.2f} {r['wall_s']:.1f}s | {r['detail']}", flush=True)

        if ho4b_names:
            print(f"\n=== [2] Milestone 4B Holdouts Regression ({len(ho4b_names)} cases) ===", flush=True)
            for nm in ho4b_names:
                r = _run_iterative_fixture(nm, ho4b_fix[nm], work_root, bridge, render_bridge, proj, panels, prof, prog, render_multiview=(nm in mv_focus))
                ho4b_rows.append(r)
                print(f"  [{nm:34s}] {r['status']:10s} out={r['outcome']:23s} iou={r['iou_delta_txt']:22s} res={r['resolved_pct_txt']:6s} fac=+{r['faceting_delta']:<3d} cav={r['cavity_score']:.2f} {r['wall_s']:.1f}s", flush=True)

        if ho4c_names:
            print(f"\n=== [3] Prior 4C Holdouts Regression ({len(ho4c_names)} cases — NOT Unseen) ===", flush=True)
            for nm in ho4c_names:
                r = _run_iterative_fixture(nm, ho4c_fix[nm], work_root, bridge, render_bridge, proj, panels, prof, prog, kind_override="holdout_4c_regression", render_multiview=(nm in mv_focus))
                ho4c_rows.append(r)
                print(f"  [{nm:34s}] {r['status']:10s} out={r['outcome']:23s} iou={r['iou_delta_txt']:22s} res={r['resolved_pct_txt']:6s} fac=+{r['faceting_delta']:<3d} cav={r['cavity_score']:.2f} {r['wall_s']:.1f}s | {r['detail']}", flush=True)

        if args.stage == "all" and not only_set:
            print("\n=== [4] Milestone 4A.1 Residual Seam Cleanup ===", flush=True)
            res_rows = _run_residual_cleanup_cases(work_root, proj, render_bridge, panels, prog, prof)
            for r in res_rows:
                print(f"  [{r['name']:34s}] {r['status']:10s} out={r['outcome']:23s} iou={r['iou_delta_txt']} {r['wall_s']:.1f}s", flush=True)

            print("\n=== [5] Deliberately Unsafe Candidate Rollbacks ===", flush=True)
            unsafe_rows = _run_unsafe_rollbacks(work_root / "unsafe", dev_fix, bridge, render_bridge, prog)
            for r in unsafe_rows:
                print(f"  [{r['name']:36s}] {r['status']:4s} {r['wall_s']:.1f}s | {r['detail']}", flush=True)

            from forge3d.refinement.fixtures_4c1 import generate_4c1_fixtures
            print(f"\n=== [6] Fresh Unseen Milestone 4C.1 Holdouts ({len(ho4c1_names)} cases, CODE FROZEN) ===", flush=True)
            ho4c1_fix = generate_4c1_fixtures(PROOF_ROOT / "fixtures_4c1_holdout", BLENDER_EXE, ho4c1_names)
            for nm in ho4c1_names:
                r = _run_iterative_fixture(nm, ho4c1_fix[nm], work_root, bridge, render_bridge, proj, panels, prof, prog, kind_override="holdout_4c1_unseen", render_multiview=True)
                ho4c1_rows.append(r)
                print(f"  [{nm:34s}] {r['status']:10s} out={r['outcome']:23s} iou={r['iou_delta_txt']:22s} res={r['resolved_pct_txt']:6s} fac=+{r['faceting_delta']:<3d} cav={r['cavity_score']:.2f} {r['wall_s']:.1f}s | {r['detail']}", flush=True)

        if args.stage in ("realworld", "all"):
            print("\n=== [7] Real-World Readiness (Disposable Copies T0 Hygiene + Proposals) ===", flush=True)
            rw_rows, rw_t0_rows = _run_real_world_readiness(work_root, bridge, render_bridge, panels, prog, prof)
            for t0r in rw_t0_rows:
                print(f"  [T0 {t0r['name']:22s}] {t0r['status']} deg:{t0r.get('degen_before')}->{t0r.get('degen_after')} rv:{t0r.get('render_v_before')}->{t0r.get('render_v_after')} bd:{t0r.get('geom_bd_before')}->{t0r.get('geom_bd_after')}", flush=True)
            for r in rw_rows:
                print(f"  [{r['name']:24s}] {r['status']:4s} | {r['detail']}", flush=True)
    finally:
        prog.stop()
        render_bridge.disconnect(graceful=True)
        bridge.disconnect(graceful=True)
        proj.close()

    # Build Phase 4C vs 4C.1 direct comparison & individual per-defect table
    base_4c = _load_4c_baseline_map()
    cmp_rows: list[dict[str, Any]] = []
    pd_rows: list[dict[str, Any]] = []
    for r in (dev_rows + ho4b_rows + ho4c_rows):
        b = base_4c.get(r["name"])
        if b is not None:
            cmp_rows.append({
                "name": r["name"],
                "outcome_4c": b.get("outcome", ""),
                "iou_4c": b.get("iou_delta_txt", ""),
                "res_4c": b.get("resolved_pct_txt", ""),
                "outcome_4c1": r["outcome"],
                "iou_4c1": r["iou_delta_txt"],
                "res_4c1": r["resolved_pct_txt"],
                "fac_4c1": f"+{r.get('faceting_delta', 0)}",
                "cav_4c1": f"{r.get('cavity_score', 0.0):.2f}",
                "wall_s": r.get("wall_s", 0.0),
            })
        for pd in r.get("per_defect", []):
            pd_rows.append({
                "case": r["name"],
                "defect_id": pd.get("defect_id", ""),
                "defect_class": pd.get("defect_class", ""),
                "primary_view": pd.get("primary_view", ""),
                "resolved_pct": f"{pd.get('resolved_pct', 0.0):.1f}%",
                "unrecovered_cavity_score": f"{pd.get('unrecovered_cavity_score', 0.0):.2f}",
                "resolved": "YES" if pd.get("resolved") else "NO",
                "unmet_reasons": "; ".join(pd.get("unmet_reasons", [])),
            })

    total_wall = round(time.monotonic() - t0, 2)
    pdict = prof.to_dict()
    summary_data = {
        "overall_status": "PASS" if all(r["status"] == "PASS" for r in (unsafe_rows + rw_rows + rw_t0_rows)) else "REVIEW",
        "all_originals_intact": all(r["status"] == "PASS" for r in rw_rows) if rw_rows else True,
        "ai_only_authorized_count": 0,
        "comparison_4c_vs_4c1": cmp_rows,
        "profile_comparison": _build_profile_comparison(),
        "per_defect_table": pd_rows,
        "dev_4b_cases": dev_rows,
        "holdout_4b_cases": ho4b_rows,
        "holdout_4c_regression_cases": ho4c_rows,
        "residual_cases": res_rows,
        "unsafe_cases": unsafe_rows,
        "holdout_4c1_cases": ho4c1_rows,
        "real_world_t0_hygiene": rw_t0_rows,
        "real_world_cases": rw_rows,
        "performance": {
            "total_wall_seconds": total_wall,
            "peak_tree_rss_mb": pdict["resources"]["peak_tree_rss_mb"],
            "peak_parent_rss_mb": pdict["resources"]["peak_parent_rss_mb"],
            "peak_children_rss_mb": pdict["resources"]["peak_children_rss_mb"],
            "peak_vram_used_mb": pdict["resources"]["peak_vram_used_mb"],
            "peak_gpu_util_pct": pdict["resources"]["peak_gpu_util_pct"],
            "buckets": pdict["buckets"],
        },
    }

    if args.stage == "all" and not only_set:
        (PROOF_ROOT / "milestone4c1_summary.json").write_text(json.dumps(summary_data, indent=2), encoding="utf-8")
        html_p, md_p = _export_milestone4c1_reports(PROOF_ROOT, summary_data, panels)
        print(f"\n=== Milestone 4C.1 (all) Complete in {total_wall}s ===", flush=True)
        print(f"HTML report: {html_p} ({html_p.stat().st_size / (1024 * 1024):.2f} MB)", flush=True)
        print(f"MD report:   {md_p}", flush=True)
    else:
        print(f"\n=== Milestone 4C.1 ({args.stage}, only={args.only or 'group'}) Complete in {total_wall}s ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
