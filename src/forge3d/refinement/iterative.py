"""Bounded multi-step iterative refinement loop for Milestone 4C.

After every accepted step:
  - Re-renders using identical frozen reference cameras.
  - Re-inspects remaining discrepancies from scratch (no stale indices/masks).
  - Rebuilds geodesic deformation masks & recalculates correction plans.
  - Evaluates against BOTH previous accepted state AND immutable original.
  - Preserves the best accepted checkpoint across all iterations.

Enforces adaptive step sizing, convergence detection, diminishing-returns stop,
oscillation detection, cumulative displacement limits, iteration limits, and wall budgets.
"""

from __future__ import annotations

import logging
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from forge3d.blender.bridge import BlenderBridge
from forge3d.core.database import ProjectDatabase
from forge3d.diagnostics.profiler import StageProfiler
from forge3d.inspection.comparison import compare_references_to_renders
from forge3d.inspection.geometry import geometry_result_to_findings, inspect_mesh_geometry
from forge3d.inspection.hybrid import fuse_hybrid_evidence
from forge3d.inspection.renderer import (
    CORE_ORTHO_VIEWS,
    InspectionRenderConfig,
    InspectionRenderResult,
    render_inspection_for_mesh,
)
from forge3d.inspection.schemas import GeometryInspectionResult, ReferenceComparisonSummary
from forge3d.refinement.candidates import generate_deformation_candidates
from forge3d.refinement.clustering import consolidate_findings_to_clusters
from forge3d.refinement.completion import (
    evaluate_repair_completion,
    measure_surface_quality_diagnostics,
    measure_view_target_discrepancy,
)
from forge3d.refinement.evaluator import compute_candidate_rank_score
from forge3d.refinement.sandbox import WorkingCopySandbox
from forge3d.refinement.schemas import (
    AcceptanceVerdict,
    CompletionEvaluation,
    DefectCluster,
    IterationRecord,
    IterativeRefinementConfig,
    OperationRiskTier,
    ProtectedRegionSpec,
    RepairOutcome,
    RepairProposal,
    SilhouetteCorrectionPlan,
)
from forge3d.refinement.silhouette_solver import (
    build_silhouette_correction_plan,
    build_tube_slice_correction_plan,
)
from forge3d.refinement.transaction import RepairTransaction, build_fixed_normalization

logger = logging.getLogger(__name__)


@dataclass
class IterativeDeformationResult:
    """Complete result from one bounded iterative refinement loop."""

    accepted_any: bool = False
    outcome: RepairOutcome = RepairOutcome.UNCHANGED
    stop_reason: str = ""
    iterations: list[IterationRecord] = field(default_factory=list)
    initial_iou: float = 0.0
    final_iou: float = 0.0
    final_mesh_path: Path | None = None
    best_cluster: DefectCluster | None = None
    best_plan: SilhouetteCorrectionPlan | None = None
    best_completion: CompletionEvaluation | None = None
    best_verdict: AcceptanceVerdict | None = None
    best_heatmap_samples: list[list[float]] = field(default_factory=list)
    all_candidate_logs: list[dict[str, Any]] = field(default_factory=list)
    decline_reason: str = ""
    total_wall_seconds: float = 0.0
    target_bboxes_by_view_orig: dict[str, list[float]] = field(default_factory=dict)


class IterativeDeformationRunner:
    """Executes bounded multi-step silhouette/tube deformation with frozen cameras."""

    def __init__(
        self,
        *,
        bridge: BlenderBridge,
        blender_executable: str,
        sandbox: WorkingCopySandbox,
        run_id: str,
        reference_paths: dict[str, Path],
        protected_regions: list[ProtectedRegionSpec] | None = None,
        db: ProjectDatabase | None = None,
        config: IterativeRefinementConfig | None = None,
        known_aligned_camera: bool = False,
        render_resolution: int = 512,
        max_candidates_per_iter: int = 3,
        render_bridge: BlenderBridge | None = None,
        profiler: StageProfiler | None = None,
        progress_cb: Any | None = None,
    ) -> None:
        self.bridge = bridge
        self.blender_executable = blender_executable
        self.sandbox = sandbox
        self.run_id = run_id
        self.reference_paths = reference_paths
        self.protected_regions = protected_regions or []
        self.db = db
        self.config = config or IterativeRefinementConfig()
        self.known_aligned_camera = known_aligned_camera
        self.render_resolution = render_resolution
        self.max_candidates_per_iter = max_candidates_per_iter
        self.render_bridge = render_bridge
        self.profiler = profiler
        self.progress_cb = progress_cb

    def _inspect_mesh(
        self,
        mesh_path: Path,
        tag: str,
        fixed_norm: dict[str, Any] | None,
    ) -> tuple[GeometryInspectionResult, ReferenceComparisonSummary, InspectionRenderResult, list[DefectCluster]]:
        ren_dir = self.sandbox.renders_dir / f"iter_{tag}"
        ov_dir = self.sandbox.run_dir / f"iter_ov_{tag}"
        rcfg = InspectionRenderConfig(
            views=list(CORE_ORTHO_VIEWS),
            passes=["clay", "silhouette", "depth", "normal"],
            resolution=self.render_resolution,
            camera_type="ORTHO",
            transparent_bg=True,
            fixed_normalization=fixed_norm,
        )
        rt0 = time.monotonic()
        ren = render_inspection_for_mesh(
            mesh_path,
            self.blender_executable,
            ren_dir,
            config=rcfg,
            render_bridge=self.render_bridge,
        )
        if self.profiler is not None:
            self.profiler.record("rendering", (time.monotonic() - rt0) * 1000.0)
        et0 = time.monotonic()
        comp = compare_references_to_renders(
            self.reference_paths,
            ren.files,
            ov_dir,
            known_aligned_camera=self.known_aligned_camera,
        )
        if self.profiler is not None:
            self.profiler.record("evaluation", (time.monotonic() - et0) * 1000.0)
        gt0 = time.monotonic()
        geo = inspect_mesh_geometry(mesh_path)
        if self.profiler is not None:
            self.profiler.record("geometric_analysis", (time.monotonic() - gt0) * 1000.0)
        hyb = fuse_hybrid_evidence(
            tier="quick_deterministic",
            geometry_findings=geometry_result_to_findings(geo),
            comparison=comp,
            render_result=ren,
            reference_paths=self.reference_paths,
            mesh_path=mesh_path,
        )
        clusters = consolidate_findings_to_clusters(hyb.findings, geometry=geo, comparison=comp)
        deform_cls = self._filter_deform_clusters(clusters)
        return geo, comp, ren, deform_cls

    @staticmethod
    def _filter_deform_clusters(clusters: list[DefectCluster]) -> list[DefectCluster]:
        deform_cls = [
            c
            for c in clusters
            if c.defect_class in ("excess_silhouette", "missing_silhouette", "duplicated_asymmetry", "unintentional_symmetry")
        ]
        deform_cls.sort(key=lambda c: (float(c.area_ratio), float(c.detector_confidence)), reverse=True)
        return deform_cls

    def _clusters_from_comp(
        self,
        geo: GeometryInspectionResult,
        comp: ReferenceComparisonSummary,
        ren: InspectionRenderResult,
        mesh_path: Path,
    ) -> list[DefectCluster]:
        hyb = fuse_hybrid_evidence(
            tier="quick_deterministic",
            geometry_findings=geometry_result_to_findings(geo),
            comparison=comp,
            render_result=ren,
            reference_paths=self.reference_paths,
            mesh_path=mesh_path,
        )
        clusters = consolidate_findings_to_clusters(hyb.findings, geometry=geo, comparison=comp)
        return self._filter_deform_clusters(clusters)

    def _build_best_plan(
        self,
        clusters: list[DefectCluster],
        mesh_path: Path,
        ren: InspectionRenderResult,
        comp: ReferenceComparisonSummary,
    ) -> tuple[list[tuple[DefectCluster, SilhouetteCorrectionPlan]], str]:
        """Return safe candidate plans ordered tube-first for multi-flank/curved limbs, or conflict reason."""
        safe_plans: list[tuple[DefectCluster, SilhouetteCorrectionPlan]] = []

        # Always check standard silhouette plans first, tracking any conflict reasons
        conflict_reasons: list[str] = []
        hard_opp_sign = False
        for cl in clusters[:3]:
            pl_std = build_silhouette_correction_plan(
                cluster=cl,
                mesh_path=mesh_path,
                render_result=ren,
                comparison=comp,
                protected_regions=self.protected_regions,
                known_aligned_camera=self.known_aligned_camera,
            )
            if pl_std.conflict_detected:
                if any("_opposite_sign" in r for r in pl_std.decline_reasons):
                    hard_opp_sign = True
                conflict_reasons.extend(pl_std.decline_reasons)
                continue
            if pl_std.safe:
                safe_plans.append((cl, pl_std))

        # Check tube-slice planner BEFORE aborting on opposite-sign (shifted curved limbs have
        # consistent front+back tube slices, while true conflicts return None from tube_slice!)
        tube_plan = build_tube_slice_correction_plan(
            clusters=clusters,
            mesh_path=mesh_path,
            render_result=ren,
            comparison=comp,
            protected_regions=self.protected_regions,
            known_aligned_camera=self.known_aligned_camera,
        )
        if tube_plan is not None and tube_plan.safe:
            t_cl = clusters[0]
            if tube_plan.defect_class:
                matched = next((c for c in clusters if c.defect_class == tube_plan.defect_class), clusters[0])
                t_cl = matched
            safe_plans.insert(0, (t_cl, tube_plan))
        elif hard_opp_sign or (conflict_reasons and not safe_plans):
            return [], "; ".join(conflict_reasons)

        if not safe_plans:
            if clusters:
                p0 = build_silhouette_correction_plan(
                    cluster=clusters[0],
                    mesh_path=mesh_path,
                    render_result=ren,
                    comparison=comp,
                    protected_regions=self.protected_regions,
                    known_aligned_camera=self.known_aligned_camera,
                )
                return [], "; ".join(p0.decline_reasons or ["no_safe_plan"])
            return [], "no_eligible_silhouette_clusters"
        return safe_plans, ""

    def run(
        self,
        *,
        case_name: str = "",
        initial_geo: GeometryInspectionResult | None = None,
        initial_comp: ReferenceComparisonSummary | None = None,
        initial_ren: InspectionRenderResult | None = None,
        initial_clusters: list[DefectCluster] | None = None,
        save_iter_previews: bool = True,
    ) -> IterativeDeformationResult:
        t0 = time.monotonic()
        res = IterativeDeformationResult()
        orig_glb = self.sandbox.original_mesh_path
        res.final_mesh_path = self.sandbox.accepted_glb_path

        if initial_geo is None or initial_comp is None or initial_ren is None:
            orig_geo, orig_comp, orig_ren, cur_clusters = self._inspect_mesh(orig_glb, "000_init", None)
        else:
            orig_geo, orig_comp, orig_ren = initial_geo, initial_comp, initial_ren
            cur_clusters = list(initial_clusters or [])

        fixed_norm = build_fixed_normalization(orig_ren)
        orig_iou = float(orig_comp.mean_silhouette_iou or 0.0)
        res.initial_iou = orig_iou
        res.final_iou = orig_iou

        # Union of original defective view bboxes for overlay + independent per-defect tracking list
        orig_tboxes: dict[str, list[float]] = {}
        tracked_defects: list[dict[str, Any]] = []
        for idx_c, cl in enumerate(cur_clusters):
            c_bbs = {vw: list(bb) for vw, bb in (cl.bboxes_by_view or {}).items() if len(bb) == 4}
            if not c_bbs and cl.primary_view and cl.bbox_2d_norm and len(cl.bbox_2d_norm) == 4:
                c_bbs[cl.primary_view] = list(cl.bbox_2d_norm)
            tracked_defects.append({
                "defect_id": cl.cluster_id or f"def_{idx_c + 1}",
                "defect_class": cl.defect_class,
                "primary_view": cl.primary_view,
                "anatomical_side": cl.anatomical_side,
                "bboxes_by_view": c_bbs,
            })
            for vw, bb in c_bbs.items():
                if vw not in orig_tboxes:
                    orig_tboxes[vw] = list(bb)
                else:
                    ob = orig_tboxes[vw]
                    orig_tboxes[vw] = [min(ob[0], bb[0]), min(ob[1], bb[1]), max(ob[2], bb[2]), max(ob[3], bb[3])]
        res.target_bboxes_by_view_orig = orig_tboxes

        cur_geo, cur_comp, cur_ren = orig_geo, orig_comp, orig_ren
        step_scale = 1.0
        low_gain_streak = 0
        oscillation_cnt = 0
        prev_dir_vec: tuple[float, float, float] | None = None
        global_step_idx = 0
        best_overall_iou = orig_iou
        best_overall_glb: Path | None = None
        last_comp_ev: CompletionEvaluation | None = None

        for it in range(1, self.config.max_iterations + 1):
            elapsed = time.monotonic() - t0
            if elapsed >= self.config.max_wall_seconds:
                res.stop_reason = f"wall_budget_exhausted({elapsed:.1f}s)"
                break
            if self.progress_cb is not None:
                try:
                    self.progress_cb(it, self.config.max_iterations, "planning")
                except Exception:
                    pass
            if not cur_clusters:
                # Synthesize residual follow-up clusters strictly for UNRESOLVED individual tracked defects
                # (never merge two distinct defects into one box so fixing A can never hide unresolved B!).
                if (
                    res.accepted_any
                    and (last_comp_ev is None or not last_comp_ev.all_criteria_met)
                    and it <= self.config.max_iterations
                    and tracked_defects
                ):
                    from forge3d.refinement.schemas import EvidenceQuality, EvidenceTier, LocalizationAccuracyClass

                    unresolved_ids = {
                        dr.defect_id for dr in (last_comp_ev.per_defect_results if last_comp_ev else []) if not dr.resolved
                    }
                    synth_list: list[DefectCluster] = []
                    for td in tracked_defects:
                        if unresolved_ids and td["defect_id"] not in unresolved_ids:
                            continue
                        t_bbs = td.get("bboxes_by_view") or {}
                        best_vw = ""
                        best_ex = 0.0
                        best_mi = 0.0
                        best_tot = 0.0
                        for vr in cur_comp.views:
                            if vr.view not in t_bbs:
                                continue
                            dm_v = measure_view_target_discrepancy(vr, t_bbs[vr.view], pad_norm=0.035)
                            if dm_v["diff_px"] > best_tot:
                                best_tot = dm_v["diff_px"]
                                best_vw = vr.view
                                best_ex = dm_v["excess_px"]
                                best_mi = dm_v["missing_px"]
                        if best_vw and best_tot >= 16.0:
                            dcls_r = "excess_silhouette" if best_ex >= best_mi else "missing_silhouette"
                            synth_list.append(
                                DefectCluster(
                                    cluster_id=td["defect_id"],
                                    defect_class=dcls_r,
                                    primary_view=best_vw,
                                    corroborating_views=list(t_bbs.keys()),
                                    anatomical_side=td.get("anatomical_side", ""),
                                    bbox_2d_norm=list(t_bbs[best_vw]),
                                    bboxes_by_view={k: list(v) for k, v in t_bbs.items()},
                                    evidence_tier=EvidenceTier.TIER_1_VERIFIED,
                                    evidence_quality=EvidenceQuality.CV_CORROBORATED,
                                    localization_class=LocalizationAccuracyClass.CV_MASK_ANCHORED,
                                )
                            )
                    if synth_list:
                        cur_clusters = synth_list
                    else:
                        res.stop_reason = "converged_no_remaining_clusters"
                        break
                else:
                    res.stop_reason = "converged_no_remaining_clusters"
                    break

            plans, dec_rsn = self._build_best_plan(cur_clusters, self.sandbox.accepted_glb_path, cur_ren, cur_comp)
            if not plans:
                if it == 1:
                    res.decline_reason = dec_rsn
                    res.outcome = (
                        RepairOutcome.REQUIRES_HUMAN_REVIEW
                        if ("conflict" in dec_rsn or "perspective" in dec_rsn or "alignment" in dec_rsn)
                        else RepairOutcome.UNCHANGED
                    )
                res.stop_reason = dec_rsn or "no_safe_plan"
                break

            # Oscillation check (consecutive opposite primary displacement directions)
            primary_plan = plans[0][1]
            if primary_plan.direction_blender and len(primary_plan.direction_blender) == 3 and primary_plan.mode != "tube_slice_correct":
                dv = primary_plan.direction_blender
                if prev_dir_vec is not None:
                    dot = dv[0] * prev_dir_vec[0] + dv[1] * prev_dir_vec[1] + dv[2] * prev_dir_vec[2]
                    if dot < -0.7:
                        oscillation_cnt += 1
                        step_scale *= self.config.adaptive_step_decay
                        if oscillation_cnt >= self.config.oscillation_limit:
                            res.stop_reason = "oscillation_detected"
                            break

            # Save ONE shared pre-edit checkpoint for all candidates in this iteration (reused across dry runs!)
            shared_pre_ckpt = self.sandbox.checkpoints_dir / f"iter_{it:02d}_pre.blend"
            try:
                self.bridge.execute_tool("reset_scene", {}, timeout=30.0)
                self.bridge.execute_tool(
                    "import_model",
                    {"path": str(self.sandbox.accepted_glb_path), "merge_vertices": True, "import_shading": "NORMALS"},
                    timeout=60.0,
                )
                ckpt_t0 = time.monotonic()
                self.bridge.execute_tool("save_checkpoint", {"path": str(shared_pre_ckpt), "preview_glb_path": ""}, timeout=60.0)
                if self.profiler is not None:
                    self.profiler.record("checkpoint_persistence", (time.monotonic() - ckpt_t0) * 1000.0)
                self.sandbox.set_base_blend(shared_pre_ckpt)
            except Exception:
                shared_pre_ckpt = None  # type: ignore[assignment]

            # Try up to 2 safe plans (tube-slice first, then contour/radial fallback)
            iter_iou_bef = float(cur_comp.mean_silhouette_iou or 0.0)
            best_tx: RepairTransaction | None = None
            best_ver: AcceptanceVerdict | None = None
            best_lbl = "baseline_unchanged"
            best_score = 0.0
            best_cl: DefectCluster = plans[0][0]
            best_pl: SilhouetteCorrectionPlan = plans[0][1]
            cand_summaries: list[dict[str, Any]] = []
            all_txs: list[RepairTransaction] = []

            for cl_try, pl_try in plans[:2]:
                cg_t0 = time.monotonic()
                cands = generate_deformation_candidates(
                    pl_try,
                    max_candidates=self.max_candidates_per_iter,
                    max_displacement_norm=min(0.16, self.config.max_cumulative_displacement_norm),
                    step_scale=step_scale,
                )
                if self.profiler is not None:
                    self.profiler.record("candidate_generation", (time.monotonic() - cg_t0) * 1000.0)
                for clbl, cparams in cands:
                    global_step_idx += 1
                    if self.progress_cb is not None:
                        try:
                            self.progress_cb(it, self.config.max_iterations, f"{pl_try.mode}:{clbl}")
                        except Exception:
                            pass
                    prop = RepairProposal(
                        cluster_id=cl_try.cluster_id,
                        defect_class=cl_try.defect_class,
                        operation_name="deform_localized_region",
                        risk_tier=OperationRiskTier.T2,
                        params=cparams,
                        requires_reference_alignment=True,
                        target_bboxes_by_view=dict(cl_try.bboxes_by_view),
                    )
                    tx = RepairTransaction(
                        bridge=self.bridge,
                        blender_executable=self.blender_executable,
                        sandbox=self.sandbox,
                        run_id=self.run_id,
                        step_index=global_step_idx,
                        cluster=cl_try,
                        proposal=prop,
                        attempt_number=global_step_idx,
                        before_geo=cur_geo,
                        original_geo=orig_geo,
                        before_comp=cur_comp,
                        original_comp=orig_comp,
                        before_renders=cur_ren,
                        reference_paths=self.reference_paths,
                        protected_regions=self.protected_regions,
                        db=self.db,
                        render_resolution=self.render_resolution,
                        dry_run_no_commit=True,
                        preserve_candidate_glb=True,
                        allow_partial_repair_acceptance=True,
                        render_bridge=self.render_bridge,
                        shared_pre_ckpt=shared_pre_ckpt,
                        profiler=self.profiler,
                        known_aligned_camera=self.known_aligned_camera,
                    )
                    cstep, cver = tx.execute()
                    all_txs.append(tx)
                    rscore = compute_candidate_rank_score(cver) if cver is not None else None
                    iou_d = float((cver.deformation_metrics or {}).get("mean_iou_delta", 0.0)) if cver else 0.0
                    ldisp = float(cver.protected_eval.max_locked_displacement_norm) if cver else 0.0
                    c_sum = {
                        "case": case_name,
                        "iter": it,
                        "mode": pl_try.mode,
                        "candidate": clbl,
                        "passed": bool(cver and cver.accepted),
                        "score": rscore,
                        "iou_delta": round(iou_d, 5),
                        "locked_disp": round(ldisp, 6),
                        "note": (
                            "; ".join(cver.rejection_reasons[:2])
                            if (cver and not cver.accepted)
                            else (cver.outcome.value if cver else cstep.verdict)
                        ),
                    }
                    cand_summaries.append(c_sum)
                    res.all_candidate_logs.append(c_sum)
                    if rscore is not None and rscore > best_score:
                        best_score = rscore
                        best_tx = tx
                        best_ver = cver
                        best_lbl = clbl
                        best_cl = cl_try
                        best_pl = pl_try
                if best_tx is not None:
                    break

            if best_tx is None or best_ver is None or not best_tx.saved_candidate_glb_path:
                # Try adaptive smaller step once before stopping
                for otx in all_txs:
                    if otx.candidate_dir is not None:
                        self.sandbox.cleanup_candidate_dir(otx.candidate_dir)
                if step_scale > 0.45 and it < self.config.max_iterations:
                    step_scale *= self.config.adaptive_step_decay
                    res.iterations.append(
                        IterationRecord(
                            iteration_index=it,
                            mode=plans[0][1].mode,
                            winner_label="baseline_unchanged",
                            iou_before=round(iter_iou_bef, 5),
                            iou_after=round(iter_iou_bef, 5),
                            outcome=RepairOutcome.UNCHANGED,
                            accepted=False,
                            stop_reason=f"step_rejected_decaying_to_{step_scale:.2f}",
                            candidate_summary=cand_summaries,
                        )
                    )
                    continue
                res.iterations.append(
                    IterationRecord(
                        iteration_index=it,
                        mode=plans[0][1].mode,
                        winner_label="baseline_unchanged",
                        iou_before=round(iter_iou_bef, 5),
                        iou_after=round(iter_iou_bef, 5),
                        outcome=RepairOutcome.UNCHANGED,
                        accepted=False,
                        stop_reason="no_candidate_passed_mandatory_gates",
                        candidate_summary=cand_summaries,
                    )
                )
                res.stop_reason = "no_candidate_passed_mandatory_gates"
                break

            # Commit winning candidate atomically
            self.sandbox.promote_candidate_atomically(
                best_tx.saved_candidate_glb_path,
                best_tx.saved_candidate_blend_path,
                best_tx.step_index,
            )
            for otx in all_txs:
                if otx is not best_tx and otx.candidate_dir is not None:
                    self.sandbox.cleanup_candidate_dir(otx.candidate_dir)

            res.accepted_any = True
            if best_pl.direction_blender and len(best_pl.direction_blender) == 3:
                prev_dir_vec = tuple(float(x) for x in best_pl.direction_blender)

            # Reuse winning candidate's exact rendered/inspected state (ZERO duplicate Blender render!)
            if best_tx.after_geo is not None and best_tx.after_comp is not None and best_tx.after_renders is not None:
                cur_geo = best_tx.after_geo
                cur_comp = best_tx.after_comp
                cur_ren = best_tx.after_renders
                cur_clusters = self._clusters_from_comp(cur_geo, cur_comp, cur_ren, self.sandbox.accepted_glb_path)
            else:
                cur_geo, cur_comp, cur_ren, cur_clusters = self._inspect_mesh(
                    self.sandbox.accepted_glb_path, f"{it:03d}", fixed_norm
                )

            # Universal T1 tangential Taubin relaxation polish when ANY accepted deformation introduces faceting or curvature spikes
            if best_pl.mask_spec is not None:
                sq_chk = measure_surface_quality_diagnostics(
                    orig_glb,
                    self.sandbox.accepted_glb_path,
                    after_renders=cur_ren,
                    target_bboxes_by_view=orig_tboxes,
                )
                n_fac = int(sq_chk["new_faceting_edges"])
                n_curv = int(sq_chk["curvature_discontinuity_delta"])
                if n_fac > 4 or n_curv > 6:
                    try:
                        r_pre = self.sandbox.accepted_glb_path
                        self.bridge.execute_tool("reset_scene", {}, timeout=30.0)
                        self.bridge.execute_tool("import_model", {"path": str(r_pre), "merge_vertices": True, "import_shading": "NORMALS"}, timeout=60.0)
                        self.bridge.execute_tool(
                            "relax_and_smooth_region",
                            {"mask_spec": best_pl.mask_spec.model_dump(), "passes": 2, "smoothing_factor": 0.24},
                            timeout=60.0,
                        )
                        pol_glb = self.sandbox.run_dir / f"pol_{it:02d}.glb"
                        pol_bl = self.sandbox.run_dir / f"pol_{it:02d}.blend"
                        self.bridge.execute_tool("export_glb", {"path": str(pol_glb), "export_normals": bool(orig_geo.has_vertex_normals_attr)}, timeout=60.0)
                        self.bridge.execute_tool("export_blend", {"path": str(pol_bl)}, timeout=60.0)
                        if pol_glb.exists():
                            p_geo, p_comp, p_ren, p_cls = self._inspect_mesh(pol_glb, f"{it:03d}p", fixed_norm)
                            p_sq = measure_surface_quality_diagnostics(
                                orig_glb, pol_glb, after_renders=p_ren, target_bboxes_by_view=orig_tboxes
                            )
                            improved_q = (int(p_sq["new_faceting_edges"]) < n_fac) or (int(p_sq["curvature_discontinuity_delta"]) < n_curv)
                            if (
                                float(p_comp.mean_silhouette_iou or 0.0) >= float(cur_comp.mean_silhouette_iou or 0.0) - 0.002
                                and improved_q
                            ):
                                self.sandbox.promote_candidate_atomically(pol_glb, pol_bl if pol_bl.exists() else None, best_tx.step_index)
                                cur_geo, cur_comp, cur_ren, cur_clusters = p_geo, p_comp, p_ren, p_cls
                    except Exception as pol_exc:
                        logger.debug("Optional relaxation polish skipped: %s", pol_exc)
            iter_iou_aft = float(cur_comp.mean_silhouette_iou or iter_iou_bef)
            gain = iter_iou_aft - iter_iou_bef

            # Evaluate strict defect-resolution + surface-quality + per-defect completion against immutable ORIGINAL!
            comp_ev = evaluate_repair_completion(
                original_comp=orig_comp,
                after_comp=cur_comp,
                original_mesh_path=orig_glb,
                after_mesh_path=self.sandbox.accepted_glb_path,
                target_bboxes_by_view=orig_tboxes,
                corroborating_views=list(best_pl.corroborating_views or []),
                tracked_defects=tracked_defects,
                after_renders=cur_ren,
                protected_intact=best_ver.protected_eval.intact,
                mesh_integrity_ok=all(c.passed for c in best_ver.category_checks),
            )
            last_comp_ev = comp_ev

            preview_p = ""
            if save_iter_previews:
                fp = cur_ren.get_pass("front", "clay")
                if fp is not None and fp.exists():
                    prev_copy = self.sandbox.run_dir / f"iter_{it:02d}_front_clay.png"
                    shutil.copy2(fp, prev_copy)
                    preview_p = str(prev_copy)

            if iter_iou_aft > best_overall_iou:
                best_overall_iou = iter_iou_aft
                best_overall_glb = self.sandbox.run_dir / f"best_iter_{it:02d}.glb"
                shutil.copy2(self.sandbox.accepted_glb_path, best_overall_glb)
                res.final_iou = iter_iou_aft
                res.best_cluster = best_cl
                res.best_plan = best_pl
                res.best_completion = comp_ev
                res.best_verdict = best_ver
                res.best_heatmap_samples = list(best_tx.heatmap_samples)

            dm = best_ver.deformation_metrics or {}
            rec = IterationRecord(
                iteration_index=it,
                mode=best_pl.mode,
                winner_label=best_lbl,
                iou_before=round(iter_iou_bef, 5),
                iou_after=round(iter_iou_aft, 5),
                resolved_pct=comp_ev.resolved_target_discrepancy_pct,
                local_contour_err_norm=comp_ev.local_contour_err_after_norm,
                max_edge_stretch=float(dm.get("max_edge_stretch", 1.0)),
                min_edge_shrink=float(dm.get("min_edge_shrink", 1.0)),
                locked_disp_norm=float(best_ver.protected_eval.max_locked_displacement_norm),
                faceting_edges=comp_ev.new_unintended_faceting_edges,
                outcome=comp_ev.recommended_outcome,
                accepted=True,
                candidate_summary=cand_summaries,
                preview_render_path=preview_p,
            )
            res.iterations.append(rec)

            # Convergence check: all 8 strict completion criteria met!
            if comp_ev.all_criteria_met:
                rec.stop_reason = "converged_all_completion_criteria_met"
                res.stop_reason = rec.stop_reason
                res.outcome = RepairOutcome.FULLY_REPAIRED
                break

            # Diminishing returns detection
            if gain < self.config.diminishing_returns_delta_iou:
                low_gain_streak += 1
                step_scale *= self.config.adaptive_step_decay
                if low_gain_streak >= self.config.diminishing_returns_patience:
                    rec.stop_reason = f"diminishing_returns(gain={gain:+.4f})"
                    res.stop_reason = rec.stop_reason
                    break
            else:
                low_gain_streak = 0

        if res.accepted_any:
            if res.best_completion is not None:
                res.outcome = res.best_completion.recommended_outcome
            else:
                res.outcome = RepairOutcome.IMPROVED_BUT_INCOMPLETE
            if not res.stop_reason:
                res.stop_reason = f"max_iterations_reached({self.config.max_iterations})"
            res.final_mesh_path = self.sandbox.accepted_glb_path
        elif res.outcome == RepairOutcome.UNCHANGED and not res.stop_reason:
            res.stop_reason = "no_safe_improvement_found"

        res.total_wall_seconds = round(time.monotonic() - t0, 2)
        return res
