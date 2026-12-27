"""RefinementEngine orchestrating the full Milestone 4A deterministic-first transactional loop."""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

import psutil

from forge3d.blender.bridge import BlenderBridge
from forge3d.core.database import ProjectDatabase
from forge3d.core.models import BlenderMode, utc_now_iso
from forge3d.inspection.agent_interface import CorrectionAttemptTracker
from forge3d.inspection.comparison import compare_references_to_renders, comparison_to_findings
from forge3d.inspection.geometry import (
    GeometryCheckConfig,
    geometry_result_to_findings,
    inspect_mesh_geometry,
)
from forge3d.inspection.hybrid import fuse_hybrid_evidence
from forge3d.inspection.renderer import (
    CORE_ORTHO_VIEWS,
    InspectionRenderConfig,
    InspectionRenderResult,
    render_inspection_for_mesh,
)
from forge3d.inspection.schemas import (
    GeometryInspectionResult,
    InspectionFinding,
    ReferenceComparisonSummary,
)
from forge3d.refinement.authority import (
    OPERATION_RISK_TIERS,
    authorize_repair,
    check_reference_alignment_compatibility,
)
from forge3d.refinement.candidates import generate_deformation_candidates
from forge3d.refinement.clustering import consolidate_findings_to_clusters
from forge3d.refinement.cutter import build_boolean_cutter_candidates, build_safe_boolean_cutter
from forge3d.refinement.evaluator import compute_candidate_rank_score
from forge3d.refinement.sandbox import WorkingCopySandbox, compute_file_sha256
from forge3d.refinement.schemas import (
    ApprovalMode,
    CandidateEvaluationRecord,
    DefectCluster,
    EvidenceTier,
    OperationRiskTier,
    ProtectedRegionSpec,
    RefinementBudget,
    RefinementRunSummary,
    RefinementStepRecord,
    RepairOutcome,
    RepairProposal,
    TransactionState,
)
from forge3d.refinement.silhouette_solver import build_silhouette_correction_plan
from forge3d.refinement.transaction import (
    RepairTransaction,
    _geo_metrics_dict,
    _persist_step,
    build_fixed_normalization,
)

logger = logging.getLogger(__name__)


def _stop_status(cancel_event: threading.Event | None, emergency_event: threading.Event | None) -> str | None:
    """Milestone 4D stop semantics: emergency outranks cooperative cancel at any check point."""
    if cancel_event is not None and cancel_event.is_set():
        return "emergency_stopped" if emergency_event is not None and emergency_event.is_set() else "cancelled"
    return None


# Deterministic ordering: T0 hygiene -> T1 guarded cleanup -> T2 controlled boolean proof -> T2 silhouette deformation
_DEFECT_PRIORITY_ORDER: dict[str, int] = {
    "degenerate_triangles": 1,
    "duplicate_vertices": 2,
    "inconsistent_normals": 3,
    "boundary_holes": 4,
    "small_floaters": 5,
    "filled_opening": 6,
    "excess_silhouette": 7,
    "duplicated_asymmetry": 8,
    "unintentional_symmetry": 8,
    "missing_silhouette": 9,
    "contour_deviation": 9,
    "silhouette_protrusion": 9,
    "silhouette_dent": 9,
}


def _persist_run(db: ProjectDatabase | None, summary: RefinementRunSummary) -> None:
    summary.updated_at = utc_now_iso()
    if db is None:
        return
    db.upsert_refinement_run(
        {
            "id": summary.run_id,
            "project_name": summary.project_name,
            "original_mesh_path": summary.original_mesh_path,
            "original_sha256": summary.original_sha256,
            "final_mesh_path": summary.final_mesh_path,
            "final_sha256": summary.final_sha256,
            "approval_mode": summary.approval_mode.value,
            "status": summary.status,
            "total_steps": summary.total_steps,
            "accepted_steps": summary.accepted_steps,
            "rejected_steps": summary.rejected_steps,
            "rollback_count": summary.rollback_count,
            "recovery_count": summary.recovery_count,
            "wall_seconds": summary.wall_seconds,
            "peak_rss_mb": summary.peak_rss_mb,
            "sandbox_disk_mb": summary.sandbox_disk_mb,
            "summary_json": json.dumps(
                {
                    "outcome": summary.outcome.value,
                    "original_integrity_verified": summary.original_integrity_verified,
                    "declined_steps": summary.declined_steps,
                    "ai_only_authorized_count": summary.ai_only_authorized_count,
                    "initial_metrics": summary.initial_metrics,
                    "final_metrics": summary.final_metrics,
                    "notes": summary.notes,
                }
            ),
            "created_at": summary.created_at,
            "updated_at": summary.updated_at,
        }
    )


def _propose_repair_for_cluster(
    cluster: DefectCluster,
    mesh_path: Path,
    render_result: InspectionRenderResult | None,
    comparison: ReferenceComparisonSummary | None,
    protected_regions: list[ProtectedRegionSpec],
    geometry: GeometryInspectionResult,
) -> RepairProposal | None:
    dcls = cluster.defect_class
    prot_boxes = [p.bounds_3d_blender for p in protected_regions]
    target_boxes = {k: list(v) for k, v in cluster.bboxes_by_view.items()}
    if not target_boxes and cluster.primary_view and cluster.bbox_2d_norm:
        target_boxes[cluster.primary_view] = list(cluster.bbox_2d_norm)

    if dcls == "degenerate_triangles":
        return RepairProposal(
            cluster_id=cluster.cluster_id,
            defect_class=dcls,
            operation_name="clean_degenerate_geometry",
            risk_tier=OPERATION_RISK_TIERS["clean_degenerate_geometry"],
            params={"area_eps": 1e-10, "edge_eps": 1e-7, "max_face_drop_ratio": 0.01},
            rationale=f"Dissolve {geometry.degenerate_triangle_count} measured degenerate triangle(s).",
            target_bboxes_by_view=target_boxes,
        )

    if dcls == "duplicate_vertices":
        return RepairProposal(
            cluster_id=cluster.cluster_id,
            defect_class=dcls,
            operation_name="remove_doubles_safe",
            risk_tier=OPERATION_RISK_TIERS["remove_doubles_safe"],
            params={
                "distance": 0.0,
                "preserve_uv_seams": True,
                "preserve_sharp_edges": True,
                "preserve_material_boundaries": True,
                "preserve_separate_closed_components": True,
            },
            rationale=f"Safely weld {geometry.duplicate_vertex_count} near-duplicate vertex position(s).",
            target_bboxes_by_view=target_boxes,
        )

    if dcls == "inconsistent_normals":
        return RepairProposal(
            cluster_id=cluster.cluster_id,
            defect_class=dcls,
            operation_name="recalculate_normals",
            risk_tier=OPERATION_RISK_TIERS["recalculate_normals"],
            params={"skip_open_thin_shells": True},
            rationale=f"Recalculate outward winding across {geometry.inconsistent_normal_edge_count} inconsistent edge(s).",
            target_bboxes_by_view=target_boxes,
        )

    if dcls == "boundary_holes":
        return RepairProposal(
            cluster_id=cluster.cluster_id,
            defect_class=dcls,
            operation_name="fill_small_holes",
            risk_tier=OPERATION_RISK_TIERS["fill_small_holes"],
            params={
                "max_sides": 16,
                "max_hole_area_ratio": 0.02,
                "require_predominantly_closed": True,
                "max_boundary_edge_ratio": 0.15,
                "protected_bounds_blender": prot_boxes,
            },
            rationale=f"Fill {geometry.boundary_loop_count} small unintended boundary loop(s) on closed mesh.",
            target_bboxes_by_view=target_boxes,
        )

    if dcls == "small_floaters":
        return RepairProposal(
            cluster_id=cluster.cluster_id,
            defect_class=dcls,
            operation_name="remove_small_floaters_guarded",
            risk_tier=OPERATION_RISK_TIERS["remove_small_floaters_guarded"],
            params={
                "max_face_ratio": 0.005,
                "max_span_ratio": 0.08,
                "max_area_ratio": 0.005,
                "preserve_symmetric_pairs": True,
                "protected_bounds_blender": prot_boxes,
            },
            rationale=f"Remove tiny stray floating speck(s) while protecting symmetric/intentional parts.",
            target_bboxes_by_view=target_boxes,
        )

    if dcls in ("filled_opening", "excess_silhouette", "duplicated_asymmetry", "unintentional_symmetry"):
        cutter = build_safe_boolean_cutter(
            cluster=cluster,
            mesh_path=mesh_path,
            render_result=render_result,
            comparison=comparison,
            protected_regions=protected_regions,
        )
        params: dict[str, Any] = {
            "cutter_kind": cutter.cutter_kind,
            "solver": cutter.solver,
            "protected_bounds_blender": prot_boxes,
            "clean_local_degenerates": True,
        }
        if cutter.safe:
            params["polygon_3d_blender"] = cutter.polygon_3d_blender
            params["extrude_vector_blender"] = cutter.extrude_vector_blender
        return RepairProposal(
            cluster_id=cluster.cluster_id,
            defect_class=dcls,
            operation_name="boolean_carve_region",
            risk_tier=OPERATION_RISK_TIERS["boolean_carve_region"],
            params=params,
            rationale=(
                f"Shape-aware contour prism boolean carve for verified {dcls} ({cluster.primary_view})."
                if cutter.safe
                else f"Declined unsafe boolean carve for {dcls}: {'; '.join(cutter.decline_reasons)}"
            ),
            requires_reference_alignment=True,
            cutter_spec=cutter,
            target_bboxes_by_view=target_boxes,
        )

    if dcls == "contour_deviation":
        return RepairProposal(
            cluster_id=cluster.cluster_id,
            defect_class=dcls,
            operation_name="deform_localized_region",
            risk_tier=OPERATION_RISK_TIERS["deform_localized_region"],
            params={
                "mode": "contour_pull",
                "paired_contour_shift": True,
                "protected_bounds_blender": prot_boxes,
            },
            rationale=(
                f"Positional/curvature shift detected in {cluster.primary_view or 'view'} "
                "(paired Red=Missing + Blue=Excess edges). Proposes localized bend/deformation "
                "toward reference — NOT trimming or boolean carving. Requires explicit human approval."
            ),
            requires_reference_alignment=True,
            target_bboxes_by_view=target_boxes,
        )

    return None


def _propose_repairs_for_cluster(
    cluster: DefectCluster,
    mesh_path: Path,
    render_result: InspectionRenderResult | None,
    comparison: ReferenceComparisonSummary | None,
    protected_regions: list[ProtectedRegionSpec],
    geometry: GeometryInspectionResult,
) -> list[RepairProposal]:
    """Build ordered repair proposal candidate(s) for a cluster (tight-fit first for booleans)."""
    dcls = cluster.defect_class
    prot_boxes = [p.bounds_3d_blender for p in protected_regions]
    target_boxes = {k: list(v) for k, v in cluster.bboxes_by_view.items()}
    if not target_boxes and cluster.primary_view and cluster.bbox_2d_norm:
        target_boxes[cluster.primary_view] = list(cluster.bbox_2d_norm)

    if dcls in ("filled_opening", "excess_silhouette", "duplicated_asymmetry", "unintentional_symmetry"):
        cutters = build_boolean_cutter_candidates(
            cluster=cluster,
            mesh_path=mesh_path,
            render_result=render_result,
            comparison=comparison,
            protected_regions=protected_regions,
        )
        proposals: list[RepairProposal] = []
        for idx, cutter in enumerate(cutters):
            params: dict[str, Any] = {
                "cutter_kind": cutter.cutter_kind,
                "solver": cutter.solver,
                "protected_bounds_blender": prot_boxes,
                "clean_local_degenerates": True,
            }
            if cutter.safe:
                params["polygon_3d_blender"] = cutter.polygon_3d_blender
                params["extrude_vector_blender"] = cutter.extrude_vector_blender
            tag = "tight" if idx == 0 else f"fallback_{idx}"
            proposals.append(
                RepairProposal(
                    cluster_id=cluster.cluster_id,
                    defect_class=dcls,
                    operation_name="boolean_carve_region",
                    risk_tier=OPERATION_RISK_TIERS["boolean_carve_region"],
                    params=params,
                    rationale=(
                        f"Shape-aware contour prism boolean carve ({tag}) for verified {dcls} ({cluster.primary_view})."
                        if cutter.safe
                        else f"Declined unsafe boolean carve ({tag}) for {dcls}: {'; '.join(cutter.decline_reasons)}"
                    ),
                    requires_reference_alignment=True,
                    cutter_spec=cutter,
                    target_bboxes_by_view=target_boxes,
                )
            )
        return proposals

    if dcls in ("missing_silhouette", "contour_deviation", "silhouette_protrusion", "silhouette_dent"):
        plan = build_silhouette_correction_plan(
            cluster=cluster,
            mesh_path=mesh_path,
            render_result=render_result,
            comparison=comparison,
            protected_regions=protected_regions,
        )
        if not plan.safe:
            return [
                RepairProposal(
                    cluster_id=cluster.cluster_id,
                    defect_class=dcls,
                    operation_name="deform_localized_region",
                    risk_tier=OPERATION_RISK_TIERS["deform_localized_region"],
                    params={"decline_reasons": plan.decline_reasons, "conflict_detected": plan.conflict_detected},
                    rationale=f"Declined unsafe deformation for {dcls}: {'; '.join(plan.decline_reasons)}",
                    requires_reference_alignment=True,
                    target_bboxes_by_view=target_boxes,
                )
            ]
        cands = generate_deformation_candidates(plan)
        proposals = []
        for label, params in cands:
            proposals.append(
                RepairProposal(
                    cluster_id=cluster.cluster_id,
                    defect_class=dcls,
                    operation_name="deform_localized_region",
                    risk_tier=OPERATION_RISK_TIERS["deform_localized_region"],
                    params=params,
                    rationale=f"Multi-view geodesic deformation ({label}) for verified {dcls} ({cluster.primary_view}).",
                    requires_reference_alignment=True,
                    target_bboxes_by_view=target_boxes,
                )
            )
        return proposals

    single = _propose_repair_for_cluster(cluster, mesh_path, render_result, comparison, protected_regions, geometry)
    return [single] if single is not None else []


def _compute_run_outcome(summary: RefinementRunSummary) -> RepairOutcome:
    """Derive honest run-level RepairOutcome without letting partial repairs masquerade as complete."""
    latest_by_cluster: dict[str, RefinementStepRecord] = {}
    for s in summary.steps:
        if s.verdict == "accepted":
            base_cid = s.cluster_id[:-5] if s.cluster_id.endswith("_stub") else s.cluster_id
            latest_by_cluster[base_cid] = s
    if latest_by_cluster:
        if any(s.outcome == RepairOutcome.IMPROVED_BUT_INCOMPLETE for s in latest_by_cluster.values()):
            return RepairOutcome.IMPROVED_BUT_INCOMPLETE
        return RepairOutcome.FULLY_REPAIRED
    if summary.rollback_count > 0:
        return RepairOutcome.ROLLED_BACK
    if summary.rejected_steps > 0:
        return RepairOutcome.REJECTED
    if summary.declined_steps > 0:
        return RepairOutcome.REQUIRES_HUMAN_REVIEW
    return RepairOutcome.UNCHANGED


class RefinementEngine:
    """Executes the Milestone 4A deterministic-first, reversible transactional refinement loop."""

    def __init__(
        self,
        *,
        blender_executable: str,
        bridge: BlenderBridge | None = None,
        db: ProjectDatabase | None = None,
        budget: RefinementBudget | None = None,
        approval_mode: ApprovalMode = ApprovalMode.SUGGEST_ONLY,
        is_isolated_validation_fixture: bool = False,
        known_aligned_camera: bool = False,
        render_resolution: int = 512,
        enable_deformation: bool = False,
        enable_residual_stub_cleanup: bool = True,
        geo_config: GeometryCheckConfig | None = None,
    ) -> None:
        self.blender_executable = blender_executable
        self._external_bridge = bridge
        self.db = db
        self.budget = budget or RefinementBudget()
        self.approval_mode = approval_mode
        self.is_isolated_validation_fixture = is_isolated_validation_fixture
        self.known_aligned_camera = known_aligned_camera
        self.render_resolution = render_resolution
        self.enable_deformation = enable_deformation
        self.enable_residual_stub_cleanup = enable_residual_stub_cleanup
        self.geo_config = geo_config or GeometryCheckConfig()

    def _inspect_state(
        self,
        mesh_path: Path,
        reference_paths: dict[str, Path],
        render_cache_root: Path,
        overlay_dir: Path,
        extra_findings: list[InspectionFinding] | None = None,
        skip_render: bool = False,
        fixed_normalization: dict[str, Any] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> tuple[
        GeometryInspectionResult,
        ReferenceComparisonSummary | None,
        InspectionRenderResult | None,
        list[DefectCluster],
    ]:
        geo = inspect_mesh_geometry(mesh_path, config=self.geo_config, cancel_event=cancel_event)
        geo_findings = geometry_result_to_findings(geo)

        comp: ReferenceComparisonSummary | None = None
        ren: InspectionRenderResult | None = None
        cv_findings: list[InspectionFinding] = []
        if reference_paths and not skip_render:
            rcfg = InspectionRenderConfig(
                views=list(CORE_ORTHO_VIEWS),
                passes=["clay", "silhouette", "depth", "normal"],
                resolution=self.render_resolution,
                camera_type="ORTHO",
                transparent_bg=True,
                fixed_normalization=fixed_normalization,
            )
            ren = render_inspection_for_mesh(
                mesh_path,
                self.blender_executable,
                render_cache_root,
                config=rcfg,
                cancel_event=cancel_event,
            )
            comp = compare_references_to_renders(reference_paths, ren.files, overlay_dir)
            hyb = fuse_hybrid_evidence(
                tier="quick_deterministic",
                geometry_findings=geo_findings,
                comparison=comp,
                render_result=ren,
                reference_paths=reference_paths,
                mesh_path=mesh_path,
                vlm_findings=extra_findings or [],
                cancel_event=cancel_event,
            )
            all_findings = hyb.findings
        else:
            all_findings = list(geo_findings) + list(extra_findings or [])

        clusters = consolidate_findings_to_clusters(
            all_findings,
            geometry=geo,
            comparison=comp,
            mesh_version_id=geo.mesh_sha256[:12],
        )
        return geo, comp, ren, clusters

    def run(
        self,
        *,
        mesh_path: str | Path,
        work_root: str | Path,
        project_name: str = "",
        reference_paths: dict[str, Path] | None = None,
        protected_regions: list[ProtectedRegionSpec] | None = None,
        advisory_ai_findings: list[InspectionFinding] | None = None,
        immutable_dirs: list[Path] | None = None,
        cancel_event: threading.Event | None = None,
        pause_event: threading.Event | None = None,
        emergency_event: threading.Event | None = None,
        skip_renders_when_no_refs: bool = True,
        force_skip_renders: bool = False,
        human_approved_ops: set[str] | None = None,
        run_id: str | None = None,
    ) -> RefinementRunSummary:
        t0 = time.monotonic()
        orig_path = Path(mesh_path).resolve()
        refs = reference_paths or {}
        prot = protected_regions or []
        proc = psutil.Process()
        peak_rss = proc.memory_info().rss / (1024.0 * 1024.0)

        sandbox = WorkingCopySandbox(
            work_root=Path(work_root),
            run_id=run_id or f"rrun_{int(time.time() * 1000)}",
            original_mesh_path=orig_path,
            immutable_dirs=immutable_dirs,
        )
        summary = RefinementRunSummary(
            run_id=sandbox.run_id,
            project_name=project_name,
            original_mesh_path=str(orig_path),
            original_sha256=sandbox.original_sha256,
            final_mesh_path=str(sandbox.accepted_glb_path),
            final_sha256=sandbox.accepted_sha256,
            approval_mode=self.approval_mode,
            is_isolated_validation_fixture=self.is_isolated_validation_fixture,
            status="running",
        )
        _persist_run(self.db, summary)

        # Preserve any advisory AI observations verbatim (never auto-authorized)
        for af in advisory_ai_findings or []:
            summary.preserved_ai_observations.append(f"[{af.view_name or 'global'}] {af.description}")

        skip_render = force_skip_renders or (skip_renders_when_no_refs and not refs)
        bridge = self._external_bridge or BlenderBridge()
        owns_bridge = self._external_bridge is None
        tracker = CorrectionAttemptTracker(max_attempts_per_target=self.budget.max_attempts_per_cluster)
        stall_counters: dict[str, int] = {}
        attempted_done_keys: set[str] = set()

        try:
            orig_geo, orig_comp, orig_ren, clusters = self._inspect_state(
                sandbox.accepted_glb_path,
                refs,
                sandbox.renders_dir / "iter_000",
                sandbox.run_dir / "overlays_iter_000",
                extra_findings=advisory_ai_findings,
                skip_render=skip_render,
                cancel_event=cancel_event,
            )
            cur_geo = orig_geo
            cur_comp = orig_comp
            cur_ren = orig_ren
            baseline_fixed_norm = build_fixed_normalization(orig_ren)
            summary.initial_metrics = _geo_metrics_dict(orig_geo, orig_comp)
            summary.clusters = clusters

            # Suggest-Only mode: inspect, consolidate, classify, propose, authorize, DO NOT MODIFY!
            if self.approval_mode == ApprovalMode.SUGGEST_ONLY:
                for cls in sorted(clusters, key=lambda c: _DEFECT_PRIORITY_ORDER.get(c.defect_class, 99)):
                    prop = _propose_repair_for_cluster(cls, sandbox.accepted_glb_path, cur_ren, cur_comp, prot, cur_geo)
                    if prop is None:
                        continue
                    al_res = (
                        check_reference_alignment_compatibility(
                            cur_comp, cls.corroborating_views or ([cls.primary_view] if cls.primary_view else None),
                            known_aligned_camera=self.known_aligned_camera,
                        )
                        if prop.requires_reference_alignment
                        else None
                    )
                    dec = authorize_repair(
                        cls, prop, self.approval_mode, tracker, self.budget,
                        alignment_result=al_res,
                        is_isolated_validation_fixture=self.is_isolated_validation_fixture,
                    )
                    summary.proposals.append(prop)
                    summary.decisions.append(dec)
                    if dec.authorized and cls.evidence_tier == EvidenceTier.TIER_3_AI_OBSERVATION:
                        summary.ai_only_authorized_count += 1
                summary.status = "suggest_only_complete"
                summary.final_metrics = summary.initial_metrics
                summary.final_mesh_path = str(sandbox.accepted_glb_path)
                summary.final_sha256 = sandbox.accepted_sha256
                sandbox.update_journal(run_status="suggest_only_complete", active_tx_state="")
                return summary

            # Launch Blender only when we actually have an authorized operation to run
            step_idx = 0
            iter_idx = 0
            while step_idx < self.budget.max_steps_per_run:
                elapsed = time.monotonic() - t0
                if elapsed >= self.budget.max_wall_seconds:
                    summary.notes.append(f"Wall-time budget reached ({elapsed:.1f}s).")
                    break
                stop_status = _stop_status(cancel_event, emergency_event)
                if stop_status:
                    summary.status = stop_status
                    summary.notes.append(
                        "Emergency stop — Forge3D-owned Blender PIDs terminated." if stop_status == "emergency_stopped"
                        else "Cancelled by user."
                    )
                    break
                # Milestone 4D Pause: wait between steps only — never interrupts a running transaction.
                if pause_event is not None and pause_event.is_set():
                    summary.notes.append("Paused by user — waiting between steps.")
                    while pause_event is not None and pause_event.is_set() and not (cancel_event is not None and cancel_event.is_set()):
                        time.sleep(0.25)
                    if pause_event.is_set():
                        summary.notes.append("Cancelled during pause.")
                    else:
                        summary.notes.append("Resumed after pause.")
                    post_pause_stop = _stop_status(cancel_event, emergency_event)
                    if post_pause_stop:
                        summary.status = post_pause_stop
                        break

                # Prioritize actionable clusters deterministically; suppress redundant excess_silhouette overlapping a filled_opening
                opening_boxes = [
                    (c.primary_view, c.bbox_2d_norm)
                    for c in clusters
                    if c.defect_class == "filled_opening" and c.bbox_2d_norm is not None
                ]

                def _overlaps_opening(cl: DefectCluster) -> bool:
                    if cl.defect_class != "excess_silhouette" or cl.bbox_2d_norm is None:
                        return False
                    a = cl.bbox_2d_norm
                    for ov, b in opening_boxes:
                        if ov != cl.primary_view or b is None:
                            continue
                        ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
                        iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
                        inter = ix * iy
                        aa = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
                        ab = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
                        if inter / max(1e-6, aa + ab - inter) >= 0.50:
                            return True
                    return False

                candidates = sorted(
                    [c for c in clusters if c.defect_class in _DEFECT_PRIORITY_ORDER and not _overlaps_opening(c)],
                    key=lambda c: _DEFECT_PRIORITY_ORDER.get(c.defect_class, 99),
                )
                ran_any = False
                for cls in candidates:
                    inner_stop = _stop_status(cancel_event, emergency_event)
                    if inner_stop:
                        summary.status = inner_stop
                        break
                    # Key on defect_class + side + view so recomputed cluster IDs don't loop infinitely
                    stable_key = f"{cls.defect_class}:{cls.primary_view}:{cls.anatomical_side}"
                    if stable_key in attempted_done_keys:
                        continue

                    cand_props = _propose_repairs_for_cluster(
                        cls, sandbox.accepted_glb_path, cur_ren, cur_comp, prot, cur_geo
                    )
                    if not cand_props:
                        attempted_done_keys.add(stable_key)
                        continue
                    # Prefer first safe candidate when multiple boolean cutter margins exist
                    safe_props = [p for p in cand_props if (p.cutter_spec is None or p.cutter_spec.safe)]
                    prop_queue = safe_props if safe_props else [cand_props[0]]

                    al_res = (
                        check_reference_alignment_compatibility(
                            cur_comp,
                            cls.corroborating_views or ([cls.primary_view] if cls.primary_view else None),
                            known_aligned_camera=self.known_aligned_camera,
                        )
                        if prop_queue[0].requires_reference_alignment
                        else None
                    )
                    approved_flag = bool(human_approved_ops and prop_queue[0].operation_name in human_approved_ops)

                    # Milestone 4B bounded multi-candidate search for deformation proposals
                    if prop_queue and prop_queue[0].operation_name == "deform_localized_region":
                        if not self.enable_deformation or not prop_queue[0].params.get("mask_spec"):
                            # Decline cleanly (preserve finding for human review)
                            summary.proposals.append(prop_queue[0])
                            dec_skip = authorize_repair(
                                cls, prop_queue[0], self.approval_mode, tracker, self.budget,
                                steps_taken=step_idx, elapsed_seconds=time.monotonic() - t0,
                                sandbox_disk_mb=sandbox.disk_usage_mb(), alignment_result=al_res,
                                is_isolated_validation_fixture=self.is_isolated_validation_fixture,
                                human_approved_proposal=approved_flag,
                            )
                            summary.decisions.append(dec_skip)
                            step_idx += 1
                            blk = list(dec_skip.blocking_reasons)
                            for dr in prop_queue[0].params.get("decline_reasons") or []:
                                blk.append(f"deformation_declined:{dr}")
                            declined_rec = RefinementStepRecord(
                                run_id=summary.run_id, step_index=step_idx,
                                cluster_id=cls.cluster_id, defect_class=cls.defect_class,
                                evidence_tier=cls.evidence_tier.value,
                                evidence_quality=cls.evidence_quality.value,
                                localization_class=cls.localization_class.value,
                                operation_name="deform_localized_region",
                                risk_tier=OPERATION_RISK_TIERS["deform_localized_region"].value,
                                params=prop_queue[0].params,
                                tx_state=TransactionState.DECLINED, verdict="declined",
                                outcome=RepairOutcome.REQUIRES_HUMAN_REVIEW,
                                blocking_reasons=blk,
                                metrics_before=_geo_metrics_dict(cur_geo, cur_comp),
                            )
                            _persist_step(self.db, declined_rec)
                            summary.steps.append(declined_rec)
                            summary.declined_steps += 1
                            summary.total_steps = step_idx
                            attempted_done_keys.add(stable_key)
                            continue

                        dec0 = authorize_repair(
                            cls, prop_queue[0], self.approval_mode, tracker, self.budget,
                            steps_taken=step_idx, elapsed_seconds=time.monotonic() - t0,
                            sandbox_disk_mb=sandbox.disk_usage_mb(), alignment_result=al_res,
                            is_isolated_validation_fixture=self.is_isolated_validation_fixture,
                            human_approved_proposal=approved_flag,
                        )
                        summary.decisions.append(dec0)
                        summary.proposals.append(prop_queue[0])
                        if not dec0.authorized:
                            step_idx += 1
                            declined_rec = RefinementStepRecord(
                                run_id=summary.run_id, step_index=step_idx,
                                cluster_id=cls.cluster_id, defect_class=cls.defect_class,
                                evidence_tier=cls.evidence_tier.value,
                                evidence_quality=cls.evidence_quality.value,
                                localization_class=cls.localization_class.value,
                                operation_name="deform_localized_region",
                                risk_tier=OPERATION_RISK_TIERS["deform_localized_region"].value,
                                params=prop_queue[0].params,
                                tx_state=TransactionState.DECLINED, verdict="declined",
                                outcome=RepairOutcome.REQUIRES_HUMAN_REVIEW,
                                blocking_reasons=list(dec0.blocking_reasons),
                                metrics_before=_geo_metrics_dict(cur_geo, cur_comp),
                            )
                            _persist_step(self.db, declined_rec)
                            summary.steps.append(declined_rec)
                            summary.declined_steps += 1
                            summary.total_steps = step_idx
                            attempted_done_keys.add(stable_key)
                            continue

                        if not bridge.is_connected:
                            bridge.launch_and_connect(self.blender_executable, mode=BlenderMode.BACKGROUND)

                        cand_records: list[dict[str, Any]] = [
                            CandidateEvaluationRecord(
                                candidate_id="cand_0_baseline",
                                label="baseline_unchanged",
                                is_baseline=True,
                                passed_mandatory_gates=True,
                                outcome=RepairOutcome.UNCHANGED,
                                rank_score=0.0,
                                target_metric_before=float(cur_comp.mean_silhouette_iou or 0.0) if cur_comp else 0.0,
                                target_metric_after=float(cur_comp.mean_silhouette_iou or 0.0) if cur_comp else 0.0,
                                target_metric_delta=0.0,
                            ).model_dump()
                        ]
                        best_tx: RepairTransaction | None = None
                        best_score = 0.0
                        best_label = "baseline_unchanged"
                        cand_limit = max(1, min(len(prop_queue), self.budget.max_candidates_per_target))
                        all_txs: list[RepairTransaction] = []
                        for ci, cprop in enumerate(prop_queue[:cand_limit], start=1):
                            step_idx += 1
                            ctx = RepairTransaction(
                                bridge=bridge, blender_executable=self.blender_executable,
                                sandbox=sandbox, run_id=summary.run_id, step_index=step_idx,
                                cluster=cls, proposal=cprop, attempt_number=ci,
                                before_geo=cur_geo, original_geo=orig_geo,
                                before_comp=cur_comp, original_comp=orig_comp,
                                before_renders=cur_ren, reference_paths=refs,
                                protected_regions=prot, db=self.db,
                                operation_timeout_seconds=self.budget.operation_timeout_seconds,
                                render_resolution=self.render_resolution,
                                cancel_event=cancel_event,
                                skip_post_render=skip_render,
                                allow_partial_repair_acceptance=self.budget.allow_partial_repair_acceptance,
                                dry_run_no_commit=True,
                                preserve_candidate_glb=True,
                                geo_config=self.geo_config,
                            )
                            cstep, cver = ctx.execute()
                            all_txs.append(ctx)
                            rscore = compute_candidate_rank_score(cver) if cver is not None else None
                            clbl = str((cprop.params.get("mask_spec") or {}).get("target_group_name") or f"cand_{ci}")
                            crec = CandidateEvaluationRecord(
                                candidate_id=f"cand_{ci}",
                                label=clbl,
                                params={"displacement_scale_norm": cprop.params.get("displacement_scale_norm"), "falloff": (cprop.params.get("mask_spec") or {}).get("falloff_profile")},
                                passed_mandatory_gates=bool(cver and cver.accepted),
                                outcome=cver.outcome if cver else RepairOutcome.ROLLED_BACK,
                                rank_score=rscore,
                                target_metric_before=cver.target_metric_before if cver else 0.0,
                                target_metric_after=cver.target_metric_after if cver else 0.0,
                                target_metric_delta=cver.target_metric_delta if cver else 0.0,
                                max_locked_displacement_norm=cver.protected_eval.max_locked_displacement_norm if cver else 0.0,
                                worst_view_iou_delta=float((cver.deformation_metrics or {}).get("worst_view_iou_delta", 0.0)) if cver else 0.0,
                                rejection_reasons=list(cver.rejection_reasons) if cver else [cstep.rollback_reason],
                                eval_ms=cstep.eval_ms,
                                candidate_glb_path=str(ctx.saved_candidate_glb_path or ""),
                            )
                            cand_records.append(crec.model_dump())
                            if rscore is not None and rscore > best_score:
                                best_score = rscore
                                best_tx = ctx
                                best_label = clbl

                        # Commit winning candidate atomically OR keep unchanged baseline
                        if best_tx is not None and best_tx.saved_candidate_glb_path and best_tx.saved_candidate_glb_path.exists():
                            sandbox.promote_candidate_atomically(
                                best_tx.saved_candidate_glb_path,
                                best_tx.saved_candidate_blend_path,
                                best_tx.step_index,
                            )
                            best_tx.step.verdict = "accepted"
                            best_tx.step.tx_state = TransactionState.COMMITTED
                            best_tx.step.candidate_records = cand_records
                            best_tx.step.candidate_glb_path = str(sandbox.accepted_glb_path)
                            _persist_step(self.db, best_tx.step)
                            summary.steps.append(best_tx.step)
                            summary.accepted_steps += 1
                            summary.total_steps = step_idx
                            tracker.record_attempt(stable_key, succeeded=True)
                            accepted_this_cluster = True
                            iter_idx += 1
                            cur_geo, cur_comp, cur_ren, clusters = self._inspect_state(
                                sandbox.accepted_glb_path, refs,
                                sandbox.renders_dir / f"iter_{iter_idx:03d}",
                                sandbox.run_dir / f"overlays_iter_{iter_idx:03d}",
                                extra_findings=advisory_ai_findings, skip_render=skip_render,
                                fixed_normalization=baseline_fixed_norm, cancel_event=cancel_event,
                            )
                            summary.clusters = clusters
                            attempted_done_keys.add(stable_key)
                            sandbox.prune_work_artifacts(self.budget.max_checkpoints_retained)
                            ran_any = True
                            # Clean losing candidate dirs
                            for otx in all_txs:
                                if otx is not best_tx and otx.candidate_dir is not None:
                                    sandbox.cleanup_candidate_dir(otx.candidate_dir)
                            break
                        else:
                            # Keep unchanged baseline (never force an unsafe edit!)
                            if all_txs:
                                last_step = all_txs[-1].step
                                last_step.verdict = "rejected"
                                last_step.tx_state = TransactionState.ROLLED_BACK
                                last_step.candidate_records = cand_records
                                _persist_step(self.db, last_step)
                                summary.steps.append(last_step)
                                summary.rejected_steps += 1
                                summary.rollback_count += 1
                            summary.total_steps = step_idx
                            for otx in all_txs:
                                if otx.candidate_dir is not None:
                                    sandbox.cleanup_candidate_dir(otx.candidate_dir)
                            attempted_done_keys.add(stable_key)
                            continue

                    accepted_this_cluster = False
                    for prop_idx, prop in enumerate(prop_queue):
                        summary.proposals.append(prop)
                        dec = authorize_repair(
                            cls,
                            prop,
                            self.approval_mode,
                            tracker,
                            self.budget,
                            steps_taken=step_idx,
                            elapsed_seconds=time.monotonic() - t0,
                            sandbox_disk_mb=sandbox.disk_usage_mb(),
                            alignment_result=al_res,
                            is_isolated_validation_fixture=self.is_isolated_validation_fixture,
                            human_approved_proposal=approved_flag,
                        )
                        summary.decisions.append(dec)
                        if dec.authorized and cls.evidence_tier == EvidenceTier.TIER_3_AI_OBSERVATION:
                            summary.ai_only_authorized_count += 1

                        if not dec.authorized:
                            step_idx += 1
                            declined_rec = RefinementStepRecord(
                                run_id=summary.run_id,
                                step_index=step_idx,
                                cluster_id=cls.cluster_id,
                                defect_class=cls.defect_class,
                                evidence_tier=cls.evidence_tier.value,
                                evidence_quality=cls.evidence_quality.value,
                                localization_class=cls.localization_class.value,
                                operation_name=prop.operation_name,
                                risk_tier=prop.risk_tier.value,
                                params=prop.params,
                                tx_state=TransactionState.DECLINED,
                                verdict="declined",
                                outcome=RepairOutcome.REQUIRES_HUMAN_REVIEW,
                                blocking_reasons=list(dec.blocking_reasons),
                                metrics_before=_geo_metrics_dict(cur_geo, cur_comp),
                            )
                            _persist_step(self.db, declined_rec)
                            summary.steps.append(declined_rec)
                            summary.declined_steps += 1
                            summary.total_steps = step_idx
                            attempted_done_keys.add(stable_key)
                            break

                        if not bridge.is_connected:
                            bridge.launch_and_connect(self.blender_executable, mode=BlenderMode.BACKGROUND)

                        step_idx += 1
                        att_num = tracker.attempts.get(stable_key, 0) + 1
                        tx = RepairTransaction(
                            bridge=bridge,
                            blender_executable=self.blender_executable,
                            sandbox=sandbox,
                            run_id=summary.run_id,
                            step_index=step_idx,
                            cluster=cls,
                            proposal=prop,
                            attempt_number=att_num,
                            before_geo=cur_geo,
                            original_geo=orig_geo,
                            before_comp=cur_comp,
                            original_comp=orig_comp,
                            before_renders=cur_ren,
                            reference_paths=refs,
                            protected_regions=prot,
                            db=self.db,
                            operation_timeout_seconds=self.budget.operation_timeout_seconds,
                            render_resolution=self.render_resolution,
                            cancel_event=cancel_event,
                            skip_post_render=skip_render,
                            allow_partial_repair_acceptance=self.budget.allow_partial_repair_acceptance,
                            geo_config=self.geo_config,
                        )
                        step_rec, verdict = tx.execute()
                        summary.steps.append(step_rec)
                        summary.total_steps = step_idx
                        peak_rss = max(peak_rss, proc.memory_info().rss / (1024.0 * 1024.0))

                        if step_rec.verdict == "accepted":
                            summary.accepted_steps += 1
                            tracker.record_attempt(stable_key, succeeded=True)
                            accepted_this_cluster = True
                            if verdict is not None and abs(verdict.target_metric_delta) < self.budget.stall_epsilon:
                                stall_counters[stable_key] = stall_counters.get(stable_key, 0) + 1
                                if stall_counters[stable_key] >= self.budget.stall_consecutive_limit:
                                    attempted_done_keys.add(stable_key)
                            else:
                                stall_counters[stable_key] = 0

                            # Recompute localization & clusters from scratch after topology change
                            iter_idx += 1
                            cur_geo, cur_comp, cur_ren, clusters = self._inspect_state(
                                sandbox.accepted_glb_path,
                                refs,
                                sandbox.renders_dir / f"iter_{iter_idx:03d}",
                                sandbox.run_dir / f"overlays_iter_{iter_idx:03d}",
                                extra_findings=advisory_ai_findings,
                                skip_render=skip_render,
                                fixed_normalization=baseline_fixed_norm,
                                cancel_event=cancel_event,
                            )

                            # Guarded post-boolean embedded carved-stub cleanup (Milestone 4B residual cleanup)
                            if (
                                self.enable_residual_stub_cleanup
                                and prop.operation_name == "boolean_carve_region"
                                and verdict is not None
                                and verdict.residual_analysis is not None
                                and verdict.residual_analysis.embedded_carved_stubs
                                and step_idx < self.budget.max_steps_per_run
                                and self.is_isolated_validation_fixture
                            ):
                                stub_boxes = [
                                    s.bounds_3d_blender for s in verdict.residual_analysis.embedded_carved_stubs
                                ]
                                stub_cluster = cls.model_copy(
                                    update={
                                        "cluster_id": f"{cls.cluster_id}_stub",
                                        "defect_class": "embedded_carved_stub",
                                    }
                                )
                                stub_prop = RepairProposal(
                                    cluster_id=stub_cluster.cluster_id,
                                    defect_class=stub_cluster.defect_class,
                                    operation_name="blend_seam_and_cleanup_residual",
                                    risk_tier=OPERATION_RISK_TIERS["blend_seam_and_cleanup_residual"],
                                    params={
                                        "mode": "remove_embedded_carved_stub",
                                        "allowed_stub_bboxes_blender": stub_boxes,
                                        "protected_bounds_blender": [p.bounds_3d_blender for p in prot],
                                        "max_stub_area_ratio": 0.12,
                                    },
                                    rationale=f"Remove {len(stub_boxes)} unreferenced embedded carved boolean stub(s).",
                                    requires_reference_alignment=True,
                                    cutter_spec=prop.cutter_spec,
                                    target_bboxes_by_view=prop.target_bboxes_by_view,
                                )
                                sdec = authorize_repair(
                                    stub_cluster,
                                    stub_prop,
                                    self.approval_mode,
                                    tracker,
                                    self.budget,
                                    steps_taken=step_idx,
                                    elapsed_seconds=time.monotonic() - t0,
                                    sandbox_disk_mb=sandbox.disk_usage_mb(),
                                    alignment_result=al_res,
                                    is_isolated_validation_fixture=self.is_isolated_validation_fixture,
                                    human_approved_proposal=approved_flag,
                                )
                                summary.proposals.append(stub_prop)
                                summary.decisions.append(sdec)
                                if sdec.authorized:
                                    step_idx += 1
                                    stx = RepairTransaction(
                                        bridge=bridge,
                                        blender_executable=self.blender_executable,
                                        sandbox=sandbox,
                                        run_id=summary.run_id,
                                        step_index=step_idx,
                                        cluster=stub_cluster,
                                        proposal=stub_prop,
                                        attempt_number=1,
                                        before_geo=cur_geo,
                                        original_geo=orig_geo,
                                        before_comp=cur_comp,
                                        original_comp=orig_comp,
                                        before_renders=cur_ren,
                                        reference_paths=refs,
                                        protected_regions=prot,
                                        db=self.db,
                                        operation_timeout_seconds=self.budget.operation_timeout_seconds,
                                        render_resolution=self.render_resolution,
                                        cancel_event=cancel_event,
                                        extra_target_aabbs_blender=stub_boxes,
                                        skip_post_render=skip_render,
                                        allow_partial_repair_acceptance=self.budget.allow_partial_repair_acceptance,
                                        geo_config=self.geo_config,
                                    )
                                    sstep, sverdict = stx.execute()
                                    summary.steps.append(sstep)
                                    summary.total_steps = step_idx
                                    if sstep.verdict == "accepted":
                                        summary.accepted_steps += 1
                                        iter_idx += 1
                                        cur_geo, cur_comp, cur_ren, clusters = self._inspect_state(
                                            sandbox.accepted_glb_path,
                                            refs,
                                            sandbox.renders_dir / f"iter_{iter_idx:03d}",
                                            sandbox.run_dir / f"overlays_iter_{iter_idx:03d}",
                                            extra_findings=advisory_ai_findings,
                                            skip_render=skip_render,
                                            fixed_normalization=baseline_fixed_norm,
                                            cancel_event=cancel_event,
                                        )
                                    else:
                                        summary.rejected_steps += 1
                                        if sstep.tx_state == TransactionState.ROLLED_BACK:
                                            summary.rollback_count += 1

                            # Guarded post-boolean detached unreferenced fragment cleanup (only when explicitly detected!)
                            if (
                                prop.operation_name == "boolean_carve_region"
                                and verdict is not None
                                and verdict.residual_analysis is not None
                                and verdict.residual_analysis.detached_unreferenced_fragments
                                and step_idx < self.budget.max_steps_per_run
                                and self.is_isolated_validation_fixture
                            ):
                                allowed_boxes = [
                                    f.bounds_3d_blender for f in verdict.residual_analysis.detached_unreferenced_fragments
                                ]
                                frag_prop = RepairProposal(
                                    cluster_id=cls.cluster_id,
                                    defect_class=cls.defect_class,
                                    operation_name="clean_boolean_residual_fragments",
                                    risk_tier=OPERATION_RISK_TIERS["clean_boolean_residual_fragments"],
                                    params={
                                        "allowed_fragment_bboxes_blender": allowed_boxes,
                                        "protected_bounds_blender": [p.bounds_3d_blender for p in prot],
                                        "max_fragment_area_ratio": 0.08,
                                    },
                                    rationale=f"Remove {len(allowed_boxes)} detached unreferenced post-boolean fragment(s).",
                                    requires_reference_alignment=True,
                                    cutter_spec=prop.cutter_spec,
                                    target_bboxes_by_view=prop.target_bboxes_by_view,
                                )
                                fdec = authorize_repair(
                                    cls,
                                    frag_prop,
                                    self.approval_mode,
                                    tracker,
                                    self.budget,
                                    steps_taken=step_idx,
                                    elapsed_seconds=time.monotonic() - t0,
                                    sandbox_disk_mb=sandbox.disk_usage_mb(),
                                    alignment_result=al_res,
                                    is_isolated_validation_fixture=self.is_isolated_validation_fixture,
                                    human_approved_proposal=approved_flag,
                                )
                                summary.proposals.append(frag_prop)
                                summary.decisions.append(fdec)
                                if fdec.authorized:
                                    step_idx += 1
                                    ftx = RepairTransaction(
                                        bridge=bridge,
                                        blender_executable=self.blender_executable,
                                        sandbox=sandbox,
                                        run_id=summary.run_id,
                                        step_index=step_idx,
                                        cluster=cls,
                                        proposal=frag_prop,
                                        attempt_number=1,
                                        before_geo=cur_geo,
                                        original_geo=orig_geo,
                                        before_comp=cur_comp,
                                        original_comp=orig_comp,
                                        before_renders=cur_ren,
                                        reference_paths=refs,
                                        protected_regions=prot,
                                        db=self.db,
                                        operation_timeout_seconds=self.budget.operation_timeout_seconds,
                                        render_resolution=self.render_resolution,
                                        cancel_event=cancel_event,
                                        skip_post_render=skip_render,
                                        allow_partial_repair_acceptance=self.budget.allow_partial_repair_acceptance,
                                        geo_config=self.geo_config,
                                    )
                                    fstep, fverdict = ftx.execute()
                                    summary.steps.append(fstep)
                                    summary.total_steps = step_idx
                                    if fstep.verdict == "accepted":
                                        summary.accepted_steps += 1
                                        iter_idx += 1
                                        cur_geo, cur_comp, cur_ren, clusters = self._inspect_state(
                                            sandbox.accepted_glb_path,
                                            refs,
                                            sandbox.renders_dir / f"iter_{iter_idx:03d}",
                                            sandbox.run_dir / f"overlays_iter_{iter_idx:03d}",
                                            extra_findings=advisory_ai_findings,
                                            skip_render=skip_render,
                                            fixed_normalization=baseline_fixed_norm,
                                            cancel_event=cancel_event,
                                        )
                                    else:
                                        summary.rejected_steps += 1
                                        if fstep.tx_state == TransactionState.ROLLED_BACK:
                                            summary.rollback_count += 1

                            summary.clusters = clusters
                            attempted_done_keys.add(stable_key)
                            sandbox.prune_work_artifacts(self.budget.max_checkpoints_retained)
                            ran_any = True
                            break
                        else:
                            summary.rejected_steps += 1
                            if step_rec.tx_state == TransactionState.ROLLED_BACK:
                                summary.rollback_count += 1
                            # Atomic boolean + guarded residual-fragment cleanup retry:
                            # When boolean_carve_region is rolled back ONLY due to new detached unreferenced
                            # fragments/slivers produced by the cut, run carve + guarded fragment cleanup
                            # atomically inside a single disposable sandbox transaction under ALL strict checks.
                            rej_keys = {r.split(":", 1)[0] for r in (verdict.rejection_reasons if verdict else [])}
                            only_resid_rejs = bool(rej_keys) and rej_keys.issubset(
                                {"no_unintended_new_components", "no_residual_slivers_regression"}
                            )
                            if (
                                prop.operation_name == "boolean_carve_region"
                                and only_resid_rejs
                                and verdict is not None
                                and verdict.residual_analysis is not None
                                and verdict.residual_analysis.detached_unreferenced_fragments
                                and step_idx < self.budget.max_steps_per_run
                                and self.is_isolated_validation_fixture
                            ):
                                allowed_boxes = [
                                    f.bounds_3d_blender for f in verdict.residual_analysis.detached_unreferenced_fragments
                                ]
                                frag_prop = RepairProposal(
                                    cluster_id=cls.cluster_id,
                                    defect_class=cls.defect_class,
                                    operation_name="clean_boolean_residual_fragments",
                                    risk_tier=OPERATION_RISK_TIERS["clean_boolean_residual_fragments"],
                                    params={
                                        "allowed_fragment_bboxes_blender": allowed_boxes,
                                        "protected_bounds_blender": [p.bounds_3d_blender for p in prot],
                                        "max_fragment_area_ratio": 0.08,
                                    },
                                    rationale=f"Atomic carve + removal of {len(allowed_boxes)} detached unreferenced fragment(s).",
                                    requires_reference_alignment=True,
                                    cutter_spec=prop.cutter_spec,
                                    target_bboxes_by_view=prop.target_bboxes_by_view,
                                )
                                fdec = authorize_repair(
                                    cls,
                                    frag_prop,
                                    self.approval_mode,
                                    tracker,
                                    self.budget,
                                    steps_taken=step_idx,
                                    elapsed_seconds=time.monotonic() - t0,
                                    sandbox_disk_mb=sandbox.disk_usage_mb(),
                                    alignment_result=al_res,
                                    is_isolated_validation_fixture=self.is_isolated_validation_fixture,
                                    human_approved_proposal=approved_flag,
                                )
                                summary.proposals.append(frag_prop)
                                summary.decisions.append(fdec)
                                if fdec.authorized:
                                    step_idx += 1
                                    carve_params = dict(prop.params)
                                    clean_params = dict(frag_prop.params)

                                    def _exec_carve_and_clean(br: BlenderBridge, _cp: dict[str, Any] = carve_params, _fp: dict[str, Any] = clean_params) -> None:
                                        br.execute_tool("boolean_carve_region", _cp, timeout=self.budget.operation_timeout_seconds)
                                        br.execute_tool("clean_boolean_residual_fragments", _fp, timeout=self.budget.operation_timeout_seconds)

                                    # Evaluate with target metric of boolean_carve_region (strict IoU/opening + new_comps==0 + slivers<=8)
                                    combo_prop = RepairProposal(
                                        cluster_id=cls.cluster_id,
                                        defect_class=cls.defect_class,
                                        operation_name="boolean_carve_region",
                                        risk_tier=OPERATION_RISK_TIERS["boolean_carve_region"],
                                        params=carve_params,
                                        rationale=frag_prop.rationale,
                                        requires_reference_alignment=True,
                                        cutter_spec=prop.cutter_spec,
                                        target_bboxes_by_view=prop.target_bboxes_by_view,
                                    )
                                    ctx_tx = RepairTransaction(
                                        bridge=bridge,
                                        blender_executable=self.blender_executable,
                                        sandbox=sandbox,
                                        run_id=summary.run_id,
                                        step_index=step_idx,
                                        cluster=cls,
                                        proposal=combo_prop,
                                        attempt_number=att_num + 1,
                                        before_geo=cur_geo,
                                        original_geo=orig_geo,
                                        before_comp=cur_comp,
                                        original_comp=orig_comp,
                                        before_renders=cur_ren,
                                        reference_paths=refs,
                                        protected_regions=prot,
                                        db=self.db,
                                        operation_timeout_seconds=self.budget.operation_timeout_seconds,
                                        render_resolution=self.render_resolution,
                                        cancel_event=cancel_event,
                                        execute_tool_fn=_exec_carve_and_clean,
                                        extra_target_aabbs_blender=allowed_boxes,
                                        skip_post_render=skip_render,
                                        allow_partial_repair_acceptance=self.budget.allow_partial_repair_acceptance,
                                        geo_config=self.geo_config,
                                    )
                                    c_step, c_verdict = ctx_tx.execute()
                                    summary.steps.append(c_step)
                                    summary.total_steps = step_idx
                                    if c_step.verdict == "accepted":
                                        summary.accepted_steps += 1
                                        tracker.record_attempt(stable_key, succeeded=True)
                                        accepted_this_cluster = True
                                        iter_idx += 1
                                        cur_geo, cur_comp, cur_ren, clusters = self._inspect_state(
                                            sandbox.accepted_glb_path,
                                            refs,
                                            sandbox.renders_dir / f"iter_{iter_idx:03d}",
                                            sandbox.run_dir / f"overlays_iter_{iter_idx:03d}",
                                            extra_findings=advisory_ai_findings,
                                            skip_render=skip_render,
                                            fixed_normalization=baseline_fixed_norm,
                                            cancel_event=cancel_event,
                                        )
                                        # Guarded post-boolean embedded carved-stub cleanup after retry carve
                                        if (
                                            self.enable_residual_stub_cleanup
                                            and c_verdict is not None
                                            and c_verdict.residual_analysis is not None
                                            and c_verdict.residual_analysis.embedded_carved_stubs
                                            and step_idx < self.budget.max_steps_per_run
                                            and self.is_isolated_validation_fixture
                                        ):
                                            stub_boxes = [
                                                s.bounds_3d_blender
                                                for s in c_verdict.residual_analysis.embedded_carved_stubs
                                            ]
                                            stub_cluster = cls.model_copy(
                                                update={
                                                    "cluster_id": f"{cls.cluster_id}_stub",
                                                    "defect_class": "embedded_carved_stub",
                                                }
                                            )
                                            stub_prop = RepairProposal(
                                                cluster_id=stub_cluster.cluster_id,
                                                defect_class=stub_cluster.defect_class,
                                                operation_name="blend_seam_and_cleanup_residual",
                                                risk_tier=OPERATION_RISK_TIERS["blend_seam_and_cleanup_residual"],
                                                params={
                                                    "mode": "remove_embedded_carved_stub",
                                                    "allowed_stub_bboxes_blender": stub_boxes,
                                                    "protected_bounds_blender": [p.bounds_3d_blender for p in prot],
                                                    "max_stub_area_ratio": 0.12,
                                                },
                                                rationale=f"Remove {len(stub_boxes)} unreferenced embedded carved boolean stub(s).",
                                                requires_reference_alignment=True,
                                                cutter_spec=prop.cutter_spec,
                                                target_bboxes_by_view=prop.target_bboxes_by_view,
                                            )
                                            sdec = authorize_repair(
                                                stub_cluster,
                                                stub_prop,
                                                self.approval_mode,
                                                tracker,
                                                self.budget,
                                                steps_taken=step_idx,
                                                elapsed_seconds=time.monotonic() - t0,
                                                sandbox_disk_mb=sandbox.disk_usage_mb(),
                                                alignment_result=al_res,
                                                is_isolated_validation_fixture=self.is_isolated_validation_fixture,
                                                human_approved_proposal=approved_flag,
                                            )
                                            summary.proposals.append(stub_prop)
                                            summary.decisions.append(sdec)
                                            if sdec.authorized:
                                                step_idx += 1
                                                stx = RepairTransaction(
                                                    bridge=bridge,
                                                    blender_executable=self.blender_executable,
                                                    sandbox=sandbox,
                                                    run_id=summary.run_id,
                                                    step_index=step_idx,
                                                    cluster=stub_cluster,
                                                    proposal=stub_prop,
                                                    attempt_number=1,
                                                    before_geo=cur_geo,
                                                    original_geo=orig_geo,
                                                    before_comp=cur_comp,
                                                    original_comp=orig_comp,
                                                    before_renders=cur_ren,
                                                    reference_paths=refs,
                                                    protected_regions=prot,
                                                    db=self.db,
                                                    operation_timeout_seconds=self.budget.operation_timeout_seconds,
                                                    render_resolution=self.render_resolution,
                                                    cancel_event=cancel_event,
                                                    extra_target_aabbs_blender=stub_boxes,
                                                    skip_post_render=skip_render,
                                                    allow_partial_repair_acceptance=self.budget.allow_partial_repair_acceptance,
                                                    geo_config=self.geo_config,
                                                )
                                                sstep, _sverdict = stx.execute()
                                                summary.steps.append(sstep)
                                                summary.total_steps = step_idx
                                                if sstep.verdict == "accepted":
                                                    summary.accepted_steps += 1
                                                    iter_idx += 1
                                                    cur_geo, cur_comp, cur_ren, clusters = self._inspect_state(
                                                        sandbox.accepted_glb_path,
                                                        refs,
                                                        sandbox.renders_dir / f"iter_{iter_idx:03d}",
                                                        sandbox.run_dir / f"overlays_iter_{iter_idx:03d}",
                                                        extra_findings=advisory_ai_findings,
                                                        skip_render=skip_render,
                                                        fixed_normalization=baseline_fixed_norm,
                                                        cancel_event=cancel_event,
                                                    )
                                                else:
                                                    summary.rejected_steps += 1
                                                    if sstep.tx_state == TransactionState.ROLLED_BACK:
                                                        summary.rollback_count += 1
                                        summary.clusters = clusters
                                        attempted_done_keys.add(stable_key)
                                        sandbox.prune_work_artifacts(self.budget.max_checkpoints_retained)
                                        ran_any = True
                                        break
                                    else:
                                        summary.rejected_steps += 1
                                        if c_step.tx_state == TransactionState.ROLLED_BACK:
                                            summary.rollback_count += 1

                            cnt = tracker.record_attempt(stable_key, succeeded=False)
                            if step_rec.verdict == "cancelled":
                                attempted_done_keys.add(stable_key)
                                summary.status = "cancelled"
                                break
                            if cnt >= self.budget.max_attempts_per_cluster:
                                attempted_done_keys.add(stable_key)
                                break
                            if prop_idx + 1 >= len(prop_queue):
                                attempted_done_keys.add(stable_key)

                    if accepted_this_cluster:
                        break

                if summary.status == "cancelled" or not ran_any:
                    break

            if summary.status == "running":
                summary.status = "completed"
            summary.outcome = _compute_run_outcome(summary)
            summary.final_metrics = _geo_metrics_dict(cur_geo, cur_comp)
            summary.final_mesh_path = str(sandbox.accepted_glb_path)
            summary.final_sha256 = sandbox.accepted_sha256
            if sandbox.accepted_blend_path.exists():
                summary.final_blend_path = str(sandbox.accepted_blend_path)
            sandbox.update_journal(run_status=summary.status, active_tx_state="")
        except Exception as exc:
            logger.exception("RefinementEngine run failed: %s", exc)
            summary.status = "failed"
            summary.notes.append(f"Run exception: {exc}")
            sandbox.update_journal(run_status="failed", active_tx_state="")
        finally:
            if owns_bridge and bridge.is_connected:
                bridge.disconnect(graceful=True)
            ok, sha_after = sandbox.verify_original_integrity()
            summary.original_sha256_after = sha_after
            summary.original_integrity_verified = ok
            summary.wall_seconds = round(time.monotonic() - t0, 3)
            summary.peak_rss_mb = round(max(peak_rss, proc.memory_info().rss / (1024.0 * 1024.0)), 1)
            summary.sandbox_disk_mb = sandbox.disk_usage_mb()
            _persist_run(self.db, summary)
        return summary
