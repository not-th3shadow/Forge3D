"""Journaled RepairTransaction implementing execute -> reinspect -> commit or automatic rollback."""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, Callable

from forge3d.blender.bridge import BlenderBridge
from forge3d.core.database import ProjectDatabase
from forge3d.core.models import BlenderMode, utc_now_iso
from forge3d.diagnostics.profiler import StageProfiler
from forge3d.inspection.comparison import compare_references_to_renders
from forge3d.inspection.geometry import GeometryCheckConfig, inspect_mesh_geometry
from forge3d.inspection.renderer import (
    CORE_ORTHO_VIEWS,
    InspectionRenderConfig,
    InspectionRenderResult,
    render_inspection_for_mesh,
)
from forge3d.inspection.schemas import (
    GeometryInspectionResult,
    ReferenceComparisonSummary,
)
from forge3d.refinement.evaluator import evaluate_repair_candidate
from forge3d.refinement.sandbox import WorkingCopySandbox
from forge3d.refinement.schemas import (
    AcceptanceVerdict,
    DefectCluster,
    ProtectedRegionSpec,
    RefinementStepRecord,
    RepairOutcome,
    RepairProposal,
    TransactionState,
)

logger = logging.getLogger(__name__)


def build_fixed_normalization(render_result: InspectionRenderResult | None) -> dict[str, Any] | None:
    """Extract frozen camera framing parameters from a baseline render result."""
    if render_result is None or not render_result.normalization:
        return None
    fn = dict(render_result.normalization)
    if "ortho_scale" not in fn:
        for cam in (render_result.cameras or {}).values():
            if "ortho_scale" in cam:
                fn["ortho_scale"] = float(cam["ortho_scale"])
                break
    return fn


def _geo_metrics_dict(geo: GeometryInspectionResult, comp: ReferenceComparisonSummary | None) -> dict[str, Any]:
    return {
        "vertex_count": geo.vertex_count,
        "render_vertex_count": geo.render_vertex_count or geo.vertex_count,
        "render_seam_split_vertex_count": geo.render_seam_split_vertex_count,
        "geometric_vertex_count": geo.geometric_vertex_count or geo.vertex_count,
        "face_count": geo.face_count,
        "triangle_count": geo.triangle_count,
        "degenerate_triangle_count": geo.degenerate_triangle_count,
        "duplicate_vertex_count": geo.duplicate_vertex_count,
        "inconsistent_normal_edge_count": geo.inconsistent_normal_edge_count,
        "geometric_inconsistent_normal_edge_count": geo.geometric_inconsistent_normal_edge_count,
        "non_manifold_edge_count": geo.non_manifold_edge_count,
        "geometric_non_manifold_edge_count": geo.geometric_non_manifold_edge_count,
        "boundary_edge_count": geo.boundary_edge_count,
        "geometric_boundary_edge_count": geo.geometric_boundary_edge_count,
        "boundary_loop_count": geo.boundary_loop_count,
        "geometric_boundary_loop_count": geo.geometric_boundary_loop_count,
        "disconnected_components": geo.disconnected_components,
        "geometric_disconnected_components": geo.geometric_disconnected_components,
        "small_floater_count": geo.small_floater_count,
        "geometric_small_floater_count": geo.geometric_small_floater_count,
        "invalid_coordinate_count": geo.invalid_coordinate_count,
        "watertight": geo.watertight,
        "geometric_watertight": geo.geometric_watertight,
        "has_vertex_normals_attr": geo.has_vertex_normals_attr,
        "has_uv_attr": geo.has_uv_attr,
        "file_size_bytes": geo.file_size_bytes,
        "surface_area": geo.surface_area,
        "mean_silhouette_iou": comp.mean_silhouette_iou if comp else None,
        "opening_count": sum(len(v.opening_regions) for v in comp.views) if comp else None,
    }


def _persist_step(db: ProjectDatabase | None, step: RefinementStepRecord) -> None:
    step.updated_at = utc_now_iso()
    if db is None:
        return
    db.upsert_refinement_step(
        {
            "id": step.id,
            "run_id": step.run_id,
            "step_index": step.step_index,
            "cluster_id": step.cluster_id,
            "defect_class": step.defect_class,
            "evidence_tier": step.evidence_tier,
            "evidence_quality": step.evidence_quality,
            "localization_class": step.localization_class,
            "operation_name": step.operation_name,
            "risk_tier": step.risk_tier,
            "params_json": json.dumps(step.params),
            "tx_state": step.tx_state.value,
            "verdict": step.verdict,
            "blocking_reasons_json": json.dumps(step.blocking_reasons),
            "rejection_reasons_json": json.dumps(step.rejection_reasons),
            "rollback_reason": step.rollback_reason,
            "attempt_number": step.attempt_number,
            "pre_checkpoint_path": step.pre_checkpoint_path,
            "post_checkpoint_path": step.post_checkpoint_path,
            "metrics_before_json": json.dumps(step.metrics_before),
            "metrics_after_json": json.dumps(step.metrics_after),
            "protected_eval_json": json.dumps(step.protected_eval),
            "operation_ms": step.operation_ms,
            "render_ms": step.render_ms,
            "eval_ms": step.eval_ms,
            "rollback_ms": step.rollback_ms,
            "created_at": step.created_at,
            "updated_at": step.updated_at,
        }
    )


class RepairTransaction:
    """Single isolated, checkpointed, automatically reversible repair step."""

    def __init__(
        self,
        *,
        bridge: BlenderBridge,
        blender_executable: str,
        sandbox: WorkingCopySandbox,
        run_id: str,
        step_index: int,
        cluster: DefectCluster,
        proposal: RepairProposal,
        attempt_number: int,
        before_geo: GeometryInspectionResult,
        original_geo: GeometryInspectionResult,
        before_comp: ReferenceComparisonSummary | None = None,
        original_comp: ReferenceComparisonSummary | None = None,
        before_renders: InspectionRenderResult | None = None,
        reference_paths: dict[str, Path] | None = None,
        protected_regions: list[ProtectedRegionSpec] | None = None,
        db: ProjectDatabase | None = None,
        operation_timeout_seconds: float = 90.0,
        render_resolution: int = 512,
        cancel_event: threading.Event | None = None,
        inject_failure_fn: Callable[[], None] | None = None,
        execute_tool_fn: Callable[[BlenderBridge], None] | None = None,
        extra_target_aabbs_blender: list[list[list[float]]] | None = None,
        skip_post_render: bool = False,
        allow_partial_repair_acceptance: bool = True,
        dry_run_no_commit: bool = False,
        preserve_candidate_glb: bool = False,
        geo_config: GeometryCheckConfig | None = None,
        render_bridge: BlenderBridge | None = None,
        shared_pre_ckpt: Path | None = None,
        profiler: StageProfiler | None = None,
        known_aligned_camera: bool = False,
    ) -> None:
        self.bridge = bridge
        self.blender_executable = blender_executable
        self.sandbox = sandbox
        self.run_id = run_id
        self.step_index = step_index
        self.cluster = cluster
        self.proposal = proposal
        self.attempt_number = attempt_number
        self.before_geo = before_geo
        self.original_geo = original_geo
        self.before_comp = before_comp
        self.original_comp = original_comp
        self.before_renders = before_renders
        self.reference_paths = reference_paths or {}
        self.protected_regions = protected_regions or []
        self.db = db
        self.operation_timeout_seconds = operation_timeout_seconds
        self.render_resolution = render_resolution
        self.cancel_event = cancel_event
        self.inject_failure_fn = inject_failure_fn
        self.execute_tool_fn = execute_tool_fn
        self.extra_target_aabbs_blender = extra_target_aabbs_blender
        self.skip_post_render = skip_post_render
        self.allow_partial_repair_acceptance = allow_partial_repair_acceptance
        self.dry_run_no_commit = dry_run_no_commit
        self.preserve_candidate_glb = preserve_candidate_glb
        self.geo_config = geo_config or GeometryCheckConfig()
        self.render_bridge = render_bridge
        self.shared_pre_ckpt = shared_pre_ckpt
        self.profiler = profiler
        self.known_aligned_camera = known_aligned_camera
        self.tool_result: dict[str, Any] = {}
        self.heatmap_samples: list[list[float]] = []
        self.saved_candidate_glb_path: Path | None = None
        self.saved_candidate_blend_path: Path | None = None

        self.step = RefinementStepRecord(
            run_id=run_id,
            step_index=step_index,
            cluster_id=cluster.cluster_id,
            defect_class=cluster.defect_class,
            evidence_tier=cluster.evidence_tier.value,
            evidence_quality=cluster.evidence_quality.value,
            localization_class=cluster.localization_class.value,
            operation_name=proposal.operation_name,
            risk_tier=proposal.risk_tier.value,
            params=dict(proposal.params),
            tx_state=TransactionState.PREPARED,
            attempt_number=attempt_number,
            metrics_before=_geo_metrics_dict(before_geo, before_comp),
        )
        self.after_geo: GeometryInspectionResult | None = None
        self.after_comp: ReferenceComparisonSummary | None = None
        self.after_renders: InspectionRenderResult | None = None
        self.verdict: AcceptanceVerdict | None = None
        self.restored_mesh_path: Path = sandbox.accepted_glb_path
        self.candidate_dir: Path | None = None

    def _transition(self, state: TransactionState) -> None:
        self.step.tx_state = state
        self.sandbox.update_journal(
            active_tx_state=state.value,
            active_step_id=self.step.id,
            active_candidate_dir=str(self.candidate_dir or ""),
        )
        _persist_step(self.db, self.step)

    def _rollback(self, pre_ckpt_blend: Path, reason: str, verdict_label: str) -> None:
        rb_t0 = time.monotonic()
        self.step.rollback_reason = reason
        self._transition(TransactionState.ROLLING_BACK)
        try:
            if not self.bridge.is_connected:
                logger.warning("Blender disconnected during rollback; relaunching headless on pre-edit checkpoint.")
                self.bridge.launch_and_connect(
                    self.blender_executable,
                    mode=BlenderMode.BACKGROUND,
                    blend_file=pre_ckpt_blend if pre_ckpt_blend.exists() else None,
                )
            elif pre_ckpt_blend.exists():
                self.bridge.execute_tool(
                    "restore_checkpoint",
                    {"path": str(pre_ckpt_blend), "preview_glb_path": ""},
                    timeout=60.0,
                )
        except Exception as rb_exc:
            logger.exception("Rollback restore attempt encountered error: %s", rb_exc)
            try:
                self.bridge.disconnect(graceful=False)
                self.bridge.launch_and_connect(
                    self.blender_executable,
                    mode=BlenderMode.BACKGROUND,
                    blend_file=pre_ckpt_blend if pre_ckpt_blend.exists() else None,
                )
            except Exception as relaunch_exc:
                logger.error("Fallback Blender relaunch failed: %s", relaunch_exc)

        if self.candidate_dir is not None:
            self.sandbox.cleanup_candidate_dir(self.candidate_dir)
        self.step.verdict = verdict_label
        if verdict_label == "rejected":
            self.step.outcome = RepairOutcome.ROLLED_BACK
        elif verdict_label in ("cancelled", "timeout", "error"):
            self.step.outcome = RepairOutcome.ROLLED_BACK
        self.step.rollback_ms = round((time.monotonic() - rb_t0) * 1000.0, 2)
        self.restored_mesh_path = self.sandbox.accepted_glb_path
        self._transition(TransactionState.ROLLED_BACK)
        self.sandbox.update_journal(active_tx_state="", active_step_id="", active_candidate_dir="")

    def execute(self) -> tuple[RefinementStepRecord, AcceptanceVerdict | None]:
        """Run one full journaled transaction and return (step_record, verdict_or_none)."""
        # Guard 0: verify immutable original SHA-256 before touching Blender
        self.sandbox.require_original_intact(f"pre_step_{self.step_index}")

        self.candidate_dir = self.sandbox.create_candidate_dir(self.step_index)
        pre_ckpt = self.sandbox.checkpoints_dir / f"step_{self.step_index:03d}_pre.blend"
        post_ckpt = self.sandbox.checkpoints_dir / f"step_{self.step_index:03d}_post.blend"
        cand_glb = self.candidate_dir / "candidate_out.glb"
        cand_blend = self.candidate_dir / "candidate_out.blend"
        self.step.pre_checkpoint_path = str(pre_ckpt)
        self.step.candidate_glb_path = str(cand_glb)
        self._transition(TransactionState.PREPARED)

        if self.cancel_event is not None and self.cancel_event.is_set():
            self._rollback(pre_ckpt, "cancelled_before_execution", "cancelled")
            return self.step, None

        # Ensure Blender holds the exact last accepted mesh before saving pre-checkpoint
        try:
            if self.shared_pre_ckpt is not None and self.dry_run_no_commit and self.shared_pre_ckpt.exists():
                pre_ckpt = self.shared_pre_ckpt
                self.step.pre_checkpoint_path = str(pre_ckpt)
                self.bridge.execute_tool("reset_scene", {}, timeout=30.0)
                self.bridge.execute_tool(
                    "import_model",
                    {
                        "path": str(self.sandbox.accepted_glb_path),
                        "merge_vertices": True,
                        "import_shading": "NORMALS",
                    },
                    timeout=60.0,
                )
            else:
                self.bridge.execute_tool("reset_scene", {}, timeout=30.0)
                self.bridge.execute_tool(
                    "import_model",
                    {
                        "path": str(self.sandbox.accepted_glb_path),
                        "merge_vertices": True,
                        "import_shading": "NORMALS",
                    },
                    timeout=60.0,
                )
                ckpt_t0 = time.monotonic()
                self.bridge.execute_tool(
                    "save_checkpoint",
                    {"path": str(pre_ckpt), "preview_glb_path": ""},
                    timeout=60.0,
                )
                if self.profiler is not None:
                    self.profiler.record("checkpoint_persistence", (time.monotonic() - ckpt_t0) * 1000.0)
                self.sandbox.set_base_blend(pre_ckpt)
        except Exception as exc:
            self._rollback(pre_ckpt, f"pre_checkpoint_failed:{exc}", "error")
            return self.step, None

        # Execute repair tool inside isolated working scene
        self._transition(TransactionState.EXECUTING)
        op_t0 = time.monotonic()
        try:
            if self.cancel_event is not None and self.cancel_event.is_set():
                raise InterruptedError("cancelled_before_tool_call")

            if self.inject_failure_fn is not None:
                self.inject_failure_fn()

            if self.execute_tool_fn is not None:
                res = self.execute_tool_fn(self.bridge)
                if isinstance(res, dict):
                    self.tool_result = res
                    if isinstance(res.get("mask_stats"), dict):
                        self.step.mask_stats = dict(res["mask_stats"])
                    if isinstance(res.get("heatmap_samples"), list):
                        self.heatmap_samples = list(res["heatmap_samples"])
            else:
                res = self.bridge.execute_tool(
                    self.proposal.operation_name,
                    self.proposal.params,
                    timeout=self.operation_timeout_seconds,
                )
                if isinstance(res, dict):
                    self.tool_result = res
                    if isinstance(res.get("mask_stats"), dict):
                        self.step.mask_stats = dict(res["mask_stats"])
                    if isinstance(res.get("heatmap_samples"), list):
                        self.heatmap_samples = list(res["heatmap_samples"])

            if self.cancel_event is not None and self.cancel_event.is_set():
                raise InterruptedError("cancelled_after_tool_call")

            # Preserve source GLB normal-attribute contract so meshes without NORMAL attrs
            # (e.g., raw Hunyuan3D GLBs) do not bloat 4.6x with fabricated per-corner flat normals.
            export_normals = bool(self.original_geo.has_vertex_normals_attr)
            io_t0 = time.monotonic()
            self.bridge.execute_tool(
                "export_glb",
                {"path": str(cand_glb), "apply_modifiers": True, "export_normals": export_normals},
                timeout=60.0,
            )
            if not self.dry_run_no_commit:
                self.bridge.execute_tool(
                    "export_blend",
                    {"path": str(cand_blend)},
                    timeout=60.0,
                )
            if self.profiler is not None:
                self.profiler.record("mesh_import_export", (time.monotonic() - io_t0) * 1000.0)
            self.step.operation_ms = round((time.monotonic() - op_t0) * 1000.0, 2)
        except InterruptedError as exc:
            self.step.operation_ms = round((time.monotonic() - op_t0) * 1000.0, 2)
            self._rollback(pre_ckpt, str(exc), "cancelled")
            return self.step, None
        except TimeoutError as exc:
            self.step.operation_ms = round((time.monotonic() - op_t0) * 1000.0, 2)
            self._rollback(pre_ckpt, f"timeout:{exc}", "timeout")
            return self.step, None
        except Exception as exc:
            self.step.operation_ms = round((time.monotonic() - op_t0) * 1000.0, 2)
            msg = str(exc)
            vlabel = "timeout" if "timed out" in msg.lower() else "error"
            self._rollback(pre_ckpt, f"tool_execution_error:{msg}", vlabel)
            return self.step, None

        # Verify immutable original unchanged after Blender export
        self.sandbox.require_original_intact(f"post_exec_step_{self.step_index}")

        # Reinspect candidate deterministically (NO VLM in inner loop!)
        self._transition(TransactionState.REINSPECTING)
        if self.cancel_event is not None and self.cancel_event.is_set():
            self._rollback(pre_ckpt, "cancelled_before_reinspect", "cancelled")
            return self.step, None

        if not cand_glb.exists() or cand_glb.stat().st_size == 0:
            self._rollback(pre_ckpt, "empty_or_missing_candidate_glb", "rejected")
            return self.step, None

        eval_t0 = time.monotonic()
        try:
            self.after_geo = inspect_mesh_geometry(cand_glb, config=self.geo_config, cancel_event=self.cancel_event)
        except Exception as exc:
            self.step.eval_ms = round((time.monotonic() - eval_t0) * 1000.0, 2)
            self._rollback(pre_ckpt, f"reinspect_geometry_failed:{exc}", "error")
            return self.step, None
        if self.profiler is not None:
            self.profiler.record("geometric_analysis", (time.monotonic() - eval_t0) * 1000.0)

        # Early rejection BEFORE expensive multi-view rendering when mandatory geometry/deformation gates already fail
        if self.dry_run_no_commit and self.proposal.operation_name == "deform_localized_region":
            early_reasons: list[str] = []
            tr = self.tool_result or {}
            if "moved_vertex_count" in tr and int(tr.get("moved_vertex_count", 0)) == 0:
                early_reasons.append("early_reject:no_vertices_moved")
            if int(tr.get("inverted_faces_count", 0)) > 0:
                early_reasons.append(f"no_triangle_inversion:triangle inversion ({int(tr['inverted_faces_count'])})")
            if int(tr.get("collapsed_faces_count", 0)) > 0:
                early_reasons.append(f"no_triangle_inversion:collapsed ({int(tr['collapsed_faces_count'])})")
            if float(tr.get("max_edge_stretch_ratio", 1.0)) > 2.5:
                early_reasons.append(f"edge_distortion_within_bounds:stretch={float(tr['max_edge_stretch_ratio']):.2f}>2.5")
            if float(tr.get("min_edge_shrink_ratio", 1.0)) < 0.35:
                early_reasons.append(f"edge_distortion_within_bounds:shrink={float(tr['min_edge_shrink_ratio']):.2f}<0.35")
            if self.after_geo.invalid_coordinate_count > 0:
                early_reasons.append("no_invalid_coordinates:NaN/Inf")
            bnm = self.before_geo.geometric_non_manifold_edge_count if self.before_geo.geometric_vertex_count > 0 else self.before_geo.non_manifold_edge_count
            anm = self.after_geo.geometric_non_manifold_edge_count if self.after_geo.geometric_vertex_count > 0 else self.after_geo.non_manifold_edge_count
            if anm > bnm:
                early_reasons.append(f"no_non_manifold_regression:{bnm}->{anm}")
            if early_reasons:
                self.step.verdict = "rejected"
                self.step.outcome = RepairOutcome.REJECTED
                self.step.rejection_reasons = early_reasons
                self.step.eval_ms = round((time.monotonic() - eval_t0) * 1000.0, 2)
                self.verdict = AcceptanceVerdict(
                    accepted=False,
                    outcome=RepairOutcome.REJECTED,
                    rejection_reasons=early_reasons,
                    deformation_metrics={
                        "inverted_face_count": int(tr.get("inverted_faces_count", 0)),
                        "collapsed_face_count": int(tr.get("collapsed_faces_count", 0)),
                        "max_edge_stretch": float(tr.get("max_edge_stretch_ratio", 1.0)),
                        "min_edge_shrink": float(tr.get("min_edge_shrink_ratio", 1.0)),
                    },
                )
                if self.candidate_dir is not None:
                    self.sandbox.cleanup_candidate_dir(self.candidate_dir)
                self.sandbox.update_journal(active_tx_state="", active_step_id="", active_candidate_dir="")
                _persist_step(self.db, self.step)
                return self.step, self.verdict

        need_renders = bool(self.reference_paths) and not self.skip_post_render
        before_sils: dict[str, Path] | None = None
        after_sils: dict[str, Path] | None = None

        if need_renders:
            ren_t0 = time.monotonic()
            try:
                fixed_norm = build_fixed_normalization(self.before_renders)
                rcfg = InspectionRenderConfig(
                    views=list(CORE_ORTHO_VIEWS),
                    passes=["clay", "silhouette", "depth", "normal"],
                    resolution=self.render_resolution,
                    camera_type="ORTHO",
                    transparent_bg=True,
                    fixed_normalization=fixed_norm,
                )
                self.after_renders = render_inspection_for_mesh(
                    cand_glb,
                    self.blender_executable,
                    self.sandbox.renders_dir / f"step_{self.step_index:03d}",
                    config=rcfg,
                    cancel_event=self.cancel_event,
                    render_bridge=self.render_bridge,
                )
                if self.profiler is not None:
                    self.profiler.record("rendering", (time.monotonic() - ren_t0) * 1000.0)
                cmp_t0 = time.monotonic()
                self.after_comp = compare_references_to_renders(
                    self.reference_paths,
                    self.after_renders.files,
                    self.candidate_dir / "overlays",
                    known_aligned_camera=self.known_aligned_camera,
                )
                if self.profiler is not None:
                    self.profiler.record("evaluation", (time.monotonic() - cmp_t0) * 1000.0)
                if self.before_renders is not None:
                    before_sils = {
                        v: p
                        for v in CORE_ORTHO_VIEWS
                        if (p := self.before_renders.get_pass(v, "silhouette")) is not None
                    }
                after_sils = {
                    v: p
                    for v in CORE_ORTHO_VIEWS
                    if (p := self.after_renders.get_pass(v, "silhouette")) is not None
                }
            except InterruptedError:
                self.step.render_ms = round((time.monotonic() - ren_t0) * 1000.0, 2)
                self._rollback(pre_ckpt, "cancelled_during_reinspect_render", "cancelled")
                return self.step, None
            except Exception as exc:
                self.step.render_ms = round((time.monotonic() - ren_t0) * 1000.0, 2)
                self._rollback(pre_ckpt, f"reinspect_render_failed:{exc}", "error")
                return self.step, None
            self.step.render_ms = round((time.monotonic() - ren_t0) * 1000.0, 2)

        eval_core_t0 = time.monotonic()
        target_aabb = None
        target_bboxes = {k: list(v) for k, v in self.proposal.target_bboxes_by_view.items()}
        proj_aabbs: list[list[list[float]]] = []
        if self.proposal.cutter_spec and self.proposal.cutter_spec.cutter_bounds_blender:
            target_aabb = self.proposal.cutter_spec.cutter_bounds_blender
            proj_aabbs.append(target_aabb)
        elif isinstance(self.proposal.params.get("mask_spec"), dict):
            ms_p = self.proposal.params["mask_spec"]
            tb_ms = ms_p.get("target_bounds_blender")
            if tb_ms and len(tb_ms) == 2:
                target_aabb = tb_ms
                if self.proposal.operation_name == "deform_localized_region":
                    # Expand the 2D eval_mask projection ONLY by the authorized geodesic falloff
                    # radius, clamped away from any protected box where target_bounds does not
                    # already overlap (keeps protected_mask_iou_min=0.995 & locked_disp<=1e-4 strict).
                    try:
                        fr_norm = float(ms_p.get("falloff_radius_norm", 0.0))
                    except Exception:
                        fr_norm = 0.0
                    if fr_norm > 0.0 and self.before_geo is not None:
                        bmin_g = self.before_geo.bounds_min or [-0.5, -0.5, 0.0]
                        bmax_g = self.before_geo.bounds_max or [0.5, 0.5, 1.0]
                        diag_est = max(
                            1e-4,
                            sum((float(bmax_g[k]) - float(bmin_g[k])) ** 2 for k in range(3)) ** 0.5,
                        )
                        pad = fr_norm * diag_est
                        t0 = [min(float(tb_ms[0][k]), float(tb_ms[1][k])) for k in range(3)]
                        t1 = [max(float(tb_ms[0][k]), float(tb_ms[1][k])) for k in range(3)]
                        exp0 = [t0[k] - pad for k in range(3)]
                        exp1 = [t1[k] + pad for k in range(3)]
                        for pr in self.protected_regions:
                            if len(pr.bounds_3d_blender) != 2:
                                continue
                            p0 = [min(float(pr.bounds_3d_blender[0][k]), float(pr.bounds_3d_blender[1][k])) for k in range(3)]
                            p1 = [max(float(pr.bounds_3d_blender[0][k]), float(pr.bounds_3d_blender[1][k])) for k in range(3)]
                            # Only clamp if expanded box overlaps protected box
                            if all(exp1[k] >= p0[k] and p1[k] >= exp0[k] for k in range(3)):
                                for k in range(3):
                                    # Clamp only axes where original target_bounds does NOT overlap protected box
                                    if t1[k] < p0[k]:
                                        exp1[k] = min(exp1[k], p0[k])
                                    elif t0[k] > p1[k]:
                                        exp0[k] = max(exp0[k], p1[k])
                        proj_aabbs.append([exp0, exp1])
                    else:
                        proj_aabbs.append(tb_ms)
                else:
                    proj_aabbs.append(tb_ms)
        for eb in self.extra_target_aabbs_blender or []:
            if len(eb) == 2:
                proj_aabbs.append(eb)
        if proj_aabbs and self.before_renders is not None and self.before_renders.cameras_json_path.exists():
            # Project the 3D cutter AABB + any explicitly authorized residual fragment boxes into ALL
            # rendered camera views so the exact edited volume is masked while everywhere else still
            # preserves protected_mask_iou >= 0.995!
            try:
                import numpy as np

                cd = json.loads(self.before_renders.cameras_json_path.read_text(encoding="utf-8"))
                norm = cd.get("normalization", {})
                ns = float(norm.get("scale", 1.0))
                no = np.asarray(norm.get("offset", [0.0, 0.0, 0.0]), dtype=np.float64)
                all_corners_list = []
                for ab in proj_aabbs:
                    b0, b1 = np.asarray(ab[0], dtype=np.float64), np.asarray(ab[1], dtype=np.float64)
                    all_corners_list.extend(
                        [[x, y, z] for x in (b0[0], b1[0]) for y in (b0[1], b1[1]) for z in (b0[2], b1[2])]
                    )
                corners = np.asarray(all_corners_list, dtype=np.float64)
                corners_norm = corners * ns + no
                hom = np.hstack((corners_norm, np.ones((len(corners_norm), 1), dtype=np.float64)))
                for vw, cam in (cd.get("cameras") or {}).items():
                    vm = np.asarray(cam["view_matrix"], dtype=np.float64)
                    pm = np.asarray(cam["projection_matrix"], dtype=np.float64)
                    clip = (pm @ (vm @ hom.T)).T
                    w = np.where(np.abs(clip[:, 3]) > 1e-8, clip[:, 3], 1.0)
                    uu = (clip[:, 0] / w + 1.0) * 0.5
                    vv = (1.0 - clip[:, 1] / w) * 0.5
                    target_bboxes[vw] = [
                        max(0.0, float(np.min(uu))),
                        max(0.0, float(np.min(vv))),
                        min(1.0, float(np.max(uu))),
                        min(1.0, float(np.max(vv))),
                    ]
            except Exception as proj_exc:
                logger.debug("Could not project cutter/fragment bounds across all views: %s", proj_exc)
        self.verdict = evaluate_repair_candidate(
            operation_name=self.proposal.operation_name,
            cluster=self.cluster,
            before_geo=self.before_geo,
            after_geo=self.after_geo,
            original_geo=self.original_geo,
            before_mesh_path=self.sandbox.accepted_glb_path,
            after_mesh_path=cand_glb,
            original_mesh_path=self.sandbox.original_mesh_path,
            before_comp=self.before_comp,
            after_comp=self.after_comp,
            original_comp=self.original_comp,
            protected_regions=self.protected_regions,
            before_silhouettes=before_sils,
            after_silhouettes=after_sils,
            after_renders=self.after_renders,
            reference_paths=self.reference_paths,
            target_bboxes_by_view=target_bboxes,
            target_region_aabb_blender=target_aabb,
            extra_target_aabbs_blender=self.extra_target_aabbs_blender,
            allow_partial_repair_acceptance=self.allow_partial_repair_acceptance,
            deform_diagnostics=(
                self.tool_result if self.proposal.operation_name == "deform_localized_region" else None
            ),
        )
        self.step.eval_ms = round((time.monotonic() - eval_core_t0) * 1000.0, 2)
        if self.profiler is not None:
            self.profiler.record("evaluation", self.step.eval_ms)
        self.step.outcome = self.verdict.outcome
        self.step.residual_analysis = (
            self.verdict.residual_analysis.model_dump() if self.verdict.residual_analysis is not None else {}
        )
        self.step.metrics_after = _geo_metrics_dict(self.after_geo, self.after_comp)
        self.step.metrics_after["repair_outcome"] = self.verdict.outcome.value
        if self.step.residual_analysis:
            self.step.metrics_after["residual_analysis"] = self.step.residual_analysis
        if self.verdict.deformation_metrics:
            self.step.metrics_after["deformation_metrics"] = dict(self.verdict.deformation_metrics)
        self.step.protected_eval = self.verdict.protected_eval.model_dump()
        self.step.rejection_reasons = list(self.verdict.rejection_reasons)

        if self.dry_run_no_commit:
            # Multi-candidate evaluation mode: keep sandbox accepted mesh untouched;
            # optionally preserve candidate GLB/BLEND for winning promotion or visual strip.
            if self.preserve_candidate_glb and cand_glb.exists():
                self.saved_candidate_glb_path = cand_glb
                self.saved_candidate_blend_path = cand_blend if cand_blend.exists() else None
            else:
                if self.candidate_dir is not None:
                    self.sandbox.cleanup_candidate_dir(self.candidate_dir)
            self.step.verdict = "accepted" if self.verdict.accepted else "rejected"
            self.step.candidate_glb_path = str(self.saved_candidate_glb_path or "")
            self.sandbox.update_journal(active_tx_state="", active_step_id="", active_candidate_dir="")
            _persist_step(self.db, self.step)
            return self.step, self.verdict

        if not self.verdict.accepted:
            reason = "; ".join(self.verdict.rejection_reasons[:5]) or "acceptance_gate_rejected"
            self._rollback(pre_ckpt, reason, "rejected")
            return self.step, self.verdict

        # Atomic commit & post-edit checkpoint
        self._transition(TransactionState.COMMITTING)
        try:
            self.sandbox.promote_candidate_atomically(cand_glb, cand_blend, self.step_index)
            if cand_blend.exists():
                import shutil

                shutil.copy2(cand_blend, post_ckpt)
            self.step.post_checkpoint_path = str(post_ckpt)
            self.step.verdict = "accepted"
            self.sandbox.cleanup_candidate_dir(self.candidate_dir)
            self.step.candidate_glb_path = str(self.sandbox.accepted_glb_path)
            self._transition(TransactionState.COMMITTED)
            self.sandbox.update_journal(active_tx_state="", active_step_id="", active_candidate_dir="")
        except Exception as exc:
            self._rollback(pre_ckpt, f"atomic_commit_failed:{exc}", "error")
            return self.step, self.verdict

        self.sandbox.require_original_intact(f"post_commit_step_{self.step_index}")
        return self.step, self.verdict
