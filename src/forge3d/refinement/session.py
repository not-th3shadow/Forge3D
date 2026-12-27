"""Interactive Milestone 4D refinement session controller (GUI-independent, fully testable).

Manages:
- Persistent branching checkpoint timeline & rejection history (SQLite + atomic JSON).
- Filterable defect/proposal queue with artist-friendly labels and decoupled authority metadata.
- All 4 user-controlled approval modes (Suggest Only default, Approve Each, Supervised Auto Safe,
  Bounded Auto Verified) without ever letting confirmation bypass safety/rollback gates.
- Non-destructive repair previews (isolated working copy; accept/reject/retry/restore separate).
- Stale proposal & stale preview invalidation on mesh change, restore, or manual Blender edits.
- Bounded user-controlled refinement sessions with pause/resume/stop & ManagedRenderWorker recycling.
"""

from __future__ import annotations

import json
import logging
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field

from forge3d.blender.bridge import BlenderBridge
from forge3d.config.settings import atomic_write_text
from forge3d.core.models import BlenderMode, new_id, utc_now_iso
from forge3d.inspection.agent_interface import CorrectionAttemptTracker
from forge3d.inspection.comparison import compare_references_to_renders, map_ref_bbox_to_render_bbox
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
from forge3d.inspection.storage import list_project_reports
from forge3d.project.exporter import resolve_safe_export_path
from forge3d.project.manager import ProjectManager
from forge3d.refinement.authority import (
    OPERATION_RISK_TIERS,
    authorize_repair,
    check_reference_alignment_compatibility,
)
from forge3d.refinement.clustering import consolidate_findings_to_clusters
from forge3d.refinement.engine import _DEFECT_PRIORITY_ORDER, _propose_repairs_for_cluster
from forge3d.refinement.sandbox import WorkingCopySandbox, _atomic_copy_file, compute_file_sha256
from forge3d.refinement.schemas import (
    ApprovalMode,
    AuthorizationDecision,
    DefectCluster,
    EvidenceTier,
    OperationRiskTier,
    ProtectedRegionSpec,
    RefinementBudget,
    RepairOutcome,
    RepairProposal,
)
from forge3d.refinement.transaction import RepairTransaction, build_fixed_normalization
from forge3d.refinement.worker_pool import ManagedRenderWorker

logger = logging.getLogger(__name__)

# Artist-friendly titles for defect classes (keeps UI readable without dumping raw enums)
_FRIENDLY_DEFECT_TITLES: dict[str, str] = {
    "degenerate_triangles": "Collapsed / Zero-Area Triangles",
    "duplicate_vertices": "Duplicate / Unwelded Vertices",
    "inconsistent_normals": "Flipped / Inconsistent Normals",
    "boundary_holes": "Small Open Holes",
    "small_floaters": "Stray Floating Fragments",
    "non_manifold": "Non-Manifold Edges",
    "invalid_coordinates": "Invalid Vertex Coordinates",
    "self_intersection": "Self-Intersecting Geometry",
    "filled_opening": "Filled-In Opening",
    "extra_opening": "Unintended Opening",
    "excess_silhouette": "Extra Silhouette Volume",
    "missing_silhouette": "Missing Silhouette Volume",
    "contour_deviation": "Positional / Curvature Shift",
    "duplicated_asymmetry": "Mirrored / Duplicated Feature",
    "unintentional_symmetry": "Lost Intentional Asymmetry",
    "silhouette_protrusion": "Outward Bulge / Protrusion",
    "silhouette_dent": "Inward Dent / Cavity",
    "polygon_efficiency": "High Triangle Density",
    "internal_geometry": "Internal / Hidden Shells",
}

_FRIENDLY_OP_LABELS: dict[str, str] = {
    "clean_degenerate_geometry": "Collapse degenerate triangles (safe)",
    "remove_doubles_safe": "Weld near-duplicate vertices (seam-safe)",
    "recalculate_normals": "Recalculate outward face normals",
    "fill_small_holes": "Cap small unintended holes",
    "remove_small_floaters_guarded": "Remove tiny unreferenced floaters",
    "boolean_carve_region": "Boolean carve bounded volume",
    "clean_boolean_residual_fragments": "Remove detached residual fragments",
    "deform_localized_region": "Localized contour deformation / shift",
    "relax_and_smooth_region": "Masked tangential surface relaxation",
    "blend_seam_and_cleanup_residual": "Cleanup embedded stub / blend seam",
}

APPROVAL_MODE_DESCRIPTIONS: dict[ApprovalMode, str] = {
    ApprovalMode.SUGGEST_ONLY: (
        "Suggest Only (Safe Default): Inspects geometry and prepares proposals, "
        "but never executes any mesh modification automatically."
    ),
    ApprovalMode.APPROVE_EACH: (
        "Approve Each: Requires your explicit confirmation before previewing or applying "
        "every eligible repair. Safety and rollback gates always remain active."
    ),
    ApprovalMode.SUPERVISED_AUTO_SAFE: (
        "Supervised Auto Safe (T0 Only): Automatically runs low-risk hygiene operations "
        "(degenerate collapse, seam-safe weld, normal recalc). T1/T2 still require manual review."
    ),
    ApprovalMode.BOUNDED_AUTO_VERIFIED: (
        "Bounded Auto Verified (T0–T1): Runs verified T0/T1 operations within your step, "
        "time, and disk budgets. T2 shape edits ALWAYS require explicit per-operation approval."
    ),
}

# User-selectable modes exposed in the desktop UI (CONTROLLED_VALIDATION_T2 is fixture-only)
UI_APPROVAL_MODES: tuple[ApprovalMode, ...] = (
    ApprovalMode.SUGGEST_ONLY,
    ApprovalMode.APPROVE_EACH,
    ApprovalMode.SUPERVISED_AUTO_SAFE,
    ApprovalMode.BOUNDED_AUTO_VERIFIED,
)


class TimelineEntry(BaseModel):
    """Persistent checkpoint node in the branching refinement history."""

    id: str = Field(default_factory=lambda: new_id("ckpt"))
    session_id: str = ""
    parent_id: str = ""
    label: str
    is_original: bool = False
    mesh_path: str
    blend_path: str = ""
    mesh_sha256: str = ""
    operation_name: str = ""
    operation_summary: str = ""
    target_region: str = "Global"
    risk_tier: str = ""
    outcome: str = RepairOutcome.UNCHANGED.value
    approval_source: str = "original"
    metrics_before: dict[str, Any] = Field(default_factory=dict)
    metrics_after: dict[str, Any] = Field(default_factory=dict)
    evidence_image_path: str = ""
    created_at: str = Field(default_factory=utc_now_iso)


class RejectionEntry(BaseModel):
    """Recorded rejected or rolled-back proposal attempt."""

    id: str = Field(default_factory=lambda: new_id("rej"))
    session_id: str = ""
    cluster_id: str = ""
    defect_class: str = ""
    operation_name: str = ""
    risk_tier: str = ""
    outcome: str = RepairOutcome.REJECTED.value
    reason: str = ""
    metrics: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utc_now_iso)


class ProposalViewItem(BaseModel):
    """UI-ready consolidated defect + repair proposal + authority status."""

    proposal_id: str
    cluster_key: str
    cluster_id: str
    title: str
    description: str
    defect_class: str
    region_label: str
    primary_view: str = ""
    severity: str = "medium"
    source_label: str = "Geometry"
    is_ai_only: bool = False
    evidence_tier: str
    evidence_quality: str
    localization_class: str
    confidence: float = 0.0
    operation_name: str = ""
    operation_label: str = ""
    risk_tier: str = ""
    expected_improvement: str = ""
    protected_summary: str = "Surrounding geometry, thin details & original asset"
    eligible: bool = False
    authorized_now: bool = False
    blocking_reasons: list[str] = Field(default_factory=list)
    user_status: Literal["open", "dismissed", "intentional", "repaired", "partial", "rejected", "stale"] = "open"
    outcome: str = RepairOutcome.UNCHANGED.value
    stale: bool = False
    stale_reason: str = ""
    base_mesh_sha256: str = ""
    bbox_2d_norm: list[float] | None = None
    clay_bbox_2d_norm: list[float] | None = None
    bounds_3d_gltf: list[list[float]] | None = None
    ref_image_path: str = ""
    clay_image_path: str = ""
    overlay_image_path: str = ""
    ai_notes: list[str] = Field(default_factory=list)
    surface_diagnostics: dict[str, Any] = Field(default_factory=dict)
    cluster: DefectCluster | None = None
    proposal: RepairProposal | None = None
    decision: AuthorizationDecision | None = None


class RepairPreviewResult(BaseModel):
    """Isolated non-destructive preview generated before permanent acceptance."""

    preview_id: str = Field(default_factory=lambda: new_id("prev"))
    proposal_id: str
    cluster_id: str
    defect_class: str
    operation_name: str
    risk_tier: str
    base_mesh_path: str
    base_mesh_sha256: str
    preview_glb_path: str = ""
    preview_blend_path: str = ""
    outcome: RepairOutcome = RepairOutcome.UNCHANGED
    can_accept: bool = False
    approval_source: str = "human_approved"
    metrics_before: dict[str, Any] = Field(default_factory=dict)
    metrics_after: dict[str, Any] = Field(default_factory=dict)
    remaining_discrepancies: list[str] = Field(default_factory=list)
    category_checks: list[dict[str, Any]] = Field(default_factory=list)
    rejection_reasons: list[str] = Field(default_factory=list)
    operation_ms: float = 0.0
    render_ms: float = 0.0
    eval_ms: float = 0.0
    evidence_overlay_path: str = ""
    created_at: str = Field(default_factory=utc_now_iso)


class InteractiveSessionConfig(BaseModel):
    """User-configurable bounds for a supervised refinement session."""

    scope: Literal["whole_model", "selected_region"] = "whole_model"
    selected_proposal_id: str = ""
    max_iterations: int = Field(default=6, ge=1, le=20)
    max_wall_seconds: float = Field(default=180.0, gt=5.0, le=3600.0)
    max_accepted_ops: int = Field(default=4, ge=1, le=25)
    max_disk_mb: float = Field(default=1024.0, ge=64.0, le=16384.0)
    render_resolution: int = Field(default=512, ge=512, le=1024)


class SessionProgressSnapshot(BaseModel):
    """Live telemetry snapshot emitted to the Refine UI during background work."""

    phase: str = "idle"
    current_operation: str = ""
    current_defect: str = ""
    iteration: int = 0
    max_iterations: int = 0
    progress_pct: int = 0
    elapsed_seconds: float = 0.0
    eta_seconds: float | None = None
    accepted_count: int = 0
    rejected_count: int = 0
    remaining_defects: int = 0
    worker_rss_mb: float = 0.0
    worker_jobs: int = 0
    worker_recycles: int = 0
    sandbox_disk_mb: float = 0.0


def _collect_project_references(project: ProjectManager) -> dict[str, Path]:
    refs: dict[str, Path] = {}
    for ref in project.metadata.references:
        slot = ref.slot.value
        if slot not in ("front", "back", "left", "right"):
            continue
        p = project.root_dir / ref.processed_rel_path
        if p.exists():
            refs[slot] = p
    return refs


def _geo_summary_dict(geo: GeometryInspectionResult, comp: ReferenceComparisonSummary | None = None) -> dict[str, Any]:
    d: dict[str, Any] = {
        "vertex_count": geo.render_vertex_count or geo.vertex_count,
        "geometric_vertex_count": geo.geometric_vertex_count or geo.vertex_count,
        "face_count": geo.face_count,
        "triangle_count": geo.triangle_count,
        "degenerate_triangles": geo.degenerate_triangle_count,
        "duplicate_vertices": geo.duplicate_vertex_count,
        "non_manifold_edges": geo.geometric_non_manifold_edge_count or geo.non_manifold_edge_count,
        "boundary_loops": geo.geometric_boundary_loop_count or geo.boundary_loop_count,
        "inconsistent_normals": geo.geometric_inconsistent_normal_edge_count or geo.inconsistent_normal_edge_count,
        "small_floaters": geo.geometric_small_floater_count or geo.small_floater_count,
        "components": geo.geometric_disconnected_components or geo.disconnected_components,
        "has_normals_attr": geo.has_vertex_normals_attr,
        "file_size_bytes": geo.file_size_bytes,
    }
    if comp is not None and comp.views:
        d["mean_iou"] = round(float(comp.mean_silhouette_iou), 4)
        for vr in comp.views:
            d[f"iou_{vr.view}"] = round(float(vr.silhouette_iou), 4)
    return d


def _severity_for_cluster(c: DefectCluster) -> str:
    if c.evidence_tier == EvidenceTier.TIER_3_AI_OBSERVATION:
        return "informational"
    if c.defect_class in ("invalid_coordinates", "filled_opening", "non_manifold"):
        return "high"
    if c.defect_class in ("degenerate_triangles", "inconsistent_normals", "contour_deviation", "duplicated_asymmetry"):
        return "medium"
    if c.defect_class in ("excess_silhouette", "missing_silhouette"):
        return "high" if c.area_ratio >= 0.08 else "medium"
    return "low"


def _expected_improvement_text(dcls: str, geo: GeometryInspectionResult) -> str:
    if dcls == "degenerate_triangles":
        return f"Collapse {geo.degenerate_triangle_count} zero-area triangle(s) without opening holes."
    if dcls == "duplicate_vertices":
        return f"Safely weld {geo.duplicate_vertex_count} duplicate position(s) preserving seams & materials."
    if dcls == "inconsistent_normals":
        return f"Fix outward winding across {geo.inconsistent_normal_edge_count} inconsistent edge(s)."
    if dcls == "boundary_holes":
        return f"Cap up to {geo.boundary_loop_count} small unintended boundary loop(s)."
    if dcls == "small_floaters":
        return "Remove tiny unreferenced specks while keeping symmetric/intentional parts."
    if dcls == "contour_deviation":
        return "Shift/bend contour toward reference while preserving thickness (NOT trimming)."
    if dcls == "filled_opening":
        return "Restore through-opening silhouette visible in aligned reference."
    if dcls in ("excess_silhouette", "missing_silhouette"):
        return "Reduce silhouette discrepancy against aligned orthographic reference."
    return "Review evidence before selecting an operation."


class InteractiveRefinementSession:
    """Stateful, persistent refinement workspace controller decoupled from Qt widgets."""

    def __init__(
        self,
        *,
        blender_executable: str = "",
        render_worker: ManagedRenderWorker | None = None,
        approval_mode: ApprovalMode = ApprovalMode.SUGGEST_ONLY,
        render_resolution: int = 512,
        geo_config: GeometryCheckConfig | None = None,
    ) -> None:
        self.blender_executable = blender_executable
        self.render_worker = render_worker or ManagedRenderWorker(blender_executable=blender_executable)
        self.approval_mode: ApprovalMode = approval_mode
        self.render_resolution = render_resolution
        self.geo_config = geo_config or GeometryCheckConfig()

        self.project: ProjectManager | None = None
        self.session_id: str = ""
        self.original_mesh_path: Path | None = None
        self.original_sha256: str = ""
        self.active_mesh_path: Path | None = None
        self.active_mesh_sha256: str = ""
        self.active_checkpoint_id: str = ""
        self.is_isolated_validation_fixture: bool = False
        self.known_aligned_camera: bool = False

        self.budget = RefinementBudget()
        self.tracker = CorrectionAttemptTracker(max_attempts_per_target=self.budget.max_attempts_per_cluster)

        self.timeline: list[TimelineEntry] = []
        self.rejections: list[RejectionEntry] = []
        self.proposals: list[ProposalViewItem] = []
        self.protected_regions: list[ProtectedRegionSpec] = []
        self.user_statuses: dict[str, str] = {}
        self.active_preview: RepairPreviewResult | None = None
        self._last_geo: GeometryInspectionResult | None = None
        self._last_comp: ReferenceComparisonSummary | None = None
        self._last_ren: InspectionRenderResult | None = None
        self._lock = threading.RLock()

    @property
    def _state_file(self) -> Path | None:
        if self.project is None:
            return None
        return self.project.refinement_work_dir / "workspace_state.json"

    @property
    def _checkpoints_store_dir(self) -> Path | None:
        if self.project is None:
            return None
        d = self.project.refinement_work_dir / "timeline_checkpoints"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def initialize_for_mesh(
        self,
        project: ProjectManager,
        mesh_path: str | Path,
        *,
        is_isolated_validation_fixture: bool = False,
        known_aligned_camera: bool = False,
        reference_paths_override: dict[str, Path] | None = None,
    ) -> None:
        """Bind session to a project & immutable original mesh, restoring persisted history."""
        with self._lock:
            self.project = project
            self.is_isolated_validation_fixture = is_isolated_validation_fixture
            self.known_aligned_camera = known_aligned_camera
            self._ref_override = dict(reference_paths_override) if reference_paths_override else None
            src = Path(mesh_path).resolve()
            if not src.exists():
                raise FileNotFoundError(f"Mesh not found: {src}")

            self.original_mesh_path = src
            self.original_sha256 = compute_file_sha256(src)
            self.session_id = f"rsess_{src.stem[:24]}_{self.original_sha256[:10]}"
            self.active_preview = None
            self.proposals = []
            self._last_geo = None
            self._last_comp = None
            self._last_ren = None

            self._load_workspace_state()
            self._reload_history_from_db()

            # Ensure immutable root original entry exists in persistent timeline
            orig_entry = next((e for e in self.timeline if e.is_original), None)
            if orig_entry is None:
                orig_entry = TimelineEntry(
                    id=f"orig_{self.original_sha256[:12]}",
                    session_id=self.session_id,
                    parent_id="",
                    label="Original Asset (Immutable)",
                    is_original=True,
                    mesh_path=str(src),
                    mesh_sha256=self.original_sha256,
                    operation_name="import_original",
                    operation_summary="Immutable baseline source asset",
                    target_region="Global",
                    outcome=RepairOutcome.UNCHANGED.value,
                    approval_source="original",
                )
                self._persist_timeline_entry(orig_entry)
                self.timeline.insert(0, orig_entry)

            # Restore active checkpoint if it still exists on disk; otherwise fallback to original
            cur = next((e for e in self.timeline if e.id == self.active_checkpoint_id), None)
            if cur is None or not Path(cur.mesh_path).exists():
                cur = orig_entry
            self.active_checkpoint_id = cur.id
            self.active_mesh_path = Path(cur.mesh_path).resolve()
            self.active_mesh_sha256 = compute_file_sha256(self.active_mesh_path)
            self._save_workspace_state()

    def _get_references(self) -> dict[str, Path]:
        if getattr(self, "_ref_override", None):
            return {k: v for k, v in self._ref_override.items() if Path(v).exists()}
        if self.project is None:
            return {}
        return _collect_project_references(self.project)

    def _load_workspace_state(self) -> None:
        sf = self._state_file
        self.user_statuses = {}
        self.protected_regions = []
        self.active_checkpoint_id = ""
        if sf is None or not sf.exists():
            return
        try:
            data = json.loads(sf.read_text(encoding="utf-8"))
            all_sessions = data.get("sessions") or {}
            sd = all_sessions.get(self.session_id) or {}
            self.user_statuses = dict(sd.get("user_statuses") or {})
            self.active_checkpoint_id = str(sd.get("active_checkpoint_id") or "")
            raw_prot = sd.get("protected_regions") or []
            self.protected_regions = [ProtectedRegionSpec.model_validate(p) for p in raw_prot]
            if sd.get("approval_mode"):
                try:
                    mode = ApprovalMode(str(sd["approval_mode"]))
                    if mode in UI_APPROVAL_MODES or self.is_isolated_validation_fixture:
                        self.approval_mode = mode
                except ValueError:
                    pass
        except Exception as exc:
            logger.warning("Failed loading refine workspace state: %s", exc)

    def _save_workspace_state(self) -> None:
        sf = self._state_file
        if sf is None or not self.session_id:
            return
        data: dict[str, Any] = {}
        if sf.exists():
            try:
                data = json.loads(sf.read_text(encoding="utf-8"))
            except Exception:
                data = {}
        sessions = data.setdefault("sessions", {})
        sessions[self.session_id] = {
            "active_checkpoint_id": self.active_checkpoint_id,
            "approval_mode": self.approval_mode.value,
            "user_statuses": dict(self.user_statuses),
            "protected_regions": [p.model_dump(mode="json") for p in self.protected_regions],
            "updated_at": utc_now_iso(),
        }
        atomic_write_text(sf, json.dumps(data, indent=2), keep_backup=True)

    def _reload_history_from_db(self) -> None:
        if self.project is None:
            self.timeline = []
            self.rejections = []
            return
        rows = self.project.db.list_timeline_entries(session_id=self.session_id, limit=200)
        self.timeline = [
            TimelineEntry(
                id=str(r["id"]),
                session_id=str(r["session_id"]),
                parent_id=str(r["parent_id"]),
                label=str(r["label"]),
                is_original=bool(r["is_original"]),
                mesh_path=str(r["mesh_path"]),
                blend_path=str(r["blend_path"]),
                mesh_sha256=str(r["mesh_sha256"]),
                operation_name=str(r["operation_name"]),
                operation_summary=str(r["operation_summary"]),
                target_region=str(r["target_region"]),
                risk_tier=str(r["risk_tier"]),
                outcome=str(r["outcome"]),
                approval_source=str(r["approval_source"]),
                metrics_before=json.loads(r["metrics_before_json"] or "{}"),
                metrics_after=json.loads(r["metrics_after_json"] or "{}"),
                evidence_image_path=str(r["evidence_image_path"]),
                created_at=str(r["created_at"]),
            )
            for r in rows
        ]
        rejs = self.project.db.list_refinement_rejections(session_id=self.session_id, limit=200)
        self.rejections = [
            RejectionEntry(
                id=str(r["id"]),
                session_id=str(r["session_id"]),
                cluster_id=str(r["cluster_id"]),
                defect_class=str(r["defect_class"]),
                operation_name=str(r["operation_name"]),
                risk_tier=str(r["risk_tier"]),
                outcome=str(r["outcome"]),
                reason=str(r["reason"]),
                metrics=json.loads(r["metrics_json"] or "{}"),
                created_at=str(r["created_at"]),
            )
            for r in rejs
        ]

    def _persist_timeline_entry(self, entry: TimelineEntry) -> None:
        if self.project is None:
            return
        self.project.db.upsert_timeline_entry(
            {
                "id": entry.id,
                "session_id": entry.session_id,
                "parent_id": entry.parent_id,
                "label": entry.label,
                "is_original": entry.is_original,
                "mesh_path": entry.mesh_path,
                "blend_path": entry.blend_path,
                "mesh_sha256": entry.mesh_sha256,
                "operation_name": entry.operation_name,
                "operation_summary": entry.operation_summary,
                "target_region": entry.target_region,
                "risk_tier": entry.risk_tier,
                "outcome": entry.outcome,
                "approval_source": entry.approval_source,
                "metrics_before_json": json.dumps(entry.metrics_before),
                "metrics_after_json": json.dumps(entry.metrics_after),
                "evidence_image_path": entry.evidence_image_path,
                "created_at": entry.created_at,
            }
        )

    def _persist_rejection(self, rej: RejectionEntry) -> None:
        if self.project is None:
            return
        self.project.db.add_refinement_rejection(
            {
                "id": rej.id,
                "session_id": rej.session_id,
                "cluster_id": rej.cluster_id,
                "defect_class": rej.defect_class,
                "operation_name": rej.operation_name,
                "risk_tier": rej.risk_tier,
                "outcome": rej.outcome,
                "reason": rej.reason,
                "metrics_json": json.dumps(rej.metrics),
                "created_at": rej.created_at,
            }
        )

    def verify_original_intact(self) -> tuple[bool, str]:
        if self.original_mesh_path is None or not self.original_mesh_path.exists():
            return False, "missing"
        cur = compute_file_sha256(self.original_mesh_path)
        return (cur == self.original_sha256), cur

    def set_approval_mode(self, mode: ApprovalMode) -> None:
        with self._lock:
            if mode == ApprovalMode.CONTROLLED_VALIDATION_T2 and not self.is_isolated_validation_fixture:
                raise PermissionError("CONTROLLED_VALIDATION_T2 is restricted to isolated validation fixtures.")
            self.approval_mode = mode
            self._recompute_authorizations()
            self._save_workspace_state()

    def _recompute_authorizations(self) -> None:
        for item in self.proposals:
            if item.cluster is None or item.proposal is None:
                item.authorized_now = False
                continue
            al_res = (
                check_reference_alignment_compatibility(
                    self._last_comp,
                    item.cluster.corroborating_views or ([item.cluster.primary_view] if item.cluster.primary_view else None),
                    known_aligned_camera=self.known_aligned_camera,
                )
                if item.proposal.requires_reference_alignment
                else None
            )
            dec = authorize_repair(
                item.cluster,
                item.proposal,
                self.approval_mode,
                self.tracker,
                self.budget,
                alignment_result=al_res,
                is_isolated_validation_fixture=self.is_isolated_validation_fixture,
            )
            item.decision = dec
            item.blocking_reasons = list(dec.blocking_reasons)
            if item.stale:
                item.authorized_now = False
                if "proposal_stale" not in item.blocking_reasons:
                    item.blocking_reasons.insert(0, f"proposal_stale:{item.stale_reason or 'mesh_changed'}")
            else:
                item.authorized_now = bool(dec.authorized)

    def mark_finding_status(self, cluster_key: str, status: Literal["open", "dismissed", "intentional"]) -> None:
        with self._lock:
            self.user_statuses[cluster_key] = status
            for item in self.proposals:
                if item.cluster_key == cluster_key:
                    item.user_status = status
            self._save_workspace_state()

    def add_protected_region(self, spec: ProtectedRegionSpec) -> None:
        with self._lock:
            self.protected_regions = [p for p in self.protected_regions if p.region_id != spec.region_id]
            self.protected_regions.append(spec)
            self._save_workspace_state()

    def remove_protected_region(self, region_id: str) -> None:
        with self._lock:
            self.protected_regions = [p for p in self.protected_regions if p.region_id != region_id]
            self._save_workspace_state()

    def invalidate_proposals(self, reason: str = "mesh_changed") -> None:
        with self._lock:
            self.active_preview = None
            for item in self.proposals:
                item.stale = True
                item.stale_reason = reason
                item.user_status = "stale" if item.user_status == "open" else item.user_status
                item.authorized_now = False
                if not any(r.startswith("proposal_stale") for r in item.blocking_reasons):
                    item.blocking_reasons.insert(0, f"proposal_stale:{reason}")

    def inspect_current(
        self,
        *,
        cancel_event: threading.Event | None = None,
        progress_cb: Callable[[SessionProgressSnapshot], None] | None = None,
        skip_renders: bool = False,
        extra_ai_findings: list[InspectionFinding] | None = None,
    ) -> list[ProposalViewItem]:
        """Inspect active mesh, consolidate findings, detect Drake-style shifts, and build proposals."""
        if self.project is None or self.active_mesh_path is None:
            raise RuntimeError("Refine session is not initialized with a project and mesh.")
        t0 = time.monotonic()

        def _emit(phase: str, pct: int, msg: str) -> None:
            if progress_cb is not None:
                tel = self.render_worker.telemetry()
                progress_cb(
                    SessionProgressSnapshot(
                        phase=phase,
                        current_operation=msg,
                        progress_pct=pct,
                        elapsed_seconds=round(time.monotonic() - t0, 2),
                        worker_rss_mb=float(tel.get("current_rss_mb", 0.0)),
                        worker_jobs=int(tel.get("jobs_completed", 0)),
                        worker_recycles=int(tel.get("recycle_count", 0)),
                    )
                )

        _emit("inspecting", 15, "Analyzing mesh topology & surface quality…")
        geo = inspect_mesh_geometry(self.active_mesh_path, config=self.geo_config, cancel_event=cancel_event)
        geo_findings = geometry_result_to_findings(geo)

        refs = self._get_references()
        comp: ReferenceComparisonSummary | None = None
        ren: InspectionRenderResult | None = None
        vlm_findings: list[InspectionFinding] = list(extra_ai_findings or [])
        if not vlm_findings and self.project is not None:
            try:
                saved = list_project_reports(self.project, limit=1)
                if saved and saved[0][1] is not None:
                    vlm_findings = [
                        f for f in saved[0][1].findings if f.source_type.value == "ai_visual_inference"
                    ]
            except Exception:
                pass

        if refs and not skip_renders and self.blender_executable and Path(self.blender_executable).exists():
            _emit("rendering", 40, f"Rendering {len(refs)} orthographic view(s)…")
            render_cache = self.project.root_dir / "renders" / "inspection_cache"
            overlay_dir = self.project.refinement_work_dir / "overlays" / self.active_mesh_sha256[:12]
            rcfg = InspectionRenderConfig(
                views=list(CORE_ORTHO_VIEWS),
                passes=["clay", "silhouette", "depth", "normal"],
                resolution=self.render_resolution,
                camera_type="ORTHO",
                transparent_bg=True,
            )
            ren = render_inspection_for_mesh(
                self.active_mesh_path,
                self.blender_executable,
                render_cache,
                config=rcfg,
                cancel_event=cancel_event,
                render_bridge=self.render_worker,
            )
            _emit("comparing", 70, "Comparing silhouettes & detecting paired contour shifts…")
            comp = compare_references_to_renders(refs, ren.files, overlay_dir)
            hyb = fuse_hybrid_evidence(
                tier="quick_deterministic",
                geometry_findings=geo_findings,
                comparison=comp,
                render_result=ren,
                reference_paths=refs,
                mesh_path=self.active_mesh_path,
                vlm_findings=vlm_findings,
                cancel_event=cancel_event,
            )
            all_findings = hyb.findings
        else:
            all_findings = list(geo_findings) + vlm_findings

        _emit("clustering", 85, "Consolidating defects & checking authority gates…")
        clusters = consolidate_findings_to_clusters(
            all_findings,
            geometry=geo,
            comparison=comp,
            mesh_version_id=self.active_mesh_sha256[:12],
        )

        # Build UI proposal items sorted by deterministic priority
        ordered = sorted(
            clusters,
            key=lambda c: (
                0 if c.evidence_tier == EvidenceTier.TIER_1_VERIFIED else (1 if c.evidence_tier == EvidenceTier.TIER_2_SUSPECTED else 2),
                _DEFECT_PRIORITY_ORDER.get(c.defect_class, 99),
            ),
        )

        items: list[ProposalViewItem] = []
        for idx, cls in enumerate(ordered, start=1):
            ckey = f"{cls.defect_class}:{cls.primary_view}:{cls.anatomical_side}"
            cands = _propose_repairs_for_cluster(
                cls,
                self.active_mesh_path,
                ren,
                comp,
                self.protected_regions,
                geo,
            )
            prop = cands[0] if cands else None
            # For pure advisory AI findings or informational items without an op, keep visible in queue!
            is_ai = cls.evidence_tier == EvidenceTier.TIER_3_AI_OBSERVATION
            al_res = (
                check_reference_alignment_compatibility(
                    comp,
                    cls.corroborating_views or ([cls.primary_view] if cls.primary_view else None),
                    known_aligned_camera=self.known_aligned_camera,
                )
                if (prop is not None and prop.requires_reference_alignment)
                else None
            )
            dec: AuthorizationDecision | None = None
            blocking: list[str] = []
            eligible = False
            authorized_now = False
            if prop is not None:
                dec = authorize_repair(
                    cls,
                    prop,
                    self.approval_mode,
                    self.tracker,
                    self.budget,
                    alignment_result=al_res,
                    is_isolated_validation_fixture=self.is_isolated_validation_fixture,
                )
                blocking = list(dec.blocking_reasons)
                eligible = bool(dec.eligible_for_suggestion) and not is_ai
                authorized_now = bool(dec.authorized)
            else:
                blocking = ["ai_observation_advisory_only" if is_ai else "no_automated_operation_for_class"]

            # Resolve evidence images & inverse-registered clay ROI bbox
            ref_p = str(refs.get(cls.primary_view, "")) if cls.primary_view else ""
            clay_p = ""
            ov_p = ""
            clay_bbox: list[float] | None = None
            if ren is not None and cls.primary_view:
                cp = ren.get_pass(cls.primary_view, "clay")
                clay_p = str(cp) if cp else ""
            if comp is not None and cls.primary_view:
                vr = next((v for v in comp.views if v.view == cls.primary_view), None)
                if vr is not None:
                    ov_p = vr.overlay_path
                    if cls.bbox_2d_norm and len(cls.bbox_2d_norm) == 4:
                        try:
                            from PIL import Image as _PILImage

                            with _PILImage.open(vr.reference_path) as _rim:
                                ref_shape = (_rim.height, _rim.width)
                            ren_target = vr.silhouette_path if (vr.silhouette_path and Path(vr.silhouette_path).exists()) else vr.render_path
                            with _PILImage.open(ren_target) as _mim:
                                ren_shape = (_mim.height, _mim.width)
                            clay_bbox = map_ref_bbox_to_render_bbox(
                                cls.bbox_2d_norm,
                                vr.registration,
                                ref_shape,
                                ren_shape,
                            )
                        except Exception:
                            clay_bbox = list(cls.bbox_2d_norm)

            src_lbl = (
                "AI Advisory"
                if is_ai
                else ("Measured Geometry" if cls.evidence_quality.value == "measured_exact" else "Reference CV")
            )
            saved_st = self.user_statuses.get(ckey, "open")
            user_st: Any = saved_st if saved_st in ("open", "dismissed", "intentional") else "open"
            prot_sum = (
                ", ".join(p.label for p in self.protected_regions)
                if self.protected_regions
                else "Surrounding surfaces, thin details & original asset"
            )
            items.append(
                ProposalViewItem(
                    proposal_id=prop.proposal_id if prop is not None else f"adv_{idx:03d}_{cls.cluster_id}",
                    cluster_key=ckey,
                    cluster_id=cls.cluster_id,
                    title=_FRIENDLY_DEFECT_TITLES.get(cls.defect_class, cls.defect_class.replace("_", " ").title()),
                    description=cls.description or (prop.rationale if prop else ""),
                    defect_class=cls.defect_class,
                    region_label=cls.region_label,
                    primary_view=cls.primary_view,
                    severity=_severity_for_cluster(cls),
                    source_label=src_lbl,
                    is_ai_only=is_ai,
                    evidence_tier=cls.evidence_tier.value,
                    evidence_quality=cls.evidence_quality.value,
                    localization_class=cls.localization_class.value,
                    confidence=round(float(cls.detector_confidence), 3),
                    operation_name=prop.operation_name if prop else "",
                    operation_label=_FRIENDLY_OP_LABELS.get(prop.operation_name, prop.operation_name) if prop else "Advisory only",
                    risk_tier=prop.risk_tier.value if prop else "",
                    expected_improvement=_expected_improvement_text(cls.defect_class, geo),
                    protected_summary=prot_sum,
                    eligible=eligible,
                    authorized_now=authorized_now,
                    blocking_reasons=blocking,
                    user_status=user_st,
                    stale=False,
                    base_mesh_sha256=self.active_mesh_sha256,
                    bbox_2d_norm=cls.bbox_2d_norm,
                    clay_bbox_2d_norm=clay_bbox,
                    bounds_3d_gltf=cls.bounds_3d_gltf,
                    ref_image_path=ref_p,
                    clay_image_path=clay_p,
                    overlay_image_path=ov_p,
                    ai_notes=list(cls.ai_notes),
                    cluster=cls,
                    proposal=prop,
                    decision=dec,
                )
            )

        with self._lock:
            self._last_geo = geo
            self._last_comp = comp
            self._last_ren = ren
            self.proposals = items
            self.active_preview = None
            self._save_workspace_state()

        _emit("ready", 100, f"Found {len(items)} finding(s).")
        return items

    def generate_preview(
        self,
        proposal_id: str,
        *,
        explicit_human_approval: bool = False,
        approval_note: str = "",
        cancel_event: threading.Event | None = None,
    ) -> RepairPreviewResult:
        """Execute one repair proposal inside an isolated candidate dir WITHOUT modifying active mesh."""
        if self.project is None or self.active_mesh_path is None:
            raise RuntimeError("Session not initialized.")
        item = next((p for p in self.proposals if p.proposal_id == proposal_id), None)
        if item is None:
            raise KeyError(f"Proposal not found: {proposal_id}")
        if item.stale or item.base_mesh_sha256 != self.active_mesh_sha256:
            return RepairPreviewResult(
                proposal_id=proposal_id,
                cluster_id=item.cluster_id,
                defect_class=item.defect_class,
                operation_name=item.operation_name,
                risk_tier=item.risk_tier,
                base_mesh_path=str(self.active_mesh_path),
                base_mesh_sha256=self.active_mesh_sha256,
                outcome=RepairOutcome.REJECTED,
                can_accept=False,
                rejection_reasons=["proposal_stale:active_mesh_changed_reinspect_required"],
            )
        if item.is_ai_only or item.evidence_tier == EvidenceTier.TIER_3_AI_OBSERVATION.value:
            return RepairPreviewResult(
                proposal_id=proposal_id,
                cluster_id=item.cluster_id,
                defect_class=item.defect_class,
                operation_name=item.operation_name,
                risk_tier=item.risk_tier,
                base_mesh_path=str(self.active_mesh_path),
                base_mesh_sha256=self.active_mesh_sha256,
                outcome=RepairOutcome.REJECTED,
                can_accept=False,
                rejection_reasons=["ai_only_never_authorized"],
            )
        if item.proposal is None or item.cluster is None:
            return RepairPreviewResult(
                proposal_id=proposal_id,
                cluster_id=item.cluster_id,
                defect_class=item.defect_class,
                operation_name=item.operation_name,
                risk_tier=item.risk_tier,
                base_mesh_path=str(self.active_mesh_path),
                base_mesh_sha256=self.active_mesh_sha256,
                outcome=RepairOutcome.REJECTED,
                can_accept=False,
                rejection_reasons=["no_executable_proposal"],
            )

        risk_tier = OPERATION_RISK_TIERS.get(item.proposal.operation_name, OperationRiskTier.T4)
        if risk_tier in (OperationRiskTier.T3, OperationRiskTier.T4):
            return RepairPreviewResult(
                proposal_id=proposal_id,
                cluster_id=item.cluster_id,
                defect_class=item.defect_class,
                operation_name=item.operation_name,
                risk_tier=risk_tier.value,
                base_mesh_path=str(self.active_mesh_path),
                base_mesh_sha256=self.active_mesh_sha256,
                outcome=RepairOutcome.REJECTED,
                can_accept=False,
                rejection_reasons=[f"risk_tier_unavailable:{risk_tier.value}"],
            )

        # Enforce approval mode: real-world T2 ALWAYS requires explicit per-operation human approval
        if self.approval_mode == ApprovalMode.SUGGEST_ONLY and not explicit_human_approval:
            return RepairPreviewResult(
                proposal_id=proposal_id,
                cluster_id=item.cluster_id,
                defect_class=item.defect_class,
                operation_name=item.operation_name,
                risk_tier=risk_tier.value,
                base_mesh_path=str(self.active_mesh_path),
                base_mesh_sha256=self.active_mesh_sha256,
                outcome=RepairOutcome.REQUIRES_HUMAN_REVIEW,
                can_accept=False,
                rejection_reasons=["suggest_only_mode:explicit_approval_required"],
            )
        if risk_tier == OperationRiskTier.T2 and not self.is_isolated_validation_fixture and not explicit_human_approval:
            return RepairPreviewResult(
                proposal_id=proposal_id,
                cluster_id=item.cluster_id,
                defect_class=item.defect_class,
                operation_name=item.operation_name,
                risk_tier=risk_tier.value,
                base_mesh_path=str(self.active_mesh_path),
                base_mesh_sha256=self.active_mesh_sha256,
                outcome=RepairOutcome.REQUIRES_HUMAN_REVIEW,
                can_accept=False,
                rejection_reasons=["t2_requires_explicit_human_approval"],
            )

        # Verify immutable original integrity before running Blender
        orig_ok, orig_sha = self.verify_original_intact()
        if not orig_ok:
            raise RuntimeError(f"Immutable original SHA-256 mismatch before preview (got {orig_sha}).")

        # Run inside isolated dry-run WorkingCopySandbox + RepairTransaction
        run_id = f"prev_{int(time.time() * 1000)}"
        work_root = self.project.refinement_work_dir / "previews"
        sandbox = WorkingCopySandbox(
            work_root=work_root,
            run_id=run_id,
            original_mesh_path=self.active_mesh_path,
            immutable_dirs=[self.project.generated_raw_meshes_dir],
        )
        before_geo = self._last_geo or inspect_mesh_geometry(self.active_mesh_path, config=self.geo_config)
        refs = self._get_references()
        need_render = bool(refs) and risk_tier == OperationRiskTier.T2
        render_bridge = self.render_worker.acquire_bridge(self.blender_executable) if need_render else None

        op_bridge = BlenderBridge()
        try:
            op_bridge.launch_and_connect(self.blender_executable, mode=BlenderMode.BACKGROUND, startup_timeout=30.0)
            tx = RepairTransaction(
                bridge=op_bridge,
                blender_executable=self.blender_executable,
                sandbox=sandbox,
                run_id=run_id,
                step_index=1,
                cluster=item.cluster,
                proposal=item.proposal,
                attempt_number=1,
                before_geo=before_geo,
                original_geo=before_geo,
                before_comp=self._last_comp,
                original_comp=self._last_comp,
                before_renders=self._last_ren,
                reference_paths=refs,
                protected_regions=self.protected_regions,
                db=self.project.db,
                operation_timeout_seconds=self.budget.operation_timeout_seconds,
                render_resolution=self.render_resolution,
                cancel_event=cancel_event,
                skip_post_render=not need_render,
                allow_partial_repair_acceptance=True,
                dry_run_no_commit=True,
                preserve_candidate_glb=True,
                geo_config=self.geo_config,
                render_bridge=render_bridge,
                known_aligned_camera=self.known_aligned_camera,
            )
            step, verdict = tx.execute()
            if need_render:
                self.render_worker.record_job_completed(f"preview:{item.defect_class}")
        finally:
            op_bridge.disconnect(graceful=True)
            if need_render:
                self.render_worker.release_bridge()
                self.render_worker.maybe_recycle_at_boundary()

        after_geo = tx.after_geo or before_geo
        after_comp = tx.after_comp
        can_accept = bool(verdict is not None and verdict.accepted and tx.saved_candidate_glb_path and tx.saved_candidate_glb_path.exists())
        cats = [c.model_dump() for c in verdict.category_checks] if verdict is not None else []
        rej_reasons = list(verdict.rejection_reasons) if verdict is not None else ([step.rollback_reason] if step.rollback_reason else [])
        rem_disc: list[str] = []
        if verdict is not None and verdict.completion_eval is not None:
            rem_disc = list(verdict.completion_eval.unmet_criteria)

        ov_path = ""
        if after_comp is not None and item.primary_view:
            vr = next((v for v in after_comp.views if v.view == item.primary_view), None)
            if vr is not None:
                ov_path = vr.overlay_path

        approval_src = (
            f"test_only_approval({approval_note})"
            if (self.is_isolated_validation_fixture and explicit_human_approval)
            else ("human_approved" if explicit_human_approval else f"auto_{self.approval_mode.value}")
        )
        preview = RepairPreviewResult(
            proposal_id=proposal_id,
            cluster_id=item.cluster_id,
            defect_class=item.defect_class,
            operation_name=item.operation_name,
            risk_tier=risk_tier.value,
            base_mesh_path=str(self.active_mesh_path),
            base_mesh_sha256=self.active_mesh_sha256,
            preview_glb_path=str(tx.saved_candidate_glb_path) if tx.saved_candidate_glb_path else "",
            preview_blend_path=str(tx.saved_candidate_blend_path) if tx.saved_candidate_blend_path else "",
            outcome=verdict.outcome if verdict is not None else step.outcome,
            can_accept=can_accept,
            approval_source=approval_src,
            metrics_before=_geo_summary_dict(before_geo, self._last_comp),
            metrics_after=_geo_summary_dict(after_geo, after_comp),
            remaining_discrepancies=rem_disc,
            category_checks=cats,
            rejection_reasons=rej_reasons,
            operation_ms=step.operation_ms,
            render_ms=step.render_ms,
            eval_ms=step.eval_ms,
            evidence_overlay_path=ov_path,
        )
        with self._lock:
            self.active_preview = preview
        return preview

    def accept_preview(self, preview_id: str | None = None) -> TimelineEntry:
        """Atomically promote a verified non-destructive preview to a new timeline checkpoint."""
        with self._lock:
            if self.project is None or self.active_mesh_path is None:
                raise RuntimeError("Session not initialized.")
            prev = self.active_preview
            if prev is None or (preview_id and prev.preview_id != preview_id):
                raise RuntimeError("No matching active preview to accept.")
            if not prev.can_accept:
                raise PermissionError(
                    "Preview failed mandatory safety/acceptance gates and cannot be accepted: "
                    + "; ".join(prev.rejection_reasons)
                )
            if prev.base_mesh_sha256 != self.active_mesh_sha256:
                raise RuntimeError("Active mesh changed after preview generation (stale preview).")
            orig_ok, orig_sha = self.verify_original_intact()
            if not orig_ok:
                raise RuntimeError(f"Immutable original SHA-256 mismatch (got {orig_sha}).")

            src_glb = Path(prev.preview_glb_path)
            if not src_glb.exists() or src_glb.stat().st_size == 0:
                raise FileNotFoundError(f"Preview mesh missing: {src_glb}")

            ckpt_dir = self._checkpoints_store_dir
            assert ckpt_dir is not None
            step_num = len(self.timeline)
            ts = time.strftime("%Y%m%d_%H%M%S")
            dst_glb = ckpt_dir / f"v{step_num:02d}_{ts}_{prev.operation_name[:24]}.glb"
            new_sha = _atomic_copy_file(src_glb, dst_glb)

            dst_blend = ""
            if prev.preview_blend_path and Path(prev.preview_blend_path).exists():
                b_target = dst_glb.with_suffix(".blend")
                _atomic_copy_file(Path(prev.preview_blend_path), b_target)
                dst_blend = str(b_target)

            prop_item = next((p for p in self.proposals if p.proposal_id == prev.proposal_id), None)
            entry = TimelineEntry(
                session_id=self.session_id,
                parent_id=self.active_checkpoint_id,
                label=f"v{step_num:02d}: {_FRIENDLY_OP_LABELS.get(prev.operation_name, prev.operation_name)}",
                is_original=False,
                mesh_path=str(dst_glb),
                blend_path=dst_blend,
                mesh_sha256=new_sha,
                operation_name=prev.operation_name,
                operation_summary=prop_item.title if prop_item else prev.defect_class,
                target_region=prop_item.region_label if prop_item else "Global",
                risk_tier=prev.risk_tier,
                outcome=prev.outcome.value,
                approval_source=prev.approval_source,
                metrics_before=prev.metrics_before,
                metrics_after=prev.metrics_after,
                evidence_image_path=prev.evidence_overlay_path,
            )
            self._persist_timeline_entry(entry)
            self.timeline.append(entry)
            self.active_checkpoint_id = entry.id
            self.active_mesh_path = dst_glb
            self.active_mesh_sha256 = new_sha
            if prop_item is not None:
                prop_item.user_status = "repaired" if prev.outcome == RepairOutcome.FULLY_REPAIRED else "partial"
                prop_item.outcome = prev.outcome.value
                self.user_statuses[prop_item.cluster_key] = prop_item.user_status
            self.active_preview = None
            # Mark all other pending proposals stale because the base mesh changed
            for p in self.proposals:
                if prop_item is None or p.proposal_id != prop_item.proposal_id:
                    p.stale = True
                    p.stale_reason = "mesh_updated_by_accepted_repair"
                    p.authorized_now = False
            self._save_workspace_state()
            return entry

    def reject_preview(self, preview_id: str | None = None, reason: str = "user_rejected") -> RejectionEntry:
        """Discard an isolated preview without modifying the accepted working mesh."""
        with self._lock:
            prev = self.active_preview
            if prev is None or (preview_id and prev.preview_id != preview_id):
                raise RuntimeError("No matching active preview to reject.")
            rej = RejectionEntry(
                session_id=self.session_id,
                cluster_id=prev.cluster_id,
                defect_class=prev.defect_class,
                operation_name=prev.operation_name,
                risk_tier=prev.risk_tier,
                outcome=RepairOutcome.REJECTED.value,
                reason=reason or "; ".join(prev.rejection_reasons) or "user_rejected",
                metrics={"before": prev.metrics_before, "after": prev.metrics_after},
            )
            self._persist_rejection(rej)
            self.rejections.insert(0, rej)
            prop_item = next((p for p in self.proposals if p.proposal_id == prev.proposal_id), None)
            if prop_item is not None:
                prop_item.user_status = "rejected"
                prop_item.outcome = RepairOutcome.REJECTED.value
            if prev.preview_glb_path:
                cand_parent = Path(prev.preview_glb_path).parent
                if self.project and self.project.refinement_work_dir in cand_parent.resolve().parents:
                    shutil.rmtree(cand_parent.parent, ignore_errors=True)
            self.active_preview = None
            self._save_workspace_state()
            return rej

    def restore_checkpoint(self, entry_id: str) -> TimelineEntry:
        """Switch active working mesh to any earlier checkpoint WITHOUT deleting subsequent history."""
        with self._lock:
            entry = next((e for e in self.timeline if e.id == entry_id), None)
            if entry is None:
                raise KeyError(f"Checkpoint not found: {entry_id}")
            target = Path(entry.mesh_path).resolve()
            if not target.exists():
                raise FileNotFoundError(f"Checkpoint mesh missing on disk: {target}")
            self.active_checkpoint_id = entry.id
            self.active_mesh_path = target
            self.active_mesh_sha256 = compute_file_sha256(target)
            self.invalidate_proposals(reason=f"restored_checkpoint:{entry.label}")
            self._save_workspace_state()
            return entry

    def return_to_original(self) -> TimelineEntry:
        orig = next((e for e in self.timeline if e.is_original), None)
        if orig is None:
            raise RuntimeError("Original baseline checkpoint missing.")
        return self.restore_checkpoint(orig.id)

    def register_manual_blender_pull(self, glb_path: str | Path, blend_path: str = "") -> TimelineEntry:
        """Record a pulled manual Blender edit as a new timeline checkpoint and invalidate stale proposals."""
        with self._lock:
            if self.project is None:
                raise RuntimeError("Session not initialized.")
            src = Path(glb_path).resolve()
            if not src.exists():
                raise FileNotFoundError(f"Pulled GLB not found: {src}")
            sha = compute_file_sha256(src)
            step_num = len(self.timeline)
            entry = TimelineEntry(
                session_id=self.session_id,
                parent_id=self.active_checkpoint_id,
                label=f"v{step_num:02d}: Manual Blender Edit",
                is_original=False,
                mesh_path=str(src),
                blend_path=blend_path,
                mesh_sha256=sha,
                operation_name="manual_blender_edit",
                operation_summary="Imported artist edits from Forge3D_Refined",
                target_region="Global",
                risk_tier="manual",
                outcome=RepairOutcome.UNCHANGED.value,
                approval_source="manual_blender",
            )
            self._persist_timeline_entry(entry)
            self.timeline.append(entry)
            self.active_checkpoint_id = entry.id
            self.active_mesh_path = src
            self.active_mesh_sha256 = sha
            self.invalidate_proposals(reason="manual_blender_edit_pulled")
            self._save_workspace_state()
            return entry

    def save_version_copy(self, label: str = "refined", dest_dir: Path | None = None) -> Path:
        """Save current refined mesh as a separate non-overwriting versioned GLB."""
        if self.project is None or self.active_mesh_path is None:
            raise RuntimeError("Session not initialized.")
        out_dir = dest_dir or self.project.optimized_meshes_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        base = f"{self.original_mesh_path.stem}_{label}" if self.original_mesh_path else label
        target = resolve_safe_export_path(out_dir, base, self.active_mesh_path.suffix or ".glb")
        _atomic_copy_file(self.active_mesh_path, target)
        return target

    def run_bounded_session(
        self,
        config: InteractiveSessionConfig,
        *,
        pause_event: threading.Event | None = None,
        cancel_event: threading.Event | None = None,
        progress_cb: Callable[[SessionProgressSnapshot], None] | None = None,
    ) -> dict[str, Any]:
        """Execute eligible repairs inside configured budgets with clean Pause/Resume/Stop."""
        t0 = time.monotonic()
        accepted = 0
        rejected = 0
        self.render_resolution = int(config.render_resolution)

        def _snap(phase: str, op: str, defect: str, it: int, pct: int) -> None:
            if progress_cb is None:
                return
            el = time.monotonic() - t0
            eta = ((el / it) * (config.max_iterations - it)) if (it > 0 and it < config.max_iterations) else None
            tel = self.render_worker.telemetry()
            progress_cb(
                SessionProgressSnapshot(
                    phase=phase,
                    current_operation=op,
                    current_defect=defect,
                    iteration=it,
                    max_iterations=config.max_iterations,
                    progress_pct=max(0, min(100, pct)),
                    elapsed_seconds=round(el, 2),
                    eta_seconds=round(eta, 1) if eta is not None else None,
                    accepted_count=accepted,
                    rejected_count=rejected,
                    remaining_defects=sum(1 for p in self.proposals if p.eligible and p.user_status == "open"),
                    worker_rss_mb=float(tel.get("current_rss_mb", 0.0)),
                    worker_jobs=int(tel.get("jobs_completed", 0)),
                    worker_recycles=int(tel.get("recycle_count", 0)),
                )
            )

        if self.approval_mode == ApprovalMode.SUGGEST_ONLY:
            self.inspect_current(cancel_event=cancel_event, progress_cb=progress_cb)
            _snap("completed", "Suggest Only complete — 0 edits executed.", "", 0, 100)
            return {"status": "suggest_only_complete", "accepted": 0, "rejected": 0, "awaiting_approval": False}

        if not self.proposals:
            self.inspect_current(cancel_event=cancel_event, progress_cb=progress_cb)

        for it in range(1, config.max_iterations + 1):
            if pause_event is not None:
                while not pause_event.is_set() and not (cancel_event and cancel_event.is_set()):
                    _snap("paused", "Paused at safe transaction boundary.", "", it - 1, int(((it - 1) / config.max_iterations) * 100))
                    time.sleep(0.1)
            if cancel_event is not None and cancel_event.is_set():
                _snap("cancelled", "Stopped safely — last checkpoint preserved.", "", it - 1, int(((it - 1) / config.max_iterations) * 100))
                return {"status": "cancelled", "accepted": accepted, "rejected": rejected, "awaiting_approval": False}
            if (time.monotonic() - t0) >= config.max_wall_seconds:
                _snap("completed", "Time budget reached.", "", it - 1, 100)
                return {"status": "budget_time_reached", "accepted": accepted, "rejected": rejected, "awaiting_approval": False}
            if accepted >= config.max_accepted_ops:
                _snap("completed", "Accepted operation limit reached.", "", it - 1, 100)
                return {"status": "budget_ops_reached", "accepted": accepted, "rejected": rejected, "awaiting_approval": False}

            if self.approval_mode == ApprovalMode.APPROVE_EACH:
                next_elig = next((p for p in self.proposals if p.eligible and not p.stale and p.user_status == "open"), None)
                msg = (
                    f"Awaiting approval for '{next_elig.title}' ({next_elig.risk_tier})."
                    if next_elig
                    else "No further eligible repairs awaiting approval."
                )
                _snap("awaiting_approval" if next_elig else "completed", msg, next_elig.title if next_elig else "", it, 100)
                return {
                    "status": "awaiting_approval" if next_elig else "completed",
                    "accepted": accepted,
                    "rejected": rejected,
                    "awaiting_approval": next_elig is not None,
                    "next_proposal_id": next_elig.proposal_id if next_elig else "",
                }

            # Pick next authorized proposal for the active mode (respecting scope)
            pool = [
                p
                for p in self.proposals
                if p.authorized_now
                and not p.stale
                and p.user_status == "open"
                and (config.scope != "selected_region" or p.proposal_id == config.selected_proposal_id)
            ]
            if not pool:
                _snap("completed", "No more authorized operations available under active mode.", "", it, 100)
                return {"status": "completed", "accepted": accepted, "rejected": rejected, "awaiting_approval": False}

            target = pool[0]
            _snap("previewing", target.operation_label, target.title, it, int(((it - 0.5) / config.max_iterations) * 100))
            prev = self.generate_preview(target.proposal_id, explicit_human_approval=False, cancel_event=cancel_event)
            if prev.can_accept:
                self.accept_preview(prev.preview_id)
                accepted += 1
                self.inspect_current(cancel_event=cancel_event)
            else:
                self.reject_preview(prev.preview_id, reason="; ".join(prev.rejection_reasons) or "safety_gate_rejected")
                rejected += 1
            self.render_worker.maybe_recycle_at_boundary()

        _snap("completed", "Reached max iterations.", "", config.max_iterations, 100)
        return {"status": "completed", "accepted": accepted, "rejected": rejected, "awaiting_approval": False}
