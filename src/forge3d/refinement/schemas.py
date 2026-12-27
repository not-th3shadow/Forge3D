"""Pydantic v2 schemas for Milestone 4A transactional deterministic-first refinement."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field

from forge3d.core.models import new_id, utc_now_iso


class EvidenceTier(str, Enum):
    """Formal Phase 4 evidence authority tier (strictly distinct from operation risk tier)."""

    TIER_1_VERIFIED = "tier1_verified"
    TIER_2_SUSPECTED = "tier2_suspected"
    TIER_3_AI_OBSERVATION = "tier3_ai_observation"


class EvidenceQuality(str, Enum):
    """Objective provenance class independent of detector confidence score."""

    MEASURED_EXACT = "measured_exact"
    CV_CORROBORATED = "cv_corroborated"
    CV_SINGLE_VIEW = "cv_single_view"
    AI_SEMANTIC_ONLY = "ai_semantic_only"
    HUMAN_CONFIRMED = "human_confirmed"


class LocalizationAccuracyClass(str, Enum):
    """Spatial anchor reliability classification."""

    EXACT_INDICES = "exact_indices"
    CV_MASK_ANCHORED = "cv_mask_anchored"
    PROJECTED_DEPTH_VERIFIED = "projected_depth_verified"
    COARSE_BBOX_ONLY = "coarse_bbox_only"
    UNLOCALIZED = "unlocalized"


class OperationRiskTier(str, Enum):
    """Operation-level modification risk classification (distinct from evidence tier)."""

    T0 = "T0"  # Hygiene / minimal
    T1 = "T1"  # Low-risk localized
    T2 = "T2"  # Moderate geometric (controlled validation proof only in 4A)
    T3 = "T3"  # High-risk structural (out of scope for auto in 4A)
    T4 = "T4"  # Specialized / Phase 4.5+


class ApprovalMode(str, Enum):
    """Explicit user-controlled refinement authorization policy."""

    SUGGEST_ONLY = "suggest_only"
    APPROVE_EACH = "approve_each"
    SUPERVISED_AUTO_SAFE = "supervised_auto_safe"
    BOUNDED_AUTO_VERIFIED = "bounded_auto_verified"
    CONTROLLED_VALIDATION_T2 = "controlled_validation_t2"


class RepairOutcome(str, Enum):
    """Explicit honest repair outcome classification (never hides incomplete edits behind PASS)."""

    FULLY_REPAIRED = "fully_repaired"
    IMPROVED_BUT_INCOMPLETE = "improved_but_incomplete"
    UNCHANGED = "unchanged"
    REJECTED = "rejected"
    ROLLED_BACK = "rolled_back"
    REQUIRES_HUMAN_REVIEW = "requires_human_review"


class ResidualFragmentInfo(BaseModel):
    """Metadata for a detected post-boolean detached fragment or thin residual element."""

    fragment_id: str
    object_name: str = ""
    bounds_3d_blender: list[list[float]]
    face_count: int = 0
    area_ratio: float = 0.0
    thickness_norm: float = 0.0
    reference_supported: bool = False
    reference_overlap_ratio: float = 0.0
    intersects_protected: bool = False
    eligible_for_cleanup: bool = False
    classification: str = ""  # detached_fragment, thin_protected_structure, residual_sliver


class ResidualAnalysisResult(BaseModel):
    """Generalizable post-edit residual geometry & reference discrepancy evaluation."""

    new_disconnected_components: int = 0
    detached_unreferenced_fragments: list[ResidualFragmentInfo] = Field(default_factory=list)
    embedded_carved_stubs: list[ResidualFragmentInfo] = Field(default_factory=list)
    protected_thin_components: list[ResidualFragmentInfo] = Field(default_factory=list)
    residual_sliver_count: int = 0
    before_target_diff_px: int = 0
    after_target_diff_px: int = 0
    remaining_target_discrepancy_ratio: float = 0.0
    remaining_openings_count: int = 0
    has_visible_residual_remnant: bool = False
    notes: list[str] = Field(default_factory=list)


class FalloffProfile(str, Enum):
    """Distance-weighted falloff profile for localized geodesic deformation."""

    LINEAR = "linear"
    SMOOTHSTEP = "smoothstep"
    GAUSSIAN = "gaussian"
    CUSTOM_BOUNDED = "custom_bounded"


class DeformationMaskSpec(BaseModel):
    """Persistent, reproducible geodesic vertex-group deformation mask specification."""

    mask_id: str = Field(default_factory=lambda: new_id("mask"))
    target_bounds_blender: list[list[float]] | None = None
    target_seed_points_blender: list[list[float]] = Field(default_factory=list)
    falloff_radius_norm: float = Field(default=0.12, gt=0.0, le=0.5)
    falloff_profile: FalloffProfile = FalloffProfile.SMOOTHSTEP
    custom_falloff_power: float = Field(default=2.0, gt=0.1, le=8.0)
    protected_bounds_blender: list[list[list[float]]] = Field(default_factory=list)
    exclusion_bounds_blender: list[list[list[float]]] = Field(default_factory=list)
    respect_component_boundaries: bool = True
    preserve_sharp_edges: bool = True
    sharp_angle_deg: float = Field(default=35.0, ge=5.0, le=175.0)
    preserve_material_boundaries: bool = True
    preserve_uv_seams: bool = True
    preserve_thin_features: bool = True
    target_group_name: str = ""
    lock_group_name: str = ""

    def resolved_target_group_name(self) -> str:
        return self.target_group_name or f"Forge3D_Target_{self.mask_id}"

    def resolved_lock_group_name(self) -> str:
        return self.lock_group_name or f"Forge3D_Lock_{self.mask_id}"


class DeformationMaskStats(BaseModel):
    """Measured vertex counts and weights for a built deformation mask."""

    target_group_name: str = ""
    lock_group_name: str = ""
    target_vertex_count: int = 0
    transition_vertex_count: int = 0
    locked_vertex_count: int = 0
    isolated_component_vertex_count: int = 0
    feature_protected_vertex_count: int = 0
    max_weight: float = 0.0
    falloff_radius_world: float = 0.0
    affected_objects: list[str] = Field(default_factory=list)


class DeformationControlPoint(BaseModel):
    """3D localized anchor guiding contour-pull deformation."""

    position_blender: list[float]
    displacement_blender: list[float]
    radius_norm: float = Field(default=0.10, gt=0.005, le=0.5)


class TubeSliceTarget(BaseModel):
    """Per-slice transverse scaling & centerline shift target for tubular/curved limbs."""

    center_blender: list[float]
    axis_blender: list[float]
    trans1_blender: list[float]
    trans2_blender: list[float]
    shift_blender: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    scale1: float = 1.0
    scale2: float = 1.0
    u_coord: float = 0.0
    half_thickness: float = 0.05


class DefectCompletionRecord(BaseModel):
    """Independent completion evaluation for ONE physical defect target on an asset."""

    defect_id: str
    defect_class: str = ""
    primary_view: str = ""
    anatomical_side: str = ""
    bboxes_by_view: dict[str, list[float]] = Field(default_factory=dict)
    orig_diff_px: float = 0.0
    after_diff_px: float = 0.0
    resolved_pct: float = 0.0
    remaining_excess_ratio: float = 0.0
    remaining_missing_ratio: float = 0.0
    local_dt_p90_norm: float = 0.0
    unrecovered_cavity_score: float = 0.0
    resolved: bool = False
    unmet_reasons: list[str] = Field(default_factory=list)


class CompletionEvaluation(BaseModel):
    """Independent defect-resolution evaluation separating improvement from full repair."""

    resolved_target_discrepancy_pct: float = 0.0
    remaining_target_discrepancy_ratio: float = 1.0
    local_contour_err_before_norm: float = 0.0
    local_contour_err_after_norm: float = 0.0
    remaining_excess_ratio_of_fg: float = 0.0
    remaining_missing_ratio_of_fg: float = 0.0
    new_unintended_faceting_edges: int = 0
    new_bad_quality_triangles: int = 0
    curvature_discontinuity_delta: int = 0
    local_normal_variance_increase_deg: float = 0.0
    unrecovered_cavity_score: float = 0.0
    reference_fidelity_ok: bool = True
    surface_quality_ok: bool = True
    surface_quality_metrics: dict[str, Any] = Field(default_factory=dict)
    per_defect_results: list[DefectCompletionRecord] = Field(default_factory=list)
    unresolved_defect_count: int = 0
    multiview_consistent: bool = True
    protected_intact: bool = True
    mesh_integrity_ok: bool = True
    global_resolved_pct: float = 0.0
    all_criteria_met: bool = False
    unmet_criteria: list[str] = Field(default_factory=list)
    recommended_outcome: RepairOutcome = RepairOutcome.IMPROVED_BUT_INCOMPLETE


class IterationRecord(BaseModel):
    """Snapshot of one step inside a bounded iterative multi-step refinement loop."""

    iteration_index: int
    mode: str = ""
    winner_label: str = "baseline_unchanged"
    iou_before: float = 0.0
    iou_after: float = 0.0
    resolved_pct: float = 0.0
    local_contour_err_norm: float = 0.0
    max_edge_stretch: float = 1.0
    min_edge_shrink: float = 1.0
    locked_disp_norm: float = 0.0
    faceting_edges: int = 0
    outcome: RepairOutcome = RepairOutcome.UNCHANGED
    accepted: bool = False
    stop_reason: str = ""
    candidate_summary: list[dict[str, Any]] = Field(default_factory=list)
    preview_render_path: str = ""


class IterativeRefinementConfig(BaseModel):
    """Bounds & convergence guards for Milestone 4C multi-step iterative refinement."""

    max_iterations: int = Field(default=6, ge=1, le=20)
    max_wall_seconds: float = Field(default=150.0, gt=5.0)
    max_cumulative_displacement_norm: float = Field(default=0.28, gt=0.01, le=0.60)
    convergence_resolved_pct: float = Field(default=0.82, ge=0.50, le=1.0)
    diminishing_returns_delta_iou: float = Field(default=0.002, ge=0.0)
    diminishing_returns_patience: int = Field(default=2, ge=1, le=5)
    oscillation_limit: int = Field(default=2, ge=1, le=5)
    adaptive_step_decay: float = Field(default=0.55, gt=0.1, le=0.95)


class SilhouetteCorrectionPlan(BaseModel):
    """Multi-view constrained geometric silhouette correction plan."""

    safe: bool = False
    defect_class: str = ""
    primary_view: str = ""
    corroborating_views: list[str] = Field(default_factory=list)
    conflict_detected: bool = False
    mode: str = "contour_pull"
    mask_spec: DeformationMaskSpec | None = None
    control_points: list[DeformationControlPoint] = Field(default_factory=list)
    slice_targets: list[TubeSliceTarget] = Field(default_factory=list)
    direction_blender: list[float] | None = None
    displacement_scale_norm: float = 0.0
    target_bounds_blender: list[list[float]] | None = None
    symmetry_paired: bool = False
    adaptive_subdivide: bool = False
    decline_reasons: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class CandidateEvaluationRecord(BaseModel):
    """Evaluation summary for one candidate in bounded multi-candidate refinement."""

    candidate_id: str
    label: str
    is_baseline: bool = False
    params: dict[str, Any] = Field(default_factory=dict)
    passed_mandatory_gates: bool = False
    outcome: RepairOutcome = RepairOutcome.REJECTED
    rank_score: float | None = None
    target_metric_before: float = 0.0
    target_metric_after: float = 0.0
    target_metric_delta: float = 0.0
    max_locked_displacement_norm: float = 0.0
    worst_view_iou_delta: float = 0.0
    remaining_discrepancy_ratio: float = 0.0
    rejection_reasons: list[str] = Field(default_factory=list)
    eval_ms: float = 0.0
    candidate_glb_path: str = ""


class TransactionState(str, Enum):
    """Journaled lifecycle states of a single repair transaction."""

    PREPARED = "prepared"
    EXECUTING = "executing"
    REINSPECTING = "reinspecting"
    COMMITTING = "committing"
    COMMITTED = "committed"
    ROLLING_BACK = "rolling_back"
    ROLLED_BACK = "rolled_back"
    RECOVERED_ROLLED_BACK = "recovered_rolled_back"
    DECLINED = "declined"


class DefectCluster(BaseModel):
    """Consolidated physical defect target combining multi-view and multi-channel findings."""

    cluster_id: str = Field(default_factory=lambda: new_id("cls"))
    defect_class: str
    region_label: str = "Global"
    primary_view: str = ""
    corroborating_views: list[str] = Field(default_factory=list)
    anatomical_side: str = ""
    bbox_2d_norm: list[float] | None = None
    bboxes_by_view: dict[str, list[float]] = Field(default_factory=dict)
    bounds_3d_blender: list[list[float]] | None = None
    bounds_3d_gltf: list[list[float]] | None = None
    affected_face_indices: list[int] = Field(default_factory=list)
    affected_vertex_indices: list[int] = Field(default_factory=list)
    area_ratio: float = 0.0
    thickness_norm: float = 0.0
    alignment_confidence: float = 0.0
    asymmetry_corroborated: bool = False
    # Decoupled authority properties (NEVER collapsed into a single float)
    detector_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    evidence_tier: EvidenceTier = EvidenceTier.TIER_2_SUSPECTED
    evidence_quality: EvidenceQuality = EvidenceQuality.CV_SINGLE_VIEW
    localization_class: LocalizationAccuracyClass = LocalizationAccuracyClass.UNLOCALIZED
    human_confirmed: bool = False
    # Non-lossy preservation of all merged findings & AI commentary
    linked_finding_ids: list[str] = Field(default_factory=list)
    evidence_provenance: list[str] = Field(default_factory=list)
    ai_notes: list[str] = Field(default_factory=list)
    mesh_version_id: str = ""
    description: str = ""


class AlignmentCompatibilityResult(BaseModel):
    """Result of checking reference-to-render camera alignment and perspective compatibility."""

    compatible: bool = False
    views_checked: list[str] = Field(default_factory=list)
    min_alignment_confidence: float = 0.0
    min_aspect_ratio_ratio: float = 0.0
    min_proportion_agreement: float = 0.0
    perspective_distortion_score: float = 0.0
    known_aligned_camera: bool = False
    reasons: list[str] = Field(default_factory=list)


class ProtectedRegionSpec(BaseModel):
    """3D bounding region (Blender Z-up world coordinates) or component lock protecting geometry."""

    region_id: str = Field(default_factory=lambda: new_id("lock"))
    label: str
    bounds_3d_blender: list[list[float]]  # [[min_x, min_y, min_z], [max_x, max_y, max_z]]
    reason: str = ""
    hard_lock: bool = True
    tolerance_displacement_norm: float = 1e-4


class ProtectedRegionEvaluation(BaseModel):
    """Post-edit spatial correspondence check across protected regions and unrelated areas."""

    intact: bool = True
    protected_mask_iou: float | None = None
    view_mask_ious: dict[str, float] = Field(default_factory=dict)
    max_locked_displacement_norm: float = 0.0
    locked_region_displacements: dict[str, float] = Field(default_factory=dict)
    preserved_component_count: int = 0
    lost_component_labels: list[str] = Field(default_factory=list)
    failure_reasons: list[str] = Field(default_factory=list)


class CutterVolumeSpec(BaseModel):
    """Validated shape-aware 3D cutting volume for controlled T2 boolean carving."""

    safe: bool = False
    cutter_kind: Literal["contour_prism", "box", "cylinder"] = "contour_prism"
    source_view: str = ""
    polygon_2d_render_norm: list[list[float]] = Field(default_factory=list)
    polygon_3d_blender: list[list[float]] = Field(default_factory=list)
    extrude_vector_blender: list[float] | None = None
    center_blender: list[float] | None = None
    extents_blender: list[float] | None = None
    axis_blender: list[float] | None = None
    depth_min: float = 0.0
    depth_max: float = 0.0
    min_border_thickness_norm: float = 0.0
    rear_geometry_detected: bool = False
    cutter_bounds_blender: list[list[float]] | None = None
    solver: Literal["EXACT", "FLOAT", "MANIFOLD"] = "EXACT"
    decline_reasons: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class RepairProposal(BaseModel):
    """Proposed operation bound to a consolidated DefectCluster."""

    proposal_id: str = Field(default_factory=lambda: new_id("prop"))
    cluster_id: str
    defect_class: str
    operation_name: str
    risk_tier: OperationRiskTier
    params: dict[str, Any] = Field(default_factory=dict)
    rationale: str = ""
    requires_reference_alignment: bool = False
    cutter_spec: CutterVolumeSpec | None = None
    target_bboxes_by_view: dict[str, list[float]] = Field(default_factory=dict)


class AuthorizationDecision(BaseModel):
    """Deterministic Authority Gate verdict for a proposed repair."""

    authorized: bool = False
    eligible_for_suggestion: bool = True
    evidence_tier: EvidenceTier
    risk_tier: OperationRiskTier
    approval_mode: ApprovalMode
    operation_name: str
    cluster_id: str
    blocking_reasons: list[str] = Field(default_factory=list)


class RefinementBudget(BaseModel):
    """Execution, iteration, disk, and stall safety budgets."""

    max_steps_per_run: int = Field(default=12, ge=1, le=200)
    max_attempts_per_cluster: int = Field(default=3, ge=1, le=10)
    max_wall_seconds: float = Field(default=300.0, gt=0.0)
    operation_timeout_seconds: float = Field(default=90.0, gt=0.0)
    max_disk_mb: float = Field(default=1024.0, gt=10.0)
    max_checkpoints_retained: int = Field(default=10, ge=2, le=100)
    max_candidates_per_target: int = Field(default=3, ge=1, le=6)
    stall_epsilon: float = Field(default=1e-4, ge=0.0)
    stall_consecutive_limit: int = Field(default=2, ge=1, le=10)
    allow_partial_repair_acceptance: bool = True


class CategoryCheckResult(BaseModel):
    """Individual mandatory acceptance/rejection category result."""

    key: str
    label: str
    passed: bool
    mandatory: bool = True
    measured_value: str = ""
    threshold: str = ""
    detail: str = ""


class AcceptanceVerdict(BaseModel):
    """Multi-category acceptance oracle verdict (no aggregate score can hide a regression)."""

    accepted: bool = False
    outcome: RepairOutcome = RepairOutcome.REJECTED
    target_metric_name: str = ""
    target_metric_before: float = 0.0
    target_metric_after: float = 0.0
    target_metric_delta: float = 0.0
    category_checks: list[CategoryCheckResult] = Field(default_factory=list)
    rejection_reasons: list[str] = Field(default_factory=list)
    protected_eval: ProtectedRegionEvaluation = Field(default_factory=ProtectedRegionEvaluation)
    residual_analysis: ResidualAnalysisResult | None = None
    completion_eval: CompletionEvaluation | None = None
    deformation_metrics: dict[str, Any] = Field(default_factory=dict)


class RefinementStepRecord(BaseModel):
    """Persisted record of a single refinement transaction or declined proposal."""

    id: str = Field(default_factory=lambda: new_id("rstep"))
    run_id: str
    step_index: int
    cluster_id: str
    defect_class: str
    evidence_tier: str
    evidence_quality: str
    localization_class: str
    operation_name: str
    risk_tier: str
    params: dict[str, Any] = Field(default_factory=dict)
    tx_state: TransactionState = TransactionState.PREPARED
    verdict: str = "pending"  # accepted, rejected, declined, rolled_back, error, cancelled, timeout
    outcome: RepairOutcome = RepairOutcome.UNCHANGED
    blocking_reasons: list[str] = Field(default_factory=list)
    rejection_reasons: list[str] = Field(default_factory=list)
    rollback_reason: str = ""
    attempt_number: int = 1
    pre_checkpoint_path: str = ""
    post_checkpoint_path: str = ""
    candidate_glb_path: str = ""
    metrics_before: dict[str, Any] = Field(default_factory=dict)
    metrics_after: dict[str, Any] = Field(default_factory=dict)
    protected_eval: dict[str, Any] = Field(default_factory=dict)
    residual_analysis: dict[str, Any] = Field(default_factory=dict)
    candidate_records: list[dict[str, Any]] = Field(default_factory=list)
    mask_stats: dict[str, Any] = Field(default_factory=dict)
    operation_ms: float = 0.0
    render_ms: float = 0.0
    eval_ms: float = 0.0
    rollback_ms: float = 0.0
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class RefinementRunSummary(BaseModel):
    """Complete summary of a single RefinementEngine execution."""

    run_id: str = Field(default_factory=lambda: new_id("rrun"))
    project_name: str = ""
    original_mesh_path: str
    original_sha256: str
    original_sha256_after: str = ""
    original_integrity_verified: bool = True
    final_mesh_path: str = ""
    final_sha256: str = ""
    final_blend_path: str = ""
    approval_mode: ApprovalMode = ApprovalMode.SUGGEST_ONLY
    is_isolated_validation_fixture: bool = False
    status: str = "running"  # running, completed, suggest_only_complete, cancelled, failed, recovered_rolled_back
    outcome: RepairOutcome = RepairOutcome.UNCHANGED
    total_steps: int = 0
    accepted_steps: int = 0
    rejected_steps: int = 0
    declined_steps: int = 0
    rollback_count: int = 0
    recovery_count: int = 0
    ai_only_authorized_count: int = 0
    wall_seconds: float = 0.0
    peak_rss_mb: float = 0.0
    sandbox_disk_mb: float = 0.0
    clusters: list[DefectCluster] = Field(default_factory=list)
    proposals: list[RepairProposal] = Field(default_factory=list)
    decisions: list[AuthorizationDecision] = Field(default_factory=list)
    steps: list[RefinementStepRecord] = Field(default_factory=list)
    initial_metrics: dict[str, Any] = Field(default_factory=dict)
    final_metrics: dict[str, Any] = Field(default_factory=dict)
    preserved_ai_observations: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
