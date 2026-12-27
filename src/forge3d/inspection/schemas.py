"""Versioned Pydantic v2 schemas for Forge3D Phase 3 inspection, regions, quality scoring, and reports."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field

from forge3d.core.models import AssetCategory, new_id, utc_now_iso


class FindingSeverity(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFORMATIONAL = "informational"


class FindingStatus(str, Enum):
    UNREVIEWED = "unreviewed"
    CONFIRMED = "confirmed"
    DISMISSED = "dismissed"
    RESOLVED = "resolved"
    NEEDS_ADDITIONAL_EVIDENCE = "needs_additional_evidence"


class FindingSourceType(str, Enum):
    MEASURED_GEOMETRY = "measured_geometry"
    QUANTITATIVE_REFERENCE = "quantitative_reference"
    AI_VISUAL_INFERENCE = "ai_visual_inference"
    USER_REPORTED = "user_reported"


class ReferenceProvenance(str, Enum):
    ORIGINAL_FULL_REFERENCE = "original_full_reference"
    CROPPED_ORIGINAL_REFERENCE = "cropped_original_reference"
    INDEPENDENT_DETAIL_REFERENCE = "independent_detail_reference"
    GENERATED_INSPECTION_RENDER = "generated_inspection_render"


class ComponentSummary(BaseModel):
    component_id: int
    vertex_count: int
    face_count: int
    face_ratio: float
    surface_area: float
    bounds_min: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    bounds_max: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    is_small_floater: bool = False
    is_internal: bool = False


class GeometryInspectionResult(BaseModel):
    """Comprehensive deterministic mesh inspection output (strictly O(F) / O(F log F))."""

    mesh_path: str
    mesh_sha256: str = ""
    analysis_seconds: float = 0.0
    valid: bool = True
    is_empty: bool = False
    vertex_count: int = 0
    face_count: int = 0
    triangle_count: int = 0
    unique_edge_count: int = 0
    object_count: int = 0
    material_names: list[str] = Field(default_factory=list)
    non_manifold_edge_count: int = 0
    boundary_edge_count: int = 0
    boundary_loop_count: int = 0
    degenerate_triangle_count: int = 0
    invalid_coordinate_count: int = 0
    duplicate_vertex_count: int = 0
    disconnected_components: int = 0
    small_floater_count: int = 0
    internal_component_count: int = 0
    inconsistent_normal_edge_count: int = 0
    winding_consistent: bool | None = None
    watertight: bool | None = None
    bounds_min: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    bounds_max: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    dimensions: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    surface_area: float = 0.0
    volume: float | None = None
    aspect_ratio_median: float = 0.0
    aspect_ratio_p95: float = 0.0
    aspect_ratio_max: float = 0.0
    high_aspect_triangle_count: int = 0
    mean_polygon_density: float = 0.0
    max_local_density_ratio: float = 0.0
    # Separate rendering-vertex vs geometric-topology metrics (Milestone 4A.1)
    render_vertex_count: int = 0
    render_seam_split_vertex_count: int = 0
    geometric_vertex_count: int = 0
    geometric_non_manifold_edge_count: int = 0
    geometric_boundary_edge_count: int = 0
    geometric_boundary_loop_count: int = 0
    geometric_disconnected_components: int = 0
    geometric_small_floater_count: int = 0
    geometric_inconsistent_normal_edge_count: int = 0
    geometric_watertight: bool | None = None
    has_vertex_normals_attr: bool = False
    has_uv_attr: bool = False
    file_size_bytes: int = 0
    # Optional checks (None when skipped/disabled)
    self_intersection_pair_count: int | None = None
    thin_region_face_count: int | None = None
    abrupt_curvature_edge_count: int | None = None
    components: list[ComponentSummary] = Field(default_factory=list)
    # Bounded index lists for precise viewport / future-agent targeting
    invalid_vertex_indices: list[int] = Field(default_factory=list)
    duplicate_vertex_indices: list[int] = Field(default_factory=list)
    degenerate_face_indices: list[int] = Field(default_factory=list)
    non_manifold_face_indices: list[int] = Field(default_factory=list)
    boundary_face_indices: list[int] = Field(default_factory=list)
    inconsistent_normal_face_indices: list[int] = Field(default_factory=list)
    self_intersection_face_indices: list[int] = Field(default_factory=list)
    thin_region_face_indices: list[int] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class RegistrationTransform(BaseModel):
    """Isotropic silhouette registration (uniform scale + translation only, zero warping)."""

    scale: float = 1.0
    tx: float = 0.0
    ty: float = 0.0
    confidence: float = 0.0
    low_confidence: bool = False
    method: str = "isotropic_centroid_iou"


class DiscrepancyRegion(BaseModel):
    kind: Literal["missing", "excess", "filled_opening", "extra_opening"]
    bbox_norm: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])  # x0, y0, x1, y1 in [0,1]
    area_ratio: float = 0.0
    pixel_count: int = 0
    thickness_norm: float = 0.0
    anatomical_side: str = ""
    local_iou: float | None = None
    paired_opposite_ratio: float = 0.0
    is_positional_or_curvature_shift: bool = False
    shift_direction_2d: list[float] = Field(default_factory=list)


class ViewComparisonResult(BaseModel):
    view: str
    reference_path: str
    render_path: str
    silhouette_path: str = ""
    overlay_path: str = ""
    registration: RegistrationTransform = Field(default_factory=RegistrationTransform)
    silhouette_iou: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    boundary_distance_mean_norm: float = 0.0
    boundary_distance_p95_norm: float = 0.0
    ref_aspect_ratio: float = 1.0
    render_aspect_ratio: float = 1.0
    aspect_ratio_diff: float = 0.0
    proportion_band_agreement: float = 0.0
    proportion_band_widths_ref: list[float] = Field(default_factory=list)
    proportion_band_widths_render: list[float] = Field(default_factory=list)
    contour_similarity: float = 0.0
    missing_regions: list[DiscrepancyRegion] = Field(default_factory=list)
    excess_regions: list[DiscrepancyRegion] = Field(default_factory=list)
    ref_opening_count: int = 0
    render_opening_count: int = 0
    opening_regions: list[DiscrepancyRegion] = Field(default_factory=list)
    alignment_confidence: float = 0.0
    low_confidence: bool = False
    confidence_notes: list[str] = Field(default_factory=list)


class AsymmetryComparisonResult(BaseModel):
    available: bool = False
    ref_lr_asymmetry_score: float | None = None
    render_lr_asymmetry_score: float | None = None
    ref_front_lr_asymmetry: float | None = None
    render_front_lr_asymmetry: float | None = None
    ref_back_lr_asymmetry: float | None = None
    render_back_lr_asymmetry: float | None = None
    asymmetry_axis: str = ""
    asymmetry_consistency: float | None = None
    potential_mirrored_duplication: bool = False
    potential_missing_asymmetry: bool = False
    summary: str = ""


class ReferenceComparisonSummary(BaseModel):
    views: list[ViewComparisonResult] = Field(default_factory=list)
    asymmetry: AsymmetryComparisonResult = Field(default_factory=AsymmetryComparisonResult)
    mean_silhouette_iou: float | None = None
    mean_proportion_agreement: float | None = None
    mean_boundary_distance_norm: float | None = None
    low_confidence_view_count: int = 0
    notes: list[str] = Field(default_factory=list)


class RegionalReferenceItem(BaseModel):
    id: str = Field(default_factory=lambda: new_id("rref"))
    region_id: str
    image_path: str
    provenance: ReferenceProvenance
    label: str = ""
    original_width: int = 0
    original_height: int = 0
    notes: str = ""
    created_at: str = Field(default_factory=utc_now_iso)


class AssetRegion(BaseModel):
    region_id: str = Field(default_factory=lambda: new_id("reg"))
    label: str
    detection_method: str  # vlm_bbox, geometric_band, connected_component, manual_roi, comparison_region
    source_views: list[str] = Field(default_factory=list)
    bboxes_2d: dict[str, list[float]] = Field(default_factory=dict)  # view -> [x0, y0, x1, y1] normalized [0,1]
    associated_face_indices: list[int] = Field(default_factory=list)
    associated_vertex_indices: list[int] = Field(default_factory=list)
    bounds_3d_gltf: list[list[float]] | None = None  # [min_xyz, max_xyz]
    bounds_3d_blender: list[list[float]] | None = None  # [min_xyz, max_xyz]
    localization_confidence: float = 0.0
    mesh_version_id: str = ""
    closeup_render_paths: dict[str, str] = Field(default_factory=dict)
    regional_references: list[RegionalReferenceItem] = Field(default_factory=list)
    suitable_for_regional_reconstruction: bool = False
    reconstruction_rationale: str = ""


class InspectionFinding(BaseModel):
    id: str = Field(default_factory=lambda: new_id("fnd"))
    category: str
    region_id: str = ""
    region_label: str = "Global"
    description: str
    severity: FindingSeverity = FindingSeverity.MEDIUM
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    source_type: FindingSourceType
    detection_method: str
    confirmed_defect: bool = False
    insufficient_evidence: bool = False
    supporting_evidence: list[str] = Field(default_factory=list)
    relevant_reference_image: str = ""
    relevant_rendered_view: str = ""
    overlay_image: str = ""
    view_name: str = ""
    bbox_2d_norm: list[float] | None = None  # [x0, y0, x1, y1] in [0,1]
    affected_face_indices: list[int] = Field(default_factory=list)
    affected_vertex_indices: list[int] = Field(default_factory=list)
    focus_bounds_gltf: list[list[float]] | None = None  # [min_xyz, max_xyz]
    recommended_correction: str = ""
    suggested_blender_tool: str = ""
    status: FindingStatus = FindingStatus.UNREVIEWED
    verification_status: Literal["unverified", "confirmed", "probable", "uncertain", "rejected"] = "unverified"
    evidence_provenance: list[str] = Field(default_factory=list)
    reviewer_notes: str = ""


class QualityIndicator(BaseModel):
    key: str
    label: str
    value: float | None = None  # 0.0–100.0 when measurable, None when N/A
    display_text: str = "N/A"
    basis: str = ""  # Measured / Quantitative / AI-Advisory / Unavailable
    explanation: str = ""
    measurable: bool = False


class QualityScorecard(BaseModel):
    indicators: list[QualityIndicator] = Field(default_factory=list)

    def get(self, key: str) -> QualityIndicator | None:
        return next((i for i in self.indicators if i.key == key), None)


class InspectionReport(BaseModel):
    """Root versioned inspection report persisted atomically to JSON."""

    schema_version: int = 1
    report_id: str = Field(default_factory=lambda: new_id("insp"))
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    project_name: str = ""
    mesh_path: str
    mesh_sha256: str = ""
    mesh_version_id: str = ""
    asset_category: AssetCategory = AssetCategory.PROP
    inspection_mode: str = "full"  # quick_geometry, reference_comparison, regional_closeup, full
    active_candidate_id: str = ""
    generation_settings: dict[str, Any] = Field(default_factory=dict)
    generation_peak_vram_mb: float | None = None
    generation_duration_seconds: float | None = None
    render_cache_dir: str = ""
    render_resolution: int | None = None
    rendered_views: dict[str, dict[str, str]] = Field(default_factory=dict)
    geometry: GeometryInspectionResult | None = None
    comparison: ReferenceComparisonSummary | None = None
    regions: list[AssetRegion] = Field(default_factory=list)
    findings: list[InspectionFinding] = Field(default_factory=list)
    scorecard: QualityScorecard = Field(default_factory=QualityScorecard)
    vision_model_id: str = ""
    vision_backend_id: str = ""
    vision_load_seconds: float | None = None
    vision_inference_seconds: float | None = None
    vision_peak_vram_mb: float | None = None
    vision_status: str = "not_run"  # not_run, completed, skipped_no_model, failed, cancelled
    vision_error: str = ""
    total_duration_seconds: float = 0.0
    notes: list[str] = Field(default_factory=list)


class IndicatorDelta(BaseModel):
    key: str
    label: str
    before_text: str
    after_text: str
    delta: float | None = None
    outcome: Literal["improved", "regressed", "unchanged", "unavailable"] = "unavailable"


class ReportComparisonDiff(BaseModel):
    before_report_id: str
    after_report_id: str
    before_label: str = ""
    after_label: str = ""
    indicator_deltas: list[IndicatorDelta] = Field(default_factory=list)
    improvements: list[str] = Field(default_factory=list)
    regressions: list[str] = Field(default_factory=list)
    region_finding_deltas: dict[str, int] = Field(default_factory=dict)
    new_finding_count: int = 0
    resolved_finding_count: int = 0
