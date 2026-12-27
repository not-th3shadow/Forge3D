"""Allowlisted Blender tool registry with explicit Pydantic parameter schemas."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, ValidationError


class ToolCategory(str, Enum):
    GEOMETRY = "geometry"
    SCULPTING = "sculpting"
    INSPECTION = "inspection"
    MATERIALS = "materials"
    PROJECT = "project"


class EmptyParams(BaseModel):
    pass


class PathParam(BaseModel):
    path: str = Field(min_length=1)


class ImportModelParams(BaseModel):
    path: str = Field(min_length=1)
    merge_vertices: bool = False
    import_shading: str = Field(default="NORMALS", pattern="^(NORMALS|FLAT|SMOOTH)$")


class ImportGeneratedAssetParams(BaseModel):
    path: str = Field(min_length=1)
    collection_name: str = "Forge3D_Generated"
    assign_clay_material: bool = True
    location_offset: list[float] | None = None


class StitchComponentParams(BaseModel):
    component_glb_path: str = Field(min_length=1)
    scale: list[float] | None = None
    offset: list[float] | None = None
    object_label: str = ""
    blend_seams: bool = True
    target_object_name: str = ""


class GetCollectionFingerprintParams(BaseModel):
    collection_name: str = "Forge3D_Refined"


class SyncRefinedCollectionParams(BaseModel):
    path: str = Field(min_length=1)
    collection_name: str = "Forge3D_Refined"
    assign_clay_material: bool = False
    preserve_transforms: bool = True
    hide_generated: bool = False


class ExportCollectionGlbParams(BaseModel):
    path: str = Field(min_length=1)
    collection_name: str = "Forge3D_Refined"
    apply_modifiers: bool = True
    export_normals: bool = True


class RenderOrthoRefsParams(BaseModel):
    output_dir: str = Field(min_length=1)
    resolution: int = Field(default=1024, ge=256, le=2048)


class RenderInspectionSuiteParams(BaseModel):
    output_dir: str = Field(min_length=1)
    views: list[str] | None = None
    passes: list[str] | None = None
    resolution: int = Field(default=512, ge=512, le=2048)
    camera_type: str = Field(default="ORTHO", pattern="^(ORTHO|PERSP)$")
    transparent_bg: bool = True
    object_names: list[str] | None = None
    fixed_normalization: dict[str, Any] | None = None


class RenderRegionCloseupParams(BaseModel):
    output_dir: str = Field(min_length=1)
    bbox_min: list[float] = Field(min_length=3, max_length=3)
    bbox_max: list[float] = Field(min_length=3, max_length=3)
    views: list[str] | None = None
    passes: list[str] | None = None
    resolution: int = Field(default=1024, ge=512, le=2048)
    margin: float = Field(default=1.35, gt=1.0, le=4.0)
    camera_type: str = Field(default="ORTHO", pattern="^(ORTHO|PERSP)$")
    transparent_bg: bool = True
    object_names: list[str] | None = None


class ExportMeshParams(BaseModel):
    path: str = Field(min_length=1)
    apply_modifiers: bool = True
    export_normals: bool = True


class RestoreCheckpointParams(BaseModel):
    path: str = Field(min_length=1)
    preview_glb_path: str = ""


class SaveCheckpointParams(BaseModel):
    path: str = Field(min_length=1)
    preview_glb_path: str = ""


class PotionStepParams(BaseModel):
    step: int = Field(ge=1, le=8)
    preview_glb_path: str = ""
    reset_if_step_1: bool = True


class CreatePrimitiveParams(BaseModel):
    kind: str = Field(pattern="^(cube|uv_sphere|cylinder|cone|torus|icosphere)$")
    name: str = "ForgePrimitive"
    size: float = Field(default=1.0, gt=0.01, le=100.0)
    location: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3)


class BevelParams(BaseModel):
    object_name: str = ""
    width: float = Field(default=0.02, gt=0.0, le=10.0)
    segments: int = Field(default=2, ge=1, le=8)


class SubdivideParams(BaseModel):
    object_name: str = ""
    levels: int = Field(default=1, ge=1, le=3)


class DecimateParams(BaseModel):
    object_name: str = ""
    ratio: float = Field(default=0.5, gt=0.05, le=1.0)


class SmoothParams(BaseModel):
    object_name: str = ""


class RecalculateNormalsParams(BaseModel):
    object_name: str = ""
    skip_open_thin_shells: bool = True


class CleanDegenerateParams(BaseModel):
    object_name: str = ""
    area_eps: float = Field(default=1e-10, gt=0.0, le=1e-3)
    edge_eps: float = Field(default=1e-7, gt=0.0, le=1e-2)
    max_face_drop_ratio: float = Field(default=0.01, gt=0.0, le=0.2)
    target_face_indices: list[int] | None = None


class RemoveDoublesSafeParams(BaseModel):
    object_name: str = ""
    distance: float = Field(default=0.0, ge=0.0, le=0.1)
    preserve_uv_seams: bool = True
    preserve_sharp_edges: bool = True
    preserve_material_boundaries: bool = True
    preserve_separate_closed_components: bool = True


class FillSmallHolesParams(BaseModel):
    object_name: str = ""
    max_sides: int = Field(default=16, ge=3, le=64)
    max_hole_area_ratio: float = Field(default=0.02, gt=0.0, le=0.2)
    require_predominantly_closed: bool = True
    max_boundary_edge_ratio: float = Field(default=0.15, gt=0.0, le=0.5)
    max_loops_to_fill: int = Field(default=8, ge=1, le=50)
    protected_bounds_blender: list[list[list[float]]] | None = None


class RemoveSmallFloatersGuardedParams(BaseModel):
    object_name: str = ""
    max_face_ratio: float = Field(default=0.005, gt=0.0, le=0.05)
    max_span_ratio: float = Field(default=0.08, gt=0.0, le=0.25)
    max_area_ratio: float = Field(default=0.005, gt=0.0, le=0.05)
    preserve_symmetric_pairs: bool = True
    protected_bounds_blender: list[list[list[float]]] | None = None
    allowed_component_bboxes_blender: list[list[list[float]]] | None = None


class BooleanCarveRegionParams(BaseModel):
    object_name: str = ""
    cutter_kind: str = Field(default="contour_prism", pattern="^(contour_prism|box|cylinder)$")
    polygon_3d_blender: list[list[float]] | None = None
    extrude_vector_blender: list[float] | None = None
    center_blender: list[float] | None = None
    extents_blender: list[float] | None = None
    axis_blender: list[float] | None = None
    solver: str = Field(default="EXACT", pattern="^(EXACT|FLOAT|MANIFOLD)$")
    protected_bounds_blender: list[list[list[float]]] | None = None
    clean_local_degenerates: bool = True


class CleanBooleanResidualFragmentsParams(BaseModel):
    object_name: str = ""
    allowed_fragment_bboxes_blender: list[list[list[float]]] | None = None
    protected_bounds_blender: list[list[list[float]]] | None = None
    max_fragment_area_ratio: float = Field(default=0.08, gt=0.0, le=0.25)


class BuildDeformationMaskParams(BaseModel):
    object_name: str = ""
    mask_spec: dict[str, Any] = Field(default_factory=dict)


class DeformLocalizedRegionParams(BaseModel):
    object_name: str = ""
    mode: str = Field(
        default="contour_pull",
        pattern="^(normal_push_pull|directional_displace|proportional_adjust|contour_pull|surface_project|tube_slice_correct)$",
    )
    mask_spec: dict[str, Any] = Field(default_factory=dict)
    displacement_scale_norm: float = Field(default=0.03, ge=-0.5, le=1.5)
    max_displacement_norm: float = Field(default=0.12, gt=0.0, le=0.5)
    direction_blender: list[float] | None = Field(default=None, min_length=3, max_length=3)
    control_points_blender: list[dict[str, Any]] | None = None
    slice_targets: list[dict[str, Any]] | None = None
    adaptive_subdivide: bool = False
    transition_smoothing_passes: int = Field(default=1, ge=0, le=6)
    smoothing_factor: float = Field(default=0.25, ge=0.0, le=0.5)
    enforce_internal_safety: bool = True


class RelaxAndSmoothRegionParams(BaseModel):
    object_name: str = ""
    mask_spec: dict[str, Any] = Field(default_factory=dict)
    passes: int = Field(default=2, ge=1, le=8)
    smoothing_factor: float = Field(default=0.25, ge=0.05, le=0.45)


class BlendSeamAndCleanupResidualParams(BaseModel):
    object_name: str = ""
    mode: str = Field(
        default="remove_embedded_carved_stub",
        pattern="^(remove_embedded_carved_stub|project_and_blend_seam)$",
    )
    allowed_stub_bboxes_blender: list[list[list[float]]] | None = None
    protected_bounds_blender: list[list[list[float]]] | None = None
    mask_spec: dict[str, Any] | None = None
    max_stub_area_ratio: float = Field(default=0.12, gt=0.0, le=0.35)
    blend_strength: float = Field(default=0.65, ge=0.0, le=1.0)
    smoothing_passes: int = Field(default=2, ge=0, le=6)


class AssignMaterialParams(BaseModel):
    object_name: str = ""
    material_name: str = "ForgeMaterial"
    base_color: list[float] = Field(default_factory=lambda: [0.7, 0.7, 0.72, 1.0], min_length=4, max_length=4)
    metallic: float = Field(default=0.0, ge=0.0, le=1.0)
    roughness: float = Field(default=0.45, ge=0.0, le=1.0)
    transmission: float = Field(default=0.0, ge=0.0, le=1.0)
    ior: float = Field(default=1.45, ge=1.0, le=3.0)


class SculptBrushParams(BaseModel):
    object_name: str = ""
    center: list[float] | None = Field(default=None, min_length=3, max_length=3)  # object-local; default: bounding-box center
    radius: float = Field(default=0.1, gt=0.0)
    strength: float = Field(default=0.5, ge=0.0, le=1.0)
    direction: str = Field(default="normal", pattern="^(normal|toward_center|away_from_center)$")
    vertex_group: str = ""


class SculptGrabParams(BaseModel):
    object_name: str = ""
    center: list[float] | None = Field(default=None, min_length=3, max_length=3)
    radius: float = Field(default=0.1, gt=0.0)
    strength: float = Field(default=0.5, ge=0.0, le=1.0)
    offset: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3)
    vertex_group: str = ""


class SmoothRegionParams(BaseModel):
    object_name: str = ""
    center: list[float] | None = Field(default=None, min_length=3, max_length=3)
    radius: float = Field(default=0.15, gt=0.0)
    factor: float = Field(default=0.5, ge=0.0, le=1.0)
    iterations: int = Field(default=4, ge=1, le=32)
    vertex_group: str = ""


class RenderPlaceholderParams(BaseModel):
    output_dir: str = ""
    resolution: int = Field(default=512, ge=128, le=4096)


class ToolDefinition(BaseModel):
    name: str
    category: ToolCategory
    description: str
    preconditions: str = "Connected Blender bridge"
    implemented_in_phase1: bool = True
    requires_gui: bool = False
    phase_target: str = "Phase 1"
    params_model: type[BaseModel] = EmptyParams

    model_config = {"arbitrary_types_allowed": True}


class ToolRegistry:
    """Strict allowlist registry validating tool calls before sending them to Blender."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    def register(self, tool: ToolDefinition) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> ToolDefinition | None:
        return self._tools.get(name)

    def list_tools(self, category: ToolCategory | None = None, only_active: bool = False) -> list[ToolDefinition]:
        items = list(self._tools.values())
        if category is not None:
            items = [t for t in items if t.category == category]
        if only_active:
            items = [t for t in items if t.implemented_in_phase1]
        return sorted(items, key=lambda t: (t.category.value, not t.implemented_in_phase1, t.name))

    def validate_call(self, tool_name: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        tool = self._tools.get(tool_name)
        if tool is None:
            raise ValueError(f"Tool '{tool_name}' is not registered in the Forge3D allowlist.")
        if not tool.implemented_in_phase1:
            raise NotImplementedError(
                f"Tool '{tool_name}' is planned for {tool.phase_target} and not yet enabled."
            )
        try:
            validated = tool.params_model.model_validate(params or {})
        except ValidationError as exc:
            raise ValueError(f"Invalid parameters for tool '{tool_name}': {exc}") from exc
        return validated.model_dump()


def build_default_tool_registry() -> ToolRegistry:
    """Create the default Forge3D tool registry with Phase 1 active tools and future schemas."""
    reg = ToolRegistry()

    # --- Active Phase 1 Tools ---
    active_tools = [
        ToolDefinition(
            name="ping",
            category=ToolCategory.PROJECT,
            description="Health check returning Blender version, PID, mode, and scene name.",
            preconditions="Bridge listening",
            params_model=EmptyParams,
        ),
        ToolDefinition(
            name="get_scene_info",
            category=ToolCategory.INSPECTION,
            description="List objects, materials, vertex/face totals, and active object.",
            params_model=EmptyParams,
        ),
        ToolDefinition(
            name="reset_scene",
            category=ToolCategory.PROJECT,
            description="Clear all mesh objects from the current Blender scene.",
            params_model=EmptyParams,
        ),
        ToolDefinition(
            name="import_model",
            category=ToolCategory.PROJECT,
            description="Import a GLB, glTF, OBJ, or STL mesh into Blender.",
            params_model=ImportModelParams,
        ),
        ToolDefinition(
            name="import_generated_asset",
            category=ToolCategory.PROJECT,
            description="Import an AI-generated mesh into a named collection without erasing user geometry.",
            params_model=ImportGeneratedAssetParams,
        ),
        ToolDefinition(
            name="create_asymmetric_test_asset",
            category=ToolCategory.GEOMETRY,
            description="Create the asymmetric procedural test totem for multiview orientation verification.",
            params_model=EmptyParams,
        ),
        ToolDefinition(
            name="render_orthographic_references",
            category=ToolCategory.INSPECTION,
            description="Render transparent RGBA orthographic front/back/left/right PNG reference images.",
            params_model=RenderOrthoRefsParams,
        ),
        ToolDefinition(
            name="render_inspection_suite",
            category=ToolCategory.INSPECTION,
            description="Render standardized 10-angle nondestructive inspection passes (clay, silhouette, depth, normal, AO, wireframe, original material).",
            phase_target="Phase 3",
            params_model=RenderInspectionSuiteParams,
        ),
        ToolDefinition(
            name="render_region_closeup",
            category=ToolCategory.INSPECTION,
            description="Render high-resolution close-up inspection passes framed tightly on a 3D bounding box.",
            phase_target="Phase 3",
            params_model=RenderRegionCloseupParams,
        ),
        ToolDefinition(
            name="export_glb",
            category=ToolCategory.PROJECT,
            description="Export the active Blender scene as binary glTF (.glb).",
            params_model=ExportMeshParams,
        ),
        ToolDefinition(
            name="export_blend",
            category=ToolCategory.PROJECT,
            description="Save a copy of the active Blender scene (.blend).",
            params_model=PathParam,
        ),
        ToolDefinition(
            name="export_obj",
            category=ToolCategory.PROJECT,
            description="Export mesh geometry as Wavefront OBJ (.obj).",
            params_model=ExportMeshParams,
        ),
        ToolDefinition(
            name="save_checkpoint",
            category=ToolCategory.PROJECT,
            description="Save a versioned .blend checkpoint and optional preview GLB.",
            params_model=SaveCheckpointParams,
        ),
        ToolDefinition(
            name="restore_checkpoint",
            category=ToolCategory.PROJECT,
            description="Restore a saved .blend checkpoint and optionally export preview GLB.",
            params_model=RestoreCheckpointParams,
        ),
        ToolDefinition(
            name="inspect_mesh",
            category=ToolCategory.INSPECTION,
            description="Inspect mesh statistics, non-manifold edges, disconnected components, degenerate faces, and bounds.",
            params_model=EmptyParams,
        ),
        ToolDefinition(
            name="fingerprint_mesh",
            category=ToolCategory.INSPECTION,
            description="Deterministic SHA-256 geometry fingerprint of every mesh object (Milestone 4D manual-edit detection).",
            params_model=EmptyParams,
        ),
        ToolDefinition(
            name="find_refined_objects",
            category=ToolCategory.PROJECT,
            description="Locate or create the persistent Forge3D_Refined object holding engine-refined geometry.",
            params_model=EmptyParams,
        ),
        ToolDefinition(
            name="potion_step",
            category=ToolCategory.GEOMETRY,
            description="Execute step N (1..8) of the progressive Medieval Potion Bottle bmesh pipeline.",
            params_model=PotionStepParams,
        ),
        ToolDefinition(
            name="create_primitive",
            category=ToolCategory.GEOMETRY,
            description="Create a named mesh primitive (cube, uv_sphere, cylinder, cone, torus, icosphere).",
            params_model=CreatePrimitiveParams,
        ),
        ToolDefinition(
            name="bevel_object",
            category=ToolCategory.GEOMETRY,
            description="Apply a bevel modifier to the target or active mesh object.",
            params_model=BevelParams,
        ),
        ToolDefinition(
            name="subdivide_object",
            category=ToolCategory.GEOMETRY,
            description="Apply a Subdivision Surface modifier (Catmull-Clark).",
            params_model=SubdivideParams,
        ),
        ToolDefinition(
            name="decimate_object",
            category=ToolCategory.GEOMETRY,
            description="Apply a Decimate (Collapse) modifier to reduce polygon count.",
            params_model=DecimateParams,
        ),
        ToolDefinition(
            name="smooth_normals",
            category=ToolCategory.GEOMETRY,
            description="Set smooth shading on mesh polygons.",
            params_model=SmoothParams,
        ),
        ToolDefinition(
            name="recalculate_normals",
            category=ToolCategory.GEOMETRY,
            description="Recalculate outward-facing normals via bmesh (skips intentional open thin shells by default).",
            phase_target="Phase 4A",
            params_model=RecalculateNormalsParams,
        ),
        ToolDefinition(
            name="clean_degenerate_geometry",
            category=ToolCategory.GEOMETRY,
            description="T0: Dissolve zero-length edges and remove degenerate faces per object with face-drop guard.",
            phase_target="Phase 4A",
            params_model=CleanDegenerateParams,
        ),
        ToolDefinition(
            name="remove_doubles_safe",
            category=ToolCategory.GEOMETRY,
            description="T0: Scale-relative vertex weld preserving UV seams, sharp edges, materials, and separate closed components.",
            phase_target="Phase 4A",
            params_model=RemoveDoublesSafeParams,
        ),
        ToolDefinition(
            name="fill_small_holes",
            category=ToolCategory.GEOMETRY,
            description="T1: Cap small unintended boundary holes on predominantly closed meshes while skipping open shells and protected openings.",
            phase_target="Phase 4A",
            params_model=FillSmallHolesParams,
        ),
        ToolDefinition(
            name="remove_small_floaters_guarded",
            category=ToolCategory.GEOMETRY,
            description="T1: Remove tiny stray floating specks while protecting primary body, symmetric pairs, and locked bounds.",
            phase_target="Phase 4A",
            params_model=RemoveSmallFloatersGuardedParams,
        ),
        ToolDefinition(
            name="boolean_carve_region",
            category=ToolCategory.GEOMETRY,
            description="T2: Carve a validated, bounded 3D cutter volume via Blender 5.2 BOOLEAN DIFFERENCE with protected-bounds rejection.",
            phase_target="Phase 4A",
            params_model=BooleanCarveRegionParams,
        ),
        ToolDefinition(
            name="clean_boolean_residual_fragments",
            category=ToolCategory.GEOMETRY,
            description="T2: Remove ONLY explicitly authorized detached post-boolean residual fragments disjoint from protected bounds.",
            phase_target="Phase 4A.1",
            params_model=CleanBooleanResidualFragmentsParams,
        ),
        ToolDefinition(
            name="build_deformation_mask",
            category=ToolCategory.GEOMETRY,
            description="T0: Build or rebuild persistent geodesic Forge3D_Target_* and Forge3D_Lock_* Blender vertex groups.",
            phase_target="Phase 4B",
            params_model=BuildDeformationMaskParams,
        ),
        ToolDefinition(
            name="deform_localized_region",
            category=ToolCategory.GEOMETRY,
            description="T2: Localized deformation weighted by geodesic vertex-group masks with sharp/UV/material/component guards (supports tube_slice_correct & guarded adaptive_subdivide).",
            phase_target="Phase 4B/4C",
            params_model=DeformLocalizedRegionParams,
        ),
        ToolDefinition(
            name="relax_and_smooth_region",
            category=ToolCategory.GEOMETRY,
            description="T1: Masked tangential Taubin surface relaxation strictly on w > 0 preserving flat mechanical creases, UV seams, and locked vertices.",
            phase_target="Phase 4C",
            params_model=RelaxAndSmoothRegionParams,
        ),
        ToolDefinition(
            name="blend_seam_and_cleanup_residual",
            category=ToolCategory.GEOMETRY,
            description="T2: Safely remove embedded carved boolean stubs (protected-coverage checked) or project/blend a connected seam bump.",
            phase_target="Phase 4B",
            params_model=BlendSeamAndCleanupResidualParams,
        ),
        ToolDefinition(
            name="assign_pbr_material",
            category=ToolCategory.MATERIALS,
            description="Create/update and assign a Principled BSDF material.",
            params_model=AssignMaterialParams,
        ),
        ToolDefinition(
            name="sculpt_draw",
            category=ToolCategory.SCULPTING,
            description="Headless draw brush: falloff-weighted vertex displacement along normals or toward/away from a center point.",
            phase_target="Phase 4",
            params_model=SculptBrushParams,
        ),
        ToolDefinition(
            name="sculpt_grab",
            category=ToolCategory.SCULPTING,
            description="Headless grab brush: translate a falloff-weighted region by an offset vector.",
            phase_target="Phase 4",
            params_model=SculptGrabParams,
        ),
        ToolDefinition(
            name="smooth_region",
            category=ToolCategory.SCULPTING,
            description="Falloff-weighted Laplacian smoothing inside a region to flatten bulges and local noise.",
            phase_target="Phase 4",
            params_model=SmoothRegionParams,
        ),
        ToolDefinition(
            name="stitch_component",
            category=ToolCategory.GEOMETRY,
            description="Phase 4.5: import a generated regional component, apply the alignment transform and boolean-UNION it onto the primary asset with optional seam cleanup.",
            phase_target="Phase 4.5",
            params_model=StitchComponentParams,
        ),
        ToolDefinition(
            name="get_collection_fingerprint",
            category=ToolCategory.PROJECT,
            description="Compute a fast O(V) content fingerprint for a Blender collection (manual-edit detection).",
            phase_target="Phase 4D",
            params_model=GetCollectionFingerprintParams,
        ),
        ToolDefinition(
            name="sync_refined_collection",
            category=ToolCategory.PROJECT,
            description="Non-destructively sync accepted refined mesh into Forge3D_Refined without touching Forge3D_Generated or user objects.",
            phase_target="Phase 4D",
            params_model=SyncRefinedCollectionParams,
        ),
        ToolDefinition(
            name="export_collection_glb",
            category=ToolCategory.PROJECT,
            description="Export only meshes inside the specified Blender collection (e.g., Forge3D_Refined) to GLB.",
            phase_target="Phase 4D",
            params_model=ExportCollectionGlbParams,
        ),
        ToolDefinition(
            name="shutdown",
            category=ToolCategory.PROJECT,
            description="Gracefully shut down the Forge3D-owned Blender bridge process.",
            params_model=EmptyParams,
        ),
    ]
    for t in active_tools:
        reg.register(t)

    # --- Planned Future Tool Schemas (Phase 3-5) ---
    planned = [
        ("voxel_remesh", ToolCategory.SCULPTING, "Uniform voxel remeshing for organic assets.", False, "Phase 4", EmptyParams),
        ("render_multi_angle", ToolCategory.INSPECTION, "Render standardized multi-angle orthographic/3-quarter views.", False, "Phase 3", RenderPlaceholderParams),
        ("capture_depth_normal", ToolCategory.INSPECTION, "Capture depth and normal maps for reference comparison.", False, "Phase 3", RenderPlaceholderParams),
        ("compare_silhouettes", ToolCategory.INSPECTION, "Measure silhouette IoU overlap against reference views.", False, "Phase 3", EmptyParams),
        ("uv_unwrap_smart", ToolCategory.MATERIALS, "Automated UV unwrapping and island packing.", False, "Phase 5", EmptyParams),
        ("bake_pbr_textures", ToolCategory.MATERIALS, "Bake normal, AO, roughness, and metallic texture maps.", False, "Phase 5", EmptyParams),
        ("boolean_operation", ToolCategory.GEOMETRY, "Union/Difference/Intersect boolean modifier.", False, "Phase 4", EmptyParams),
        ("mirror_modifier", ToolCategory.GEOMETRY, "Apply symmetry mirror modifier.", False, "Phase 4", EmptyParams),
        ("separate_components", ToolCategory.GEOMETRY, "Separate disconnected mesh islands into objects.", False, "Phase 4", EmptyParams),
        ("join_components", ToolCategory.GEOMETRY, "Join selected mesh objects into one asset.", False, "Phase 4", EmptyParams),
        ("remove_doubles", ToolCategory.GEOMETRY, "Merge vertices by distance.", False, "Phase 4", EmptyParams),
    ]
    for name, cat, desc, req_gui, phase, pmodel in planned:
        reg.register(
            ToolDefinition(
                name=name,
                category=cat,
                description=desc,
                implemented_in_phase1=False,
                requires_gui=req_gui,
                phase_target=phase,
                params_model=pmodel,
            )
        )

    return reg
