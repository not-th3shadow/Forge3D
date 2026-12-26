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


class ImportGeneratedAssetParams(BaseModel):
    path: str = Field(min_length=1)
    collection_name: str = "Forge3D_Generated"
    assign_clay_material: bool = True
    location_offset: list[float] | None = None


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
            params_model=PathParam,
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
            description="Recalculate outward-facing normals via bmesh.",
            params_model=SmoothParams,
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
