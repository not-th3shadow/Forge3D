"""Standardized, nondestructive Blender 5.2 inspection rendering pipeline.

Strictly stdlib + bpy/mathutils (zero third-party pip dependencies inside Blender).

Coordinate convention (Subject faces -Y):
  - front:           camera at (0, -D, Zc) looking +Y
  - back:            camera at (0, +D, Zc) looking -Y
  - left (anat +X):  camera at (+D, 0, Zc) looking -X
  - right (anat -X): camera at (-D, 0, Zc) looking +X
  - front_left_3q, front_right_3q, rear_left_3q, rear_right_3q
  - top, bottom
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import bpy
from mathutils import Vector

STANDARD_VIEWS: tuple[str, ...] = (
    "front",
    "back",
    "left",
    "right",
    "front_left_3q",
    "front_right_3q",
    "rear_left_3q",
    "rear_right_3q",
    "top",
    "bottom",
)

SUPPORTED_PASSES: tuple[str, ...] = (
    "clay",
    "silhouette",
    "depth",
    "normal",
    "ao",
    "wireframe",
    "original_material",
)


def _get_or_create_node_tree(mat: bpy.types.Material) -> bpy.types.NodeTree:
    nt = getattr(mat, "node_tree", None)
    if nt is None:
        mat.use_nodes = True
        nt = mat.node_tree
    return nt


def _make_clay_material(name: str = "_ForgeInspect_Clay") -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    nt = _get_or_create_node_tree(mat)
    nodes = nt.nodes
    links = nt.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.48
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.42
    bsdf.inputs["Metallic"].default_value = 0.0

    # Sculptural mid-gray clay darkened subtly in crevices via AO so fine relief reads clearly
    ao = nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 16
    ao.inputs["Distance"].default_value = 0.06
    ao.inputs["Color"].default_value = (0.36, 0.37, 0.39, 1.0)

    mix_ao = nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.inputs["Factor"].default_value = 0.45
    mix_ao.inputs[6].default_value = (0.36, 0.37, 0.39, 1.0)  # Socket A
    links.new(ao.outputs["AO"], mix_ao.inputs[7])             # Socket B
    links.new(mix_ao.outputs[2], bsdf.inputs["Base Color"])   # Result
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_depth_material(depth_near: float, depth_far: float, name: str = "_ForgeInspect_Depth") -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    nt = _get_or_create_node_tree(mat)
    nodes = nt.nodes
    links = nt.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    em = nodes.new("ShaderNodeEmission")
    cam_data = nodes.new("ShaderNodeCameraData")
    mr = nodes.new("ShaderNodeMapRange")
    mr.clamp = True
    mr.inputs["From Min"].default_value = float(depth_near)
    mr.inputs["From Max"].default_value = float(depth_far)
    # Near -> 1.0 (white), Far -> 0.0 (black)
    mr.inputs["To Min"].default_value = 1.0
    mr.inputs["To Max"].default_value = 0.0
    links.new(cam_data.outputs["View Z Depth"], mr.inputs["Value"])
    links.new(mr.outputs["Result"], em.inputs["Color"])
    links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def _make_normal_material(name: str = "_ForgeInspect_Normal") -> bpy.types.Material:
    """World-space surface normal encoded linearly as RGB = normal * 0.5 + 0.5."""
    mat = bpy.data.materials.new(name=name)
    nt = _get_or_create_node_tree(mat)
    nodes = nt.nodes
    links = nt.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    em = nodes.new("ShaderNodeEmission")
    geom = nodes.new("ShaderNodeNewGeometry")
    vmath_mul = nodes.new("ShaderNodeVectorMath")
    vmath_mul.operation = "SCALE"
    vmath_mul.inputs["Scale"].default_value = 0.5
    vmath_add = nodes.new("ShaderNodeVectorMath")
    vmath_add.operation = "ADD"
    vmath_add.inputs[1].default_value = (0.5, 0.5, 0.5)
    links.new(geom.outputs["Normal"], vmath_mul.inputs[0])
    links.new(vmath_mul.outputs["Vector"], vmath_add.inputs[0])
    links.new(vmath_add.outputs["Vector"], em.inputs["Color"])
    links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def _make_ao_material(distance: float = 0.25, samples: int = 16, name: str = "_ForgeInspect_AO") -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    nt = _get_or_create_node_tree(mat)
    nodes = nt.nodes
    links = nt.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    em = nodes.new("ShaderNodeEmission")
    ao = nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = int(samples)
    ao.inputs["Distance"].default_value = float(distance)
    links.new(ao.outputs["AO"], em.inputs["Color"])
    links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def _make_wireframe_material(name: str = "_ForgeInspect_Wire") -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    nt = _get_or_create_node_tree(mat)
    nodes = nt.nodes
    links = nt.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    mix_sh = nodes.new("ShaderNodeMixShader")
    clay = nodes.new("ShaderNodeBsdfPrincipled")
    clay.inputs["Base Color"].default_value = (0.68, 0.70, 0.72, 1.0)
    clay.inputs["Roughness"].default_value = 0.65
    wire_em = nodes.new("ShaderNodeEmission")
    wire_em.inputs["Color"].default_value = (0.08, 0.12, 0.14, 1.0)
    wire = nodes.new("ShaderNodeWireframe")
    wire.use_pixel_size = True
    wire.inputs["Size"].default_value = 1.0
    links.new(wire.outputs["Fac"], mix_sh.inputs["Fac"])
    links.new(clay.outputs["BSDF"], mix_sh.inputs[1])
    links.new(wire_em.outputs["Emission"], mix_sh.inputs[2])
    links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
    return mat


def _compute_world_bounds(mesh_objs: list[bpy.types.Object]) -> tuple[Vector, Vector]:
    mn = Vector((float("inf"), float("inf"), float("inf")))
    mx = Vector((float("-inf"), float("-inf"), float("-inf")))
    for obj in mesh_objs:
        for corner in obj.bound_box:
            wc = obj.matrix_world @ Vector(corner)
            mn.x = min(mn.x, wc.x)
            mn.y = min(mn.y, wc.y)
            mn.z = min(mn.z, wc.z)
            mx.x = max(mx.x, wc.x)
            mx.y = max(mx.y, wc.y)
            mx.z = max(mx.z, wc.z)
    if mn.x == float("inf"):
        return Vector((-0.5, -0.5, 0.0)), Vector((0.5, 0.5, 1.0))
    return mn, mx


def _view_pose(view_name: str, target: Vector, dist: float) -> tuple[Vector, tuple[float, float, float] | None]:
    tx, ty, tz = target.x, target.y, target.z
    # Standardized camera positions matching Forge3D Front=-Y, Back=+Y, Left=+X, Right=-X
    if view_name == "front":
        return Vector((tx, ty - dist, tz)), (math.radians(90.0), 0.0, 0.0)
    if view_name == "back":
        return Vector((tx, ty + dist, tz)), (math.radians(90.0), 0.0, math.radians(180.0))
    if view_name == "left":
        return Vector((tx + dist, ty, tz)), (math.radians(90.0), 0.0, math.radians(90.0))
    if view_name == "right":
        return Vector((tx - dist, ty, tz)), (math.radians(90.0), 0.0, math.radians(-90.0))
    if view_name == "top":
        return Vector((tx, ty, tz + dist)), (0.0, 0.0, 0.0)
    if view_name == "bottom":
        return Vector((tx, ty, tz - dist)), (math.radians(180.0), 0.0, 0.0)
    if view_name == "front_left_3q":
        return Vector((tx + dist * 0.62, ty - dist * 0.68, tz + dist * 0.36)), None
    if view_name == "front_right_3q":
        return Vector((tx - dist * 0.62, ty - dist * 0.68, tz + dist * 0.36)), None
    if view_name == "rear_left_3q":
        return Vector((tx + dist * 0.62, ty + dist * 0.68, tz + dist * 0.36)), None
    if view_name == "rear_right_3q":
        return Vector((tx - dist * 0.62, ty + dist * 0.68, tz + dist * 0.36)), None
    raise ValueError(f"Unsupported inspection view: {view_name}")


def _matrix_to_list(mat: Any) -> list[list[float]]:
    return [[round(float(v), 7) for v in row] for row in mat]


def _extract_silhouette_from_rgba(rgba_path: Path, out_path: Path) -> None:
    """Derive a binary silhouette mask PNG directly from the clay render's alpha channel."""
    img = bpy.data.images.load(str(rgba_path), check_existing=False)
    try:
        w, h = img.size[0], img.size[1]
        pixels = list(img.pixels[:])  # flat RGBA floats
        out_img = bpy.data.images.new("_ForgeSilhouetteTmp", width=w, height=h, alpha=False)
        try:
            out_pix = [0.0] * (w * h * 4)
            for i in range(0, w * h * 4, 4):
                m = 1.0 if pixels[i + 3] > 0.5 else 0.0
                out_pix[i] = m
                out_pix[i + 1] = m
                out_pix[i + 2] = m
                out_pix[i + 3] = 1.0
            out_img.pixels.foreach_set(out_pix)
            out_img.filepath_raw = str(out_path)
            out_img.file_format = "PNG"
            out_img.save()
        finally:
            bpy.data.images.remove(out_img)
    finally:
        bpy.data.images.remove(img)


def _setup_studio_lighting(scene: bpy.types.Scene, collection: bpy.types.Collection) -> list[bpy.types.Object]:
    created: list[bpy.types.Object] = []
    # Balanced sculptural 5-light rig with subtle symmetric side-fill so both anatomical sides read clearly
    rig = (
        (1.35, (48.0, 0.0, 32.0), (1.0, 0.99, 0.97)),     # Key (front-left +X raking 3/4)
        (0.68, (52.0, 0.0, -42.0), (0.94, 0.96, 1.0)),    # Front-right fill (lifts -X side, ~2:1 key/fill)
        (0.62, (66.0, 0.0, 150.0), (0.96, 0.98, 1.0)),    # Rear-left rim separation
        (0.45, (66.0, 0.0, -150.0), (0.95, 0.97, 1.0)),   # Rear-right rim separation
        (0.20, (140.0, 0.0, 0.0), (0.96, 0.97, 1.0)),     # Subtle underside bounce
    )
    for idx, (energy, rot_deg, color) in enumerate(rig):
        ld = bpy.data.lights.new(f"_ForgeInspectSun_{idx}", type="SUN")
        ld.energy = energy
        ld.color = color
        lo = bpy.data.objects.new(f"_ForgeInspectSun_{idx}", ld)
        lo.rotation_euler = tuple(math.radians(a) for a in rot_deg)
        collection.objects.link(lo)
        created.append(lo)

    world = bpy.data.worlds.new("_ForgeInspectWorld")
    nt = getattr(world, "node_tree", None)
    if nt is None:
        world.use_nodes = True
        nt = world.node_tree
    bg = nt.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.55, 0.58, 0.62, 1.0)
        bg.inputs["Strength"].default_value = 0.24
    scene.world = world
    return created


def _render_in_isolated_scene(
    source_meshes: list[bpy.types.Object],
    out_dir: Path,
    views: list[str],
    passes: list[str],
    resolution: int,
    target_center: Vector,
    norm_scale: float,
    norm_offset: Vector,
    orig_bounds_min: Vector,
    orig_bounds_max: Vector,
    ortho_scale: float,
    dist: float,
    camera_type: str = "ORTHO",
    transparent_bg: bool = True,
    ao_distance: float = 0.25,
) -> dict[str, Any]:
    """Build a temporary isolated scene sharing mesh datablocks without mutating source objects."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prev_window_scene = bpy.context.window.scene if bpy.context.window else None

    temp_scene = bpy.data.scenes.new("_Forge3D_InspectScene")
    temp_scene.render.engine = "BLENDER_EEVEE"
    temp_scene.render.resolution_x = int(resolution)
    temp_scene.render.resolution_y = int(resolution)
    temp_scene.render.resolution_percentage = 100
    temp_scene.render.film_transparent = bool(transparent_bg)
    temp_scene.render.image_settings.file_format = "PNG"
    temp_scene.render.image_settings.color_mode = "RGBA"
    temp_scene.render.image_settings.color_depth = "8"

    # AgX preserves highlight roll-off on sculptural clay; fallback to Standard if unavailable
    try:
        temp_scene.view_settings.view_transform = "AgX"
        clay_view_transform = "AgX"
    except Exception:
        temp_scene.view_settings.view_transform = "Standard"
        clay_view_transform = "Standard"
    temp_scene.view_settings.look = "None"
    temp_scene.view_settings.exposure = 0.0
    temp_scene.view_settings.gamma = 1.0

    temp_objs: list[bpy.types.Object] = []
    temp_mats: list[bpy.types.Material] = []
    temp_world: bpy.types.World | None = None
    rendered_files: dict[str, dict[str, str]] = {}
    cameras_meta: dict[str, Any] = {}

    try:
        # Parent linked copies (NOT originals) under a normalization root with zero rotation
        norm_root = bpy.data.objects.new("_ForgeInspectNormRoot", None)
        temp_scene.collection.objects.link(norm_root)
        temp_objs.append(norm_root)

        for src in source_meshes:
            dup = bpy.data.objects.new(f"_ForgeInspectCopy_{src.name}", src.data)
            temp_scene.collection.objects.link(dup)
            dup.parent = norm_root
            dup.matrix_parent_inverse.identity()
            dup.matrix_basis = src.matrix_world.copy()
            temp_objs.append(dup)

        norm_root.scale = (norm_scale, norm_scale, norm_scale)
        norm_root.location = norm_offset

        light_objs = _setup_studio_lighting(temp_scene, temp_scene.collection)
        temp_objs.extend(light_objs)
        temp_world = temp_scene.world

        cdata = bpy.data.cameras.new("_ForgeInspectCam")
        cdata.type = camera_type
        if camera_type == "ORTHO":
            cdata.ortho_scale = float(ortho_scale)
        else:
            cdata.lens = 50.0
        clip_start = max(0.01, dist * 0.1)
        clip_end = max(10.0, dist * 4.0)
        cdata.clip_start = clip_start
        cdata.clip_end = clip_end
        cobj = bpy.data.objects.new("_ForgeInspectCam", cdata)
        temp_scene.collection.objects.link(cobj)
        temp_objs.append(cobj)
        temp_scene.camera = cobj

        depth_near = max(clip_start, dist - ortho_scale * 1.1)
        depth_far = dist + ortho_scale * 1.1

        mats_by_pass: dict[str, bpy.types.Material | None] = {}
        if "clay" in passes or "silhouette" in passes:
            m = _make_clay_material()
            mats_by_pass["clay"] = m
            temp_mats.append(m)
        if "depth" in passes:
            m = _make_depth_material(depth_near, depth_far)
            mats_by_pass["depth"] = m
            temp_mats.append(m)
        if "normal" in passes:
            m = _make_normal_material()
            mats_by_pass["normal"] = m
            temp_mats.append(m)
        if "ao" in passes:
            m = _make_ao_material(distance=ao_distance, samples=16)
            mats_by_pass["ao"] = m
            temp_mats.append(m)
        if "wireframe" in passes:
            m = _make_wireframe_material()
            mats_by_pass["wireframe"] = m
            temp_mats.append(m)
        if "original_material" in passes:
            mats_by_pass["original_material"] = None

        vl = temp_scene.view_layers[0]
        if bpy.context.window:
            bpy.context.window.scene = temp_scene

        render_order = [p for p in ("clay", "depth", "normal", "ao", "wireframe", "original_material") if p in mats_by_pass]

        for view_name in views:
            loc, rot_euler = _view_pose(view_name, target_center, dist)
            cobj.location = loc
            if rot_euler is None:
                direction = target_center - loc
                cobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
            else:
                cobj.rotation_euler = rot_euler

            vl.update()
            depsgraph = temp_scene.view_layers[0].depsgraph
            # Evaluate camera matrices after transform update
            mat_world = cobj.matrix_world.copy()
            mat_view = mat_world.inverted()
            mat_proj = cobj.calc_matrix_camera(
                depsgraph,
                x=int(resolution),
                y=int(resolution),
            )
            cameras_meta[view_name] = {
                "camera_type": camera_type,
                "ortho_scale": round(float(ortho_scale), 6),
                "location": [round(float(x), 6) for x in loc],
                "rotation_euler": [round(float(x), 6) for x in cobj.rotation_euler],
                "target": [round(float(x), 6) for x in target_center],
                "matrix_world": _matrix_to_list(mat_world),
                "view_matrix": _matrix_to_list(mat_view),
                "projection_matrix": _matrix_to_list(mat_proj),
                "clip_start": round(float(clip_start), 6),
                "clip_end": round(float(clip_end), 6),
                "depth_near": round(float(depth_near), 6),
                "depth_far": round(float(depth_far), 6),
                "resolution": int(resolution),
            }

            view_files: dict[str, str] = {}
            bg_node = temp_world.node_tree.nodes.get("Background") if (temp_world and getattr(temp_world, "node_tree", None)) else None
            for pass_name in render_order:
                vl.material_override = mats_by_pass[pass_name]
                if pass_name == "depth":
                    temp_scene.view_settings.view_transform = "Raw"
                    temp_scene.render.image_settings.color_mode = "BW"
                    temp_scene.render.image_settings.color_depth = "16"
                    temp_scene.render.film_transparent = False
                    if bg_node:
                        bg_node.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
                        bg_node.inputs["Strength"].default_value = 0.0
                elif pass_name in ("normal", "ao"):
                    temp_scene.view_settings.view_transform = "Raw"
                    temp_scene.render.image_settings.color_mode = "RGBA"
                    temp_scene.render.image_settings.color_depth = "8"
                    temp_scene.render.film_transparent = bool(transparent_bg)
                    if bg_node:
                        bg_node.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
                        bg_node.inputs["Strength"].default_value = 0.0
                else:
                    temp_scene.view_settings.view_transform = clay_view_transform
                    temp_scene.render.image_settings.color_mode = "RGBA"
                    temp_scene.render.image_settings.color_depth = "8"
                    temp_scene.render.film_transparent = bool(transparent_bg)
                    if bg_node:
                        bg_node.inputs["Color"].default_value = (0.55, 0.58, 0.62, 1.0)
                        bg_node.inputs["Strength"].default_value = 0.24

                out_file = out_dir / f"{view_name}_{pass_name}.png"
                temp_scene.render.filepath = str(out_file)
                bpy.ops.render.render(write_still=True, scene=temp_scene.name)
                view_files[pass_name] = str(out_file)

                if pass_name == "clay" and "silhouette" in passes:
                    sil_file = out_dir / f"{view_name}_silhouette.png"
                    _extract_silhouette_from_rgba(out_file, sil_file)
                    view_files["silhouette"] = str(sil_file)

            rendered_files[view_name] = view_files

        payload = {
            "pipeline_version": 3,
            "output_dir": str(out_dir),
            "resolution": int(resolution),
            "views": views,
            "passes": passes,
            "coordinate_convention": {
                "front": "-Y",
                "back": "+Y",
                "left_anatomical": "+X",
                "right_anatomical": "-X",
                "up": "+Z",
            },
            "normalization": {
                "scale": round(float(norm_scale), 8),
                "offset": [round(float(x), 8) for x in norm_offset],
                "target_center": [round(float(x), 8) for x in target_center],
                "orig_bounds_min": [round(float(x), 8) for x in orig_bounds_min],
                "orig_bounds_max": [round(float(x), 8) for x in orig_bounds_max],
                "ortho_scale": round(float(ortho_scale), 8),
                "dist": round(float(dist), 8),
            },
            "cameras": cameras_meta,
            "files": rendered_files,
        }
        (out_dir / "cameras.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload
    finally:
        if prev_window_scene and bpy.context.window:
            try:
                bpy.context.window.scene = prev_window_scene
            except Exception:
                pass
        for obj in temp_objs:
            data = obj.data
            try:
                bpy.data.objects.remove(obj, do_unlink=True)
            except Exception:
                pass
            if isinstance(data, bpy.types.Camera):
                try:
                    bpy.data.cameras.remove(data)
                except Exception:
                    pass
            elif isinstance(data, bpy.types.Light):
                try:
                    bpy.data.lights.remove(data)
                except Exception:
                    pass
        try:
            bpy.data.scenes.remove(temp_scene, do_unlink=True)
        except Exception:
            pass
        for mat in temp_mats:
            try:
                bpy.data.materials.remove(mat)
            except Exception:
                pass
        if temp_world is not None:
            try:
                bpy.data.worlds.remove(temp_world)
            except Exception:
                pass


def render_inspection_suite(
    output_dir: str,
    views: list[str] | None = None,
    passes: list[str] | None = None,
    resolution: int = 512,
    camera_type: str = "ORTHO",
    transparent_bg: bool = True,
    object_names: list[str] | None = None,
    fixed_normalization: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Render standardized nondestructive inspection suite for the current Blender scene.

    When ``fixed_normalization`` is provided (from a prior render's ``cameras.json``),
    camera transforms, scale, offset, target center, distance, and ``ortho_scale`` are
    frozen exactly instead of re-framing around the modified mesh bounds.
    """
    req_views = list(views or STANDARD_VIEWS)
    for v in req_views:
        if v not in STANDARD_VIEWS:
            raise ValueError(f"Unknown inspection view '{v}'. Allowed: {STANDARD_VIEWS}")
    req_passes = list(passes or ("clay", "silhouette", "depth", "normal"))
    for p in req_passes:
        if p not in SUPPORTED_PASSES:
            raise ValueError(f"Unknown inspection pass '{p}'. Allowed: {SUPPORTED_PASSES}")
    if resolution not in (512, 1024, 2048):
        raise ValueError(f"Unsupported inspection resolution {resolution}. Use 512, 1024, or 2048.")

    if object_names:
        source_meshes = [
            bpy.data.objects[n]
            for n in object_names
            if n in bpy.data.objects and bpy.data.objects[n].type == "MESH"
        ]
    else:
        source_meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not source_meshes:
        raise ValueError("No mesh objects available to render in the current scene.")

    if fixed_normalization is not None:
        norm_scale = float(fixed_normalization["scale"])
        norm_offset = Vector(tuple(float(x) for x in fixed_normalization["offset"]))
        target_center = Vector(tuple(float(x) for x in fixed_normalization.get("target_center", (0.0, 0.0, 0.5))))
        mn = Vector(tuple(float(x) for x in fixed_normalization.get("orig_bounds_min", (0.0, 0.0, 0.0))))
        mx = Vector(tuple(float(x) for x in fixed_normalization.get("orig_bounds_max", (1.0, 1.0, 1.0))))
        ortho_scale = float(fixed_normalization.get("ortho_scale", 1.28))
        dist = float(fixed_normalization.get("dist", 3.0))
    else:
        mn, mx = _compute_world_bounds(source_meshes)
        center = (mn + mx) * 0.5
        size = mx - mn
        max_dim = max(size.x, size.y, size.z, 1e-4)
        norm_scale = 1.0 / max_dim
        target_center = Vector((0.0, 0.0, 0.5))
        norm_offset = target_center - (center * norm_scale)
        ortho_scale = 1.28
        dist = 3.0

    return _render_in_isolated_scene(
        source_meshes=source_meshes,
        out_dir=Path(output_dir).resolve(),
        views=req_views,
        passes=req_passes,
        resolution=int(resolution),
        target_center=target_center,
        norm_scale=norm_scale,
        norm_offset=norm_offset,
        orig_bounds_min=mn,
        orig_bounds_max=mx,
        ortho_scale=ortho_scale,
        dist=dist,
        camera_type=camera_type,
        transparent_bg=transparent_bg,
    )


def render_region_closeup(
    output_dir: str,
    bbox_min: list[float],
    bbox_max: list[float],
    views: list[str] | None = None,
    passes: list[str] | None = None,
    resolution: int = 1024,
    margin: float = 1.35,
    camera_type: str = "ORTHO",
    transparent_bg: bool = True,
    object_names: list[str] | None = None,
) -> dict[str, Any]:
    """Render tight high-resolution close-up views around a 3D bounding box (Blender Z-up space)."""
    req_views = list(views or ("front", "front_left_3q", "front_right_3q"))
    for v in req_views:
        if v not in STANDARD_VIEWS:
            raise ValueError(f"Unknown inspection view '{v}'. Allowed: {STANDARD_VIEWS}")
    req_passes = list(passes or ("clay", "depth", "normal"))
    if resolution not in (512, 1024, 2048):
        raise ValueError(f"Unsupported close-up resolution {resolution}. Use 512, 1024, or 2048.")

    if object_names:
        source_meshes = [
            bpy.data.objects[n]
            for n in object_names
            if n in bpy.data.objects and bpy.data.objects[n].type == "MESH"
        ]
    else:
        source_meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not source_meshes:
        raise ValueError("No mesh objects available to render for close-up.")

    mn, mx = _compute_world_bounds(source_meshes)
    center = (mn + mx) * 0.5
    size = mx - mn
    max_dim = max(size.x, size.y, size.z, 1e-4)
    norm_scale = 1.0 / max_dim
    norm_root_target = Vector((0.0, 0.0, 0.5))
    norm_offset = norm_root_target - (center * norm_scale)

    r_min = Vector((float(bbox_min[0]), float(bbox_min[1]), float(bbox_min[2])))
    r_max = Vector((float(bbox_max[0]), float(bbox_max[1]), float(bbox_max[2])))
    r_center_norm = ((r_min + r_max) * 0.5) * norm_scale + norm_offset
    r_size_norm = (r_max - r_min) * norm_scale
    r_max_dim = max(r_size_norm.x, r_size_norm.y, r_size_norm.z, 0.04)
    ortho_scale = max(0.06, r_max_dim * float(margin))

    payload = _render_in_isolated_scene(
        source_meshes=source_meshes,
        out_dir=Path(output_dir).resolve(),
        views=req_views,
        passes=req_passes,
        resolution=int(resolution),
        target_center=r_center_norm,
        norm_scale=norm_scale,
        norm_offset=norm_offset,
        orig_bounds_min=mn,
        orig_bounds_max=mx,
        ortho_scale=ortho_scale,
        dist=2.8,
        camera_type=camera_type,
        transparent_bg=transparent_bg,
    )
    payload["region_bbox_min_blender"] = [float(x) for x in r_min]
    payload["region_bbox_max_blender"] = [float(x) for x in r_max]
    (Path(output_dir).resolve() / "cameras.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
