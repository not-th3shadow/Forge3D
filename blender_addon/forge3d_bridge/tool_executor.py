"""Strict allowlist tool dispatcher inside Blender (zero arbitrary exec/eval)."""

from __future__ import annotations

import os
from typing import Any, Callable

import bpy

from . import asymmetric_test_asset, geometry_ops, inspection_render, potion_bottle


def _handle_ping(_params: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": "ok",
        "blender_version": bpy.app.version_string,
        "pid": os.getpid(),
        "background": bool(bpy.app.background),
        "scene_name": bpy.context.scene.name,
        "filepath": bpy.data.filepath,
    }


def _handle_get_scene_info(_params: dict[str, Any]) -> dict[str, Any]:
    stats = geometry_ops.inspect_scene_mesh_stats()
    active = bpy.context.view_layer.objects.active
    return {
        "scene_name": bpy.context.scene.name,
        "filepath": bpy.data.filepath,
        "active_object": active.name if active else "",
        **stats,
    }


def _handle_shutdown(_params: dict[str, Any]) -> dict[str, Any]:
    from . import server

    server.request_shutdown()
    return {"shutting_down": True}


TOOL_HANDLERS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "ping": _handle_ping,
    "get_scene_info": _handle_get_scene_info,
    "reset_scene": lambda p: geometry_ops.reset_scene(),
    "import_model": lambda p: geometry_ops.import_model(p["path"]),
    "import_generated_asset": lambda p: geometry_ops.import_generated_asset(
        p["path"],
        p.get("collection_name", "Forge3D_Generated"),
        bool(p.get("assign_clay_material", True)),
        p.get("location_offset"),
    ),
    "create_asymmetric_test_asset": lambda p: asymmetric_test_asset.create_asymmetric_test_asset(),
    "render_orthographic_references": lambda p: asymmetric_test_asset.render_orthographic_references(
        p["output_dir"],
        int(p.get("resolution", 1024)),
    ),
    "render_inspection_suite": lambda p: inspection_render.render_inspection_suite(
        p["output_dir"],
        p.get("views"),
        p.get("passes"),
        int(p.get("resolution", 512)),
        str(p.get("camera_type", "ORTHO")),
        bool(p.get("transparent_bg", True)),
        p.get("object_names"),
    ),
    "render_region_closeup": lambda p: inspection_render.render_region_closeup(
        p["output_dir"],
        p["bbox_min"],
        p["bbox_max"],
        p.get("views"),
        p.get("passes"),
        int(p.get("resolution", 1024)),
        float(p.get("margin", 1.35)),
        str(p.get("camera_type", "ORTHO")),
        bool(p.get("transparent_bg", True)),
        p.get("object_names"),
    ),
    "export_glb": lambda p: geometry_ops.export_glb(p["path"], p.get("apply_modifiers", True)),
    "export_blend": lambda p: geometry_ops.export_blend(p["path"]),
    "export_obj": lambda p: geometry_ops.export_obj(p["path"], p.get("apply_modifiers", True)),
    "save_checkpoint": lambda p: geometry_ops.save_checkpoint(p["path"], p.get("preview_glb_path", "")),
    "restore_checkpoint": lambda p: geometry_ops.restore_checkpoint(p["path"], p.get("preview_glb_path", "")),
    "inspect_mesh": lambda p: geometry_ops.inspect_scene_mesh_stats(),
    "potion_step": lambda p: potion_bottle.execute_potion_step(
        int(p["step"]),
        p.get("preview_glb_path", ""),
        bool(p.get("reset_if_step_1", True)),
    ),
    "create_primitive": lambda p: geometry_ops.create_primitive(
        p["kind"],
        p.get("name", "ForgePrimitive"),
        float(p.get("size", 1.0)),
        p.get("location"),
    ),
    "bevel_object": lambda p: geometry_ops.bevel_object(
        p.get("object_name", ""),
        float(p.get("width", 0.02)),
        int(p.get("segments", 2)),
    ),
    "subdivide_object": lambda p: geometry_ops.subdivide_object(
        p.get("object_name", ""),
        int(p.get("levels", 1)),
    ),
    "decimate_object": lambda p: geometry_ops.decimate_object(
        p.get("object_name", ""),
        float(p.get("ratio", 0.5)),
    ),
    "smooth_normals": lambda p: geometry_ops.smooth_normals(p.get("object_name", "")),
    "recalculate_normals": lambda p: geometry_ops.recalculate_normals(p.get("object_name", "")),
    "sculpt_draw": lambda p: geometry_ops.sculpt_draw(
        p.get("object_name", ""),
        p.get("center"),
        float(p.get("radius", 0.1)),
        float(p.get("strength", 0.5)),
        str(p.get("direction", "normal")),
        str(p.get("vertex_group", "")),
    ),
    "sculpt_grab": lambda p: geometry_ops.sculpt_grab(
        p.get("object_name", ""),
        p.get("center"),
        float(p.get("radius", 0.1)),
        float(p.get("strength", 0.5)),
        p.get("offset"),
        str(p.get("vertex_group", "")),
    ),
    "smooth_region": lambda p: geometry_ops.smooth_region(
        p.get("object_name", ""),
        p.get("center"),
        float(p.get("radius", 0.15)),
        float(p.get("factor", 0.5)),
        int(p.get("iterations", 4)),
        str(p.get("vertex_group", "")),
    ),
    "assign_pbr_material": lambda p: geometry_ops.assign_pbr_material(
        p.get("object_name", ""),
        p.get("material_name", "ForgeMaterial"),
        p.get("base_color"),
        float(p.get("metallic", 0.0)),
        float(p.get("roughness", 0.45)),
        float(p.get("transmission", 0.0)),
        float(p.get("ior", 1.45)),
    ),
    "shutdown": _handle_shutdown,
}


def dispatch_tool(tool_name: str, params: dict[str, Any] | None) -> dict[str, Any]:
    handler = TOOL_HANDLERS.get(tool_name)
    if handler is None:
        raise ValueError(f"Tool '{tool_name}' is not in the Forge3D Blender allowlist.")
    return handler(params or {})
