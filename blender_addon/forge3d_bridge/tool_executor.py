"""Strict allowlist tool dispatcher inside Blender (zero arbitrary exec/eval)."""

from __future__ import annotations

import os
from typing import Any, Callable

import bpy

from . import asymmetric_test_asset, deform_ops, geometry_ops, inspection_render, potion_bottle, repair_ops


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
    "import_model": lambda p: geometry_ops.import_model(
        p["path"],
        bool(p.get("merge_vertices", False)),
        str(p.get("import_shading", "NORMALS")),
    ),
    "import_generated_asset": lambda p: geometry_ops.import_generated_asset(
        p["path"],
        p.get("collection_name", "Forge3D_Generated"),
        bool(p.get("assign_clay_material", True)),
        p.get("location_offset"),
    ),
    "get_collection_fingerprint": lambda p: geometry_ops.get_collection_fingerprint(
        p.get("collection_name", "Forge3D_Refined"),
    ),
    "sync_refined_collection": lambda p: geometry_ops.sync_refined_collection(
        p["path"],
        p.get("collection_name", "Forge3D_Refined"),
        bool(p.get("assign_clay_material", False)),
        bool(p.get("preserve_transforms", True)),
        bool(p.get("hide_generated", False)),
    ),
    "export_collection_glb": lambda p: geometry_ops.export_collection_glb(
        p["path"],
        p.get("collection_name", "Forge3D_Refined"),
        bool(p.get("apply_modifiers", True)),
        bool(p.get("export_normals", True)),
    ),
    "stitch_component": lambda p: repair_ops.stitch_component(
        str(p.get("component_glb_path", "")),
        p.get("scale"),
        p.get("offset"),
        str(p.get("object_label", "")),
        bool(p.get("blend_seams", True)),
        str(p.get("target_object_name", "")),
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
        p.get("fixed_normalization"),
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
    "export_glb": lambda p: geometry_ops.export_glb(
        p["path"],
        p.get("apply_modifiers", True),
        bool(p.get("export_normals", True)),
    ),
    "export_blend": lambda p: geometry_ops.export_blend(p["path"]),
    "export_obj": lambda p: geometry_ops.export_obj(p["path"], p.get("apply_modifiers", True)),
    "save_checkpoint": lambda p: geometry_ops.save_checkpoint(p["path"], p.get("preview_glb_path", "")),
    "restore_checkpoint": lambda p: geometry_ops.restore_checkpoint(p["path"], p.get("preview_glb_path", "")),
    "inspect_mesh": lambda p: geometry_ops.inspect_scene_mesh_stats(),
    "fingerprint_mesh": lambda p: geometry_ops.fingerprint_mesh(),
    "find_refined_objects": lambda p: geometry_ops.find_refined_objects(),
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
    "recalculate_normals": lambda p: repair_ops.recalculate_normals_safe(
        p.get("object_name", ""),
        bool(p.get("skip_open_thin_shells", True)),
    ),
    "clean_degenerate_geometry": lambda p: repair_ops.clean_degenerate_geometry(
        p.get("object_name", ""),
        float(p.get("area_eps", 1e-10)),
        float(p.get("edge_eps", 1e-7)),
        float(p.get("max_face_drop_ratio", 0.01)),
        p.get("target_face_indices"),
    ),
    "remove_doubles_safe": lambda p: repair_ops.remove_doubles_safe(
        p.get("object_name", ""),
        float(p.get("distance", 0.0)),
        bool(p.get("preserve_uv_seams", True)),
        bool(p.get("preserve_sharp_edges", True)),
        bool(p.get("preserve_material_boundaries", True)),
        bool(p.get("preserve_separate_closed_components", True)),
    ),
    "fill_small_holes": lambda p: repair_ops.fill_small_holes(
        p.get("object_name", ""),
        int(p.get("max_sides", 16)),
        float(p.get("max_hole_area_ratio", 0.02)),
        bool(p.get("require_predominantly_closed", True)),
        float(p.get("max_boundary_edge_ratio", 0.15)),
        int(p.get("max_loops_to_fill", 8)),
        p.get("protected_bounds_blender"),
    ),
    "remove_small_floaters_guarded": lambda p: repair_ops.remove_small_floaters_guarded(
        p.get("object_name", ""),
        float(p.get("max_face_ratio", 0.005)),
        float(p.get("max_span_ratio", 0.08)),
        float(p.get("max_area_ratio", 0.005)),
        bool(p.get("preserve_symmetric_pairs", True)),
        p.get("protected_bounds_blender"),
        p.get("allowed_component_bboxes_blender"),
    ),
    "boolean_carve_region": lambda p: repair_ops.boolean_carve_region(
        p.get("object_name", ""),
        str(p.get("cutter_kind", "contour_prism")),
        p.get("polygon_3d_blender"),
        p.get("extrude_vector_blender"),
        p.get("center_blender"),
        p.get("extents_blender"),
        p.get("axis_blender"),
        str(p.get("solver", "EXACT")),
        p.get("protected_bounds_blender"),
        bool(p.get("clean_local_degenerates", True)),
    ),
    "clean_boolean_residual_fragments": lambda p: repair_ops.clean_boolean_residual_fragments(
        p.get("object_name", ""),
        p.get("allowed_fragment_bboxes_blender"),
        p.get("protected_bounds_blender"),
        float(p.get("max_fragment_area_ratio", 0.08)),
    ),
    "build_deformation_mask": lambda p: deform_ops.build_deformation_mask(
        p.get("object_name", ""),
        p.get("mask_spec"),
    ),
    "deform_localized_region": lambda p: deform_ops.deform_localized_region(
        p.get("object_name", ""),
        str(p.get("mode", "contour_pull")),
        p.get("mask_spec"),
        float(p.get("displacement_scale_norm", 0.03)),
        float(p.get("max_displacement_norm", 0.12)),
        p.get("direction_blender"),
        p.get("control_points_blender"),
        int(p.get("transition_smoothing_passes", 1)),
        float(p.get("smoothing_factor", 0.25)),
        bool(p.get("enforce_internal_safety", True)),
        p.get("slice_targets"),
        bool(p.get("adaptive_subdivide", False)),
    ),
    "relax_and_smooth_region": lambda p: deform_ops.relax_and_smooth_region(
        p.get("object_name", ""),
        p.get("mask_spec"),
        int(p.get("passes", 2)),
        float(p.get("smoothing_factor", 0.25)),
    ),
    "blend_seam_and_cleanup_residual": lambda p: deform_ops.blend_seam_and_cleanup_residual(
        p.get("object_name", ""),
        str(p.get("mode", "remove_embedded_carved_stub")),
        p.get("allowed_stub_bboxes_blender"),
        p.get("protected_bounds_blender"),
        p.get("mask_spec"),
        float(p.get("max_stub_area_ratio", 0.12)),
        float(p.get("blend_strength", 0.65)),
        int(p.get("smoothing_passes", 2)),
    ),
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
