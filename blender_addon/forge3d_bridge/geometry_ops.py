"""Pure bpy/bmesh geometry, inspection, material, import/export, and checkpoint operations."""

from __future__ import annotations

from array import array
from collections import deque
import hashlib
from pathlib import Path
from typing import Any

import bmesh
import bpy
from mathutils import Vector


def ensure_object_mode() -> None:
    obj = bpy.context.view_layer.objects.active
    if obj and obj.mode != "OBJECT":
        try:
            bpy.ops.object.mode_set(mode="OBJECT")
        except Exception:
            pass


def deselect_all() -> None:
    for obj in bpy.context.scene.objects:
        obj.select_set(False)


def get_mesh_objects() -> list[bpy.types.Object]:
    return [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]


def resolve_target_object(object_name: str = "") -> bpy.types.Object:
    if object_name:
        obj = bpy.data.objects.get(object_name)
        if obj is None or obj.type != "MESH":
            raise ValueError(f"Mesh object '{object_name}' not found.")
        return obj
    active = bpy.context.view_layer.objects.active
    if active and active.type == "MESH":
        return active
    meshes = get_mesh_objects()
    if meshes:
        return meshes[0]
    raise ValueError("No mesh objects exist in the current Blender scene.")


def get_or_create_node_tree(mat: bpy.types.Material) -> bpy.types.NodeTree:
    """Blender 5.2-safe accessor avoiding deprecated unconditional use_nodes=True."""
    nt = getattr(mat, "node_tree", None)
    if nt is None:
        mat.use_nodes = True
        nt = mat.node_tree
    return nt


def get_or_create_pbr_material(
    name: str,
    base_color: tuple[float, float, float, float] = (0.7, 0.7, 0.72, 1.0),
    metallic: float = 0.0,
    roughness: float = 0.45,
    transmission: float = 0.0,
    ior: float = 1.45,
    alpha: float = 1.0,
    coat_weight: float = 0.0,
    emission_color: tuple[float, float, float, float] | None = None,
    emission_strength: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
    nt = get_or_create_node_tree(mat)
    nodes = nt.nodes
    links = nt.links
    bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
    output = next((n for n in nodes if n.type == "OUTPUT_MATERIAL"), None)
    if bsdf is None:
        bsdf = nodes.new(type="ShaderNodeBsdfPrincipled")
    if output is None:
        output = nodes.new(type="ShaderNodeOutputMaterial")
    links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])

    def _set_input(socket_name: str, value: Any) -> None:
        sock = bsdf.inputs.get(socket_name)
        if sock is not None:
            sock.default_value = value

    _set_input("Base Color", base_color)
    _set_input("Metallic", metallic)
    _set_input("Roughness", roughness)
    _set_input("IOR", ior)
    _set_input("Alpha", alpha)
    _set_input("Transmission Weight", transmission)
    _set_input("Coat Weight", coat_weight)
    if emission_color is not None and emission_strength > 0.0:
        _set_input("Emission Color", emission_color)
        _set_input("Emission Strength", emission_strength)

    # Also mirror diffuse color for solid viewport readability
    mat.diffuse_color = (base_color[0], base_color[1], base_color[2], alpha)
    return mat


def set_smooth_shading(obj: bpy.types.Object) -> None:
    """Set smooth shading directly on polygon data (works in headless & GUI)."""
    if obj.type != "MESH" or not obj.data.polygons:
        return
    obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))
    obj.data.update()


def recalculate_mesh_normals(obj: bpy.types.Object) -> None:
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(obj.data)
        obj.data.update()
    finally:
        bm.free()


def apply_modifier(obj: bpy.types.Object, mod_name: str) -> None:
    ensure_object_mode()
    deselect_all()
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=mod_name)


def count_connected_components(bm: bmesh.types.BMesh) -> int:
    visited: set[int] = set()
    components = 0
    bm.verts.ensure_lookup_table()
    for v in bm.verts:
        if v.index in visited:
            continue
        components += 1
        q = deque([v])
        visited.add(v.index)
        while q:
            cur = q.popleft()
            for edge in cur.link_edges:
                other = edge.other_vert(cur)
                if other.index not in visited:
                    visited.add(other.index)
                    q.append(other)
    return components


def inspect_scene_mesh_stats() -> dict[str, Any]:
    """Compute comprehensive mesh statistics across all mesh objects in the scene."""
    meshes = get_mesh_objects()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    total_verts = 0
    total_edges = 0
    total_faces = 0
    total_tris = 0
    non_manifold_edges = 0
    disconnected_components = 0
    degenerate_faces = 0
    mat_names: set[str] = set()
    obj_names: list[str] = []

    min_v = Vector((float("inf"), float("inf"), float("inf")))
    max_v = Vector((float("-inf"), float("-inf"), float("-inf")))

    for obj in meshes:
        obj_names.append(obj.name)
        for slot in obj.material_slots:
            if slot.material:
                mat_names.add(slot.material.name)

        eval_obj = obj.evaluated_get(depsgraph)
        me = eval_obj.to_mesh()
        try:
            me.calc_loop_triangles()
            total_verts += len(me.vertices)
            total_edges += len(me.edges)
            total_faces += len(me.polygons)
            total_tris += len(me.loop_triangles)

            for corner in obj.bound_box:
                wc = obj.matrix_world @ Vector(corner)
                min_v.x = min(min_v.x, wc.x)
                min_v.y = min(min_v.y, wc.y)
                min_v.z = min(min_v.z, wc.z)
                max_v.x = max(max_v.x, wc.x)
                max_v.y = max(max_v.y, wc.y)
                max_v.z = max(max_v.z, wc.z)

            bm = bmesh.new()
            try:
                bm.from_mesh(me)
                bm.edges.ensure_lookup_table()
                bm.faces.ensure_lookup_table()
                non_manifold_edges += sum(1 for e in bm.edges if not e.is_manifold)
                degenerate_faces += sum(1 for f in bm.faces if f.calc_area() < 1e-10)
                if len(bm.verts) > 0:
                    disconnected_components += count_connected_components(bm)
            finally:
                bm.free()
        finally:
            eval_obj.to_mesh_clear()

    if not meshes or min_v.x == float("inf"):
        bmin = [0.0, 0.0, 0.0]
        bmax = [0.0, 0.0, 0.0]
        dims = [0.0, 0.0, 0.0]
    else:
        bmin = [round(min_v.x, 5), round(min_v.y, 5), round(min_v.z, 5)]
        bmax = [round(max_v.x, 5), round(max_v.y, 5), round(max_v.z, 5)]
        dims = [round(max_v.x - min_v.x, 5), round(max_v.y - min_v.y, 5), round(max_v.z - min_v.z, 5)]

    return {
        "source": f"blender-{bpy.app.version_string}",
        "object_count": len(meshes),
        "vertex_count": total_verts,
        "edge_count": total_edges,
        "face_count": total_faces,
        "triangle_count": total_tris,
        "material_names": sorted(mat_names),
        "object_names": obj_names,
        "non_manifold_edges": non_manifold_edges,
        "disconnected_components": disconnected_components,
        "degenerate_faces": degenerate_faces,
        "bounds_min": bmin,
        "bounds_max": bmax,
        "dimensions": dims,
    }


def reset_scene() -> dict[str, Any]:
    ensure_object_mode()
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for me in list(bpy.data.meshes):
        if me.users == 0:
            bpy.data.meshes.remove(me)
    for mat in list(bpy.data.materials):
        if mat.users == 0:
            bpy.data.materials.remove(mat)
    for img in list(bpy.data.images):
        if img.users == 0:
            bpy.data.images.remove(img)
    for cam in list(bpy.data.cameras):
        if cam.users == 0:
            bpy.data.cameras.remove(cam)
    for lt in list(bpy.data.lights):
        if lt.users == 0:
            bpy.data.lights.remove(lt)
    return {"cleared": True, **inspect_scene_mesh_stats()}


def fingerprint_mesh() -> dict[str, Any]:
    """Deterministic geometry fingerprint of every mesh object in the scene.

    Used by Milestone 4D manual-edit detection: the desktop side compares this digest against the
    last accepted refinement SHA to tell artist edits apart from engine output. Per-object digests
    are sorted by name so vertex ordering within a mesh cannot change the result.
    """
    import hashlib
    import struct

    meshes = get_mesh_objects()
    per_object: dict[str, str] = {}
    total_verts = 0
    total_tris = 0
    for obj in sorted(meshes, key=lambda o: o.name):
        h = hashlib.sha256()
        n_verts = 0
        n_tris = 0
        me = obj.to_mesh() if obj.mode == "EDITED" else None
        bm = bmesh.new()
        try:
            bm.from_mesh(me if me is not None else obj.data)
            for v in bm.verts:
                h.update(struct.pack("fff", float(v.co.x), float(v.co.y), float(v.co.z)))
            n_verts = len(bm.verts)
            n_tris = len(bm.faces)
        finally:
            bm.free()
            if me is not None:
                obj.to_mesh_clear()
        per_object[obj.name] = h.hexdigest()
        total_verts += n_verts
        total_tris += n_tris
    combined = hashlib.sha256()
    for name in sorted(per_object):
        combined.update(name.encode("utf-8"))
        combined.update(bytes.fromhex(per_object[name]))
    return {
        "fingerprint": combined.hexdigest(),
        "object_count": len(meshes),
        "vertex_count": total_verts,
        "triangle_count": total_tris,
        "per_object": per_object,
    }


def find_refined_objects() -> dict[str, Any]:
    """Locate or adopt mesh objects under the persistent ``Forge3D_Refined`` name (Milestone 4D).

    Engine output is re-imported and then adopted into this name so a live session can always tell
    which geometry came from refinement. Existing ``Forge3D_Refined*`` objects are returned as-is;
    otherwise every mesh object in the scene is renamed (first keeps the bare name, extras get an
    index suffix). An empty scene simply yields nothing to adopt.
    """
    meshes = get_mesh_objects()
    existing = [o for o in meshes if o.name.startswith("Forge3D_Refined")]
    if existing:
        return {
            "names": [o.name for o in existing],
            "created": False,
            "object_count": len(existing),
        }
    names: list[str] = []
    for i, obj in enumerate(meshes):
        obj.name = "Forge3D_Refined" if i == 0 else f"Forge3D_Refined_{i:03d}"
        names.append(obj.name)
    return {"names": names, "created": bool(names), "object_count": len(meshes)}


def export_glb(path: str, apply_modifiers: bool = True, export_normals: bool = True) -> dict[str, Any]:
    out = Path(path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    ensure_object_mode()
    deselect_all()
    meshes = get_mesh_objects()
    for obj in meshes:
        obj.select_set(True)
    if meshes:
        bpy.context.view_layer.objects.active = meshes[0]
    bpy.ops.export_scene.gltf(
        filepath=str(out),
        export_format="GLB",
        use_selection=bool(meshes),
        export_apply=apply_modifiers,
        export_yup=True,
        export_normals=bool(export_normals),
        export_materials="EXPORT",
    )
    return {
        "path": str(out),
        "size_bytes": out.stat().st_size if out.exists() else 0,
        "object_count": len(meshes),
        "export_normals": bool(export_normals),
    }


def export_obj(path: str, apply_modifiers: bool = True) -> dict[str, Any]:
    out = Path(path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    ensure_object_mode()
    deselect_all()
    meshes = get_mesh_objects()
    for obj in meshes:
        obj.select_set(True)
    if meshes:
        bpy.context.view_layer.objects.active = meshes[0]
    bpy.ops.wm.obj_export(
        filepath=str(out),
        export_selected_objects=bool(meshes),
        apply_modifiers=apply_modifiers,
    )
    return {
        "path": str(out),
        "size_bytes": out.stat().st_size if out.exists() else 0,
    }


def export_blend(path: str) -> dict[str, Any]:
    out = Path(path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out), copy=True)
    return {
        "path": str(out),
        "size_bytes": out.stat().st_size if out.exists() else 0,
    }


def save_checkpoint(path: str, preview_glb_path: str = "") -> dict[str, Any]:
    blend_info = export_blend(path)
    stats = inspect_scene_mesh_stats()
    glb_info = None
    if preview_glb_path:
        glb_info = export_glb(preview_glb_path, apply_modifiers=True)
    return {
        "blend_path": blend_info["path"],
        "blend_size_bytes": blend_info["size_bytes"],
        "preview_glb_path": glb_info["path"] if glb_info else "",
        "stats": stats,
    }


def restore_checkpoint(path: str, preview_glb_path: str = "") -> dict[str, Any]:
    target = Path(path).resolve()
    if not target.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {target}")
    bpy.ops.wm.open_mainfile(filepath=str(target))
    stats = inspect_scene_mesh_stats()
    glb_info = None
    if preview_glb_path:
        glb_info = export_glb(preview_glb_path, apply_modifiers=True)
    return {
        "restored_path": str(target),
        "preview_glb_path": glb_info["path"] if glb_info else "",
        "stats": stats,
    }


def import_model(path: str, merge_vertices: bool = False, import_shading: str = "NORMALS") -> dict[str, Any]:
    src = Path(path).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Model file not found: {src}")
    ext = src.suffix.lower()
    ensure_object_mode()
    if ext in (".glb", ".gltf"):
        shading = str(import_shading).upper()
        if shading not in ("NORMALS", "FLAT", "SMOOTH"):
            shading = "NORMALS"
        bpy.ops.import_scene.gltf(
            filepath=str(src),
            merge_vertices=bool(merge_vertices),
            import_shading=shading,
        )
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=str(src))
    elif ext == ".stl":
        bpy.ops.wm.stl_import(filepath=str(src))
    else:
        raise ValueError(f"Unsupported model import format: {ext}")
    return {
        "imported_path": str(src),
        "merge_vertices": bool(merge_vertices),
        "import_shading": str(import_shading),
        "stats": inspect_scene_mesh_stats(),
    }


def import_generated_asset(
    path: str,
    collection_name: str = "Forge3D_Generated",
    assign_clay_material: bool = True,
    location_offset: list[float] | None = None,
) -> dict[str, Any]:
    """Non-destructively import an AI-generated mesh into a named collection without deleting user geometry."""
    src = Path(path).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Generated model file not found: {src}")

    ensure_object_mode()
    before_objs = set(bpy.data.objects)
    ext = src.suffix.lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(src))
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=str(src))
    elif ext == ".stl":
        bpy.ops.wm.stl_import(filepath=str(src))
    else:
        raise ValueError(f"Unsupported generated model format: {ext}")

    new_objs = [obj for obj in bpy.data.objects if obj not in before_objs]
    col = bpy.data.collections.get(collection_name)
    if col is None:
        col = bpy.data.collections.new(collection_name)
        bpy.context.scene.collection.children.link(col)

    clay_mat = None
    if assign_clay_material:
        clay_mat = get_or_create_pbr_material(
            "Mat_Forge3D_StudioClay",
            base_color=(0.64, 0.65, 0.67, 1.0),
            metallic=0.0,
            roughness=0.52,
            alpha=1.0,
        )

    offset = Vector(location_offset) if (location_offset and len(location_offset) == 3) else None
    imported_names: list[str] = []
    for obj in new_objs:
        # Move into target collection without touching pre-existing user objects
        for existing_col in list(obj.users_collection):
            existing_col.objects.unlink(obj)
        col.objects.link(obj)
        if offset is not None and obj.parent is None:
            obj.location = obj.location + offset
        if obj.type == "MESH":
            set_smooth_shading(obj)
            if clay_mat is not None and len(obj.data.materials) == 0:
                obj.data.materials.append(clay_mat)
        imported_names.append(obj.name)

    return {
        "imported_path": str(src),
        "collection": collection_name,
        "imported_objects": imported_names,
        "preserved_existing_count": len(before_objs),
        "stats": inspect_scene_mesh_stats(),
    }


def _get_collection_mesh_objects(collection_name: str) -> list[bpy.types.Object]:
    col = bpy.data.collections.get(collection_name)
    if col is None:
        return []
    return sorted([obj for obj in col.all_objects if obj.type == "MESH"], key=lambda o: o.name)


def _compute_collection_fingerprint(collection_name: str = "Forge3D_Refined") -> dict[str, Any]:
    """Compute a fast O(V) deterministic fingerprint for a Blender collection (pure stdlib + bpy)."""
    col = bpy.data.collections.get(collection_name)
    if col is None:
        return {
            "exists": False,
            "collection": collection_name,
            "object_count": 0,
            "object_names": [],
            "vertex_count": 0,
            "face_count": 0,
            "material_names": [],
            "uv_layers": [],
            "has_custom_normals": False,
            "bounds_min": [0.0, 0.0, 0.0],
            "bounds_max": [0.0, 0.0, 0.0],
            "fingerprint": "",
        }

    meshes = _get_collection_mesh_objects(collection_name)
    h = hashlib.sha256()
    total_v = 0
    total_f = 0
    mats: set[str] = set()
    uvs: set[str] = set()
    has_custom_n = False
    min_v = Vector((float("inf"), float("inf"), float("inf")))
    max_v = Vector((float("-inf"), float("-inf"), float("-inf")))

    for obj in meshes:
        me = obj.data
        nv = len(me.vertices)
        nf = len(me.polygons)
        total_v += nv
        total_f += nf
        obj_mats = [s.material.name for s in obj.material_slots if s.material]
        obj_uvs = [uv.name for uv in me.uv_layers]
        mats.update(obj_mats)
        uvs.update(obj_uvs)
        if getattr(me, "has_custom_normals", False):
            has_custom_n = True

        # Header metadata + world transform (rounded to 1e-4 so tiny float jitter stays stable)
        mat_vals = [round(float(x), 4) for row in obj.matrix_world for x in row]
        h.update(f"OBJ|{obj.name}|{nv}|{nf}|{obj_mats}|{obj_uvs}|{mat_vals}|".encode("utf-8"))

        # Fast O(V) vertex buffer digest quantized to 1e-4 using stdlib array + struct bytes
        if nv > 0:
            buf = array("f", [0.0]) * (nv * 3)
            me.vertices.foreach_get("co", buf)
            # Sample deterministically if massive, always hashing count + quantized values cleanly
            q = array("i", (int(round(c * 10000.0)) for c in buf))
            h.update(q.tobytes())

        for corner in obj.bound_box:
            wc = obj.matrix_world @ Vector(corner)
            min_v.x = min(min_v.x, wc.x)
            min_v.y = min(min_v.y, wc.y)
            min_v.z = min(min_v.z, wc.z)
            max_v.x = max(max_v.x, wc.x)
            max_v.y = max(max_v.y, wc.y)
            max_v.z = max(max_v.z, wc.z)

    if not meshes or min_v.x == float("inf"):
        bmin, bmax = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    else:
        bmin = [round(min_v.x, 5), round(min_v.y, 5), round(min_v.z, 5)]
        bmax = [round(max_v.x, 5), round(max_v.y, 5), round(max_v.z, 5)]

    return {
        "exists": True,
        "collection": collection_name,
        "object_count": len(meshes),
        "object_names": [o.name for o in meshes],
        "vertex_count": total_v,
        "face_count": total_f,
        "material_names": sorted(mats),
        "uv_layers": sorted(uvs),
        "has_custom_normals": has_custom_n,
        "bounds_min": bmin,
        "bounds_max": bmax,
        "fingerprint": h.hexdigest()[:32] if meshes else "empty",
    }


def get_collection_fingerprint(collection_name: str = "Forge3D_Refined") -> dict[str, Any]:
    """Return a deterministic content fingerprint for ``collection_name`` (read-only)."""
    return _compute_collection_fingerprint(collection_name)


def sync_refined_collection(
    path: str,
    collection_name: str = "Forge3D_Refined",
    assign_clay_material: bool = False,
    preserve_transforms: bool = True,
    hide_generated: bool = False,
) -> dict[str, Any]:
    """Non-destructively replace ONLY objects inside ``Forge3D_Refined``.

    Preserves ``Forge3D_Generated`` and all unrelated user collections/objects untouched.
    """
    src = Path(path).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Refined model file not found: {src}")

    ensure_object_mode()
    col = bpy.data.collections.get(collection_name)
    saved_root_matrix = None
    if col is not None:
        existing_meshes = _get_collection_mesh_objects(collection_name)
        if preserve_transforms and existing_meshes:
            root_obj = next((o for o in existing_meshes if o.parent is None), existing_meshes[0])
            saved_root_matrix = root_obj.matrix_world.copy()
        for obj in list(col.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        for me in list(bpy.data.meshes):
            if me.users == 0:
                bpy.data.meshes.remove(me)
    else:
        col = bpy.data.collections.new(collection_name)
        bpy.context.scene.collection.children.link(col)

    before_objs = set(bpy.data.objects)
    ext = src.suffix.lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(src), merge_vertices=True, import_shading="NORMALS")
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=str(src))
    elif ext == ".stl":
        bpy.ops.wm.stl_import(filepath=str(src))
    else:
        raise ValueError(f"Unsupported refined model format: {ext}")

    new_objs = [obj for obj in bpy.data.objects if obj not in before_objs]
    clay_mat = None
    if assign_clay_material:
        clay_mat = get_or_create_pbr_material(
            "Mat_Forge3D_RefinedClay",
            base_color=(0.66, 0.72, 0.70, 1.0),
            metallic=0.0,
            roughness=0.48,
            alpha=1.0,
        )

    imported_names: list[str] = []
    for obj in new_objs:
        for existing_col in list(obj.users_collection):
            existing_col.objects.unlink(obj)
        col.objects.link(obj)
        if saved_root_matrix is not None and obj.parent is None and obj.type == "MESH":
            obj.matrix_world = saved_root_matrix.copy()
        if obj.type == "MESH" and clay_mat is not None and len(obj.data.materials) == 0:
            obj.data.materials.append(clay_mat)
        imported_names.append(obj.name)

    if hide_generated:
        gen_col = bpy.data.collections.get("Forge3D_Generated")
        if gen_col is not None:
            gen_col.hide_viewport = True

    fp_info = _compute_collection_fingerprint(collection_name)
    return {
        "imported_path": str(src),
        "collection": collection_name,
        "imported_objects": imported_names,
        "fingerprint": fp_info,
        "stats": inspect_scene_mesh_stats(),
        "limitations": [
            "Modifiers are applied on GLB round-trip export.",
            "Custom non-Principled shader node trees are not preserved in GLB.",
        ],
    }


def export_collection_glb(
    path: str,
    collection_name: str = "Forge3D_Refined",
    apply_modifiers: bool = True,
    export_normals: bool = True,
) -> dict[str, Any]:
    """Export ONLY mesh objects in ``collection_name`` (or all scene meshes if empty) as GLB."""
    out = Path(path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    ensure_object_mode()
    deselect_all()
    meshes = _get_collection_mesh_objects(collection_name) if collection_name else get_mesh_objects()
    if not meshes:
        raise ValueError(f"No mesh objects found in collection '{collection_name or '<scene>'}'.")
    for obj in meshes:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    bpy.ops.export_scene.gltf(
        filepath=str(out),
        export_format="GLB",
        use_selection=True,
        export_apply=bool(apply_modifiers),
        export_yup=True,
        export_normals=bool(export_normals),
        export_materials="EXPORT",
    )
    return {
        "path": str(out),
        "collection": collection_name,
        "size_bytes": out.stat().st_size if out.exists() else 0,
        "object_count": len(meshes),
        "export_normals": bool(export_normals),
    }


def create_primitive(kind: str, name: str = "ForgePrimitive", size: float = 1.0, location: list[float] | None = None) -> dict[str, Any]:
    loc = tuple(location or [0.0, 0.0, 0.0])
    ensure_object_mode()
    if kind == "cube":
        bpy.ops.mesh.primitive_cube_add(size=size, location=loc)
    elif kind == "uv_sphere":
        bpy.ops.mesh.primitive_uv_sphere_add(radius=size * 0.5, location=loc)
    elif kind == "cylinder":
        bpy.ops.mesh.primitive_cylinder_add(radius=size * 0.5, depth=size, location=loc)
    elif kind == "cone":
        bpy.ops.mesh.primitive_cone_add(radius1=size * 0.5, depth=size, location=loc)
    elif kind == "torus":
        bpy.ops.mesh.primitive_torus_add(major_radius=size * 0.5, minor_radius=size * 0.16, location=loc)
    elif kind == "icosphere":
        bpy.ops.mesh.primitive_ico_sphere_add(radius=size * 0.5, location=loc)
    else:
        raise ValueError(f"Unsupported primitive kind: {kind}")
    obj = bpy.context.view_layer.objects.active
    obj.name = name
    set_smooth_shading(obj)
    return {"object_name": obj.name, "stats": inspect_scene_mesh_stats()}


def bevel_object(object_name: str = "", width: float = 0.02, segments: int = 2) -> dict[str, Any]:
    obj = resolve_target_object(object_name)
    mod = obj.modifiers.new(name="ForgeBevel", type="BEVEL")
    mod.width = width
    mod.segments = segments
    mod.limit_method = "ANGLE"
    apply_modifier(obj, mod.name)
    recalculate_mesh_normals(obj)
    return {"object_name": obj.name, "stats": inspect_scene_mesh_stats()}


def subdivide_object(object_name: str = "", levels: int = 1) -> dict[str, Any]:
    obj = resolve_target_object(object_name)
    mod = obj.modifiers.new(name="ForgeSubsurf", type="SUBSURF")
    mod.levels = levels
    mod.render_levels = levels
    apply_modifier(obj, mod.name)
    set_smooth_shading(obj)
    return {"object_name": obj.name, "stats": inspect_scene_mesh_stats()}


def decimate_object(object_name: str = "", ratio: float = 0.5) -> dict[str, Any]:
    obj = resolve_target_object(object_name)
    mod = obj.modifiers.new(name="ForgeDecimate", type="DECIMATE")
    mod.ratio = ratio
    apply_modifier(obj, mod.name)
    return {"object_name": obj.name, "stats": inspect_scene_mesh_stats()}


def smooth_normals(object_name: str = "") -> dict[str, Any]:
    obj = resolve_target_object(object_name)
    set_smooth_shading(obj)
    return {"object_name": obj.name, "stats": inspect_scene_mesh_stats()}


def recalculate_normals(object_name: str = "") -> dict[str, Any]:
    obj = resolve_target_object(object_name)
    recalculate_mesh_normals(obj)
    return {"object_name": obj.name, "stats": inspect_scene_mesh_stats()}


# ---------------------------------------------------------------------------
# Headless sculpt brushes (Phase 4) — pure bmesh, no GUI brush context needed.
# Center/offset arguments are interpreted in object-local coordinates; when the
# object has a non-identity transform, world-space points are converted on entry.
# ---------------------------------------------------------------------------


def _sculpt_center_local(obj: bpy.types.Object, center: list[float] | None) -> Vector:
    """Resolve a brush center in object-local space (explicit point or bounding-box center)."""
    if center is not None and len(center) == 3:
        return obj.matrix_world.inverted() @ Vector((float(center[0]), float(center[1]), float(center[2])))
    corner_sum = Vector((0.0, 0.0, 0.0))
    for corner in obj.bound_box:
        corner_sum += Vector(corner)
    return corner_sum / 8.0


def _sculpt_weights(
    bm: bmesh.types.BMesh,
    obj: bpy.types.Object,
    center: Vector,
    radius: float,
    vertex_group: str = "",
) -> dict[int, float]:
    """Compact smooth falloff weight per affected vertex index (0 outside radius).

    When ``vertex_group`` is given, deformation is locked to vertices carrying a
    positive weight in that group (region-specific geometry locking).
    """
    weights: dict[int, float] = {}
    deform_index = -1
    group_index = -1
    if vertex_group:
        vg = obj.vertex_groups.get(vertex_group)
        if vg is None:
            raise ValueError(f"Vertex group '{vertex_group}' not found on object '{obj.name}'.")
        deform_index = bm.verts.layers.deform.verify()
        group_index = vg.index

    for v in bm.verts:
        d = (v.co - center).length
        if d >= radius:
            continue
        t = d / radius
        w = (1.0 - t * t) ** 2
        if deform_index >= 0:
            vg_w = float(bm.verts[v.index][deform_index].get(group_index, 0.0))
            if vg_w <= 0.0:
                continue
            w *= min(1.0, vg_w)
        weights[v.index] = w
    return weights


def sculpt_draw(
    object_name: str = "",
    center: list[float] | None = None,
    radius: float = 0.1,
    strength: float = 0.5,
    direction: str = "normal",
    vertex_group: str = "",
) -> dict[str, Any]:
    """Draw-style brush: displace vertices within the falloff radius along normals or toward/away from the center."""
    obj = resolve_target_object(object_name)
    if direction not in ("normal", "toward_center", "away_from_center"):
        raise ValueError(f"Unsupported sculpt direction: {direction}")
    local_center = _sculpt_center_local(obj, center)
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bm.verts.ensure_lookup_table()
        weights = _sculpt_weights(bm, obj, local_center, radius, vertex_group)
        max_disp = 0.0
        for v in bm.verts:
            if v.index not in weights:
                continue
            w = weights[v.index]
            amount = radius * strength * w
            if direction == "normal":
                delta = Vector(v.normal) * amount
            else:
                toward = local_center - v.co
                if toward.length > 1e-9:
                    unit = toward.normalized()
                    sign = 1.0 if direction == "toward_center" else -1.0
                    delta = unit * (sign * amount)
                else:
                    delta = Vector((0.0, 0.0, 0.0))
            v.co += delta
            max_disp = max(max_disp, delta.length)
        bm.to_mesh(obj.data)
        obj.data.update()
    finally:
        bm.free()
    return {
        "object_name": obj.name,
        "affected_vertices": len(weights),
        "max_displacement": round(max_disp, 6),
        "stats": inspect_scene_mesh_stats(),
    }


def sculpt_grab(
    object_name: str = "",
    center: list[float] | None = None,
    radius: float = 0.1,
    strength: float = 0.5,
    offset: list[float] | None = None,
    vertex_group: str = "",
) -> dict[str, Any]:
    """Grab-style brush: translate the weighted region by a smooth-falloff-weighted offset vector."""
    obj = resolve_target_object(object_name)
    raw = offset or [0.0, 0.0, 0.0]
    off_world = Vector((float(raw[0]), float(raw[1]), float(raw[2])))
    local_center = _sculpt_center_local(obj, center)
    # Convert the world-space offset into object-local direction (rotation/scale aware).
    mw3 = obj.matrix_world.to_3x3()
    local_offset = mw3.inverted() @ off_world
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bm.verts.ensure_lookup_table()
        weights = _sculpt_weights(bm, obj, local_center, radius, vertex_group)
        max_disp = 0.0
        for v in bm.verts:
            if v.index not in weights:
                continue
            delta = local_offset * (weights[v.index] * strength)
            v.co += delta
            max_disp = max(max_disp, delta.length)
        bm.to_mesh(obj.data)
        obj.data.update()
    finally:
        bm.free()
    return {
        "object_name": obj.name,
        "affected_vertices": len(weights),
        "max_displacement": round(max_disp, 6),
        "stats": inspect_scene_mesh_stats(),
    }


def smooth_region(
    object_name: str = "",
    center: list[float] | None = None,
    radius: float = 0.15,
    factor: float = 0.5,
    iterations: int = 4,
    vertex_group: str = "",
) -> dict[str, Any]:
    """Falloff-weighted Laplacian smoothing inside a region — flattens bulges and local noise without touching the rest."""
    obj = resolve_target_object(object_name)
    local_center = _sculpt_center_local(obj, center)
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bm.verts.ensure_lookup_table()
        weights = _sculpt_weights(bm, obj, local_center, radius, vertex_group)
        if not weights:
            return {
                "object_name": obj.name,
                "affected_vertices": 0,
                "iterations": iterations,
                "stats": inspect_scene_mesh_stats(),
            }
        neighbor_map = {v.index: [e.other_vert(v).index for e in v.link_edges] for v in bm.verts if v.index in weights}
        for _ in range(max(1, iterations)):
            targets: dict[int, Vector] = {}
            for idx, neighbors in neighbor_map.items():
                if not neighbors:
                    continue
                avg = Vector((0.0, 0.0, 0.0))
                for nidx in neighbors:
                    avg += bm.verts[nidx].co
                avg /= float(len(neighbors))
                targets[idx] = avg
            max_disp = 0.0
            for idx, avg in targets.items():
                delta = (avg - bm.verts[idx].co) * (factor * weights[idx])
                bm.verts[idx].co += delta
                max_disp = max(max_disp, delta.length)
        bm.to_mesh(obj.data)
        obj.data.update()
    finally:
        bm.free()
    return {
        "object_name": obj.name,
        "affected_vertices": len(weights),
        "iterations": iterations,
        "stats": inspect_scene_mesh_stats(),
    }


def assign_pbr_material(
    object_name: str = "",
    material_name: str = "ForgeMaterial",
    base_color: list[float] | None = None,
    metallic: float = 0.0,
    roughness: float = 0.45,
    transmission: float = 0.0,
    ior: float = 1.45,
) -> dict[str, Any]:
    obj = resolve_target_object(object_name)
    bc = tuple(base_color or [0.7, 0.7, 0.72, 1.0])
    mat = get_or_create_pbr_material(
        name=material_name,
        base_color=bc,  # type: ignore[arg-type]
        metallic=metallic,
        roughness=roughness,
        transmission=transmission,
        ior=ior,
        alpha=bc[3],
    )
    if obj.data.materials:
        obj.data.materials[0] = mat
    else:
        obj.data.materials.append(mat)
    return {"object_name": obj.name, "material_name": mat.name, "stats": inspect_scene_mesh_stats()}
