"""Milestone 4A localized & guarded Blender 5.2 repair operations.

Strictly stdlib + bpy/bmesh/mathutils (zero third-party pip packages inside Blender).

Preserves material assignments, UV seams, sharp edges, creases, vertex groups,
intentional disconnected components, open shells, and protected bounding regions.
"""

from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from typing import Any

import bmesh
import bpy
from mathutils import Matrix, Vector

from .geometry_ops import (
    apply_modifier,
    deselect_all,
    ensure_object_mode,
    get_mesh_objects,
    inspect_scene_mesh_stats,
)


def _target_mesh_objects(object_name: str = "") -> list[bpy.types.Object]:
    if object_name:
        obj = bpy.data.objects.get(object_name)
        if obj is None or obj.type != "MESH":
            raise ValueError(f"Mesh object '{object_name}' not found.")
        return [obj]
    meshes = get_mesh_objects()
    if not meshes:
        raise ValueError("No mesh objects exist in the current Blender scene.")
    return meshes


def _world_aabb(obj: bpy.types.Object) -> tuple[Vector, Vector]:
    """World-space AABB computed from actual vertex coordinates.

    ``obj.bound_box`` is a lazily-updated cache that can be stale right after bmesh writes +
    ``data.update()`` (no depsgraph re-evaluation yet), so walk the mesh directly.
    """
    mn = Vector((float("inf"), float("inf"), float("inf")))
    mx = Vector((float("-inf"), float("-inf"), float("-inf")))
    mw = obj.matrix_world
    if obj.type == "MESH" and len(obj.data.vertices):
        for v in obj.data.vertices:
            wc = mw @ v.co
            mn.x = min(mn.x, wc.x)
            mn.y = min(mn.y, wc.y)
            mn.z = min(mn.z, wc.z)
            mx.x = max(mx.x, wc.x)
            mx.y = max(mx.y, wc.y)
            mx.z = max(mx.z, wc.z)
    if not math.isfinite(mn.x):
        return Vector((0.0, 0.0, 0.0)), Vector((0.0, 0.0, 0.0))
    return mn, mx


def _aabb_intersects(
    a_min: Vector,
    a_max: Vector,
    b_min: Vector,
    b_max: Vector,
    eps: float = 0.0,
) -> bool:
    return (
        a_max.x >= b_min.x - eps
        and b_max.x >= a_min.x - eps
        and a_max.y >= b_min.y - eps
        and b_max.y >= a_min.y - eps
        and a_max.z >= b_min.z - eps
        and b_max.z >= a_min.z - eps
    )


def _point_in_aabb(pt: Vector, b_min: Vector, b_max: Vector, eps: float = 0.0) -> bool:
    return (
        b_min.x - eps <= pt.x <= b_max.x + eps
        and b_min.y - eps <= pt.y <= b_max.y + eps
        and b_min.z - eps <= pt.z <= b_max.z + eps
    )


def _normalize_protected_boxes(
    protected_bounds_blender: list[list[list[float]]] | None,
) -> list[tuple[Vector, Vector]]:
    boxes: list[tuple[Vector, Vector]] = []
    if not protected_bounds_blender:
        return boxes
    for entry in protected_bounds_blender:
        if len(entry) != 2 or len(entry[0]) != 3 or len(entry[1]) != 3:
            continue
        p0 = Vector((float(entry[0][0]), float(entry[0][1]), float(entry[0][2])))
        p1 = Vector((float(entry[1][0]), float(entry[1][1]), float(entry[1][2])))
        bmin = Vector((min(p0.x, p1.x), min(p0.y, p1.y), min(p0.z, p1.z)))
        bmax = Vector((max(p0.x, p1.x), max(p0.y, p1.y), max(p0.z, p1.z)))
        boxes.append((bmin, bmax))
    return boxes


def _count_inconsistent_manifold_edges(bm: bmesh.types.BMesh) -> int:
    inconsistent = 0
    for edge in bm.edges:
        if len(edge.link_faces) != 2:
            continue
        f0, f1 = edge.link_faces[0], edge.link_faces[1]
        # Consistent winding traverses a shared edge in opposite directions
        d0 = None
        d1 = None
        for loop in f0.loops:
            if loop.edge == edge:
                d0 = (loop.vert.index, loop.link_loop_next.vert.index)
                break
        for loop in f1.loops:
            if loop.edge == edge:
                d1 = (loop.vert.index, loop.link_loop_next.vert.index)
                break
        if d0 is not None and d1 is not None and d0 == d1:
            inconsistent += 1
    return inconsistent


def _has_duplicate_loop_verts(face: bmesh.types.BMFace) -> bool:
    idxs = [v.index for v in face.verts]
    return len(idxs) != len(set(idxs))


def _obj_diag(obj: bpy.types.Object) -> float:
    bmin, bmax = _world_aabb(obj)
    return max(1e-6, (bmax - bmin).length)


def _collapse_degenerates_manifold_safe(
    bm: bmesh.types.BMesh,
    area_eps: float,
    edge_eps: float,
    max_passes: int = 5,
) -> None:
    """Eliminate degenerate triangles via dissolve_degenerate + manifold shortest-edge collapse
    without punching boundary holes into watertight meshes.
    """
    eff_edge_eps = max(float(edge_eps), 1e-6)
    for _ in range(max_passes):
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        bmesh.ops.dissolve_degenerate(bm, dist=eff_edge_eps, edges=list(bm.edges))
        bm.faces.ensure_lookup_table()
        rem = [f for f in bm.faces if f.is_valid and (f.calc_area() < area_eps or _has_duplicate_loop_verts(f))]
        if not rem:
            break
        short_edges: list[bmesh.types.BMEdge] = []
        used_verts: set[int] = set()
        for f in rem:
            if not f.is_valid or not f.edges:
                continue
            cand = [e for e in f.edges if e.is_valid and len(e.link_faces) == 2]
            if not cand:
                continue
            se = min(cand, key=lambda e: e.calc_length())
            v0i, v1i = se.verts[0].index, se.verts[1].index
            if v0i in used_verts or v1i in used_verts:
                continue
            used_verts.add(v0i)
            used_verts.add(v1i)
            short_edges.append(se)
        if not short_edges:
            break
        bmesh.ops.collapse(bm, edges=short_edges, uvs=True)

    # Only delete strictly uncollapsible loose/non-manifold degenerate faces (0 valid manifold edges)
    bm.faces.ensure_lookup_table()
    final_rem = [
        f
        for f in bm.faces
        if f.is_valid
        and (f.calc_area() < area_eps or _has_duplicate_loop_verts(f))
        and all(len(e.link_faces) != 2 for e in f.edges)
    ]
    if final_rem:
        bmesh.ops.delete(bm, geom=final_rem, context="FACES")


def _weld_gltf_split_corners_if_closed(obj: bpy.types.Object, dist: float = 1e-6) -> bool:
    """Weld strictly coincident glTF flat-normal/UV corner splits INSIDE one object only.

    Marks split edges sharp/seam before welding so shading and per-loop UVs remain intact.
    Refuses welding if the object is genuinely an open shell (e.g. cup with large unpartnered rim).
    """
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        before_bd = sum(1 for e in bm.edges if len(e.link_faces) == 1)
        if before_bd == 0 or len(bm.verts) < 4:
            return False

        b_verts = {v for e in bm.edges if len(e.link_faces) == 1 for v in e.verts}
        cell = max(dist * 10.0, 1e-5)
        buckets: dict[tuple[int, int, int], list[bmesh.types.BMVert]] = {}
        for v in b_verts:
            key = (int(math.floor(v.co.x / cell)), int(math.floor(v.co.y / cell)), int(math.floor(v.co.z / cell)))
            buckets.setdefault(key, []).append(v)
        partnered = 0
        for v in b_verts:
            cx, cy, cz = int(math.floor(v.co.x / cell)), int(math.floor(v.co.y / cell)), int(math.floor(v.co.z / cell))
            found = False
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        for o in buckets.get((cx + dx, cy + dy, cz + dz), ()):
                            if o != v and (o.co - v.co).length <= dist:
                                found = True
                                break
                        if found:
                            break
                    if found:
                        break
                if found:
                    break
            if found:
                partnered += 1
        if partnered < int(len(b_verts) * 0.90):
            return False

        has_uv = len(bm.loops.layers.uv) > 0
        for e in bm.edges:
            if len(e.link_faces) == 1:
                if not e.link_faces[0].smooth:
                    e.smooth = False
                if has_uv:
                    e.seam = True

        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=dist)
        bm.edges.ensure_lookup_table()
        after_bd = sum(1 for e in bm.edges if len(e.link_faces) == 1)
        if after_bd >= before_bd:
            return False
        bm.to_mesh(obj.data)
        obj.data.update()
        return True
    finally:
        bm.free()


def clean_degenerate_geometry(
    object_name: str = "",
    area_eps: float = 1e-10,
    edge_eps: float = 1e-7,
    max_face_drop_ratio: float = 0.01,
    target_face_indices: list[int] | None = None,
) -> dict[str, Any]:
    """Dissolve zero-length edges and collapse degenerate faces per object without punching boundary holes."""
    ensure_object_mode()
    objs = _target_mesh_objects(object_name)
    total_before_degen = 0
    total_after_degen = 0
    total_removed_faces = 0
    total_before_bd = 0
    total_after_bd = 0
    total_before_verts = 0
    total_after_verts = 0
    total_before_faces = 0
    total_after_faces = 0
    touched: list[str] = []

    for obj in objs:
        bm = bmesh.new()
        try:
            bm.from_mesh(obj.data)
            bm.verts.ensure_lookup_table()
            bm.edges.ensure_lookup_table()
            bm.faces.ensure_lookup_table()
            before_verts = len(bm.verts)
            before_faces = len(bm.faces)
            total_before_verts += before_verts
            total_before_faces += before_faces
            if before_faces == 0:
                continue

            before_bd = sum(1 for e in bm.edges if len(e.link_faces) == 1)
            total_before_bd += before_bd
            degen_faces = [
                f
                for f in bm.faces
                if (f.calc_area() < area_eps or _has_duplicate_loop_verts(f))
            ]
            before_degen = len(degen_faces)
            total_before_degen += before_degen

            if before_degen == 0 and not any(e.calc_length() < edge_eps for e in bm.edges):
                total_after_verts += before_verts
                total_after_faces += before_faces
                total_after_bd += before_bd
                continue

            _collapse_degenerates_manifold_safe(bm, area_eps=area_eps, edge_eps=edge_eps, max_passes=5)

            bm.verts.ensure_lookup_table()
            bm.edges.ensure_lookup_table()
            bm.faces.ensure_lookup_table()
            after_verts = len(bm.verts)
            after_faces = len(bm.faces)
            after_bd = sum(1 for e in bm.edges if len(e.link_faces) == 1)

            drop_ratio = float(before_faces - after_faces) / float(max(1, before_faces))
            if drop_ratio > float(max_face_drop_ratio):
                raise ValueError(
                    f"Degenerate cleanup aborted on '{obj.name}': face drop ratio "
                    f"{drop_ratio:.4f} exceeds safety limit {max_face_drop_ratio:.4f}."
                )
            if after_bd > before_bd:
                raise ValueError(
                    f"Degenerate cleanup aborted on '{obj.name}': boundary edges increased "
                    f"({before_bd} -> {after_bd}); refusing to punch holes in mesh."
                )

            after_degen = sum(
                1 for f in bm.faces if (f.calc_area() < area_eps or _has_duplicate_loop_verts(f))
            )
            total_after_degen += after_degen
            total_after_verts += after_verts
            total_after_faces += after_faces
            total_after_bd += after_bd
            total_removed_faces += max(0, before_faces - after_faces)

            if before_faces != after_faces or before_degen != after_degen or before_verts != after_verts:
                bm.to_mesh(obj.data)
                obj.data.update()
                touched.append(obj.name)
        finally:
            bm.free()

    return {
        "object_names": touched,
        "before_degenerate": total_before_degen,
        "after_degenerate": total_after_degen,
        "before_boundary_edges": total_before_bd,
        "after_boundary_edges": total_after_bd,
        "before_verts": total_before_verts,
        "after_verts": total_after_verts,
        "before_faces": total_before_faces,
        "after_faces": total_after_faces,
        "removed_faces": total_removed_faces,
        "stats": inspect_scene_mesh_stats(),
    }


def _vertex_uv_is_continuous(v: bmesh.types.BMVert, uv_layer: Any, uv_eps: float = 1e-5) -> bool:
    loops = v.link_loops
    if len(loops) <= 1:
        return True
    first = loops[0][uv_layer].uv
    for lp in loops[1:]:
        uv = lp[uv_layer].uv
        if abs(uv.x - first.x) > uv_eps or abs(uv.y - first.y) > uv_eps:
            return False
    return True


def _bm_vertex_components(bm: bmesh.types.BMesh) -> tuple[dict[int, int], set[int]]:
    """Return (vert_index -> comp_id, set of comp_ids that are closed shells)."""
    bm.verts.ensure_lookup_table()
    comp_map: dict[int, int] = {}
    closed_comps: set[int] = set()
    cid = 0
    for v in bm.verts:
        if v.index in comp_map:
            continue
        q = deque([v])
        comp_map[v.index] = cid
        face_ids: set[int] = set()
        has_boundary = False
        while q:
            cur = q.popleft()
            for f in cur.link_faces:
                face_ids.add(f.index)
            for e in cur.link_edges:
                if len(e.link_faces) == 1:
                    has_boundary = True
                other = e.other_vert(cur)
                if other.index not in comp_map:
                    comp_map[other.index] = cid
                    q.append(other)
        if not has_boundary and len(face_ids) >= 4:
            closed_comps.add(cid)
        cid += 1
    return comp_map, closed_comps


def remove_doubles_safe(
    object_name: str = "",
    distance: float = 0.0,
    preserve_uv_seams: bool = True,
    preserve_sharp_edges: bool = True,
    preserve_material_boundaries: bool = True,
    preserve_separate_closed_components: bool = True,
) -> dict[str, Any]:
    """Safely weld near-duplicate vertices while preserving seams, sharp edges, materials, and separate shells."""
    ensure_object_mode()
    objs = _target_mesh_objects(object_name)
    total_before = 0
    total_after = 0
    total_merged = 0
    touched: list[str] = []
    last_eps = 0.0

    for obj in objs:
        diag = _obj_diag(obj)
        auto_eps = min(1e-5 * diag, 1e-4)
        max_allowed = 1e-3 * diag
        eps = auto_eps if distance <= 0.0 else min(float(distance), max_allowed)
        eps = max(1e-9, eps)
        last_eps = eps

        bm = bmesh.new()
        try:
            bm.from_mesh(obj.data)
            bm.verts.ensure_lookup_table()
            bm.edges.ensure_lookup_table()
            bm.faces.ensure_lookup_table()
            before_v = len(bm.verts)
            total_before += before_v
            if before_v < 2:
                total_after += before_v
                continue

            comp_map, closed_comps = _bm_vertex_components(bm)
            uv_layers = list(bm.loops.layers.uv.values()) if preserve_uv_seams else []
            crease_layer = bm.edges.layers.float.get("crease_edge") if preserve_sharp_edges else None

            groups: dict[tuple[Any, ...], list[bmesh.types.BMVert]] = {}
            for v in bm.verts:
                skip = False
                if preserve_uv_seams:
                    if any(e.seam for e in v.link_edges):
                        skip = True
                    elif uv_layers and any(not _vertex_uv_is_continuous(v, ul) for ul in uv_layers):
                        skip = True
                if not skip and preserve_sharp_edges:
                    if any(not e.smooth for e in v.link_edges):
                        skip = True
                    elif crease_layer is not None and any(e[crease_layer] > 0.0 for e in v.link_edges):
                        skip = True
                if skip:
                    continue

                cid = comp_map.get(v.index, -1)
                comp_key = cid if (preserve_separate_closed_components and cid in closed_comps) else -1
                if preserve_material_boundaries:
                    mat_key = tuple(sorted({f.material_index for f in v.link_faces}))
                else:
                    mat_key = ()
                key = (comp_key, mat_key)
                groups.setdefault(key, []).append(v)

            for gverts in groups.values():
                if len(gverts) >= 2:
                    alive = [v for v in gverts if v.is_valid]
                    if len(alive) >= 2:
                        bmesh.ops.remove_doubles(bm, verts=alive, dist=eps)

            bm.verts.ensure_lookup_table()
            after_v = len(bm.verts)
            total_after += after_v
            merged = max(0, before_v - after_v)
            total_merged += merged
            if merged > 0:
                bm.to_mesh(obj.data)
                obj.data.update()
                touched.append(obj.name)
        finally:
            bm.free()

    return {
        "object_names": touched,
        "merged_count": total_merged,
        "distance_used": last_eps,
        "before_verts": total_before,
        "after_verts": total_after,
        "stats": inspect_scene_mesh_stats(),
    }


def recalculate_normals_safe(
    object_name: str = "",
    skip_open_thin_shells: bool = True,
) -> dict[str, Any]:
    """Recalculate outward-facing normals while skipping intentional open thin shells when safe."""
    ensure_object_mode()
    objs = _target_mesh_objects(object_name)
    before_bad = 0
    after_bad = 0
    skipped: list[str] = []
    touched: list[str] = []

    for obj in objs:
        bm = bmesh.new()
        try:
            bm.from_mesh(obj.data)
            bm.verts.ensure_lookup_table()
            bm.edges.ensure_lookup_table()
            bm.faces.ensure_lookup_table()
            if not bm.faces:
                continue

            cur_bad = _count_inconsistent_manifold_edges(bm)
            before_bad += cur_bad
            boundary_edges = sum(1 for e in bm.edges if len(e.link_faces) == 1)
            if skip_open_thin_shells and boundary_edges > 0 and cur_bad == 0:
                skipped.append(obj.name)
                after_bad += cur_bad
                continue

            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            bm.verts.ensure_lookup_table()
            bm.edges.ensure_lookup_table()
            bm.faces.ensure_lookup_table()
            new_bad = _count_inconsistent_manifold_edges(bm)
            if new_bad > cur_bad:
                # Refuse worsening winding consistency
                skipped.append(obj.name)
                after_bad += cur_bad
                continue

            after_bad += new_bad
            bm.to_mesh(obj.data)
            obj.data.update()
            touched.append(obj.name)
        finally:
            bm.free()

    return {
        "object_names": touched,
        "skipped_objects": skipped,
        "before_inconsistent_edges": before_bad,
        "after_inconsistent_edges": after_bad,
        "stats": inspect_scene_mesh_stats(),
    }


def _trace_boundary_loops(bm: bmesh.types.BMesh) -> list[list[bmesh.types.BMEdge]]:
    b_edges = [e for e in bm.edges if len(e.link_faces) == 1]
    if not b_edges:
        return []
    vert_to_edges: dict[int, list[bmesh.types.BMEdge]] = {}
    for e in b_edges:
        for v in e.verts:
            vert_to_edges.setdefault(v.index, []).append(e)
    visited: set[int] = set()
    loops: list[list[bmesh.types.BMEdge]] = []
    for e in b_edges:
        if e.index in visited:
            continue
        comp_edges: list[bmesh.types.BMEdge] = []
        q = deque([e])
        visited.add(e.index)
        while q:
            cur = q.popleft()
            comp_edges.append(cur)
            for v in cur.verts:
                for nb in vert_to_edges.get(v.index, []):
                    if nb.index not in visited:
                        visited.add(nb.index)
                        q.append(nb)
        loops.append(comp_edges)
    return loops


def _estimate_loop_area(loop_edges: list[bmesh.types.BMEdge], mat_world: Matrix) -> tuple[float, Vector]:
    pts_set: dict[int, Vector] = {}
    for e in loop_edges:
        for v in e.verts:
            if v.index not in pts_set:
                pts_set[v.index] = mat_world @ v.co
    pts = list(pts_set.values())
    if len(pts) < 3:
        return 0.0, (pts[0] if pts else Vector((0.0, 0.0, 0.0)))
    centroid = sum(pts, Vector((0.0, 0.0, 0.0))) / float(len(pts))
    area = 0.0
    for e in loop_edges:
        p0 = mat_world @ e.verts[0].co
        p1 = mat_world @ e.verts[1].co
        area += 0.5 * (p0 - centroid).cross(p1 - centroid).length
    return area, centroid


def fill_small_holes(
    object_name: str = "",
    max_sides: int = 16,
    max_hole_area_ratio: float = 0.02,
    require_predominantly_closed: bool = True,
    max_boundary_edge_ratio: float = 0.15,
    max_loops_to_fill: int = 8,
    protected_bounds_blender: list[list[list[float]]] | None = None,
) -> dict[str, Any]:
    """Fill small unintended boundary holes while refusing to cap open shells or protected openings."""
    ensure_object_mode()
    objs = _target_mesh_objects(object_name)
    protected = _normalize_protected_boxes(protected_bounds_blender)
    loops_detected = 0
    loops_filled = 0
    loops_skipped = 0
    faces_added = 0
    touched: list[str] = []

    for obj in objs:
        bm = bmesh.new()
        try:
            bm.from_mesh(obj.data)
            bm.verts.ensure_lookup_table()
            bm.edges.ensure_lookup_table()
            bm.faces.ensure_lookup_table()
            if not bm.edges or not bm.faces:
                continue

            b_edge_count = sum(1 for e in bm.edges if len(e.link_faces) == 1)
            if b_edge_count == 0:
                continue
            before_nm = sum(1 for e in bm.edges if len(e.link_faces) > 2)

            # Weld coincident UV/normal-split boundary vertices within THIS object only
            # so holes_fill caps a single clean loop instead of introducing non-manifold edges.
            boundary_verts = [v for v in bm.verts if any(len(e.link_faces) == 1 for e in v.link_edges)]
            if len(boundary_verts) >= 2:
                bmesh.ops.remove_doubles(bm, verts=boundary_verts, dist=1e-6)
                bm.verts.ensure_lookup_table()
                bm.edges.ensure_lookup_table()
                bm.faces.ensure_lookup_table()
                b_edge_count = sum(1 for e in bm.edges if len(e.link_faces) == 1)
                if b_edge_count == 0:
                    continue

            loops = _trace_boundary_loops(bm)
            loops_detected += len(loops)
            b_ratio = float(b_edge_count) / float(max(1, len(bm.edges)))
            if require_predominantly_closed and b_ratio > float(max_boundary_edge_ratio):
                loops_skipped += len(loops)
                continue

            # World-space total mesh area
            scale_area = abs(obj.matrix_world.determinant()) ** (2.0 / 3.0)
            mesh_area = max(1e-8, sum(f.calc_area() for f in bm.faces) * scale_area)
            before_face_count = len(bm.faces)
            filled_this_obj = 0

            for loop_edges in loops:
                if filled_this_obj >= int(max_loops_to_fill) or loops_filled >= int(max_loops_to_fill):
                    loops_skipped += 1
                    continue
                if len(loop_edges) > int(max_sides):
                    loops_skipped += 1
                    continue
                loop_area, loop_centroid = _estimate_loop_area(loop_edges, obj.matrix_world)
                if (loop_area / mesh_area) > float(max_hole_area_ratio):
                    loops_skipped += 1
                    continue
                if any(_point_in_aabb(loop_centroid, bmin, bmax, eps=1e-4) for bmin, bmax in protected):
                    loops_skipped += 1
                    continue

                alive_edges = [e for e in loop_edges if e.is_valid and len(e.link_faces) == 1]
                if len(alive_edges) < 3:
                    loops_skipped += 1
                    continue
                existing_faces = set(bm.faces)
                res = bmesh.ops.holes_fill(bm, edges=alive_edges, sides=int(max_sides))
                new_faces = [g for g in (res.get("faces") or []) if isinstance(g, bmesh.types.BMFace)]
                if not new_faces:
                    new_faces = [f for f in bm.faces if f not in existing_faces]
                if new_faces:
                    # Copy material index from adjacent neighbor face
                    neighbor_mats: list[int] = []
                    for e in alive_edges:
                        for f in e.link_faces:
                            if f not in new_faces:
                                neighbor_mats.append(f.material_index)
                    mat_idx = neighbor_mats[0] if neighbor_mats else 0
                    for nf in new_faces:
                        nf.material_index = mat_idx
                    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
                    loops_filled += 1
                    filled_this_obj += 1
                else:
                    loops_skipped += 1

            bm.edges.ensure_lookup_table()
            bm.faces.ensure_lookup_table()
            after_nm = sum(1 for e in bm.edges if len(e.link_faces) > 2)
            added = max(0, len(bm.faces) - before_face_count)
            if filled_this_obj > 0 and added > 0 and after_nm <= before_nm:
                faces_added += added
                bm.to_mesh(obj.data)
                obj.data.update()
                touched.append(obj.name)
        finally:
            bm.free()

    return {
        "object_names": touched,
        "loops_detected": loops_detected,
        "loops_filled": loops_filled,
        "loops_skipped_guarded": loops_skipped,
        "faces_added": faces_added,
        "stats": inspect_scene_mesh_stats(),
    }


def _collect_world_components(objs: list[bpy.types.Object], weld_eps: float = 1e-6) -> list[dict[str, Any]]:
    """Collect world-space connected components grouped by quantized local vertex positions.

    Grouping by quantized position ensures glTF normal/UV seam splits never split a single
    continuous surface into phantom disconnected floaters.
    """
    comps: list[dict[str, Any]] = []
    for obj in objs:
        bm = bmesh.new()
        try:
            bm.from_mesh(obj.data)
            bm.verts.ensure_lookup_table()
            bm.faces.ensure_lookup_table()
            if not bm.faces:
                continue

            # Map every BMVert index to a quantized local position key
            vert_key: list[tuple[int, int, int]] = []
            key_to_verts: dict[tuple[int, int, int], list[int]] = {}
            for v in bm.verts:
                k = (
                    int(round(v.co.x / weld_eps)),
                    int(round(v.co.y / weld_eps)),
                    int(round(v.co.z / weld_eps)),
                )
                vert_key.append(k)
                key_to_verts.setdefault(k, []).append(v.index)

            visited_keys: set[tuple[int, int, int]] = set()
            mw = obj.matrix_world
            scale_area = abs(mw.determinant()) ** (2.0 / 3.0)
            for k_start in key_to_verts:
                if k_start in visited_keys:
                    continue
                q = deque([k_start])
                visited_keys.add(k_start)
                v_indices: list[int] = []
                f_set: set[int] = set()
                while q:
                    cur_k = q.popleft()
                    for vi in key_to_verts[cur_k]:
                        v_indices.append(vi)
                        v_bm = bm.verts[vi]
                        for f in v_bm.link_faces:
                            f_set.add(f.index)
                        for e in v_bm.link_edges:
                            other_k = vert_key[e.other_vert(v_bm).index]
                            if other_k not in visited_keys:
                                visited_keys.add(other_k)
                                q.append(other_k)
                if not f_set:
                    continue
                bmin = Vector((float("inf"), float("inf"), float("inf")))
                bmax = Vector((float("-inf"), float("-inf"), float("-inf")))
                csum = Vector((0.0, 0.0, 0.0))
                uniq_keys: set[tuple[int, int, int]] = set()
                for vi in v_indices:
                    ck = vert_key[vi]
                    if ck in uniq_keys:
                        continue
                    uniq_keys.add(ck)
                    wp = mw @ bm.verts[vi].co
                    csum += wp
                    bmin.x = min(bmin.x, wp.x)
                    bmin.y = min(bmin.y, wp.y)
                    bmin.z = min(bmin.z, wp.z)
                    bmax.x = max(bmax.x, wp.x)
                    bmax.y = max(bmax.y, wp.y)
                    bmax.z = max(bmax.z, wp.z)
                centroid = csum / float(max(1, len(uniq_keys)))
                area = sum(bm.faces[fi].calc_area() for fi in f_set) * scale_area
                comps.append(
                    {
                        "obj_name": obj.name,
                        "face_indices": sorted(f_set),
                        "face_count": len(f_set),
                        "area": area,
                        "bmin": bmin,
                        "bmax": bmax,
                        "span": (bmax - bmin).length,
                        "centroid": centroid,
                    }
                )
        finally:
            bm.free()
    comps.sort(key=lambda c: c["face_count"], reverse=True)
    return comps


def remove_small_floaters_guarded(
    object_name: str = "",
    max_face_ratio: float = 0.005,
    max_span_ratio: float = 0.08,
    max_area_ratio: float = 0.005,
    preserve_symmetric_pairs: bool = True,
    protected_bounds_blender: list[list[list[float]]] | None = None,
    allowed_component_bboxes_blender: list[list[list[float]]] | None = None,
) -> dict[str, Any]:
    """Remove tiny confirmed stray floaters while protecting main body, symmetric pairs, and locked bounds."""
    ensure_object_mode()
    objs = _target_mesh_objects(object_name)
    comps = _collect_world_components(objs)
    comps.sort(key=lambda c: c["area"], reverse=True)
    if len(comps) <= 1:
        return {
            "removed_component_count": 0,
            "kept_component_count": len(comps),
            "skipped_protected_reasons": [],
            "stats": inspect_scene_mesh_stats(),
        }

    total_faces = max(1, sum(c["face_count"] for c in comps))
    total_area = max(1e-8, sum(c["area"] for c in comps))
    gmin = Vector((min(c["bmin"].x for c in comps), min(c["bmin"].y for c in comps), min(c["bmin"].z for c in comps)))
    gmax = Vector((max(c["bmax"].x for c in comps), max(c["bmax"].y for c in comps), max(c["bmax"].z for c in comps)))
    gdiag = max(1e-6, (gmax - gmin).length)

    protected = _normalize_protected_boxes(protected_bounds_blender)
    allowed_boxes = (
        _normalize_protected_boxes(allowed_component_bboxes_blender)
        if allowed_component_bboxes_blender is not None
        else None
    )

    to_remove_by_obj: dict[str, set[int]] = {}
    removed_count = 0
    kept_count = 1  # Primary component index 0 always kept
    skipped_reasons: list[str] = []

    for i, comp in enumerate(comps[1:], start=1):
        f_ratio = float(comp["face_count"]) / float(total_faces)
        a_ratio = float(comp["area"]) / float(total_area)
        s_ratio = float(comp["span"]) / float(gdiag)

        if f_ratio >= max_face_ratio or s_ratio >= max_span_ratio or a_ratio >= max_area_ratio:
            kept_count += 1
            skipped_reasons.append(f"{comp['obj_name']}:exceeds_floater_size")
            continue

        if any(_aabb_intersects(comp["bmin"], comp["bmax"], bmin, bmax, eps=1e-4) for bmin, bmax in protected):
            kept_count += 1
            skipped_reasons.append(f"{comp['obj_name']}:intersects_protected_region")
            continue

        if preserve_symmetric_pairs:
            mirror_c = Vector((-comp["centroid"].x, comp["centroid"].y, comp["centroid"].z))
            sym_tol = 0.08 * gdiag
            has_partner = False
            for j, other in enumerate(comps):
                if j == i or j == 0:
                    continue
                if (other["centroid"] - mirror_c).length <= sym_tol:
                    ratio = float(other["face_count"]) / float(max(1, comp["face_count"]))
                    if 0.45 <= ratio <= 2.2:
                        has_partner = True
                        break
            if has_partner:
                kept_count += 1
                skipped_reasons.append(f"{comp['obj_name']}:symmetric_pair_preserved")
                continue

        if allowed_boxes is not None:
            if not any(_point_in_aabb(comp["centroid"], bmin, bmax, eps=1e-3) for bmin, bmax in allowed_boxes):
                kept_count += 1
                skipped_reasons.append(f"{comp['obj_name']}:not_in_allowed_floater_boxes")
                continue

        to_remove_by_obj.setdefault(comp["obj_name"], set()).update(comp["face_indices"])
        removed_count += 1

    for obj_name, fset in to_remove_by_obj.items():
        obj = bpy.data.objects.get(obj_name)
        if obj is None or obj.type != "MESH":
            continue
        bm = bmesh.new()
        try:
            bm.from_mesh(obj.data)
            bm.faces.ensure_lookup_table()
            del_faces = [bm.faces[fi] for fi in fset if 0 <= fi < len(bm.faces)]
            if del_faces:
                bmesh.ops.delete(bm, geom=del_faces, context="FACES")
            # Remove any orphaned loose vertices
            loose_verts = [v for v in bm.verts if not v.link_faces]
            if loose_verts:
                bmesh.ops.delete(bm, geom=loose_verts, context="VERTS")
            if len(bm.faces) == 0:
                me = obj.data
                bpy.data.objects.remove(obj, do_unlink=True)
                if me.users == 0:
                    bpy.data.meshes.remove(me)
            else:
                bm.to_mesh(obj.data)
                obj.data.update()
        finally:
            bm.free()

    return {
        "removed_component_count": removed_count,
        "kept_component_count": kept_count,
        "skipped_protected_reasons": skipped_reasons,
        "stats": inspect_scene_mesh_stats(),
    }


def _create_cutter_object(
    cutter_kind: str,
    polygon_3d_blender: list[list[float]] | None,
    extrude_vector_blender: list[float] | None,
    center_blender: list[float] | None,
    extents_blender: list[float] | None,
    axis_blender: list[float] | None,
) -> bpy.types.Object:
    bm = bmesh.new()
    try:
        if cutter_kind == "contour_prism":
            if not polygon_3d_blender or len(polygon_3d_blender) < 3:
                raise ValueError("contour_prism cutter requires >= 3 3D polygon vertices.")
            if not extrude_vector_blender or len(extrude_vector_blender) != 3:
                raise ValueError("contour_prism cutter requires a 3D extrude_vector_blender.")
            ext = Vector((float(extrude_vector_blender[0]), float(extrude_vector_blender[1]), float(extrude_vector_blender[2])))
            if not all(math.isfinite(c) for c in ext) or ext.length < 1e-5:
                raise ValueError("Invalid extrude vector for contour_prism cutter.")
            bot_verts = []
            for pt in polygon_3d_blender:
                v = Vector((float(pt[0]), float(pt[1]), float(pt[2])))
                if not all(math.isfinite(c) for c in v):
                    raise ValueError("Non-finite coordinate in contour_prism polygon.")
                bot_verts.append(bm.verts.new(v))
            try:
                base_face = bm.faces.new(bot_verts)
            except ValueError as exc:
                raise ValueError(f"Invalid contour polygon for cutter: {exc}") from exc
            ret = bmesh.ops.extrude_face_region(bm, geom=[base_face])
            ext_verts = [g for g in ret["geom"] if isinstance(g, bmesh.types.BMVert)]
            bmesh.ops.translate(bm, verts=ext_verts, vec=ext)
            bmesh.ops.triangulate(bm, faces=list(bm.faces))
            bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        elif cutter_kind == "box":
            if not center_blender or not extents_blender:
                raise ValueError("box cutter requires center_blender and extents_blender.")
            ctr = Vector((float(center_blender[0]), float(center_blender[1]), float(center_blender[2])))
            ext = Vector((float(extents_blender[0]), float(extents_blender[1]), float(extents_blender[2])))
            if min(ext.x, ext.y, ext.z) < 1e-5 or not all(math.isfinite(c) for c in (*ctr, *ext)):
                raise ValueError("Invalid box cutter center or extents.")
            mat = Matrix.Translation(ctr) @ Matrix.Diagonal((ext.x, ext.y, ext.z, 1.0))
            bmesh.ops.create_cube(bm, size=1.0, matrix=mat)
        elif cutter_kind == "cylinder":
            if not center_blender or not extents_blender:
                raise ValueError("cylinder cutter requires center_blender and extents_blender.")
            ctr = Vector((float(center_blender[0]), float(center_blender[1]), float(center_blender[2])))
            rad = max(1e-4, 0.5 * float(extents_blender[0]))
            depth = max(1e-4, float(extents_blender[2]))
            ax = Vector((0.0, 0.0, 1.0))
            if axis_blender and len(axis_blender) == 3:
                cand_ax = Vector((float(axis_blender[0]), float(axis_blender[1]), float(axis_blender[2])))
                if cand_ax.length > 1e-6:
                    ax = cand_ax.normalized()
            rot = Vector((0.0, 0.0, 1.0)).rotation_difference(ax).to_matrix().to_4x4()
            mat = Matrix.Translation(ctr) @ rot
            bmesh.ops.create_cone(
                bm,
                cap_ends=True,
                cap_tris=True,
                segments=24,
                radius1=rad,
                radius2=rad,
                depth=depth,
                matrix=mat,
            )
        else:
            raise ValueError(f"Unsupported cutter_kind: {cutter_kind}")

        # Verify cutter is closed manifold with positive volume
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        vol = abs(float(bm.calc_volume()))
        if vol <= 1e-9:
            raise ValueError(f"Cutter volume is degenerate ({vol}).")
        non_man = sum(1 for e in bm.edges if len(e.link_faces) != 2)
        if non_man > 0:
            raise ValueError(f"Cutter mesh is not closed manifold ({non_man} non-manifold edges).")

        me = bpy.data.meshes.new("_Forge3D_TempCutterMesh")
        bm.to_mesh(me)
        me.update()
    finally:
        bm.free()

    obj = bpy.data.objects.new("_Forge3D_TempCutter", me)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.update()
    return obj


def boolean_carve_region(
    object_name: str = "",
    cutter_kind: str = "contour_prism",
    polygon_3d_blender: list[list[float]] | None = None,
    extrude_vector_blender: list[float] | None = None,
    center_blender: list[float] | None = None,
    extents_blender: list[float] | None = None,
    axis_blender: list[float] | None = None,
    solver: str = "EXACT",
    protected_bounds_blender: list[list[list[float]]] | None = None,
    clean_local_degenerates: bool = True,
) -> dict[str, Any]:
    """Carve a bounded, validated 3D cutter volume via Blender 5.2 BOOLEAN DIFFERENCE."""
    ensure_object_mode()
    targets = _target_mesh_objects(object_name)
    protected = _normalize_protected_boxes(protected_bounds_blender)

    cutter_obj = _create_cutter_object(
        cutter_kind=cutter_kind,
        polygon_3d_blender=polygon_3d_blender,
        extrude_vector_blender=extrude_vector_blender,
        center_blender=center_blender,
        extents_blender=extents_blender,
        axis_blender=axis_blender,
    )
    affected: list[str] = []
    removed_empty: list[str] = []

    try:
        cmin, cmax = _world_aabb(cutter_obj)
        # Defense-in-depth: refuse any cutter intersecting protected bounds
        for bmin, bmax in protected:
            if _aabb_intersects(cmin, cmax, bmin, bmax, eps=1e-4):
                raise ValueError(
                    "Cutter volume intersects protected region bounds "
                    f"({[round(x, 4) for x in bmin]}..{[round(x, 4) for x in bmax]})."
                )

        # Validate Blender 5.2 solver enum
        eff_solver = str(solver).upper()
        if eff_solver not in ("EXACT", "FLOAT", "MANIFOLD"):
            eff_solver = "EXACT"

        intersecting = []
        for obj in targets:
            if obj == cutter_obj:
                continue
            omin, omax = _world_aabb(obj)
            if _aabb_intersects(omin, omax, cmin, cmax, eps=1e-4):
                intersecting.append(obj)

        pre_welded: list[str] = []
        for obj in intersecting:
            # Weld coincident glTF flat-normal/UV corner splits INSIDE each target object only
            # so boolean operates on a true closed manifold solid instead of open paper faces.
            if _weld_gltf_split_corners_if_closed(obj, dist=1e-6):
                pre_welded.append(obj.name)

            mod = obj.modifiers.new(name="ForgeBooleanCarve", type="BOOLEAN")
            mod.operation = "DIFFERENCE"
            mod.object = cutter_obj
            try:
                mod.solver = eff_solver
            except Exception:
                mod.solver = "EXACT"
            apply_modifier(obj, mod.name)

            if len(obj.data.polygons) == 0 or len(obj.data.vertices) == 0:
                removed_empty.append(obj.name)
                me = obj.data
                bpy.data.objects.remove(obj, do_unlink=True)
                if me.users == 0:
                    bpy.data.meshes.remove(me)
                continue

            if clean_local_degenerates:
                bm = bmesh.new()
                try:
                    bm.from_mesh(obj.data)
                    bm.edges.ensure_lookup_table()
                    bm.faces.ensure_lookup_table()
                    bmesh.ops.triangulate(bm, faces=list(bm.faces))
                    _collapse_degenerates_manifold_safe(bm, area_eps=1e-9, edge_eps=1e-6, max_passes=4)
                    bm.edges.ensure_lookup_table()
                    pre_bd = sum(1 for e in bm.edges if len(e.link_faces) == 1)
                    pre_nm = sum(1 for e in bm.edges if len(e.link_faces) > 2)
                    bm_clean = bm.copy()
                    adopted_clean = False
                    try:
                        bmesh.ops.dissolve_limit(
                            bm_clean,
                            angle_limit=math.radians(1.0),
                            use_dissolve_boundaries=False,
                            verts=list(bm_clean.verts),
                            edges=list(bm_clean.edges),
                            delimit={"MATERIAL", "SEAM", "SHARP"},
                        )
                        bmesh.ops.triangulate(bm_clean, faces=list(bm_clean.faces))
                        _collapse_degenerates_manifold_safe(bm_clean, area_eps=1e-9, edge_eps=1e-6, max_passes=2)
                        bm_clean.edges.ensure_lookup_table()
                        bm_clean.faces.ensure_lookup_table()
                        post_bd = sum(1 for e in bm_clean.edges if len(e.link_faces) == 1)
                        post_nm = sum(1 for e in bm_clean.edges if len(e.link_faces) > 2)
                        if len(bm_clean.faces) > 0 and post_bd <= pre_bd and post_nm <= pre_nm:
                            adopted_clean = True
                    except Exception:
                        adopted_clean = False
                    work_bm = bm_clean if adopted_clean else bm
                    loose_v = [v for v in work_bm.verts if not v.link_faces]
                    if loose_v:
                        bmesh.ops.delete(work_bm, geom=loose_v, context="VERTS")
                    if len(work_bm.faces) > 0:
                        bmesh.ops.recalc_face_normals(work_bm, faces=list(work_bm.faces))
                        work_bm.to_mesh(obj.data)
                        obj.data.update()
                    bm_clean.free()
                finally:
                    bm.free()
            affected.append(obj.name)

        # Remove temp cutter BEFORE reporting final scene stats
        me = cutter_obj.data
        bpy.data.objects.remove(cutter_obj, do_unlink=True)
        cutter_obj = None  # type: ignore[assignment]
        if me is not None and me.users == 0:
            bpy.data.meshes.remove(me)

        return {
            "affected_objects": affected,
            "pre_welded_objects": pre_welded,
            "removed_empty_objects": removed_empty,
            "cutter_kind": cutter_kind,
            "cutter_bounds_min": [round(float(x), 5) for x in cmin],
            "cutter_bounds_max": [round(float(x), 5) for x in cmax],
            "stats": inspect_scene_mesh_stats(),
        }
    finally:
        if cutter_obj is not None:
            me = cutter_obj.data
            try:
                bpy.data.objects.remove(cutter_obj, do_unlink=True)
            except Exception:
                pass
            if me is not None and me.users == 0:
                try:
                    bpy.data.meshes.remove(me)
                except Exception:
                    pass


def clean_boolean_residual_fragments(
    object_name: str = "",
    allowed_fragment_bboxes_blender: list[list[list[float]]] | None = None,
    protected_bounds_blender: list[list[list[float]]] | None = None,
    max_fragment_area_ratio: float = 0.08,
) -> dict[str, Any]:
    """Safely remove ONLY explicitly authorized detached post-boolean residual fragments."""
    ensure_object_mode()
    if not allowed_fragment_bboxes_blender:
        return {
            "removed_fragment_count": 0,
            "skipped_reasons": ["no_allowed_fragment_bboxes"],
            "stats": inspect_scene_mesh_stats(),
        }

    objs = _target_mesh_objects(object_name)
    comps = _collect_world_components(objs)
    comps.sort(key=lambda c: c["area"], reverse=True)
    if len(comps) <= 1:
        return {
            "removed_fragment_count": 0,
            "skipped_reasons": ["single_component_only"],
            "stats": inspect_scene_mesh_stats(),
        }

    total_area = max(1e-8, sum(c["area"] for c in comps))
    allowed = _normalize_protected_boxes(allowed_fragment_bboxes_blender)
    protected = _normalize_protected_boxes(protected_bounds_blender)

    to_remove: dict[str, set[int]] = {}
    removed_cnt = 0
    skipped: list[str] = []

    for comp in comps[1:]:
        a_ratio = float(comp["area"]) / float(total_area)
        if a_ratio > float(max_fragment_area_ratio):
            skipped.append(f"{comp['obj_name']}:exceeds_area_ratio({a_ratio:.4f})")
            continue
        if any(_aabb_intersects(comp["bmin"], comp["bmax"], bmin, bmax, eps=1e-4) for bmin, bmax in protected):
            skipped.append(f"{comp['obj_name']}:intersects_protected_region")
            continue
        if not any(_point_in_aabb(comp["centroid"], amin, amax, eps=2e-3) for amin, amax in allowed):
            continue
        to_remove.setdefault(comp["obj_name"], set()).update(comp["face_indices"])
        removed_cnt += 1

    for obj_name, fset in to_remove.items():
        obj = bpy.data.objects.get(obj_name)
        if obj is None or obj.type != "MESH":
            continue
        bm = bmesh.new()
        try:
            bm.from_mesh(obj.data)
            bm.faces.ensure_lookup_table()
            del_faces = [bm.faces[fi] for fi in fset if 0 <= fi < len(bm.faces)]
            if del_faces:
                bmesh.ops.delete(bm, geom=del_faces, context="FACES")
            loose_v = [v for v in bm.verts if not v.link_faces]
            if loose_v:
                bmesh.ops.delete(bm, geom=loose_v, context="VERTS")
            if len(bm.faces) == 0:
                me = obj.data
                bpy.data.objects.remove(obj, do_unlink=True)
                if me.users == 0:
                    bpy.data.meshes.remove(me)
            else:
                bm.to_mesh(obj.data)
                obj.data.update()
        finally:
            bm.free()

    return {
        "removed_fragment_count": removed_cnt,
        "skipped_reasons": skipped,
        "stats": inspect_scene_mesh_stats(),
    }


def stitch_component(
    component_glb_path: str = "",
    scale: list[float] | None = None,
    offset: list[float] | None = None,
    object_label: str = "",
    blend_seams: bool = True,
    target_object_name: str = "",
) -> dict[str, Any]:
    """Phase 4.5: import a generated regional component and boolean-UNION it onto the primary asset.

    Pipeline: import GLB/OBJ/STL → rename to ``Forge3D_Component_<label>`` → bake the per-axis
    ``final = scale * vertex + offset`` transform into mesh data → join multi-object imports →
    weld glTF split corners on both sides → BOOLEAN UNION (EXACT, FLOAT fallback) onto the target
    → drop empty targets and temp component objects → optional seam cleanup that only removes
    detached fragments inside the component's own bounds.

    ``scale``/``offset`` are 3-vectors computed host-side by ``compute_alignment`` in the Blender
    frame: ``final_pos = scale * R(v) + offset``, where ``R`` is the glTF Y-up → Z-up rotation the
    importer applies (wherever it lives — vertex data or node matrix; both layouts are handled).
    """
    ensure_object_mode()

    src = Path(str(component_glb_path)).resolve() if component_glb_path else None
    if src is None or not src.exists():
        raise FileNotFoundError(f"Component model file not found: {component_glb_path}")
    ext = src.suffix.lower()
    if ext not in (".glb", ".gltf", ".obj", ".stl"):
        raise ValueError(f"Unsupported component format: {ext}")

    scale_vec = Vector(scale) if scale and len(scale) == 3 else Vector((1.0, 1.0, 1.0))
    offset_vec = Vector(offset) if offset and len(offset) == 3 else Vector((0.0, 0.0, 0.0))

    before_objs = set(bpy.data.objects)
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(src))
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=str(src))
    else:
        bpy.ops.wm.stl_import(filepath=str(src))

    comp_objs = [o for o in bpy.data.objects if o not in before_objs and o.type == "MESH"]
    if not comp_objs:
        raise RuntimeError(f"Component import produced no mesh objects: {src}")

    label = str(object_label).strip() or "component"
    base_name = f"Forge3D_Component_{label}"
    renamed: list[str] = []
    for idx, obj in enumerate(comp_objs):
        name = base_name if idx == 0 else f"{base_name}_{idx:02d}"
        unique = name
        counter = 1
        while bpy.data.objects.get(unique) is not None and bpy.data.objects[unique] != obj:
            unique = f"{name}_{counter:02d}"
            counter += 1
        obj.name = unique
        renamed.append(obj.name)

    scale_mat = Matrix(
        (
            (scale_vec.x, 0.0, 0.0, 0.0),
            (0.0, scale_vec.y, 0.0, 0.0),
            (0.0, 0.0, scale_vec.z, 0.0),
            (0.0, 0.0, 0.0, 1.0),
        )
    )
    for obj in comp_objs:
        # Bake ``T @ S @ mw`` into LOCAL mesh data and flatten the object matrix. ``mw`` is the
        # glTF importer's own transform (Y-up→Z-up rotation lives either baked into vertex data
        # with an identity matrix — Blender 5.x behavior — or in the node matrix). Folding it in
        # makes world placement exactly ``scale * R(v) + offset`` for both layouts without ever
        # double-applying the rotation.
        xform = Matrix.Translation(offset_vec) @ scale_mat @ obj.matrix_world
        bm = bmesh.new()
        try:
            bm.from_mesh(obj.data)
            bm.transform(xform)
            bm.to_mesh(obj.data)
            obj.data.update()
        finally:
            bm.free()
        obj.matrix_world = Matrix.Identity(4)

    if len(comp_objs) > 1:
        deselect_all()
        comp_objs[0].select_set(True)
        for obj in comp_objs[1:]:
            obj.select_set(True)
        bpy.context.view_layer.objects.active = comp_objs[0]
        bpy.ops.object.join()
        component_obj = comp_objs[0]
    else:
        component_obj = comp_objs[0]

    # Resolve the primary target: explicit name, else the largest non-component mesh.
    comp_names = {o.name for o in comp_objs} | {component_obj.name}
    if target_object_name:
        target = bpy.data.objects.get(target_object_name)
        if target is None or target.type != "MESH":
            _remove_object(component_obj)
            raise ValueError(f"Mesh object '{target_object_name}' not found.")
    else:
        candidates = [o for o in get_mesh_objects() if o.name not in comp_names]
        if not candidates:
            _remove_object(component_obj)
            raise ValueError("No primary mesh object found to stitch onto.")

        def _aabb_volume(obj: bpy.types.Object) -> float:
            # World-space bounding volume — vertex counts tie between primitives (cube vs cube).
            mn, mx = _world_aabb(obj)
            return (mx.x - mn.x) * (mx.y - mn.y) * (mx.z - mn.z)

        target = max(candidates, key=_aabb_volume)

    comp_min, comp_max = _world_aabb(component_obj)
    # Target bounds must be captured PRE-union: after the boolean merges both shells into the
    # target mesh its AABB swallows the component and every overlap test trivially passes.
    tgt_min, tgt_max = _world_aabb(target)

    # Weld glTF split corners on both sides so UNION sees closed manifolds.
    pre_welded: list[str] = []
    for obj in [component_obj, target]:
        if _weld_gltf_split_corners_if_closed(obj, dist=1e-6):
            pre_welded.append(obj.name)

    mod = target.modifiers.new(name="ForgeBooleanStitch", type="BOOLEAN")
    mod.operation = "UNION"
    mod.object = component_obj
    try:
        mod.solver = "EXACT"
    except Exception:
        mod.solver = "FLOAT"
    solver_used = str(mod.solver)
    apply_modifier(target, mod.name)

    # Weld exact duplicates left along the boolean seam so the union counts as one solid.
    if not target.modifiers and len(target.data.vertices):
        weld_bm = bmesh.new()
        try:
            weld_bm.from_mesh(target.data)
            bmesh.ops.remove_doubles(weld_bm, verts=list(weld_bm.verts), dist=1e-6)
            weld_bm.to_mesh(target.data)
            target.data.update()
        finally:
            weld_bm.free()

    removed_empty = False
    if len(target.data.polygons) == 0 or len(target.data.vertices) == 0:
        removed_empty = True
        me = target.data
        bpy.data.objects.remove(target, do_unlink=True)
        if me.users == 0:
            bpy.data.meshes.remove(me)

    _remove_object(component_obj)

    # Residual fragments only exist where the boolean actually cut geometry: a fully detached
    # component never intersects the target, so cleanup would false-positive on the whole wing.
    seam_cleanup: dict[str, Any] | None = None
    if blend_seams and not removed_empty:
        if _aabb_intersects(comp_min, comp_max, tgt_min, tgt_max, eps=1e-4):
            seam_cleanup = clean_boolean_residual_fragments(
                object_name=target.name,
                allowed_fragment_bboxes_blender=[
                    [list(comp_min), list(comp_max)],
                ],
                max_fragment_area_ratio=0.25,
            )

    return {
        "object_name": target.name,
        "component_objects": renamed,
        "component_object_joined": component_obj.name if len(comp_objs) > 1 else "",
        "scale_applied": [round(float(s), 6) for s in scale_vec],
        "offset_applied": [round(float(o), 6) for o in offset_vec],
        "solver": solver_used,
        "pre_welded_objects": pre_welded,
        "removed_empty_target": removed_empty,
        "seam_cleanup": seam_cleanup,
        "component_bounds_min": [round(float(x), 5) for x in comp_min],
        "component_bounds_max": [round(float(x), 5) for x in comp_max],
        "stats": inspect_scene_mesh_stats(),
    }


def _remove_object(obj: bpy.types.Object) -> None:
    me = obj.data
    try:
        bpy.data.objects.remove(obj, do_unlink=True)
    except Exception:
        pass
    if me is not None and getattr(me, "users", 0) == 0:
        try:
            bpy.data.meshes.remove(me)
        except Exception:
            pass
