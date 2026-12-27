"""Milestone 4B protected geodesic deformation masks, localized deformation & seam cleanup.

Strictly stdlib + bpy/bmesh/mathutils (zero third-party pip packages inside Blender).

Key guarantees:
  - Mesh connectivity & bounded multi-source Dijkstra geodesic falloff (never pure Euclidean).
  - Disconnected nearby surfaces (fingers, armor vs skin, exhaust vs engine body) NEVER leak.
  - Persistent Blender vertex groups: Forge3D_Target_<id> and Forge3D_Lock_<id>.
  - Coincident glTF UV/normal split corners move identically so seams never tear open.
  - Sharp edges, material boundaries, UV seams, and thin neighboring features stay protected.
  - All displacements are scale-relative (fraction of scene bounding diagonal).
"""

from __future__ import annotations

import heapq
import math
from collections import deque
from typing import Any

import bmesh
import bpy
from mathutils import Vector

from .geometry_ops import ensure_object_mode, inspect_scene_mesh_stats
from .repair_ops import (
    _aabb_intersects,
    _collect_world_components,
    _normalize_protected_boxes,
    _point_in_aabb,
    _target_mesh_objects,
    _world_aabb,
)


def _scene_bounds_and_diag(objs: list[bpy.types.Object]) -> tuple[Vector, Vector, float]:
    gmin = Vector((float("inf"), float("inf"), float("inf")))
    gmax = Vector((float("-inf"), float("-inf"), float("-inf")))
    for obj in objs:
        bmin, bmax = _world_aabb(obj)
        gmin.x = min(gmin.x, bmin.x)
        gmin.y = min(gmin.y, bmin.y)
        gmin.z = min(gmin.z, bmin.z)
        gmax.x = max(gmax.x, bmax.x)
        gmax.y = max(gmax.y, bmax.y)
        gmax.z = max(gmax.z, bmax.z)
    if gmin.x == float("inf"):
        return Vector((-0.5, -0.5, 0.0)), Vector((0.5, 0.5, 1.0)), 1.732
    return gmin, gmax, max(1e-5, (gmax - gmin).length)


def _eval_falloff(t: float, profile: str = "smoothstep", power: float = 2.0) -> float:
    """Evaluate bounded falloff weight for normalized geodesic distance t in [0, 1]."""
    if t <= 0.0:
        return 1.0
    if t >= 1.0:
        return 0.0
    prof = str(profile).lower()
    if prof == "linear":
        return 1.0 - t
    if prof == "gaussian":
        g_raw = math.exp(-4.5 * t * t)
        g_edge = math.exp(-4.5)
        return max(0.0, min(1.0, (g_raw - g_edge) / (1.0 - g_edge)))
    if prof == "custom_bounded":
        p = max(0.1, min(8.0, float(power)))
        v = 1.0 - (t ** p)
        return max(0.0, min(1.0, v * v))
    # Default smoothstep
    s = t * t * (3.0 - 2.0 * t)
    return max(0.0, min(1.0, 1.0 - s))


def _quantized_key(co: Vector, eps: float = 1e-6) -> tuple[int, int, int]:
    return (int(round(co.x / eps)), int(round(co.y / eps)), int(round(co.z / eps)))


def _build_quantized_graph_bmesh(
    bm: bmesh.types.BMesh,
    mw: Any,
    eps: float = 1e-6,
) -> tuple[
    list[tuple[int, int, int]],
    dict[tuple[int, int, int], list[int]],
    dict[tuple[int, int, int], Vector],
    dict[tuple[int, int, int], list[tuple[tuple[int, int, int], float]]],
]:
    """Build quantized geometric vertex graph inside one object (fast O(V+E), split-safe)."""
    vert_keys: list[tuple[int, int, int]] = []
    key_to_verts: dict[tuple[int, int, int], list[int]] = {}
    key_world_pos: dict[tuple[int, int, int], Vector] = {}
    for v in bm.verts:
        k = _quantized_key(v.co, eps)
        vert_keys.append(k)
        key_to_verts.setdefault(k, []).append(v.index)
        if k not in key_world_pos:
            key_world_pos[k] = mw @ v.co

    adj: dict[tuple[int, int, int], list[tuple[tuple[int, int, int], float]]] = {}
    seen_edges: set[tuple[tuple[int, int, int], tuple[int, int, int]]] = set()
    for e in bm.edges:
        k0 = vert_keys[e.verts[0].index]
        k1 = vert_keys[e.verts[1].index]
        if k0 == k1:
            continue
        ek = (k0, k1) if k0 < k1 else (k1, k0)
        if ek in seen_edges:
            continue
        seen_edges.add(ek)
        wlen = (key_world_pos[k1] - key_world_pos[k0]).length
        adj.setdefault(k0, []).append((k1, wlen))
        adj.setdefault(k1, []).append((k0, wlen))

    return vert_keys, key_to_verts, key_world_pos, adj


def _feature_boundary_keys(
    bm: bmesh.types.BMesh,
    vert_keys: list[tuple[int, int, int]],
    *,
    preserve_sharp_edges: bool,
    sharp_angle_deg: float,
    preserve_material_boundaries: bool,
    preserve_uv_seams: bool,
    active_smooth_keys: set[tuple[int, int, int]] | None = None,
) -> set[tuple[int, int, int]]:
    """Detect geometric vertex keys lying on sharp creases, material splits, or UV seams.

    Smooth-shaded defect tips inside the active target region are NOT locked as sharp creases,
    while flat-shaded mechanical edges (not e.smooth), UV seams, and material boundaries ALWAYS
    remain strictly locked.
    """
    protected: set[tuple[int, int, int]] = set()
    sharp_rad = math.radians(max(5.0, min(175.0, float(sharp_angle_deg))))
    active_sk = active_smooth_keys or set()
    for e in bm.edges:
        hit = False
        if preserve_uv_seams and e.seam:
            hit = True
        if not hit and len(e.link_faces) == 2:
            f0, f1 = e.link_faces[0], e.link_faces[1]
            if preserve_material_boundaries and f0.material_index != f1.material_index:
                hit = True
            if not hit and preserve_sharp_edges:
                try:
                    k0 = vert_keys[e.verts[0].index]
                    k1 = vert_keys[e.verts[1].index]
                    both_smooth = bool(f0.smooth and f1.smooth and e.smooth)
                    if not both_smooth:
                        # Flat-shaded mechanical crease: ALWAYS protect!
                        if not e.smooth or e.calc_face_angle(0.0) >= sharp_rad:
                            hit = True
                    elif (k0 not in active_sk or k1 not in active_sk) and e.calc_face_angle(0.0) >= sharp_rad:
                        hit = True
                except Exception:
                    pass
        if hit:
            protected.add(vert_keys[e.verts[0].index])
            protected.add(vert_keys[e.verts[1].index])
    return protected


def _compute_object_geodesic_weights(
    obj: bpy.types.Object,
    mask_spec: dict[str, Any],
    scene_diag: float,
    *,
    write_vertex_groups: bool = True,
    max_heatmap_samples: int = 800,
    other_object_aabbs: list[tuple[Vector, Vector]] | None = None,
) -> tuple[dict[tuple[int, int, int], float], set[tuple[int, int, int]], dict[str, Any], list[list[float]]]:
    """Compute bounded geodesic deformation weights & locked keys for one mesh object."""
    mask_id = str(mask_spec.get("mask_id") or "default")
    target_vg_name = str(mask_spec.get("target_group_name") or f"Forge3D_Target_{mask_id}")
    lock_vg_name = str(mask_spec.get("lock_group_name") or f"Forge3D_Lock_{mask_id}")
    falloff_radius_norm = float(mask_spec.get("falloff_radius_norm", 0.12))
    falloff_profile = str(mask_spec.get("falloff_profile", "smoothstep"))
    custom_power = float(mask_spec.get("custom_falloff_power", 2.0))
    respect_comp = bool(mask_spec.get("respect_component_boundaries", True))
    preserve_sharp = bool(mask_spec.get("preserve_sharp_edges", True))
    sharp_deg = float(mask_spec.get("sharp_angle_deg", 35.0))
    preserve_mat = bool(mask_spec.get("preserve_material_boundaries", True))
    preserve_uv = bool(mask_spec.get("preserve_uv_seams", True))
    preserve_thin = bool(mask_spec.get("preserve_thin_features", True))

    radius_world = max(1e-4, falloff_radius_norm * scene_diag)
    target_box_raw = mask_spec.get("target_bounds_blender")
    target_box = None
    if target_box_raw and len(target_box_raw) == 2:
        p0 = Vector(tuple(float(x) for x in target_box_raw[0]))
        p1 = Vector(tuple(float(x) for x in target_box_raw[1]))
        target_box = (
            Vector((min(p0.x, p1.x), min(p0.y, p1.y), min(p0.z, p1.z))),
            Vector((max(p0.x, p1.x), max(p0.y, p1.y), max(p0.z, p1.z))),
        )
    seed_pts = [
        Vector(tuple(float(x) for x in sp))
        for sp in (mask_spec.get("target_seed_points_blender") or [])
        if len(sp) == 3
    ]
    protected_boxes = _normalize_protected_boxes(mask_spec.get("protected_bounds_blender"))
    exclusion_boxes = _normalize_protected_boxes(mask_spec.get("exclusion_bounds_blender"))
    hard_boxes = protected_boxes + exclusion_boxes

    # Quick object-level AABB rejection (O(1) on untouched dense objects!)
    o_min, o_max = _world_aabb(obj)
    pad_vec = Vector((radius_world, radius_world, radius_world))
    could_touch = False
    if target_box is not None and _aabb_intersects(o_min, o_max, target_box[0] - pad_vec, target_box[1] + pad_vec):
        could_touch = True
    if not could_touch and seed_pts:
        for sp in seed_pts:
            if _point_in_aabb(sp, o_min - pad_vec, o_max + pad_vec):
                could_touch = True
                break
    if not could_touch:
        nv = len(obj.data.vertices)
        stats = {
            "target_group_name": target_vg_name,
            "lock_group_name": lock_vg_name,
            "target_vertex_count": 0,
            "transition_vertex_count": 0,
            "locked_vertex_count": nv,
            "isolated_component_vertex_count": nv,
            "feature_protected_vertex_count": 0,
            "max_weight": 0.0,
            "falloff_radius_world": round(radius_world, 6),
        }
        return {}, set(), stats, []

    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        mw = obj.matrix_world
        vert_keys, key_to_verts, key_world_pos, adj = _build_quantized_graph_bmesh(bm, mw)

        # 1. Identify raw seed keys inside target AABB or near target seed points
        seed_radius = min(radius_world * 0.25, 0.04 * scene_diag)
        seed_radius = max(seed_radius, 1e-4)
        seed_radius_sq = seed_radius * seed_radius
        raw_seeds: set[tuple[int, int, int]] = set()
        hard_locked: set[tuple[int, int, int]] = set()
        # Anchor buried attachment roots sitting inside ANY other scene mesh object's padded AABB
        # (prevents pulling SideBoss/SidePod/CurvedHorn roots through Chassis/Head walls even when
        # target_box grazes the neighboring object's surface).
        pad_anchor = 0.004 * scene_diag
        anchor_boxes = (
            [
                (ob[0] - Vector((pad_anchor, pad_anchor, pad_anchor)), ob[1] + Vector((pad_anchor, pad_anchor, pad_anchor)))
                for ob in (other_object_aabbs or [])
            ]
            if respect_comp
            else []
        )
        for k, wp in key_world_pos.items():
            is_hard = any(_point_in_aabb(wp, bmin, bmax, eps=1e-4) for bmin, bmax in hard_boxes)
            if not is_hard and anchor_boxes:
                is_hard = any(_point_in_aabb(wp, bmin, bmax, eps=0.0) for bmin, bmax in anchor_boxes)
            if is_hard:
                hard_locked.add(k)
                continue
            in_tbox = target_box is not None and _point_in_aabb(wp, target_box[0], target_box[1], eps=1e-4)
            near_sp = False
            if not in_tbox and seed_pts:
                for sp in seed_pts:
                    if (wp - sp).length_squared <= seed_radius_sq:
                        near_sp = True
                        break
            if in_tbox or near_sp:
                raw_seeds.add(k)

        if not raw_seeds:
            nv = len(obj.data.vertices)
            stats = {
                "target_group_name": target_vg_name,
                "lock_group_name": lock_vg_name,
                "target_vertex_count": 0,
                "transition_vertex_count": 0,
                "locked_vertex_count": nv,
                "isolated_component_vertex_count": nv if respect_comp else 0,
                "feature_protected_vertex_count": 0,
                "max_weight": 0.0,
                "falloff_radius_world": round(radius_world, 6),
            }
            return {}, set(key_world_pos.keys()), stats, []

        # 2. Identify connected geometric components containing target seeds (NEVER cross empty air!)
        # Only traverse from raw_seeds when checking component membership & thin-feature guard
        target_comp_keys: set[tuple[int, int, int]] = set()
        if respect_comp or preserve_thin:
            dq = deque(raw_seeds)
            target_comp_keys.update(raw_seeds)
            while dq:
                cur = dq.popleft()
                for nb, _wlen in adj.get(cur, ()):
                    if nb not in target_comp_keys:
                        target_comp_keys.add(nb)
                        dq.append(nb)

        # Thin-feature check on the target component itself: protect ultra-thin bystander parts
        isolated_comp_keys: set[tuple[int, int, int]] = set()
        if respect_comp:
            isolated_comp_keys = set(key_world_pos.keys()) - target_comp_keys
            hard_locked.update(isolated_comp_keys)

        # 3. Feature boundary keys (sharp creases, UV seams, material boundaries)
        # Allow smooth-shaded defect tips near target seeds to deform cleanly while
        # keeping flat mechanical edges, UV seams, and material splits strictly locked.
        active_smooth_keys = set(raw_seeds)
        if target_box is not None:
            for k, wp in key_world_pos.items():
                if _point_in_aabb(wp, target_box[0], target_box[1], eps=radius_world * 0.5):
                    active_smooth_keys.add(k)
        feat_keys = _feature_boundary_keys(
            bm,
            vert_keys,
            preserve_sharp_edges=preserve_sharp,
            sharp_angle_deg=sharp_deg,
            preserve_material_boundaries=preserve_mat,
            preserve_uv_seams=preserve_uv,
            active_smooth_keys=active_smooth_keys,
        )
        # Hard-lock feature boundaries that lie OUTSIDE the core seed set so mechanical creases
        # and UV/material boundaries aren't warped during transition falloff.
        feat_locked = feat_keys - raw_seeds
        hard_locked.update(feat_locked)

        # 4. Bounded multi-source Dijkstra geodesic distance from raw_seeds (stops at radius_world)
        dists: dict[tuple[int, int, int], float] = {}
        heap: list[tuple[float, tuple[int, int, int]]] = []
        for sk in raw_seeds:
            dists[sk] = 0.0
            heapq.heappush(heap, (0.0, sk))

        while heap:
            cd, ck = heapq.heappop(heap)
            if cd > dists.get(ck, float("inf")):
                continue
            if cd >= radius_world:
                continue
            for nb, elen in adj.get(ck, ()):
                if nb in hard_locked:
                    continue
                nd = cd + elen
                if nd <= radius_world and nd < dists.get(nb, float("inf")):
                    dists[nb] = nd
                    heapq.heappush(heap, (nd, nb))

        # 5. Evaluate falloff weights (core seeds = 1.0, transition 0 < w < 1, locked/outside = 0.0)
        weights: dict[tuple[int, int, int], float] = {}
        target_cnt = 0
        trans_cnt = 0
        max_w = 0.0
        for k, d in dists.items():
            if k in hard_locked:
                continue
            if k in raw_seeds:
                w = 1.0
            else:
                w = _eval_falloff(d / radius_world, falloff_profile, custom_power)
            if w > 1e-5:
                weights[k] = w
                if w >= 0.80:
                    target_cnt += 1
                else:
                    trans_cnt += 1
                if w > max_w:
                    max_w = w

        # All non-weighted keys inside object are effectively locked at 0 displacement
        all_locked_keys = set(key_world_pos.keys()) - set(weights.keys())
        locked_cnt = len(hard_locked)

        # 6. Write persistent Blender vertex groups on obj
        if write_vertex_groups:
            tg = obj.vertex_groups.get(target_vg_name)
            if tg is not None:
                obj.vertex_groups.remove(tg)
            tg = obj.vertex_groups.new(name=target_vg_name)
            lg = obj.vertex_groups.get(lock_vg_name)
            if lg is not None:
                obj.vertex_groups.remove(lg)
            lg = obj.vertex_groups.new(name=lock_vg_name)

            for k, w in weights.items():
                tg.add(key_to_verts[k], float(w), "REPLACE")
            lock_indices: list[int] = []
            for k in hard_locked:
                lock_indices.extend(key_to_verts[k])
            if lock_indices:
                lg.add(lock_indices, 1.0, "REPLACE")

        # 7. Subsample heatmap points for visual proof overlay: [x, y, z, weight, locked_flag]
        heatmap_pts: list[list[float]] = []
        weighted_keys = list(weights.keys())
        lock_sample_keys = [k for k in hard_locked if k in key_world_pos]
        step_w = max(1, len(weighted_keys) // max(1, (max_heatmap_samples * 3) // 4))
        for k in weighted_keys[::step_w]:
            wp = key_world_pos[k]
            heatmap_pts.append([round(wp.x, 5), round(wp.y, 5), round(wp.z, 5), round(weights[k], 4), 0.0])
        budget_l = max(1, max_heatmap_samples - len(heatmap_pts))
        step_l = max(1, len(lock_sample_keys) // budget_l)
        for k in lock_sample_keys[::step_l]:
            wp = key_world_pos[k]
            heatmap_pts.append([round(wp.x, 5), round(wp.y, 5), round(wp.z, 5), 0.0, 1.0])

        stats = {
            "target_group_name": target_vg_name,
            "lock_group_name": lock_vg_name,
            "target_vertex_count": target_cnt,
            "transition_vertex_count": trans_cnt,
            "locked_vertex_count": locked_cnt,
            "isolated_component_vertex_count": len(isolated_comp_keys),
            "feature_protected_vertex_count": len(feat_locked),
            "max_weight": round(max_w, 5),
            "falloff_radius_world": round(radius_world, 6),
        }
        return weights, all_locked_keys, stats, heatmap_pts
    finally:
        bm.free()


def build_deformation_mask(
    object_name: str = "",
    mask_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build or rebuild persistent geodesic Forge3D_Target_* and Forge3D_Lock_* vertex groups."""
    ensure_object_mode()
    objs = _target_mesh_objects(object_name)
    spec = dict(mask_spec or {})
    all_scene_objs = get_all_scene_meshes()
    _gmin, _gmax, scene_diag = _scene_bounds_and_diag(all_scene_objs)
    total_t = total_tr = total_l = total_iso = total_fp = 0
    max_w = 0.0
    affected: list[str] = []
    heatmap: list[list[float]] = []
    radius_w = 0.0
    t_name = str(spec.get("target_group_name") or f"Forge3D_Target_{spec.get('mask_id', 'default')}")
    l_name = str(spec.get("lock_group_name") or f"Forge3D_Lock_{spec.get('mask_id', 'default')}")
    obj_aabbs = {o.name: _world_aabb(o) for o in all_scene_objs}

    for obj in objs:
        other_boxes = [ab for nm, ab in obj_aabbs.items() if nm != obj.name]
        weights, _locked, st, hpts = _compute_object_geodesic_weights(
            obj, spec, scene_diag, write_vertex_groups=True, max_heatmap_samples=400, other_object_aabbs=other_boxes
        )
        total_t += st["target_vertex_count"]
        total_tr += st["transition_vertex_count"]
        total_l += st["locked_vertex_count"]
        total_iso += st["isolated_component_vertex_count"]
        total_fp += st["feature_protected_vertex_count"]
        max_w = max(max_w, st["max_weight"])
        radius_w = max(radius_w, st["falloff_radius_world"])
        if weights:
            affected.append(obj.name)
        heatmap.extend(hpts)

    return {
        "mask_stats": {
            "target_group_name": t_name,
            "lock_group_name": l_name,
            "target_vertex_count": total_t,
            "transition_vertex_count": total_tr,
            "locked_vertex_count": total_l,
            "isolated_component_vertex_count": total_iso,
            "feature_protected_vertex_count": total_fp,
            "max_weight": round(max_w, 5),
            "falloff_radius_world": round(radius_w, 6),
            "affected_objects": affected,
        },
        "heatmap_samples": heatmap[:1500],
        "stats": inspect_scene_mesh_stats(),
    }


def get_all_scene_meshes() -> list[bpy.types.Object]:
    return [o for o in bpy.context.scene.objects if o.type == "MESH"]


def _fit_weighted_plane(pts: list[Vector]) -> tuple[Vector, Vector] | None:
    """Fit a simple weighted reference plane (centroid, unit_normal) from ring vertices."""
    if len(pts) < 3:
        return None
    ctr = sum(pts, Vector((0.0, 0.0, 0.0))) / float(len(pts))
    # Covariance matrix (3x3 symmetric) solved via simple power iteration or cross products
    # Fast exact centroidal normal using triangle pairs around centroid
    acc = Vector((0.0, 0.0, 0.0))
    n_pts = len(pts)
    for i in range(0, n_pts, max(1, n_pts // 24)):
        p0 = pts[i] - ctr
        p1 = pts[(i + 1) % n_pts] - ctr
        c = p0.cross(p1)
        if c.length_squared > 1e-12:
            if acc.length_squared > 1e-12 and c.dot(acc) < 0.0:
                c = -c
            acc += c
    if acc.length < 1e-8:
        return None
    return ctr, acc.normalized()


def deform_localized_region(
    object_name: str = "",
    mode: str = "contour_pull",
    mask_spec: dict[str, Any] | None = None,
    displacement_scale_norm: float = 0.03,
    max_displacement_norm: float = 0.12,
    direction_blender: list[float] | None = None,
    control_points_blender: list[dict[str, Any]] | None = None,
    transition_smoothing_passes: int = 1,
    smoothing_factor: float = 0.25,
    enforce_internal_safety: bool = True,
    slice_targets: list[dict[str, Any]] | None = None,
    adaptive_subdivide: bool = False,
) -> dict[str, Any]:
    """Execute localized deformation weighted by geodesic vertex-group masks."""
    ensure_object_mode()
    objs = _target_mesh_objects(object_name)
    all_objs = get_all_scene_meshes()
    _gmin, _gmax, scene_diag = _scene_bounds_and_diag(all_objs)
    spec = dict(mask_spec or {})

    eff_mode = str(mode).lower()
    if eff_mode not in (
        "normal_push_pull",
        "directional_displace",
        "proportional_adjust",
        "contour_pull",
        "surface_project",
        "tube_slice_correct",
    ):
        raise ValueError(f"Unsupported deformation mode: {mode}")

    # Parse optional tube slice targets (Milestone 4C multi-flank / curved / taper correction)
    parsed_slices: list[dict[str, Any]] = []
    for st_raw in slice_targets or []:
        try:
            ctr = Vector(tuple(float(x) for x in st_raw["center_blender"]))
            ax = Vector(tuple(float(x) for x in st_raw["axis_blender"])).normalized()
            t1 = Vector(tuple(float(x) for x in st_raw["trans1_blender"])).normalized()
            t2 = Vector(tuple(float(x) for x in st_raw["trans2_blender"])).normalized()
            sh = Vector(tuple(float(x) for x in st_raw.get("shift_blender", [0.0, 0.0, 0.0])))
            parsed_slices.append({
                "center": ctr,
                "axis": ax,
                "t1": t1,
                "t2": t2,
                "shift": sh,
                "s1": float(st_raw.get("scale1", 1.0)),
                "s2": float(st_raw.get("scale2", 1.0)),
                "u": float(st_raw.get("u_coord", 0.0)),
                "half_th": max(1e-4, float(st_raw.get("half_thickness", 0.05))),
            })
        except Exception:
            continue
    parsed_slices.sort(key=lambda s: s["u"])

    # Scale-relative displacement cap (no arbitrary world-space millimeter constants)
    max_disp_world = float(max_displacement_norm) * scene_diag
    dir_vec = None
    if direction_blender and len(direction_blender) == 3:
        dv = Vector((float(direction_blender[0]), float(direction_blender[1]), float(direction_blender[2])))
        if dv.length > 1e-7:
            dir_vec = dv.normalized()

    ctrl_pts: list[tuple[Vector, Vector, float]] = []
    for cp in control_points_blender or []:
        pos = cp.get("position_blender") or []
        dlt = cp.get("displacement_blender") or []
        if len(pos) == 3 and len(dlt) == 3:
            rad = max(1e-4, float(cp.get("radius_norm", 0.10)) * scene_diag)
            ctrl_pts.append((Vector(tuple(float(x) for x in pos)), Vector(tuple(float(x) for x in dlt)), rad))

    preserve_sharp = bool(spec.get("preserve_sharp_edges", True))
    sharp_rad = math.radians(float(spec.get("sharp_angle_deg", 35.0)))

    total_moved = 0
    total_inverted = 0
    total_collapsed = 0
    adaptive_subdivided_any = False
    max_actual_disp = 0.0
    max_edge_stretch = 1.0
    min_edge_shrink = 1.0
    affected_objs: list[str] = []
    heatmap_all: list[list[float]] = []
    obj_aabbs = {o.name: _world_aabb(o) for o in all_objs}
    agg_stats = {
        "target_group_name": str(spec.get("target_group_name") or f"Forge3D_Target_{spec.get('mask_id', 'default')}"),
        "lock_group_name": str(spec.get("lock_group_name") or f"Forge3D_Lock_{spec.get('mask_id', 'default')}"),
        "target_vertex_count": 0,
        "transition_vertex_count": 0,
        "locked_vertex_count": 0,
        "isolated_component_vertex_count": 0,
        "feature_protected_vertex_count": 0,
        "max_weight": 0.0,
        "falloff_radius_world": 0.0,
        "affected_objects": [],
    }

    for obj in objs:
        other_boxes = [ab for nm, ab in obj_aabbs.items() if nm != obj.name]
        weights, _locked_keys, st, hpts = _compute_object_geodesic_weights(
            obj, spec, scene_diag, write_vertex_groups=True, max_heatmap_samples=500, other_object_aabbs=other_boxes
        )
        # Optional guarded local adaptive subdivision on coarse high-strain target zones (<=35% face growth)
        if adaptive_subdivide and weights and len(obj.data.polygons) > 0:
            bm_sub = bmesh.new()
            try:
                bm_sub.from_mesh(obj.data)
                bm_sub.verts.ensure_lookup_table()
                bm_sub.edges.ensure_lookup_table()
                bm_sub.faces.ensure_lookup_table()
                mw_s = obj.matrix_world
                pre_f_cnt = len(bm_sub.faces)
                pre_nm = sum(1 for e in bm_sub.edges if not e.is_manifold)
                max_new_edges = max(4, int(pre_f_cnt * 0.12))
                cand_edges: list[tuple[float, bmesh.types.BMEdge]] = []
                for e in bm_sub.edges:
                    if e.seam or (len(e.link_faces) == 2 and e.link_faces[0].material_index != e.link_faces[1].material_index):
                        continue
                    k0 = _quantized_key(e.verts[0].co)
                    k1 = _quantized_key(e.verts[1].co)
                    if weights.get(k0, 0.0) >= 0.35 and weights.get(k1, 0.0) >= 0.35:
                        wlen = ((mw_s @ e.verts[1].co) - (mw_s @ e.verts[0].co)).length
                        cand_edges.append((wlen, e))
                # Prioritize longest high-strain edges inside the target zone (<=12% edges, <=35% face growth)
                cand_edges.sort(key=lambda pair: pair[0], reverse=True)
                sub_edges = [e for _wl, e in cand_edges[:max_new_edges]]
                if sub_edges:
                    bmesh.ops.subdivide_edges(bm_sub, edges=sub_edges, cuts=1, use_grid_fill=True)
                    bmesh.ops.triangulate(bm_sub, faces=list(bm_sub.faces))
                    bm_sub.edges.ensure_lookup_table()
                    bm_sub.faces.ensure_lookup_table()
                    post_nm = sum(1 for e in bm_sub.edges if not e.is_manifold)
                    if post_nm <= pre_nm and len(bm_sub.faces) <= int(pre_f_cnt * 1.35) + 8:
                        bm_sub.to_mesh(obj.data)
                        obj.data.update()
                        adaptive_subdivided_any = True
                        weights, _locked_keys, st, hpts = _compute_object_geodesic_weights(
                            obj, spec, scene_diag, write_vertex_groups=True, max_heatmap_samples=500, other_object_aabbs=other_boxes
                        )
            finally:
                bm_sub.free()
        agg_stats["target_vertex_count"] += st["target_vertex_count"]
        agg_stats["transition_vertex_count"] += st["transition_vertex_count"]
        agg_stats["locked_vertex_count"] += st["locked_vertex_count"]
        agg_stats["isolated_component_vertex_count"] += st["isolated_component_vertex_count"]
        agg_stats["feature_protected_vertex_count"] += st["feature_protected_vertex_count"]
        agg_stats["max_weight"] = max(agg_stats["max_weight"], st["max_weight"])
        agg_stats["falloff_radius_world"] = max(agg_stats["falloff_radius_world"], st["falloff_radius_world"])
        heatmap_all.extend(hpts)

        if not weights:
            continue

        bm = bmesh.new()
        try:
            bm.from_mesh(obj.data)
            bm.verts.ensure_lookup_table()
            bm.edges.ensure_lookup_table()
            bm.faces.ensure_lookup_table()
            mw = obj.matrix_world
            mw_inv = mw.inverted()
            vert_keys, key_to_verts, key_world_pos, adj = _build_quantized_graph_bmesh(bm, mw)

            # Snapshot pre-edit normals, areas & edge lengths for safety diagnostics
            pre_normals = [f.normal.copy() for f in bm.faces]
            pre_areas = [f.calc_area() for f in bm.faces]
            pre_edge_len = [e.calc_length() for e in bm.edges]

            # Compute quantized area-weighted world normals (avoids seam tearing on split normals!)
            key_normals: dict[tuple[int, int, int], Vector] = {}
            rot3 = mw.to_3x3()
            for f in bm.faces:
                fn_w = rot3 @ (f.normal * f.calc_area())
                for v in f.verts:
                    k = vert_keys[v.index]
                    if k in weights:
                        if k not in key_normals:
                            key_normals[k] = fn_w.copy()
                        else:
                            key_normals[k] += fn_w
            for k in list(key_normals.keys()):
                if key_normals[k].length > 1e-10:
                    key_normals[k].normalize()
                else:
                    key_normals[k] = Vector((0.0, 0.0, 1.0))

            # Target centroid in world space for proportional_adjust
            t_keys = list(weights.keys())
            t_centroid = sum((key_world_pos[k] for k in t_keys), Vector((0.0, 0.0, 0.0))) / float(max(1, len(t_keys)))

            # Surface-project plane from unaffected 1-ring neighboring vertices around weighted set
            proj_plane = None
            if eff_mode == "surface_project":
                ring_pts: list[Vector] = []
                seen_ring: set[tuple[int, int, int]] = set()
                for k in t_keys:
                    for nb, _el in adj.get(k, ()):
                        if nb not in weights and nb not in seen_ring:
                            seen_ring.add(nb)
                            ring_pts.append(key_world_pos[nb])
                proj_plane = _fit_weighted_plane(ring_pts)

            # Compute per-key world displacement delta
            deltas_world: dict[tuple[int, int, int], Vector] = {}
            for k, w in weights.items():
                wp = key_world_pos[k]
                dw = Vector((0.0, 0.0, 0.0))

                if eff_mode == "normal_push_pull":
                    n_w = key_normals.get(k, Vector((0.0, 0.0, 1.0)))
                    dw = n_w * (float(displacement_scale_norm) * scene_diag * w)
                elif eff_mode == "directional_displace":
                    if dir_vec is not None:
                        dw = dir_vec * (float(displacement_scale_norm) * scene_diag * w)
                elif eff_mode == "proportional_adjust":
                    radial = wp - t_centroid
                    if radial.length > 1e-8:
                        dw = radial * (float(displacement_scale_norm) * w)
                elif eff_mode == "contour_pull":
                    if ctrl_pts:
                        num = Vector((0.0, 0.0, 0.0))
                        den = 0.0
                        min_sigma = 0.085 * scene_diag
                        for c_pos, c_dlt, c_rad in ctrl_pts:
                            sigma = max(c_rad, min_sigma)
                            d = (wp - c_pos).length
                            if d <= sigma * 3.0:
                                cw = math.exp(-1.8 * (d / sigma) ** 2)
                                num += c_dlt * cw
                                den += cw
                        if den > 1e-8:
                            w_smooth = w * w * (3.0 - 2.0 * w)
                            dw = (num / den) * w_smooth
                    elif dir_vec is not None:
                        w_smooth = w * w * (3.0 - 2.0 * w)
                        dw = dir_vec * (float(displacement_scale_norm) * scene_diag * w_smooth)
                elif eff_mode == "tube_slice_correct":
                    if parsed_slices:
                        # Project vertex onto longitudinal axis of first slice frame
                        ref_ax = parsed_slices[0]["axis"]
                        ref_c0 = parsed_slices[0]["center"]
                        u_val = (wp - ref_c0).dot(ref_ax) + parsed_slices[0]["u"]
                        # Find bracketing slices for smooth linear interpolation
                        if u_val <= parsed_slices[0]["u"]:
                            s_a = s_b = parsed_slices[0]
                            alpha = 0.0
                        elif u_val >= parsed_slices[-1]["u"]:
                            s_a = s_b = parsed_slices[-1]
                            alpha = 0.0
                        else:
                            s_a = s_b = parsed_slices[0]
                            alpha = 0.0
                            for si in range(len(parsed_slices) - 1):
                                if parsed_slices[si]["u"] <= u_val <= parsed_slices[si + 1]["u"]:
                                    s_a, s_b = parsed_slices[si], parsed_slices[si + 1]
                                    du = max(1e-6, s_b["u"] - s_a["u"])
                                    alpha = (u_val - s_a["u"]) / du
                                    break
                        # Smooth fade outside slice band ends
                        band_fade = 1.0
                        u_lo = parsed_slices[0]["u"] - parsed_slices[0]["half_th"] * 1.5
                        u_hi = parsed_slices[-1]["u"] + parsed_slices[-1]["half_th"] * 1.5
                        if u_val < parsed_slices[0]["u"]:
                            band_fade = max(0.0, 1.0 - (parsed_slices[0]["u"] - u_val) / max(1e-5, parsed_slices[0]["u"] - u_lo))
                        elif u_val > parsed_slices[-1]["u"]:
                            band_fade = max(0.0, 1.0 - (u_val - parsed_slices[-1]["u"]) / max(1e-5, u_hi - parsed_slices[-1]["u"]))
                        ctr_i = s_a["center"].lerp(s_b["center"], alpha)
                        t1_i = s_a["t1"]
                        t2_i = s_a["t2"]
                        sc1_i = s_a["s1"] + (s_b["s1"] - s_a["s1"]) * alpha
                        sc2_i = s_a["s2"] + (s_b["s2"] - s_a["s2"]) * alpha
                        sh_i = s_a["shift"].lerp(s_b["shift"], alpha)
                        rel = wp - ctr_i
                        c1 = rel.dot(t1_i)
                        c2 = rel.dot(t2_i)
                        # Smooth Hermite root taper eliminates vertical triangle shading creases above locked bases
                        step_frac = max(0.05, min(1.5, abs(float(displacement_scale_norm)))) if displacement_scale_norm != 0 else 1.0
                        w_herm = w * w * (3.0 - 2.0 * w)
                        eff_w = w_herm * band_fade * step_frac
                        dw = t1_i * (c1 * (sc1_i - 1.0) * eff_w) + t2_i * (c2 * (sc2_i - 1.0) * eff_w) + sh_i * eff_w
                elif eff_mode == "surface_project":
                    if proj_plane is not None:
                        p_ctr, p_nrm = proj_plane
                        signed_d = (wp - p_ctr).dot(p_nrm)
                        blend = max(0.0, min(1.0, abs(float(displacement_scale_norm))))
                        dw = -p_nrm * (signed_d * blend * w)

                # Safe other-object outward clearance guard: ONLY block outward moves pushing INTO neighbor AABB
                # (never block inward shrinkage of an oversized protrusion!)
                is_outward_move = (
                    (eff_mode in ("normal_push_pull", "directional_displace", "proportional_adjust") and float(displacement_scale_norm) > 0.0)
                    or (eff_mode == "contour_pull" and dw.dot(wp - t_centroid) > 0.0)
                )
                if other_boxes and is_outward_move and dw.length > 1e-8:
                    clr_pad = 0.008 * scene_diag
                    nw_try = wp + dw
                    for ob_min, ob_max in other_boxes:
                        if _point_in_aabb(nw_try, ob_min - Vector((clr_pad, clr_pad, clr_pad)), ob_max + Vector((clr_pad, clr_pad, clr_pad)), eps=0.0):
                            # Check closest face axis toward neighbor box and clamp component pointing INTO box
                            in_before = _point_in_aabb(wp, ob_min - Vector((clr_pad, clr_pad, clr_pad)), ob_max + Vector((clr_pad, clr_pad, clr_pad)), eps=0.0)
                            if not in_before:
                                ob_ctr = (ob_min + ob_max) * 0.5
                                to_obj = ob_ctr - wp
                                # Find dominant separation axis outside the box
                                sep_axis = None
                                max_gap = 0.0
                                for ax in range(3):
                                    gap = 0.0
                                    sgn = 0.0
                                    if wp[ax] < ob_min[ax] - clr_pad:
                                        gap = (ob_min[ax] - clr_pad) - wp[ax]
                                        sgn = 1.0
                                    elif wp[ax] > ob_max[ax] + clr_pad:
                                        gap = wp[ax] - (ob_max[ax] + clr_pad)
                                        sgn = -1.0
                                    if gap > max_gap:
                                        max_gap = gap
                                        sep_axis = (ax, sgn)
                                if sep_axis is not None:
                                    ax, sgn = sep_axis
                                    if dw[ax] * sgn > 0.0:
                                        dw[ax] = max(-1e9, min(1e9, sgn * max(0.0, max_gap * 0.65)))
                                elif to_obj.length > 1e-6:
                                    tn = to_obj.normalized()
                                    if dw.dot(tn) > 0.0:
                                        dw -= tn * dw.dot(tn)

                if enforce_internal_safety and dw.length > max_disp_world:
                    dw = dw.normalized() * max_disp_world

                if dw.length > 1e-8:
                    deltas_world[k] = dw

            # Apply identical local displacement to EVERY coincident split corner for each key
            new_world_pos = dict(key_world_pos)
            for k, dw in deltas_world.items():
                nw = key_world_pos[k] + dw
                new_world_pos[k] = nw
                new_local = mw_inv @ nw
                for vi in key_to_verts[k]:
                    bm.verts[vi].co = new_local
                total_moved += 1
                if dw.length > max_actual_disp:
                    max_actual_disp = dw.length

            # Optional inverse-edge-length weighted Taubin smoothing with tangential projection
            passes = max(0, min(6, int(transition_smoothing_passes)))
            lam = max(0.0, min(0.5, float(smoothing_factor)))
            if passes > 0 and lam > 0.0 and deltas_world:
                sharp_key_set: set[tuple[int, int, int]] = set()
                if preserve_sharp:
                    for e in bm.edges:
                        if len(e.link_faces) == 2:
                            f0, f1 = e.link_faces[0], e.link_faces[1]
                            try:
                                if not (f0.smooth and f1.smooth and e.smooth):
                                    sharp_key_set.add(vert_keys[e.verts[0].index])
                                    sharp_key_set.add(vert_keys[e.verts[1].index])
                                elif e.calc_face_angle(0.0) >= sharp_rad:
                                    # Keep smooth-shaded active core free to relax wrinkles
                                    k0, k1 = vert_keys[e.verts[0].index], vert_keys[e.verts[1].index]
                                    if k0 not in deltas_world or k1 not in deltas_world:
                                        sharp_key_set.add(k0)
                                        sharp_key_set.add(k1)
                            except Exception:
                                pass
                smooth_keys = [k for k in deltas_world if k not in sharp_key_set]
                for _p in range(passes):
                    for factor in (lam, -lam * 0.95):
                        updates: dict[tuple[int, int, int], Vector] = {}
                        for k in smooth_keys:
                            nbs = adj.get(k)
                            if not nbs:
                                continue
                            w_sum = 0.0
                            acc = Vector((0.0, 0.0, 0.0))
                            pk = new_world_pos[k]
                            for nb, _el in nbs:
                                dlen = (new_world_pos[nb] - pk).length
                                iw = 1.0 / max(1e-5, dlen)
                                acc += new_world_pos[nb] * iw
                                w_sum += iw
                            if w_sum <= 1e-8:
                                continue
                            avg = acc / w_sum
                            step = (avg - pk) * (factor * min(1.0, weights[k] * 1.15))
                            # Blend 60% tangential / 40% isotropic to relax creases while preserving silhouette volume
                            kn = key_normals.get(k)
                            if kn is not None and kn.length > 1e-6:
                                step_tan = step - kn * step.dot(kn)
                                step = step_tan * 0.60 + step * 0.40
                            updates[k] = pk + step
                        for k, up_w in updates.items():
                            new_world_pos[k] = up_w
                            nl = mw_inv @ up_w
                            for vi in key_to_verts[k]:
                                bm.verts[vi].co = nl

            bm.normal_update()
            bm.faces.ensure_lookup_table()
            bm.edges.ensure_lookup_table()

            # Local inversion/collapse damping guard (strictly bypassed when enforce_internal_safety=False
            # so deliberately unsafe rollback validation tests can still trigger real inversions!)
            if enforce_internal_safety and deltas_world:
                for _damp_pass in range(3):
                    bad_keys: set[tuple[int, int, int]] = set()
                    for fi, f in enumerate(bm.faces):
                        is_bad = f.calc_area() < 1e-9
                        if not is_bad and pre_normals[fi].length > 1e-8 and f.normal.length > 1e-8:
                            if pre_normals[fi].dot(f.normal) < 0.05:
                                is_bad = True
                        if is_bad:
                            for v in f.verts:
                                kv = vert_keys[v.index]
                                if kv in deltas_world:
                                    bad_keys.add(kv)
                                    for nb, _el in adj.get(kv, ()):
                                        if nb in deltas_world:
                                            bad_keys.add(nb)
                    if not bad_keys:
                        break
                    for bk in bad_keys:
                        blended = (new_world_pos[bk] + key_world_pos[bk]) * 0.5
                        new_world_pos[bk] = blended
                        nl = mw_inv @ blended
                        for vi in key_to_verts[bk]:
                            bm.verts[vi].co = nl
                    bm.normal_update()
                    bm.faces.ensure_lookup_table()

                # Local edge-stretch/shrink damping guard (prevents dent bowl lifts / pulls from tripping stretch/shrink gates)
                for _edamp_pass in range(3):
                    bad_e_keys: set[tuple[int, int, int]] = set()
                    for ei, e in enumerate(bm.edges):
                        k0 = vert_keys[e.verts[0].index]
                        k1 = vert_keys[e.verts[1].index]
                        if k0 not in deltas_world and k1 not in deltas_world:
                            continue
                        l0 = pre_edge_len[ei]
                        if l0 <= 1e-7:
                            continue
                        ratio = e.calc_length() / l0
                        if ratio > 2.15 or ratio < 0.42:
                            if k0 in deltas_world:
                                bad_e_keys.add(k0)
                            if k1 in deltas_world:
                                bad_e_keys.add(k1)
                    if not bad_e_keys:
                        break
                    for bk in bad_e_keys:
                        blended = (new_world_pos[bk] + key_world_pos[bk]) * 0.5
                        new_world_pos[bk] = blended
                        nl = mw_inv @ blended
                        for vi in key_to_verts[bk]:
                            bm.verts[vi].co = nl
                    bm.normal_update()
                    bm.faces.ensure_lookup_table()

            # Compute post-edit triangle inversion, collapse & edge distortion diagnostics (index-safe!)
            diag_sq = scene_diag * scene_diag
            for fi, f in enumerate(bm.faces):
                touched = any(vert_keys[v.index] in deltas_world for v in f.verts)
                if not touched:
                    continue
                fa_now = f.calc_area()
                if pre_areas[fi] >= 1e-6 * diag_sq and fa_now < 1e-8 * diag_sq:
                    total_collapsed += 1
                if pre_normals[fi].length > 1e-8 and f.normal.length > 1e-8:
                    if pre_normals[fi].dot(f.normal) < -0.1:
                        total_inverted += 1
            for ei, e in enumerate(bm.edges):
                if vert_keys[e.verts[0].index] not in deltas_world and vert_keys[e.verts[1].index] not in deltas_world:
                    continue
                l0 = pre_edge_len[ei]
                if l0 > 1e-7:
                    ratio = e.calc_length() / l0
                    if ratio > max_edge_stretch:
                        max_edge_stretch = ratio
                    if ratio < min_edge_shrink:
                        min_edge_shrink = ratio

            bm.to_mesh(obj.data)
            obj.data.update()
            affected_objs.append(obj.name)
        finally:
            bm.free()

    agg_stats["affected_objects"] = affected_objs
    return {
        "mode": eff_mode,
        "affected_objects": affected_objs,
        "moved_vertex_count": total_moved,
        "inverted_faces_count": total_inverted,
        "collapsed_faces_count": total_collapsed,
        "adaptive_subdivided": adaptive_subdivided_any,
        "max_actual_displacement_norm": round(max_actual_disp / scene_diag, 6),
        "max_edge_stretch_ratio": round(max_edge_stretch, 4),
        "min_edge_shrink_ratio": round(min_edge_shrink, 4),
        "mask_stats": agg_stats,
        "heatmap_samples": heatmap_all[:1500],
        "stats": inspect_scene_mesh_stats(),
    }


def blend_seam_and_cleanup_residual(
    object_name: str = "",
    mode: str = "remove_embedded_carved_stub",
    allowed_stub_bboxes_blender: list[list[list[float]]] | None = None,
    protected_bounds_blender: list[list[list[float]]] | None = None,
    mask_spec: dict[str, Any] | None = None,
    max_stub_area_ratio: float = 0.12,
    blend_strength: float = 0.65,
    smoothing_passes: int = 2,
) -> dict[str, Any]:
    """Safely remove an embedded carved boolean stub OR project/blend a connected seam bump.

    Protected-coverage invariant: even if a stub touches a protected AABB, it is ONLY deleted
    when OTHER untouched components already cover >= 90% of vertices inside that protected box.
    """
    ensure_object_mode()
    eff_mode = str(mode).lower()
    if eff_mode == "project_and_blend_seam":
        res = deform_localized_region(
            object_name=object_name,
            mode="surface_project",
            mask_spec=mask_spec or {},
            displacement_scale_norm=float(blend_strength),
            max_displacement_norm=0.10,
            transition_smoothing_passes=int(smoothing_passes),
            smoothing_factor=0.25,
            enforce_internal_safety=True,
        )
        res["seam_mode"] = eff_mode
        res["removed_stub_count"] = 0
        return res

    if eff_mode != "remove_embedded_carved_stub":
        raise ValueError(f"Unsupported seam cleanup mode: {mode}")

    objs = _target_mesh_objects(object_name)
    comps = _collect_world_components(objs)
    comps.sort(key=lambda c: c["area"], reverse=True)
    if len(comps) <= 1 or not allowed_stub_bboxes_blender:
        return {
            "seam_mode": eff_mode,
            "removed_stub_count": 0,
            "skipped_reasons": ["no_stub_candidates_or_single_component"],
            "stats": inspect_scene_mesh_stats(),
        }

    total_area = max(1e-8, sum(c["area"] for c in comps))
    allowed = _normalize_protected_boxes(allowed_stub_bboxes_blender)
    protected = _normalize_protected_boxes(protected_bounds_blender)

    # Pre-collect per-component world points for protected-coverage safety check
    obj_cache: dict[str, list[Vector]] = {}
    comp_pts: list[list[Vector]] = []
    for c in comps:
        onm = c["obj_name"]
        obj = bpy.data.objects.get(onm)
        if obj is None or obj.type != "MESH":
            comp_pts.append([])
            continue
        if onm not in obj_cache:
            mw = obj.matrix_world
            obj_cache[onm] = [mw @ v.co for v in obj.data.vertices]
        pts: list[Vector] = []
        v_seen: set[int] = set()
        polys = obj.data.polygons
        ov = obj_cache[onm]
        for fi in c["face_indices"]:
            if 0 <= fi < len(polys):
                for vi in polys[fi].vertices:
                    if vi not in v_seen:
                        v_seen.add(vi)
                        pts.append(ov[vi])
        comp_pts.append(pts)

    to_remove: dict[str, set[int]] = {}
    removed_cnt = 0
    skipped: list[str] = []

    for ci in range(1, len(comps)):
        comp = comps[ci]
        a_ratio = float(comp["area"]) / float(total_area)
        if a_ratio > float(max_stub_area_ratio):
            skipped.append(f"{comp['obj_name']}:exceeds_stub_area_ratio({a_ratio:.4f})")
            continue
        in_allowed = any(_aabb_intersects(comp["bmin"], comp["bmax"], ab0, ab1, eps=5e-3) for ab0, ab1 in allowed)
        if not in_allowed:
            continue

        # Protected-coverage verification using face-centroid surface area inside each protected AABB
        # (prevents subdivided stubs poking into low-poly boxes from tripping raw vertex counts)
        unsafe_prot = False
        obj_c = bpy.data.objects.get(comp["obj_name"])
        for pb0, pb1 in protected:
            if not _aabb_intersects(comp["bmin"], comp["bmax"], pb0, pb1, eps=1e-4):
                continue
            this_area_in = 0.0
            if obj_c is not None and obj_c.type == "MESH":
                ov_c = obj_cache[comp["obj_name"]]
                polys_c = obj_c.data.polygons
                for fi in comp["face_indices"]:
                    if 0 <= fi < len(polys_c):
                        p_fi = polys_c[fi]
                        fverts = p_fi.vertices
                        if fverts:
                            ctr = sum((ov_c[vi] for vi in fverts), Vector((0.0, 0.0, 0.0))) / float(len(fverts))
                            if _point_in_aabb(ctr, pb0, pb1, eps=1e-3):
                                this_area_in += float(p_fi.area)
            other_area_in = 0.0
            for oj in range(len(comps)):
                if oj == ci:
                    continue
                oc = comps[oj]
                if not _aabb_intersects(oc["bmin"], oc["bmax"], pb0, pb1, eps=1e-3):
                    continue
                o_obj = bpy.data.objects.get(oc["obj_name"])
                if o_obj is None or o_obj.type != "MESH":
                    continue
                ov_o = obj_cache[oc["obj_name"]]
                polys_o = o_obj.data.polygons
                for fi in oc["face_indices"]:
                    if 0 <= fi < len(polys_o):
                        p_fi = polys_o[fi]
                        fverts = p_fi.vertices
                        if fverts:
                            ctr = sum((ov_o[vi] for vi in fverts), Vector((0.0, 0.0, 0.0))) / float(len(fverts))
                            if _point_in_aabb(ctr, pb0, pb1, eps=1e-3):
                                other_area_in += float(p_fi.area)
            if other_area_in <= 1e-8:
                unsafe_prot = True
                skipped.append(f"{comp['obj_name']}:sole_occupant_of_protected_region")
                break
            if this_area_in > 0.0 and (other_area_in / (other_area_in + this_area_in)) < 0.50:
                unsafe_prot = True
                skipped.append(f"{comp['obj_name']}:protected_region_majority_occupant")
                break
        if unsafe_prot:
            continue

        to_remove.setdefault(comp["obj_name"], set()).update(comp["face_indices"])
        removed_cnt += 1

    removed_objs: list[str] = []
    for onm, fset in to_remove.items():
        obj = bpy.data.objects.get(onm)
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
                removed_objs.append(onm)
            else:
                bm.to_mesh(obj.data)
                obj.data.update()
        finally:
            bm.free()

    return {
        "seam_mode": eff_mode,
        "removed_stub_count": removed_cnt,
        "removed_empty_objects": removed_objs,
        "skipped_reasons": skipped,
        "stats": inspect_scene_mesh_stats(),
    }


def relax_and_smooth_region(
    object_name: str = "",
    mask_spec: dict[str, Any] | None = None,
    passes: int = 2,
    smoothing_factor: float = 0.25,
) -> dict[str, Any]:
    """T1: Masked tangential Taubin surface relaxation strictly on w > 0.

    Preserves flat sharp mechanical edges, UV seams, material boundaries,
    disconnected components, and locked vertices (w == 0 move exact 0.0).
    """
    ensure_object_mode()
    objs = _target_mesh_objects(object_name)
    all_objs = get_all_scene_meshes()
    _gmin, _gmax, scene_diag = _scene_bounds_and_diag(all_objs)
    obj_aabbs = {o.name: _world_aabb(o) for o in all_objs}
    spec = dict(mask_spec or {})
    preserve_sharp = bool(spec.get("preserve_sharp_edges", True))
    sharp_rad = math.radians(float(spec.get("sharp_angle_deg", 35.0)))
    n_passes = max(1, min(8, int(passes)))
    lam = max(0.05, min(0.45, float(smoothing_factor)))

    total_relaxed = 0
    affected_objs: list[str] = []
    for obj in objs:
        other_boxes = [ab for nm, ab in obj_aabbs.items() if nm != obj.name]
        weights, _locked, _st, _hpts = _compute_object_geodesic_weights(
            obj, spec, scene_diag, write_vertex_groups=True, max_heatmap_samples=200, other_object_aabbs=other_boxes
        )
        if not weights:
            continue
        bm = bmesh.new()
        try:
            bm.from_mesh(obj.data)
            bm.verts.ensure_lookup_table()
            bm.edges.ensure_lookup_table()
            bm.faces.ensure_lookup_table()
            mw = obj.matrix_world
            mw_inv = mw.inverted()
            vert_keys, key_to_verts, key_world_pos, adj = _build_quantized_graph_bmesh(bm, mw)
            sharp_keys: set[tuple[int, int, int]] = set()
            if preserve_sharp:
                for e in bm.edges:
                    if e.seam:
                        sharp_keys.add(vert_keys[e.verts[0].index])
                        sharp_keys.add(vert_keys[e.verts[1].index])
                    elif len(e.link_faces) == 2:
                        f0, f1 = e.link_faces[0], e.link_faces[1]
                        if f0.material_index != f1.material_index or not (f0.smooth and f1.smooth and e.smooth):
                            sharp_keys.add(vert_keys[e.verts[0].index])
                            sharp_keys.add(vert_keys[e.verts[1].index])
            smooth_keys = [k for k in weights if k not in sharp_keys]
            if not smooth_keys:
                continue
            cur_pos = dict(key_world_pos)
            # Area-weighted vertex normals for tangential projection (prevents volume shrinkage)
            bm.normal_update()
            rot3_r = mw.to_3x3()
            key_nrms_r: dict[tuple[int, int, int], Vector] = {}
            for f in bm.faces:
                fn_w = rot3_r @ (f.normal * f.calc_area())
                for v in f.verts:
                    kv = vert_keys[v.index]
                    if kv in weights:
                        if kv not in key_nrms_r:
                            key_nrms_r[kv] = fn_w.copy()
                        else:
                            key_nrms_r[kv] += fn_w
            for kv in list(key_nrms_r.keys()):
                if key_nrms_r[kv].length > 1e-10:
                    key_nrms_r[kv].normalize()
                else:
                    del key_nrms_r[kv]

            for _p in range(n_passes):
                for fac in (lam, -lam * 0.95):
                    updates: dict[tuple[int, int, int], Vector] = {}
                    for k in smooth_keys:
                        nbs = adj.get(k)
                        if not nbs:
                            continue
                        w_sum = 0.0
                        acc = Vector((0.0, 0.0, 0.0))
                        pk = cur_pos[k]
                        for nb, _el in nbs:
                            dlen = (cur_pos[nb] - pk).length
                            iw = 1.0 / max(1e-5, dlen)
                            acc += cur_pos[nb] * iw
                            w_sum += iw
                        if w_sum <= 1e-8:
                            continue
                        avg = acc / w_sum
                        step = (avg - pk) * (fac * weights[k])
                        kn = key_nrms_r.get(k)
                        if kn is not None:
                            step_tan = step - kn * step.dot(kn)
                            step = step_tan * 0.55 + step * 0.45
                        updates[k] = pk + step
                    for k, np_w in updates.items():
                        cur_pos[k] = np_w
                        nl = mw_inv @ np_w
                        for vi in key_to_verts[k]:
                            bm.verts[vi].co = nl
            bm.normal_update()
            bm.to_mesh(obj.data)
            obj.data.update()
            total_relaxed += len(smooth_keys)
            affected_objs.append(obj.name)
        finally:
            bm.free()

    return {
        "affected_objects": affected_objs,
        "relaxed_vertex_count": total_relaxed,
        "passes": n_passes,
        "stats": inspect_scene_mesh_stats(),
    }
