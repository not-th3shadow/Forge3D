"""Deterministic O(F) / O(F log F) geometry inspection engine (zero SciPy / zero O(VxF))."""

from __future__ import annotations

import hashlib
import json
import logging
import struct
import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh

from forge3d.inspection.schemas import (
    ComponentSummary,
    FindingSeverity,
    FindingSourceType,
    GeometryInspectionResult,
    InspectionFinding,
)

logger = logging.getLogger(__name__)

MAX_SAVED_INDICES = 5000


@dataclass
class GeometryCheckConfig:
    """Allows toggling optional heavier geometry checks while staying non-blocking."""

    check_self_intersections: bool = True
    check_internal_geometry: bool = True
    check_thin_regions: bool = True
    check_curvature_spikes: bool = True
    max_intersection_candidates: int = 250000
    max_face_count_for_optional: int = 450000
    duplicate_quantize_eps: float = 1e-6


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_glb_attributes(path: Path) -> dict[str, Any]:
    """Read GLB JSON header chunk to detect vertex attributes without decoding buffers."""
    info: dict[str, Any] = {
        "has_normals": False,
        "has_uvs": False,
        "mesh_count": 0,
        "primitive_count": 0,
        "file_size_bytes": 0,
    }
    if not path.exists():
        return info
    info["file_size_bytes"] = int(path.stat().st_size)
    if path.suffix.lower() != ".glb":
        return info
    try:
        with path.open("rb") as fh:
            header = fh.read(20)
            if len(header) < 20:
                return info
            magic = header[:4]
            _ver = struct.unpack("<I", header[4:8])[0]
            _total_len = struct.unpack("<I", header[8:12])[0]
            chunk_len = struct.unpack("<I", header[12:16])[0]
            chunk_type = header[16:20]
            if magic != b"glTF" or chunk_type != b"JSON" or chunk_len > 32 * 1024 * 1024:
                return info
            raw_json = fh.read(chunk_len)
        gltf = json.loads(raw_json.decode("utf-8"))
        meshes = gltf.get("meshes") or []
        info["mesh_count"] = len(meshes)
        prims = 0
        has_n = False
        has_uv = False
        for m in meshes:
            for pr in (m.get("primitives") or []):
                prims += 1
                attrs = pr.get("attributes") or {}
                if "NORMAL" in attrs:
                    has_n = True
                if any(k.startswith("TEXCOORD_") for k in attrs):
                    has_uv = True
        info["primitive_count"] = prims
        info["has_normals"] = has_n
        info["has_uvs"] = has_uv
    except Exception as exc:
        logger.debug("Could not parse GLB attributes for %s: %s", path, exc)
    return info


def load_per_object_raw_meshes(path: Path) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Load GLB/OBJ/STL preserving separate mesh objects and raw indices (zero SciPy)."""
    scene_or_mesh = trimesh.load(str(path), force="scene", process=False)
    items: list[tuple[str, np.ndarray, np.ndarray]] = []

    def _collect(name: str, geom: trimesh.Trimesh, xform: np.ndarray) -> None:
        if len(geom.vertices) == 0 or len(geom.faces) == 0:
            return
        v = np.asarray(geom.vertices, dtype=np.float64)
        if not np.allclose(xform, np.eye(4)):
            v = v @ xform[:3, :3].T + xform[:3, 3]
        f = np.asarray(geom.faces, dtype=np.int64)
        items.append((name, v, f))

    if isinstance(scene_or_mesh, trimesh.Scene):
        if scene_or_mesh.graph and scene_or_mesh.graph.nodes_geometry:
            for node_name in scene_or_mesh.graph.nodes_geometry:
                xf, gname = scene_or_mesh.graph[node_name]
                geom = scene_or_mesh.geometry.get(gname)
                if isinstance(geom, trimesh.Trimesh):
                    _collect(str(node_name), geom, np.asarray(xf, dtype=np.float64))
        else:
            for gname, geom in scene_or_mesh.geometry.items():
                if isinstance(geom, trimesh.Trimesh):
                    _collect(str(gname), geom, np.eye(4, dtype=np.float64))
    elif isinstance(scene_or_mesh, trimesh.Trimesh):
        _collect("mesh_0", scene_or_mesh, np.eye(4, dtype=np.float64))
    return items


def _compute_geometric_topology(
    per_obj_meshes: list[tuple[str, np.ndarray, np.ndarray]],
    eps: float = 1e-6,
    valid_coords: bool = True,
    global_max_dim: float = 1.0,
) -> dict[str, Any]:
    """Compute true geometric topology by welding coincident positions WITHIN each object only.

    Never welds across separate objects and never alters the raw rendering vertex list.
    """
    if not per_obj_meshes or not valid_coords:
        return {
            "geometric_vertex_count": sum(len(v) for _, v, _ in per_obj_meshes),
            "geometric_non_manifold_edge_count": 0,
            "geometric_boundary_edge_count": 0,
            "geometric_boundary_loop_count": 0,
            "geometric_disconnected_components": 0,
            "geometric_small_floater_count": 0,
            "geometric_inconsistent_normal_edge_count": 0,
            "geometric_watertight": None,
        }

    g_verts_parts: list[np.ndarray] = []
    g_faces_parts: list[np.ndarray] = []
    v_off = 0
    for _name, v, f in per_obj_meshes:
        if len(v) == 0 or len(f) == 0:
            continue
        q = np.floor(v / eps + 0.5).astype(np.int64)
        # Lexicographical sort to find unique quantized positions per object in O(V log V)
        order = np.lexsort((q[:, 2], q[:, 1], q[:, 0]))
        qs = q[order]
        is_new = np.empty(len(qs), dtype=bool)
        is_new[0] = True
        is_new[1:] = np.any(qs[1:] != qs[:-1], axis=1)
        group_ids = np.cumsum(is_new) - 1
        inv = np.empty(len(v), dtype=np.int64)
        inv[order] = group_ids
        uniq_pos = np.empty((int(group_ids[-1]) + 1, 3), dtype=np.float64)
        uniq_pos[group_ids[is_new]] = v[order[is_new]]

        f_remapped = inv[f]
        # Exclude triangles that collapsed strictly due to quantization
        non_deg = (
            (f_remapped[:, 0] != f_remapped[:, 1])
            & (f_remapped[:, 1] != f_remapped[:, 2])
            & (f_remapped[:, 0] != f_remapped[:, 2])
        )
        g_verts_parts.append(uniq_pos)
        if np.any(non_deg):
            g_faces_parts.append(f_remapped[non_deg] + v_off)
        v_off += len(uniq_pos)

    if not g_verts_parts or not g_faces_parts:
        return {
            "geometric_vertex_count": 0,
            "geometric_non_manifold_edge_count": 0,
            "geometric_boundary_edge_count": 0,
            "geometric_boundary_loop_count": 0,
            "geometric_disconnected_components": 0,
            "geometric_small_floater_count": 0,
            "geometric_inconsistent_normal_edge_count": 0,
            "geometric_watertight": False,
        }

    gv = np.vstack(g_verts_parts)
    gf = np.vstack(g_faces_parts)
    _ue, g_nm, g_bd, g_bad_w, _nmf, _bdf, _bwf, g_bd_pairs = _edge_analysis(gf)
    g_loops = _count_boundary_loops(g_bd_pairs)
    e0 = gv[gf[:, 1]] - gv[gf[:, 0]]
    e1 = gv[gf[:, 2]] - gv[gf[:, 0]]
    g_areas = 0.5 * np.linalg.norm(np.cross(e0, e1), axis=1)
    g_comps, g_floaters, _g_internal = _analyze_components(gv, gf, g_areas, True, global_max_dim)
    g_wt = (g_nm == 0) and (g_bd == 0) and (len(gf) > 0)
    return {
        "geometric_vertex_count": int(len(gv)),
        "geometric_non_manifold_edge_count": int(g_nm),
        "geometric_boundary_edge_count": int(g_bd),
        "geometric_boundary_loop_count": int(g_loops),
        "geometric_disconnected_components": int(len(g_comps)),
        "geometric_small_floater_count": int(g_floaters),
        "geometric_inconsistent_normal_edge_count": int(g_bad_w),
        "geometric_watertight": bool(g_wt),
    }


def load_combined_raw_mesh(path: Path) -> tuple[np.ndarray, np.ndarray, int, list[str]]:
    """Load GLB/OBJ/STL preserving raw vertices/faces without Trimesh auto-repair or SciPy calls."""
    scene_or_mesh = trimesh.load(str(path), force="scene", process=False)
    parts_v: list[np.ndarray] = []
    parts_f: list[np.ndarray] = []
    mat_names: set[str] = set()
    obj_count = 0
    v_offset = 0

    def _collect(geom: trimesh.Trimesh, xform: np.ndarray) -> None:
        nonlocal v_offset, obj_count
        if len(geom.vertices) == 0 or len(geom.faces) == 0:
            return
        v = np.asarray(geom.vertices, dtype=np.float64)
        if not np.allclose(xform, np.eye(4)):
            v = v @ xform[:3, :3].T + xform[:3, 3]
        f = np.asarray(geom.faces, dtype=np.int64) + v_offset
        parts_v.append(v)
        parts_f.append(f)
        v_offset += len(v)
        obj_count += 1
        visual = getattr(geom, "visual", None)
        mat = getattr(visual, "material", None) if visual is not None else None
        if mat is not None and getattr(mat, "name", None):
            mat_names.add(str(mat.name))

    if isinstance(scene_or_mesh, trimesh.Scene):
        if scene_or_mesh.graph and scene_or_mesh.graph.nodes_geometry:
            for node_name in scene_or_mesh.graph.nodes_geometry:
                xf, gname = scene_or_mesh.graph[node_name]
                geom = scene_or_mesh.geometry.get(gname)
                if isinstance(geom, trimesh.Trimesh):
                    _collect(geom, np.asarray(xf, dtype=np.float64))
        else:
            for geom in scene_or_mesh.geometry.values():
                if isinstance(geom, trimesh.Trimesh):
                    _collect(geom, np.eye(4, dtype=np.float64))
    elif isinstance(scene_or_mesh, trimesh.Trimesh):
        _collect(scene_or_mesh, np.eye(4, dtype=np.float64))

    if not parts_v:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64), 0, []
    return np.vstack(parts_v), np.vstack(parts_f), obj_count, sorted(mat_names)


def _edge_analysis(faces: np.ndarray) -> tuple[int, int, int, int, list[int], list[int], list[int], list[tuple[int, int]]]:
    """Vectorized edge, boundary, non-manifold, and half-edge winding analysis.

    Returns:
        unique_edges, non_manifold_edges, boundary_edges, inconsistent_normal_edges,
        nm_face_indices, boundary_face_indices, bad_winding_face_indices, boundary_edge_pairs
    """
    n_faces = len(faces)
    if n_faces == 0:
        return 0, 0, 0, 0, [], [], [], []

    a = np.concatenate((faces[:, 0], faces[:, 1], faces[:, 2]))
    b = np.concatenate((faces[:, 1], faces[:, 2], faces[:, 0]))
    fidx = np.concatenate((np.arange(n_faces), np.arange(n_faces), np.arange(n_faces)))
    directed = a < b  # True if half-edge goes (min -> max)
    emin = np.minimum(a, b)
    emax = np.maximum(a, b)
    packed = (emin << 32) | emax

    order = np.argsort(packed, kind="quicksort")
    packed_s = packed[order]
    fidx_s = fidx[order]
    dir_s = directed[order]

    is_new = np.empty(len(packed_s), dtype=bool)
    is_new[0] = True
    is_new[1:] = packed_s[1:] != packed_s[:-1]
    starts = np.flatnonzero(is_new)
    ends = np.append(starts[1:], len(packed_s))
    counts = ends - starts

    unique_count = int(len(counts))
    bd_mask = counts == 1
    nm_mask = counts > 2
    man_mask = counts == 2

    bd_starts = starts[bd_mask]
    nm_starts = starts[nm_mask]
    nm_ends = ends[nm_mask]

    boundary_count = int(len(bd_starts))
    non_manifold_count = int(len(nm_starts))

    bd_faces = np.unique(fidx_s[bd_starts]).tolist()[:MAX_SAVED_INDICES] if boundary_count else []
    bd_pairs: list[tuple[int, int]] = []
    if boundary_count:
        bd_packed = packed_s[bd_starts]
        bd_u = (bd_packed >> 32).tolist()
        bd_v = (bd_packed & 0xFFFFFFFF).tolist()
        bd_pairs = list(zip(bd_u, bd_v))

    nm_faces_set: set[int] = set()
    for s, e in zip(nm_starts.tolist(), nm_ends.tolist()):
        for k in range(s, e):
            nm_faces_set.add(int(fidx_s[k]))
            if len(nm_faces_set) >= MAX_SAVED_INDICES:
                break
        if len(nm_faces_set) >= MAX_SAVED_INDICES:
            break

    # Consistent winding on manifold edges (count == 2): two faces must traverse opposite directions
    man_starts = starts[man_mask]
    if len(man_starts):
        bad_w = dir_s[man_starts] == dir_s[man_starts + 1]
        inconsistent_count = int(np.sum(bad_w))
        if inconsistent_count:
            bad_pos = man_starts[bad_w]
            bad_faces = np.unique(np.concatenate((fidx_s[bad_pos], fidx_s[bad_pos + 1]))).tolist()[:MAX_SAVED_INDICES]
        else:
            bad_faces = []
    else:
        inconsistent_count = 0
        bad_faces = []

    return (
        unique_count,
        non_manifold_count,
        boundary_count,
        inconsistent_count,
        sorted(nm_faces_set)[:MAX_SAVED_INDICES],
        bd_faces,
        bad_faces,
        bd_pairs,
    )


def _count_boundary_loops(boundary_edges: list[tuple[int, int]]) -> int:
    if not boundary_edges:
        return 0
    adj: dict[int, list[int]] = defaultdict(list)
    for u, v in boundary_edges:
        adj[u].append(v)
        adj[v].append(u)
    visited: set[int] = set()
    loops = 0
    for start in adj:
        if start in visited:
            continue
        loops += 1
        stack = [start]
        visited.add(start)
        while stack:
            cur = stack.pop()
            for nb in adj[cur]:
                if nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
    return loops


def _count_duplicate_vertices(verts: np.ndarray, eps: float) -> tuple[int, list[int]]:
    if len(verts) == 0:
        return 0, []
    q = np.floor(verts / eps + 0.5).astype(np.int64)
    # Lexicographical sort to group identical quantized coordinates in O(V log V)
    order = np.lexsort((q[:, 2], q[:, 1], q[:, 0]))
    qs = q[order]
    same = np.all(qs[1:] == qs[:-1], axis=1)
    dup_count = int(np.sum(same))
    if dup_count == 0:
        return 0, []
    dup_indices = order[1:][same][:MAX_SAVED_INDICES].tolist()
    return dup_count, dup_indices


def _analyze_components(
    verts: np.ndarray,
    faces: np.ndarray,
    face_areas: np.ndarray,
    valid_coords: bool,
    global_max_dim: float,
) -> tuple[list[ComponentSummary], int, int]:
    """Path-compressed Union-Find returning rich component summaries & floater/internal flags."""
    num_verts = len(verts)
    if num_verts == 0 or len(faces) == 0:
        return [], 0, 0
    parent = list(range(num_verts))
    for a, b, c in faces.tolist():
        if 0 <= a < num_verts and 0 <= b < num_verts and 0 <= c < num_verts:
            ra = a
            while parent[ra] != ra:
                parent[ra] = parent[parent[ra]]
                ra = parent[ra]
            rb = b
            while parent[rb] != rb:
                parent[rb] = parent[parent[rb]]
                rb = parent[rb]
            if ra != rb:
                parent[rb] = ra
            rc = c
            while parent[rc] != rc:
                parent[rc] = parent[parent[rc]]
                rc = parent[rc]
            if ra != rc:
                parent[rc] = ra

    # Assign root to every face
    roots_arr = np.empty(len(faces), dtype=np.int64)
    f0 = faces[:, 0].tolist()
    for fi, v in enumerate(f0):
        r = v
        while parent[r] != r:
            parent[r] = parent[parent[r]]
            r = parent[r]
        roots_arr[fi] = r

    unique_roots, inv, f_counts = np.unique(roots_arr, return_inverse=True, return_counts=True)
    # Sort largest component first
    order = np.argsort(-f_counts)
    total_faces = max(1, len(faces))

    summaries: list[ComponentSummary] = []
    for cid, o_idx in enumerate(order[:100]):
        root_id = int(unique_roots[o_idx])
        f_mask = inv == o_idx
        c_faces = faces[f_mask]
        c_verts_idx = np.unique(c_faces)
        area = float(np.sum(face_areas[f_mask])) if len(face_areas) == len(faces) else 0.0
        if valid_coords and len(c_verts_idx) > 0:
            cv = verts[c_verts_idx]
            bmin = cv.min(axis=0)
            bmax = cv.max(axis=0)
            c_dim = float(np.max(bmax - bmin))
            bmin_l = [round(float(x), 5) for x in bmin]
            bmax_l = [round(float(x), 5) for x in bmax]
        else:
            c_dim = 0.0
            bmin_l = [0.0, 0.0, 0.0]
            bmax_l = [0.0, 0.0, 0.0]
        face_ratio = float(f_counts[o_idx]) / float(total_faces)
        span_ratio = (c_dim / global_max_dim) if global_max_dim > 0.0 else 0.0
        is_floater = cid > 0 and (
            (face_ratio < 0.005 and span_ratio < 0.08)
            or (face_ratio < 0.02 and span_ratio < 0.03)
        )
        summaries.append(
            ComponentSummary(
                component_id=cid,
                vertex_count=int(len(c_verts_idx)),
                face_count=int(f_counts[o_idx]),
                face_ratio=round(face_ratio, 6),
                surface_area=round(area, 6),
                bounds_min=bmin_l,
                bounds_max=bmax_l,
                is_small_floater=is_floater,
                is_internal=False,
            )
        )

    # Mark secondary components strictly enclosed inside primary component AABB
    internal_count = 0
    if len(summaries) > 1 and valid_coords:
        pmn = summaries[0].bounds_min
        pmx = summaries[0].bounds_max
        eps = max(1e-5, global_max_dim * 0.002)
        for comp in summaries[1:]:
            if (
                comp.bounds_min[0] > pmn[0] + eps
                and comp.bounds_min[1] > pmn[1] + eps
                and comp.bounds_min[2] > pmn[2] + eps
                and comp.bounds_max[0] < pmx[0] - eps
                and comp.bounds_max[1] < pmx[1] - eps
                and comp.bounds_max[2] < pmx[2] - eps
            ):
                comp.is_internal = True
                internal_count += 1

    small_floaters = sum(1 for c in summaries if c.is_small_floater)
    return summaries, small_floaters, internal_count


def _tri_tri_intersect_single(
    a0: np.ndarray, a1: np.ndarray, a2: np.ndarray,
    b0: np.ndarray, b1: np.ndarray, b2: np.ndarray,
) -> bool:
    """Strict interior triangle-triangle intersection test (Moller plane/segment test)."""
    # Test B against plane of A
    na = np.cross(a1 - a0, a2 - a0)
    la = np.linalg.norm(na)
    if la < 1e-12:
        return False
    na /= la
    db = np.array([np.dot(na, b0 - a0), np.dot(na, b1 - a0), np.dot(na, b2 - a0)])
    if np.all(db >= -1e-7) or np.all(db <= 1e-7):
        return False

    # Test A against plane of B
    nb = np.cross(b1 - b0, b2 - b0)
    lb = np.linalg.norm(nb)
    if lb < 1e-12:
        return False
    nb /= lb
    da = np.array([np.dot(nb, a0 - b0), np.dot(nb, a1 - b0), np.dot(nb, a2 - b0)])
    if np.all(da >= -1e-7) or np.all(da <= 1e-7):
        return False

    d = np.cross(na, nb)
    ld = np.linalg.norm(d)
    if ld < 1e-10:
        return False
    axis = int(np.argmax(np.abs(d)))

    def _interval(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, dists: np.ndarray) -> tuple[float, float]:
        # Separate lone vertex on one side from the pair on the other
        signs = np.sign(dists)
        if signs[0] != signs[1] and signs[0] != signs[2]:
            solo, o1, o2 = 0, 1, 2
        elif signs[1] != signs[0] and signs[1] != signs[2]:
            solo, o1, o2 = 1, 0, 2
        else:
            solo, o1, o2 = 2, 0, 1
        pts = (p0, p1, p2)
        t1 = dists[o1] / (dists[o1] - dists[solo])
        t2 = dists[o2] / (dists[o2] - dists[solo])
        i1 = pts[o1][axis] + t1 * (pts[solo][axis] - pts[o1][axis])
        i2 = pts[o2][axis] + t2 * (pts[solo][axis] - pts[o2][axis])
        return (i1, i2) if i1 <= i2 else (i2, i1)

    t0_min, t0_max = _interval(a0, a1, a2, da)
    t1_min, t1_max = _interval(b0, b1, b2, db)
    return max(t0_min, t1_min) < min(t0_max, t1_max) - 1e-7


def _detect_self_intersections_and_thin_regions(
    verts: np.ndarray,
    faces: np.ndarray,
    face_normals: np.ndarray,
    dims: np.ndarray,
    check_si: bool,
    check_thin: bool,
    max_candidates: int,
    cancel_event: threading.Event | None,
) -> tuple[int | None, list[int], int | None, list[int]]:
    """Spatial-grid broadphase for bounded self-intersection and thin-wall checks."""
    if len(faces) < 4 or float(np.max(dims)) < 1e-6:
        return (0 if check_si else None), [], (0 if check_thin else None), []

    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    centroids = (v0 + v1 + v2) / 3.0
    bmin = verts.min(axis=0)
    max_dim = float(np.max(dims))
    # Adapt grid resolution to mesh density while avoiding huge buckets
    grid_n = max(12, min(40, int(round((len(faces) / 20.0) ** (1.0 / 3.0)))))
    cell_size = max_dim / float(grid_n)
    ci = np.clip(((centroids - bmin) / cell_size).astype(np.int64), 0, grid_n - 1)
    cell_keys = (ci[:, 0] * grid_n + ci[:, 1]) * grid_n + ci[:, 2]

    order = np.argsort(cell_keys)
    keys_s = cell_keys[order]
    is_new = np.empty(len(keys_s), dtype=bool)
    is_new[0] = True
    is_new[1:] = keys_s[1:] != keys_s[:-1]
    starts = np.flatnonzero(is_new)
    ends = np.append(starts[1:], len(keys_s))

    tri_min = np.minimum(np.minimum(v0, v1), v2)
    tri_max = np.maximum(np.maximum(v0, v1), v2)
    thin_dist_sq = (max_dim * 0.005) ** 2

    si_pairs = 0
    si_faces: set[int] = set()
    thin_faces: set[int] = set()
    checked = 0

    for s, e in zip(starts.tolist(), ends.tolist()):
        if cancel_event is not None and cancel_event.is_set():
            break
        bucket = order[s:e]
        nb = len(bucket)
        if nb < 2:
            continue
        # Cap per-cell work to stay strictly responsive even on extreme clusters
        if nb > 64:
            bucket = bucket[:64]
            nb = 64
        for i in range(nb):
            fi = int(bucket[i])
            f_i_verts = (int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2]))
            for j in range(i + 1, nb):
                checked += 1
                if checked > max_candidates:
                    return (
                        (si_pairs if check_si else None),
                        sorted(si_faces)[:MAX_SAVED_INDICES],
                        (len(thin_faces) if check_thin else None),
                        sorted(thin_faces)[:MAX_SAVED_INDICES],
                    )
                fj = int(bucket[j])
                # Skip triangles sharing any vertex (adjacent neighbors)
                if (
                    faces[fj, 0] in f_i_verts
                    or faces[fj, 1] in f_i_verts
                    or faces[fj, 2] in f_i_verts
                ):
                    continue
                if check_si:
                    if (
                        tri_max[fi, 0] >= tri_min[fj, 0] and tri_max[fj, 0] >= tri_min[fi, 0]
                        and tri_max[fi, 1] >= tri_min[fj, 1] and tri_max[fj, 1] >= tri_min[fi, 1]
                        and tri_max[fi, 2] >= tri_min[fj, 2] and tri_max[fj, 2] >= tri_min[fi, 2]
                    ):
                        if _tri_tri_intersect_single(v0[fi], v1[fi], v2[fi], v0[fj], v1[fj], v2[fj]):
                            si_pairs += 1
                            si_faces.add(fi)
                            si_faces.add(fj)
                if check_thin:
                    if np.dot(face_normals[fi], face_normals[fj]) < -0.75:
                        dc = centroids[fi] - centroids[fj]
                        if float(np.dot(dc, dc)) <= thin_dist_sq:
                            thin_faces.add(fi)
                            thin_faces.add(fj)

    return (
        (si_pairs if check_si else None),
        sorted(si_faces)[:MAX_SAVED_INDICES],
        (len(thin_faces) if check_thin else None),
        sorted(thin_faces)[:MAX_SAVED_INDICES],
    )


def _count_abrupt_curvature_edges(faces: np.ndarray, face_normals: np.ndarray, angle_deg: float = 120.0) -> int:
    if len(faces) < 2:
        return 0
    n_faces = len(faces)
    a = np.concatenate((faces[:, 0], faces[:, 1], faces[:, 2]))
    b = np.concatenate((faces[:, 1], faces[:, 2], faces[:, 0]))
    fidx = np.concatenate((np.arange(n_faces), np.arange(n_faces), np.arange(n_faces)))
    packed = (np.minimum(a, b) << 32) | np.maximum(a, b)
    order = np.argsort(packed)
    packed_s = packed[order]
    fidx_s = fidx[order]
    is_new = np.empty(len(packed_s), dtype=bool)
    is_new[0] = True
    is_new[1:] = packed_s[1:] != packed_s[:-1]
    starts = np.flatnonzero(is_new)
    ends = np.append(starts[1:], len(packed_s))
    man_starts = starts[(ends - starts) == 2]
    if len(man_starts) == 0:
        return 0
    dots = np.sum(face_normals[fidx_s[man_starts]] * face_normals[fidx_s[man_starts + 1]], axis=1)
    cos_thresh = float(np.cos(np.radians(angle_deg)))
    return int(np.sum(dots < cos_thresh))


def inspect_mesh_geometry(
    mesh_path: str | Path,
    config: GeometryCheckConfig | None = None,
    cancel_event: threading.Event | None = None,
) -> GeometryInspectionResult:
    """Run complete deterministic geometry inspection on a GLB/OBJ/STL file."""
    t0 = time.monotonic()
    cfg = config or GeometryCheckConfig()
    target = Path(mesh_path).resolve()
    if not target.exists():
        return GeometryInspectionResult(
            mesh_path=str(target),
            valid=False,
            is_empty=True,
            notes=[f"Mesh file not found: {target}"],
        )

    mesh_sha = _sha256_file(target)
    verts, faces, obj_count, mat_names = load_combined_raw_mesh(target)
    if len(verts) == 0 or len(faces) == 0:
        return GeometryInspectionResult(
            mesh_path=str(target),
            mesh_sha256=mesh_sha,
            valid=False,
            is_empty=True,
            notes=["Mesh contains 0 vertices or 0 triangles."],
        )

    finite_mask = np.isfinite(verts).all(axis=1)
    invalid_idx = np.flatnonzero(~finite_mask)
    invalid_count = int(len(invalid_idx))
    valid_coords = invalid_count == 0

    notes: list[str] = []
    if valid_coords:
        bmin = verts.min(axis=0)
        bmax = verts.max(axis=0)
        dims = bmax - bmin
        max_dim = float(np.max(dims))
        bmin_l = [round(float(x), 5) for x in bmin]
        bmax_l = [round(float(x), 5) for x in bmax]
        dims_l = [round(float(x), 5) for x in dims]
        dup_count, dup_idx = _count_duplicate_vertices(verts, cfg.duplicate_quantize_eps)
    else:
        max_dim = 0.0
        dims = np.zeros(3, dtype=np.float64)
        bmin_l = [0.0, 0.0, 0.0]
        bmax_l = [0.0, 0.0, 0.0]
        dims_l = [0.0, 0.0, 0.0]
        dup_count, dup_idx = 0, []
        notes.append(f"Skipped bounding/volume/duplicate checks due to {invalid_count} NaN/Inf vertices.")

    # Triangle areas, normals, degenerates, aspect ratios
    dup_face_idx = (faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 0] == faces[:, 2])
    if valid_coords:
        v0 = verts[faces[:, 0]]
        v1 = verts[faces[:, 1]]
        v2 = verts[faces[:, 2]]
        e0 = v1 - v0
        e1 = v2 - v1
        e2 = v0 - v2
        cross = np.cross(e0, v2 - v0)
        cross_len = np.linalg.norm(cross, axis=1)
        face_areas = 0.5 * cross_len
        safe_len = np.maximum(cross_len[:, None], 1e-12)
        face_normals = cross / safe_len
        degen_mask = dup_face_idx | (face_areas < 1e-10)
        surface_area = float(np.sum(face_areas))

        # Aspect ratio = longest_edge * semi_perimeter / (2 * area) (equilateral ~= 1.15)
        l0 = np.linalg.norm(e0, axis=1)
        l1 = np.linalg.norm(e1, axis=1)
        l2 = np.linalg.norm(e2, axis=1)
        longest = np.maximum(np.maximum(l0, l1), l2)
        semi_p = 0.5 * (l0 + l1 + l2)
        valid_ar = (~degen_mask) & (face_areas > 1e-12)
        if np.any(valid_ar):
            ar = (longest[valid_ar] * semi_p[valid_ar]) / (2.0 * face_areas[valid_ar])
            ar_med = float(np.median(ar))
            ar_p95 = float(np.percentile(ar, 95))
            ar_max = float(np.max(ar))
            high_ar_count = int(np.sum(ar > 10.0))
        else:
            ar_med = ar_p95 = ar_max = 0.0
            high_ar_count = 0

        # Local polygon density variation across 8x8x8 spatial cells
        if max_dim > 1e-5:
            centroids = (v0 + v1 + v2) / 3.0
            ci = np.clip(((centroids - bmin) / (max_dim / 8.0)).astype(np.int64), 0, 7)
            ck = (ci[:, 0] * 8 + ci[:, 1]) * 8 + ci[:, 2]
            _, cell_counts = np.unique(ck, return_counts=True)
            med_cell = max(1.0, float(np.median(cell_counts)))
            max_density_ratio = float(np.max(cell_counts)) / med_cell
        else:
            max_density_ratio = 1.0
        mean_density = float(len(faces)) / max(surface_area, 1e-6)
    else:
        face_areas = np.zeros(len(faces), dtype=np.float64)
        face_normals = np.zeros((len(faces), 3), dtype=np.float64)
        degen_mask = dup_face_idx
        surface_area = 0.0
        ar_med = ar_p95 = ar_max = 0.0
        high_ar_count = 0
        mean_density = 0.0
        max_density_ratio = 0.0

    degen_faces = np.flatnonzero(degen_mask)
    degen_count = int(len(degen_faces))

    # Edges, non-manifold, boundary, winding consistency
    (
        u_edges,
        nm_edges,
        bd_edges,
        bad_winding_edges,
        nm_faces,
        bd_faces,
        bad_w_faces,
        bd_pairs,
    ) = _edge_analysis(faces)
    bd_loops = _count_boundary_loops(bd_pairs)
    winding_consistent = bad_winding_edges == 0
    watertight = (nm_edges == 0) and (bd_edges == 0) and (len(faces) > 0)

    volume: float | None = None
    if valid_coords and watertight and winding_consistent:
        # Signed tetrahedral volume (mathematically valid only for closed, consistently oriented meshes)
        v0 = verts[faces[:, 0]]
        v1 = verts[faces[:, 1]]
        v2 = verts[faces[:, 2]]
        vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
        volume = round(abs(vol), 6)

    components, small_floaters, internal_count = _analyze_components(
        verts, faces, face_areas, valid_coords, max_dim
    )

    si_pairs: int | None = None
    si_faces: list[int] = []
    thin_count: int | None = None
    thin_faces: list[int] = []
    abrupt_curv: int | None = None

    run_optional = valid_coords and len(faces) <= cfg.max_face_count_for_optional
    if valid_coords and len(faces) > cfg.max_face_count_for_optional:
        notes.append(
            f"Optional spatial checks skipped (mesh has {len(faces):,} tris > {cfg.max_face_count_for_optional:,} budget)."
        )
    if run_optional and (cfg.check_self_intersections or cfg.check_thin_regions):
        si_pairs, si_faces, thin_count, thin_faces = _detect_self_intersections_and_thin_regions(
            verts,
            faces,
            face_normals,
            dims,
            check_si=cfg.check_self_intersections,
            check_thin=cfg.check_thin_regions,
            max_candidates=cfg.max_intersection_candidates,
            cancel_event=cancel_event,
        )
    if valid_coords and cfg.check_curvature_spikes:
        abrupt_curv = _count_abrupt_curvature_edges(faces, face_normals, angle_deg=120.0)

    glb_attrs = inspect_glb_attributes(target)
    per_obj_meshes = load_per_object_raw_meshes(target)
    geom_topo = _compute_geometric_topology(
        per_obj_meshes,
        eps=cfg.duplicate_quantize_eps,
        valid_coords=valid_coords,
        global_max_dim=max_dim,
    )
    render_v_cnt = int(len(verts))
    seam_split_cnt = max(0, render_v_cnt - int(geom_topo["geometric_vertex_count"]))

    dur = time.monotonic() - t0
    return GeometryInspectionResult(
        mesh_path=str(target),
        mesh_sha256=mesh_sha,
        analysis_seconds=round(dur, 4),
        valid=valid_coords and len(faces) > 0 and max_dim >= 1e-5,
        is_empty=False,
        vertex_count=int(len(verts)),
        face_count=int(len(faces)),
        triangle_count=int(len(faces)),
        unique_edge_count=u_edges,
        object_count=obj_count,
        material_names=mat_names,
        non_manifold_edge_count=nm_edges,
        boundary_edge_count=bd_edges,
        boundary_loop_count=bd_loops,
        degenerate_triangle_count=degen_count,
        invalid_coordinate_count=invalid_count,
        duplicate_vertex_count=dup_count,
        disconnected_components=len(components),
        small_floater_count=small_floaters,
        internal_component_count=internal_count if cfg.check_internal_geometry else 0,
        inconsistent_normal_edge_count=bad_winding_edges,
        winding_consistent=winding_consistent,
        watertight=watertight,
        bounds_min=bmin_l,
        bounds_max=bmax_l,
        dimensions=dims_l,
        surface_area=round(surface_area, 6),
        volume=volume,
        aspect_ratio_median=round(ar_med, 3),
        aspect_ratio_p95=round(ar_p95, 3),
        aspect_ratio_max=round(ar_max, 3),
        high_aspect_triangle_count=high_ar_count,
        mean_polygon_density=round(mean_density, 2),
        max_local_density_ratio=round(max_density_ratio, 2),
        render_vertex_count=render_v_cnt,
        render_seam_split_vertex_count=seam_split_cnt,
        geometric_vertex_count=int(geom_topo["geometric_vertex_count"]),
        geometric_non_manifold_edge_count=int(geom_topo["geometric_non_manifold_edge_count"]),
        geometric_boundary_edge_count=int(geom_topo["geometric_boundary_edge_count"]),
        geometric_boundary_loop_count=int(geom_topo["geometric_boundary_loop_count"]),
        geometric_disconnected_components=int(geom_topo["geometric_disconnected_components"]),
        geometric_small_floater_count=int(geom_topo["geometric_small_floater_count"]),
        geometric_inconsistent_normal_edge_count=int(geom_topo["geometric_inconsistent_normal_edge_count"]),
        geometric_watertight=geom_topo["geometric_watertight"],
        has_vertex_normals_attr=bool(glb_attrs["has_normals"]),
        has_uv_attr=bool(glb_attrs["has_uvs"]),
        file_size_bytes=int(glb_attrs["file_size_bytes"]),
        self_intersection_pair_count=si_pairs,
        thin_region_face_count=thin_count,
        abrupt_curvature_edge_count=abrupt_curv,
        components=components,
        invalid_vertex_indices=invalid_idx[:MAX_SAVED_INDICES].tolist(),
        duplicate_vertex_indices=dup_idx,
        degenerate_face_indices=degen_faces[:MAX_SAVED_INDICES].tolist(),
        non_manifold_face_indices=nm_faces,
        boundary_face_indices=bd_faces,
        inconsistent_normal_face_indices=bad_w_faces,
        self_intersection_face_indices=si_faces,
        thin_region_face_indices=thin_faces,
        notes=notes,
    )


def geometry_result_to_findings(geo: GeometryInspectionResult) -> list[InspectionFinding]:
    """Convert deterministic geometry measurements into structured InspectionFinding items."""
    findings: list[InspectionFinding] = []
    if geo.is_empty:
        findings.append(
            InspectionFinding(
                category="mesh_integrity",
                region_label="Global",
                description="Mesh is empty or could not be parsed.",
                severity=FindingSeverity.CRITICAL,
                confidence=1.0,
                source_type=FindingSourceType.MEASURED_GEOMETRY,
                detection_method="deterministic_mesh_check",
                confirmed_defect=True,
                recommended_correction="Verify export or regenerate geometry.",
            )
        )
        return findings

    if geo.invalid_coordinate_count > 0:
        findings.append(
            InspectionFinding(
                category="mesh_integrity",
                region_label="Global",
                description=f"Contains {geo.invalid_coordinate_count:,} invalid (NaN/Inf) vertex coordinate(s).",
                severity=FindingSeverity.CRITICAL,
                confidence=1.0,
                source_type=FindingSourceType.MEASURED_GEOMETRY,
                detection_method="finite_vertex_check",
                confirmed_defect=True,
                supporting_evidence=[f"invalid_coordinate_count={geo.invalid_coordinate_count}"],
                affected_vertex_indices=geo.invalid_vertex_indices[:500],
                recommended_correction="Remove or clamp non-finite vertices before further processing.",
                suggested_blender_tool="remove_doubles",
            )
        )

    if geo.non_manifold_edge_count > 0:
        sev = FindingSeverity.HIGH if geo.non_manifold_edge_count >= 10 else FindingSeverity.MEDIUM
        findings.append(
            InspectionFinding(
                category="mesh_integrity",
                region_label="Global",
                description=(
                    f"Detected {geo.non_manifold_edge_count:,} non-manifold edge(s) shared by more than two faces."
                ),
                severity=sev,
                confidence=1.0,
                source_type=FindingSourceType.MEASURED_GEOMETRY,
                detection_method="edge_incidence_count",
                confirmed_defect=True,
                supporting_evidence=[f"non_manifold_edge_count={geo.non_manifold_edge_count}"],
                affected_face_indices=geo.non_manifold_face_indices[:500],
                recommended_correction="Clean non-manifold edges via remesh or targeted bmesh repair.",
                suggested_blender_tool="voxel_remesh",
            )
        )

    if geo.boundary_edge_count > 0:
        findings.append(
            InspectionFinding(
                category="mesh_integrity",
                region_label="Global",
                description=(
                    f"Mesh is open with {geo.boundary_edge_count:,} boundary edge(s) across "
                    f"{geo.boundary_loop_count} loop(s) (not watertight)."
                ),
                severity=FindingSeverity.MEDIUM if geo.boundary_loop_count <= 4 else FindingSeverity.HIGH,
                confidence=1.0,
                source_type=FindingSourceType.MEASURED_GEOMETRY,
                detection_method="boundary_loop_trace",
                confirmed_defect=False,  # Open boundaries can be intentional (e.g. clothing/single-sided sheets)
                supporting_evidence=[
                    f"boundary_edge_count={geo.boundary_edge_count}",
                    f"boundary_loop_count={geo.boundary_loop_count}",
                ],
                affected_face_indices=geo.boundary_face_indices[:500],
                recommended_correction="Verify whether open boundaries are intentional; cap holes if asset should be solid.",
                suggested_blender_tool="voxel_remesh",
            )
        )

    if geo.degenerate_triangle_count > 0:
        sev = FindingSeverity.LOW if geo.degenerate_triangle_count < 100 else FindingSeverity.MEDIUM
        findings.append(
            InspectionFinding(
                category="mesh_integrity",
                region_label="Global",
                description=(
                    f"Detected {geo.degenerate_triangle_count:,} degenerate (zero-area or duplicate-index) triangle(s)."
                ),
                severity=sev,
                confidence=1.0,
                source_type=FindingSourceType.MEASURED_GEOMETRY,
                detection_method="triangle_area_check",
                confirmed_defect=True,
                supporting_evidence=[f"degenerate_triangle_count={geo.degenerate_triangle_count}"],
                affected_face_indices=geo.degenerate_face_indices[:500],
                recommended_correction="Dissolve degenerate triangles during mesh cleanup.",
                suggested_blender_tool="remove_doubles",
            )
        )

    if geo.inconsistent_normal_edge_count > 0:
        findings.append(
            InspectionFinding(
                category="mesh_integrity",
                region_label="Global",
                description=(
                    f"Detected {geo.inconsistent_normal_edge_count:,} edge(s) with inconsistent face winding/normals."
                ),
                severity=FindingSeverity.HIGH,
                confidence=1.0,
                source_type=FindingSourceType.MEASURED_GEOMETRY,
                detection_method="half_edge_winding_check",
                confirmed_defect=True,
                supporting_evidence=[f"inconsistent_normal_edge_count={geo.inconsistent_normal_edge_count}"],
                affected_face_indices=geo.inconsistent_normal_face_indices[:500],
                recommended_correction="Recalculate outward-facing normals consistently.",
                suggested_blender_tool="recalculate_normals",
            )
        )

    if geo.duplicate_vertex_count > 0:
        findings.append(
            InspectionFinding(
                category="mesh_integrity",
                region_label="Global",
                description=f"Found {geo.duplicate_vertex_count:,} near-duplicate vertex position(s) (eps=1e-6).",
                severity=FindingSeverity.INFORMATIONAL,
                confidence=0.95,
                source_type=FindingSourceType.MEASURED_GEOMETRY,
                detection_method="quantized_vertex_hash",
                confirmed_defect=False,
                supporting_evidence=[f"duplicate_vertex_count={geo.duplicate_vertex_count}"],
                affected_vertex_indices=geo.duplicate_vertex_indices[:500],
                recommended_correction="Note: UV/normal seams may legitimately share positions; weld only on geometry cleanup.",
                suggested_blender_tool="remove_doubles",
            )
        )

    if geo.small_floater_count > 0:
        findings.append(
            InspectionFinding(
                category="floating_geometry",
                region_label="Global",
                description=(
                    f"Possible small floating geometry: {geo.small_floater_count} tiny disconnected island(s) "
                    f"out of {geo.disconnected_components} total component(s) (<0.5% faces & <8% span). "
                    "Review visually to confirm these are not intentional small details."
                ),
                severity=FindingSeverity.LOW,
                confidence=0.72,
                source_type=FindingSourceType.MEASURED_GEOMETRY,
                detection_method="union_find_component_analysis",
                confirmed_defect=False,
                supporting_evidence=[
                    f"small_floater_count={geo.small_floater_count}",
                    f"disconnected_components={geo.disconnected_components}",
                ],
                recommended_correction="Inspect islands in viewport before removing; keep intentional accessories/fasteners.",
                suggested_blender_tool="separate_components",
            )
        )
    elif geo.disconnected_components > 1:
        findings.append(
            InspectionFinding(
                category="components",
                region_label="Global",
                description=(
                    f"Mesh comprises {geo.disconnected_components} disconnected component(s). "
                    "Multi-part geometry may be intentional and is not automatically flagged as defective."
                ),
                severity=FindingSeverity.INFORMATIONAL,
                confidence=1.0,
                source_type=FindingSourceType.MEASURED_GEOMETRY,
                detection_method="union_find_component_analysis",
                confirmed_defect=False,
                supporting_evidence=[f"disconnected_components={geo.disconnected_components}"],
                recommended_correction="No change required if components represent distinct asset parts.",
            )
        )

    if geo.self_intersection_pair_count and geo.self_intersection_pair_count > 0:
        findings.append(
            InspectionFinding(
                category="self_intersection",
                region_label="Global",
                description=(
                    f"Detected {geo.self_intersection_pair_count:,} candidate self-intersecting non-adjacent triangle pair(s)."
                ),
                severity=FindingSeverity.MEDIUM,
                confidence=0.92,
                source_type=FindingSourceType.MEASURED_GEOMETRY,
                detection_method="spatial_grid_moller_test",
                confirmed_defect=True,
                supporting_evidence=[f"self_intersection_pair_count={geo.self_intersection_pair_count}"],
                affected_face_indices=geo.self_intersection_face_indices[:500],
                recommended_correction="Inspect intersections; resolve with voxel remesh or manual separation before baking/rigging.",
                suggested_blender_tool="voxel_remesh",
            )
        )

    if geo.thin_region_face_count and geo.thin_region_face_count > 10:
        findings.append(
            InspectionFinding(
                category="thin_regions",
                region_label="Global",
                description=(
                    f"Possible thin-wall region involving ~{geo.thin_region_face_count:,} opposing close-proximity triangle(s)."
                ),
                severity=FindingSeverity.LOW,
                confidence=0.65,
                source_type=FindingSourceType.MEASURED_GEOMETRY,
                detection_method="opposing_normal_proximity",
                confirmed_defect=False,
                supporting_evidence=[f"thin_region_face_count={geo.thin_region_face_count}"],
                affected_face_indices=geo.thin_region_face_indices[:500],
                recommended_correction="Verify thickness visually (may be intentional fabric, fins, or straps).",
            )
        )

    if geo.internal_component_count > 0:
        findings.append(
            InspectionFinding(
                category="internal_geometry",
                region_label="Global",
                description=(
                    f"Detected {geo.internal_component_count} disconnected component(s) enclosed within the primary bounding box "
                    "(possible internal/occluded geometry)."
                ),
                severity=FindingSeverity.LOW,
                confidence=0.65,
                source_type=FindingSourceType.MEASURED_GEOMETRY,
                detection_method="aabb_enclosure_check",
                confirmed_defect=False,
                supporting_evidence=[f"internal_component_count={geo.internal_component_count}"],
                recommended_correction="Confirm whether enclosed shells are intentional (e.g., eyes/liquid) before cleanup.",
                suggested_blender_tool="separate_components",
            )
        )

    if geo.triangle_count > 200000:
        findings.append(
            InspectionFinding(
                category="polygon_efficiency",
                region_label="Global",
                description=(
                    f"High triangle count ({geo.triangle_count:,} tris). Typical for raw marching-cubes output; "
                    "retopology/decimation will be needed for real-time Godot game use (Phase 7)."
                ),
                severity=FindingSeverity.INFORMATIONAL,
                confidence=1.0,
                source_type=FindingSourceType.MEASURED_GEOMETRY,
                detection_method="triangle_count_check",
                confirmed_defect=False,
                supporting_evidence=[f"triangle_count={geo.triangle_count}"],
                recommended_correction="Retain high-res source for sculpting/baking; generate optimized LOD in Phase 7.",
                suggested_blender_tool="decimate_object",
            )
        )

    return findings
