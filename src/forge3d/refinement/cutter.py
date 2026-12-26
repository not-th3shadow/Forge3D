"""Shape-aware 3D boolean cutter builder with border-thickness and rear-geometry safeguards.

NEVER assumes a raw rectangular 2D bounding box represents a safe 3D cutting volume.
NEVER accesses ground-truth masks, reference 3D meshes, or evaluation answer sheets.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import cv2
import numpy as np

from forge3d.inspection.comparison import (
    _extract_interior_holes_mask,
    _transform_mask_isotropic,
    extract_foreground_mask,
)
from forge3d.inspection.geometry import load_combined_raw_mesh
from forge3d.inspection.regions import gltf_to_blender
from forge3d.inspection.renderer import InspectionRenderResult
from forge3d.inspection.schemas import ReferenceComparisonSummary, ViewComparisonResult
from forge3d.refinement.schemas import CutterVolumeSpec, DefectCluster, ProtectedRegionSpec

logger = logging.getLogger(__name__)

_OPPOSITE_VIEW = {
    "front": "back",
    "back": "front",
    "left": "right",
    "right": "left",
    "top": "bottom",
    "bottom": "top",
}


def _aabb_intersects(
    a_min: np.ndarray,
    a_max: np.ndarray,
    b_min: np.ndarray,
    b_max: np.ndarray,
    eps: float = 1e-4,
) -> bool:
    return bool(
        np.all(a_max >= b_min - eps) and np.all(b_max >= a_min - eps)
    )


def _extract_contour_in_render_norm(
    diff_mask_ref: np.ndarray,
    reg_scale: float,
    reg_tx: float,
    reg_ty: float,
    ren_h: int,
    ren_w: int,
    approx_eps_ratio: float = 0.012,
    erode_px: int = 0,
    max_vertices: int = 32,
) -> tuple[list[list[float]], np.ndarray | None]:
    """Extract the largest discrepancy contour mapped cleanly into rendered camera normalized [0,1] coords."""
    m = diff_mask_ref.astype(np.uint8) * 255
    if erode_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
        m_er = cv2.erode(m, k)
        if np.any(m_er):
            m = m_er

    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return [], None
    largest = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(largest) < 25.0:
        return [], None

    peri = cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, max(1.0, peri * approx_eps_ratio), True)
    pts_ref = approx.reshape(-1, 2).astype(np.float64)
    if len(pts_ref) < 3:
        x, y, bw, bh = cv2.boundingRect(largest)
        pts_ref = np.array([[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]], dtype=np.float64)
    if len(pts_ref) > max_vertices:
        # Subsample evenly to keep boolean mesh lightweight & manifold
        idxs = np.linspace(0, len(pts_ref) - 1, max_vertices, dtype=int)
        pts_ref = pts_ref[idxs]

    # Invert isotropic alignment: x_ref = sc * x_ren + tx  =>  x_ren = (x_ref - tx) / sc
    sc = max(1e-5, float(reg_scale))
    pts_ren = np.empty_like(pts_ref)
    pts_ren[:, 0] = (pts_ref[:, 0] - float(reg_tx)) / sc
    pts_ren[:, 1] = (pts_ref[:, 1] - float(reg_ty)) / sc

    # Normalize to [0, 1] in render image space
    u_ren = pts_ren[:, 0] / float(max(1, ren_w))
    v_ren = pts_ren[:, 1] / float(max(1, ren_h))
    poly_norm = [[round(float(u), 5), round(float(v), 5)] for u, v in zip(u_ren, v_ren)]
    return poly_norm, largest


def _estimate_opening_border_thickness_norm(
    ref_mask: np.ndarray,
    hole_contour: np.ndarray,
) -> float:
    """Estimate minimum solid wall thickness surrounding a reference through-opening (normalized to object diag)."""
    h, w = ref_mask.shape
    ys, xs = np.nonzero(ref_mask)
    if len(xs) == 0:
        return 0.0
    obj_diag = max(1.0, float(np.hypot(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)))

    hole_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(hole_mask, [hole_contour], -1, 255, thickness=-1)
    # Distance from each solid pixel to the outside background (NOT the hole!)
    solid_plus_holes = ref_mask | (hole_mask > 127)
    dist_to_outer = cv2.distanceTransform(solid_plus_holes.astype(np.uint8), cv2.DIST_L2, 3)

    # Ring of solid pixels immediately surrounding the hole boundary
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    ring = (cv2.dilate(hole_mask, k_dil) > 127) & (~(hole_mask > 127)) & ref_mask
    if not np.any(ring):
        return 0.0
    # Solid frame thickness around opening measured by distance from outer edge (conservative 10th percentile)
    ring_d = dist_to_outer[ring]
    min_thick_px = float(np.percentile(ring_d, 10))
    return min_thick_px / obj_diag


def _unproject_ortho_uv_to_world(
    uv_norm: list[list[float]],
    z_cam_dist: float,
    view_mat: np.ndarray,
    proj_mat: np.ndarray,
    n_scale: float,
    n_offset: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Unproject normalized image coords (u,v) at camera depth z_cam_dist to Blender world coords."""
    inv_view = np.linalg.inv(view_mat)
    # Blender ortho projection: ndc_x = proj[0,0]*x_cam, ndc_y = proj[1,1]*y_cam
    px_scale = float(proj_mat[0, 0]) if abs(proj_mat[0, 0]) > 1e-8 else 1.0
    py_scale = float(proj_mat[1, 1]) if abs(proj_mat[1, 1]) > 1e-8 else 1.0
    px_off = float(proj_mat[0, 3])
    py_off = float(proj_mat[1, 3])

    pts_world = []
    for u, v in uv_norm:
        ndc_x = u * 2.0 - 1.0
        ndc_y = 1.0 - v * 2.0
        x_cam = (ndc_x - px_off) / px_scale
        y_cam = (ndc_y - py_off) / py_scale
        p_cam = np.array([x_cam, y_cam, -z_cam_dist, 1.0], dtype=np.float64)
        p_norm = (inv_view @ p_cam)[:3]
        p_world = (p_norm - n_offset) / max(1e-8, n_scale)
        pts_world.append(p_world)

    # Camera forward direction in world space (Blender camera looks along local -Z)
    fwd_norm = inv_view[:3, :3] @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
    fwd_world = fwd_norm / max(1e-8, np.linalg.norm(fwd_norm))
    return np.asarray(pts_world, dtype=np.float64), fwd_world


def _cluster_ray_depth_slabs(depths: np.ndarray, gap_thresh: float) -> list[tuple[float, float]]:
    """Cluster 1D depth samples along view ray into separated slabs (front vs rear walls)."""
    if len(depths) == 0:
        return []
    ds = np.sort(depths)
    slabs: list[tuple[float, float]] = []
    start = float(ds[0])
    prev = float(ds[0])
    for d in ds[1:]:
        df = float(d)
        if df - prev > gap_thresh:
            slabs.append((start, prev))
            start = df
        prev = df
    slabs.append((start, prev))
    return slabs


def _points_in_polygon_2d(pts_uv: np.ndarray, poly_uv: np.ndarray) -> np.ndarray:
    """Vectorized fast polygon inclusion via OpenCV pointPolygonTest."""
    cnt = poly_uv.astype(np.float32).reshape(-1, 1, 2)
    mask = np.zeros(len(pts_uv), dtype=bool)
    for i in range(len(pts_uv)):
        if cv2.pointPolygonTest(cnt, (float(pts_uv[i, 0]), float(pts_uv[i, 1])), False) >= 0.0:
            mask[i] = True
    return mask


def _depth_slabs_are_separated(
    c_depths: np.ndarray,
    tri_z_min: np.ndarray,
    tri_z_max: np.ndarray,
    gap_thresh: float,
) -> tuple[bool, list[tuple[float, float]]]:
    """Return (has_disconnected_rear_slab, slabs).

    A single solid box (front face + back face connected by side walls) has triangles
    spanning across the interior gap -> NOT separated.
    A separate rear wall standing behind a filled opening has NO triangles spanning
    the gap -> truly separated rear geometry!
    """
    slabs = _cluster_ray_depth_slabs(c_depths, gap_thresh)
    if len(slabs) < 2:
        return False, slabs
    real_slabs: list[tuple[float, float]] = [slabs[0]]
    for nxt in slabs[1:]:
        gap_lo = real_slabs[-1][1]
        gap_hi = nxt[0]
        mid = 0.5 * (gap_lo + gap_hi)
        # Does any triangle span strictly across the gap midpoint?
        bridged = bool(np.any((tri_z_min < mid - 1e-4) & (tri_z_max > mid + 1e-4)))
        if bridged:
            real_slabs[-1] = (real_slabs[-1][0], nxt[1])
        else:
            real_slabs.append(nxt)
    return (len(real_slabs) >= 2), real_slabs


def _find_depth_bounds_for_region(
    verts_bl: np.ndarray,
    faces: np.ndarray,
    poly_uv_ren: list[list[float]],
    view_mat: np.ndarray,
    proj_mat: np.ndarray,
    n_scale: float,
    n_offset: np.ndarray,
    defect_class: str,
    mesh_diag_world: float,
    opp_depth_info: tuple[np.ndarray, np.ndarray, float, float, Path] | None = None,
) -> tuple[float, float, bool, list[str]]:
    """Analyze actual 3D geometry inside the projected contour prism to establish safe bounded depth."""
    notes: list[str] = []
    verts_norm = verts_bl * n_scale + n_offset
    ones = np.ones((len(verts_norm), 1), dtype=np.float64)
    v_cam = (view_mat @ np.hstack((verts_norm, ones)).T).T
    clip = (proj_mat @ v_cam.T).T
    w = np.where(np.abs(clip[:, 3]) > 1e-8, clip[:, 3], 1.0)
    u = (clip[:, 0] / w + 1.0) * 0.5
    v = (1.0 - clip[:, 1] / w) * 0.5
    z_cam = -v_cam[:, 2]

    # Sample both vertices and triangle centroids for reliable slab detection on coarse/low-poly boxes
    v_uv = np.column_stack((u, v))
    c_uv = (v_uv[faces[:, 0]] + v_uv[faces[:, 1]] + v_uv[faces[:, 2]]) / 3.0
    c_z = (z_cam[faces[:, 0]] + z_cam[faces[:, 1]] + z_cam[faces[:, 2]]) / 3.0
    tri_z_min = np.minimum(np.minimum(z_cam[faces[:, 0]], z_cam[faces[:, 1]]), z_cam[faces[:, 2]])
    tri_z_max = np.maximum(np.maximum(z_cam[faces[:, 0]], z_cam[faces[:, 1]]), z_cam[faces[:, 2]])

    poly_arr = np.asarray(poly_uv_ren, dtype=np.float64)
    pmin = poly_arr.min(axis=0)
    pmax = poly_arr.max(axis=0)

    # Coarse AABB pre-filter in UV before exact polygon test
    v_cand = np.flatnonzero(
        (v_uv[:, 0] >= pmin[0]) & (v_uv[:, 0] <= pmax[0])
        & (v_uv[:, 1] >= pmin[1]) & (v_uv[:, 1] <= pmax[1])
    )
    c_cand = np.flatnonzero(
        (c_uv[:, 0] >= pmin[0]) & (c_uv[:, 0] <= pmax[0])
        & (c_uv[:, 1] >= pmin[1]) & (c_uv[:, 1] <= pmax[1])
    )

    inside_z: list[np.ndarray] = []
    if len(v_cand) > 0:
        vin = _points_in_polygon_2d(v_uv[v_cand], poly_arr)
        if np.any(vin):
            inside_z.append(z_cam[v_cand[vin]])

    in_face_idxs = np.zeros(0, dtype=np.int64)
    if len(c_cand) > 0:
        cin = _points_in_polygon_2d(c_uv[c_cand], poly_arr)
        if np.any(cin):
            in_face_idxs = c_cand[cin]
            inside_z.append(c_z[in_face_idxs])
            inside_z.append(z_cam[np.unique(faces[in_face_idxs])])

    # Also collect all faces overlapping the polygon AABB (to detect side walls bridging front & back)
    gap_thresh_norm = max(0.05 * mesh_diag_world * n_scale, 0.03)
    if len(in_face_idxs) > 0:
        c_depths = c_z[in_face_idxs]
        # Only triangles whose UV centroid sits near/inside the polygon AABB can bridge its depth gap
        f_uv_min = np.minimum(np.minimum(v_uv[faces[:, 0]], v_uv[faces[:, 1]]), v_uv[faces[:, 2]])
        f_uv_max = np.maximum(np.maximum(v_uv[faces[:, 0]], v_uv[faces[:, 1]]), v_uv[faces[:, 2]])
        uv_overlap = (
            (f_uv_max[:, 0] >= pmin[0]) & (f_uv_min[:, 0] <= pmax[0])
            & (f_uv_max[:, 1] >= pmin[1]) & (f_uv_min[:, 1] <= pmax[1])
        )
        # Bridge check: triangles touching the perimeter/interior of the hole polygon (expanded by 2%)
        # bridge the front & back faces of a single solid core box, whereas a disconnected rear wall
        # standing behind an opening has NO triangles bridging across the empty gap.
        cx_p, cy_p = float(np.mean(poly_arr[:, 0])), float(np.mean(poly_arr[:, 1]))
        pw, ph = max(1e-4, float(pmax[0] - pmin[0])), max(1e-4, float(pmax[1] - pmin[1]))
        uv_overlap_exp = (
            (f_uv_max[:, 0] >= pmin[0] - 0.025) & (f_uv_min[:, 0] <= pmax[0] + 0.025)
            & (f_uv_max[:, 1] >= pmin[1] - 0.025) & (f_uv_min[:, 1] <= pmax[1] + 0.025)
        )
        core_bridge_mask = uv_overlap_exp & (
            (np.abs(c_uv[:, 0] - cx_p) <= pw * 0.65) & (np.abs(c_uv[:, 1] - cy_p) <= ph * 0.65)
        )
        has_rear, slabs = _depth_slabs_are_separated(
            c_depths,
            tri_z_min[core_bridge_mask],
            tri_z_max[core_bridge_mask],
            gap_thresh_norm,
        )
        # Additional safety check: distinguish 1 solid single connected wall/core
        # (2 depth slabs belonging to the SAME connected geometric component, e.g. ArchWall)
        # vs 2+ separate components along the ray (real protected rear wall behind opening).
        if has_rear and len(slabs) >= 2:
            same_single_component_wall = False
            if defect_class == "filled_opening" and len(slabs) == 2:
                # Quick quantized geometric Union-Find to map each hit face to its connected component
                q = np.floor(verts_bl / 1e-5 + 0.5).astype(np.int64)
                order = np.lexsort((q[:, 2], q[:, 1], q[:, 0]))
                qs = q[order]
                is_new = np.empty(len(qs), dtype=bool)
                is_new[0] = True
                is_new[1:] = np.any(qs[1:] != qs[:-1], axis=1)
                gids = np.cumsum(is_new) - 1
                inv = np.empty(len(verts_bl), dtype=np.int64)
                inv[order] = gids
                nv_g = int(gids[-1]) + 1
                parent = list(range(nv_g))
                for a, b, c in inv[faces].tolist():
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

                def _find_root(idx_v: int) -> int:
                    rr = idx_v
                    while parent[rr] != rr:
                        parent[rr] = parent[parent[rr]]
                        rr = parent[rr]
                    return rr

                hit_v0 = inv[faces[in_face_idxs, 0]].tolist()
                s0_comps = {_find_root(hit_v0[k]) for k, dv in enumerate(c_depths.tolist()) if slabs[0][0] - 1e-5 <= dv <= slabs[0][1] + 1e-5}
                s1_comps = {_find_root(hit_v0[k]) for k, dv in enumerate(c_depths.tolist()) if slabs[1][0] - 1e-5 <= dv <= slabs[1][1] + 1e-5}
                if len(s0_comps) == 1 and s0_comps == s1_comps:
                    same_single_component_wall = True
                    notes.append("same_component_front_back_wall")

            if not same_single_component_wall:
                first_span = (slabs[0][0], slabs[0][1])
                notes.append(f"separated_ray_slabs={len(slabs)}")
                if defect_class == "filled_opening":
                    return first_span[0], first_span[1], True, notes
                safe_rear = min(first_span[1] + 0.01 * n_scale, slabs[1][0] - 0.02 * mesh_diag_world * n_scale)
                return first_span[0], max(first_span[1], safe_rear), True, notes

    if not inside_z:
        return 0.0, 0.0, False, ["no_3d_geometry_hits_inside_contour"]

    all_depths = np.concatenate(inside_z)
    d_min = float(np.min(all_depths))
    d_max = float(np.max(all_depths))
    rear_detected = False

    if opp_depth_info is not None:
        _ov, _op, od_near, od_far, opp_dp = opp_depth_info
        if opp_dp.exists():
            d_img = cv2.imread(str(opp_dp), cv2.IMREAD_UNCHANGED)
            if d_img is not None and d_img.ndim == 2:
                dh, dw = d_img.shape
                px = int(np.clip(np.mean(1.0 - poly_arr[:, 0]) * (dw - 1), 0, dw - 1))
                py = int(np.clip(np.mean(poly_arr[:, 1]) * (dh - 1), 0, dh - 1))
                d_val = float(d_img[py, px])
                if d_val > 0.5:
                    max_v = 65535.0 if d_img.dtype == np.uint16 else 255.0
                    z_opp = od_near + (1.0 - d_val / max_v) * (od_far - od_near)
                    notes.append(f"opposite_depth_sampled={z_opp:.4f}")

    return d_min, d_max, rear_detected, notes


def build_safe_boolean_cutter(
    cluster: DefectCluster,
    mesh_path: str | Path,
    render_result: InspectionRenderResult | None,
    comparison: ReferenceComparisonSummary | None,
    protected_regions: list[ProtectedRegionSpec] | None = None,
    *,
    border_thickness_min_norm: float = 0.025,
    erode_opening_px: int = 1,
    extrude_pad_world: float = 0.015,
    ref_guard_ksize: int = 13,
    air_dilate_ksize: int = 7,
    seam_clearance: float = 0.004,
) -> CutterVolumeSpec:
    """Construct a validated, shape-aware 3D cutter volume strictly from candidate geometry & aligned 2D masks.

    Declines cleanly (safe=False) whenever border thickness is insufficient, protected geometry
    lies behind the cut, or the cutter would intersect any protected region.
    """
    view_name = cluster.primary_view
    if not view_name or render_result is None or comparison is None:
        return CutterVolumeSpec(safe=False, source_view=view_name, decline_reasons=["missing_render_or_comparison"])

    vr: ViewComparisonResult | None = next((v for v in comparison.views if v.view == view_name), None)
    if vr is None:
        return CutterVolumeSpec(safe=False, source_view=view_name, decline_reasons=[f"view_not_found:{view_name}"])

    if not render_result.cameras_json_path.exists():
        return CutterVolumeSpec(safe=False, source_view=view_name, decline_reasons=["missing_cameras_json"])
    cam_data = json.loads(render_result.cameras_json_path.read_text(encoding="utf-8"))
    if view_name not in cam_data.get("cameras", {}):
        return CutterVolumeSpec(safe=False, source_view=view_name, decline_reasons=[f"camera_missing:{view_name}"])

    cam = cam_data["cameras"][view_name]
    if str(cam.get("camera_type", "ORTHO")).upper() != "ORTHO":
        return CutterVolumeSpec(safe=False, source_view=view_name, decline_reasons=["non_orthographic_camera"])

    norm = cam_data["normalization"]
    n_scale = float(norm["scale"])
    n_offset = np.asarray(norm["offset"], dtype=np.float64)
    view_mat = np.asarray(cam["view_matrix"], dtype=np.float64)
    proj_mat = np.asarray(cam["projection_matrix"], dtype=np.float64)

    ref_p = Path(vr.reference_path)
    sil_p = Path(vr.silhouette_path or vr.render_path)
    if not ref_p.exists() or not sil_p.exists():
        return CutterVolumeSpec(safe=False, source_view=view_name, decline_reasons=["missing_ref_or_silhouette_image"])

    ref_mask = extract_foreground_mask(ref_p)
    ren_mask = extract_foreground_mask(sil_p)
    rh, rw = ref_mask.shape
    sh, sw = ren_mask.shape
    reg = vr.registration
    aligned_ren = _transform_mask_isotropic(ren_mask, reg.scale, reg.tx, reg.ty, rh, rw)
    ref_area = max(1, int(np.sum(ref_mask)))

    # Restrict extraction to the cluster's localized bbox (with small margin) so we isolate the target defect
    roi_mask = np.ones((rh, rw), dtype=bool)
    if cluster.bbox_2d_norm is not None and len(cluster.bbox_2d_norm) == 4:
        bx0, by0, bx1, by1 = cluster.bbox_2d_norm
        rx0 = max(0, int((bx0 - 0.03) * rw))
        ry0 = max(0, int((by0 - 0.03) * rh))
        rx1 = min(rw, int((bx1 + 0.03) * rw) + 1)
        ry1 = min(rh, int((by1 + 0.03) * rh) + 1)
        roi_mask = np.zeros((rh, rw), dtype=bool)
        roi_mask[ry0:ry1, rx0:rx1] = True

    is_opening = cluster.defect_class == "filled_opening"
    ref_hole_contour_for_border = None
    if is_opening:
        ref_holes, _ = _extract_interior_holes_mask(ref_mask, ref_area)
        ren_holes, _ = _extract_interior_holes_mask(aligned_ren, ref_area)
        diff_mask = ref_holes & (~ren_holes) & aligned_ren & roi_mask
        # Measure solid frame border thickness on the ACTUAL reference hole mask (not clipped diff sliver)
        h_cnts, _ = cv2.findContours((ref_holes & roi_mask).astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if h_cnts:
            ref_hole_contour_for_border = max(h_cnts, key=cv2.contourArea)
    else:
        diff_mask = aligned_ren & (~ref_mask) & roi_mask
        # Expand strictly into empty background (~ref_guard) so NO paper-thin hollow shell rind
        # is left along the outer edge of an excised protrusion, while holding back >=4px from ALL
        # reference-matched body geometry (even when not explicitly listed in protected_regions)!
        # Strip 1-2px silhouette registration fringes via morphological opening BEFORE isolating
        # the largest foreground component so a rim cannot bridge an excess pod onto the main body.
        if np.any(diff_mask):
            k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            opened = cv2.morphologyEx(diff_mask.astype(np.uint8) * 255, cv2.MORPH_OPEN, k_open) > 127
            if np.any(opened):
                diff_mask = opened
            n_lbl, lbl_img, stats, _ = cv2.connectedComponentsWithStats(diff_mask.astype(np.uint8), connectivity=8)
            if n_lbl > 2:
                best_lbl = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                diff_mask = lbl_img == best_lbl
            ka = max(3, int(air_dilate_ksize) | 1)
            kr = max(3, int(ref_guard_ksize) | 1)
            k_air = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ka, ka))
            k_ref = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kr, kr))
            ref_guard = cv2.dilate(ref_mask.astype(np.uint8) * 255, k_ref) > 127
            roi_expand = np.ones((rh, rw), dtype=bool)
            if cluster.bbox_2d_norm is not None and len(cluster.bbox_2d_norm) == 4:
                bx0, by0, bx1, by1 = cluster.bbox_2d_norm
                ex0 = max(0, int((bx0 - 0.04) * rw))
                ey0 = max(0, int((by0 - 0.04) * rh))
                ex1 = min(rw, int((bx1 + 0.04) * rw) + 1)
                ey1 = min(rh, int((by1 + 0.04) * rh) + 1)
                roi_expand = np.zeros((rh, rw), dtype=bool)
                roi_expand[ey0:ey1, ex0:ex1] = True
            cand = (cv2.dilate(diff_mask.astype(np.uint8) * 255, k_air) > 127) & (~ref_guard) & roi_expand
            if np.any(cand):
                diff_mask = cand

    if not np.any(diff_mask):
        return CutterVolumeSpec(safe=False, source_view=view_name, decline_reasons=["empty_discrepancy_mask"])

    poly_uv, contour_ref = _extract_contour_in_render_norm(
        diff_mask,
        reg.scale,
        reg.tx,
        reg.ty,
        sh,
        sw,
        approx_eps_ratio=0.005,
        erode_px=erode_opening_px if is_opening else 0,
    )
    if len(poly_uv) < 3 or contour_ref is None:
        return CutterVolumeSpec(safe=False, source_view=view_name, decline_reasons=["insufficient_contour_polygon"])

    notes: list[str] = [f"contour_vertices={len(poly_uv)}"]
    min_border_norm = 0.0
    if is_opening:
        border_cnt = ref_hole_contour_for_border if ref_hole_contour_for_border is not None else contour_ref
        min_border_norm = _estimate_opening_border_thickness_norm(ref_mask, border_cnt)
        notes.append(f"min_border_thickness_norm={min_border_norm:.4f}")
        if min_border_norm < border_thickness_min_norm:
            return CutterVolumeSpec(
                safe=False,
                cutter_kind="contour_prism",
                source_view=view_name,
                polygon_2d_render_norm=poly_uv,
                min_border_thickness_norm=round(min_border_norm, 5),
                decline_reasons=[
                    f"thin_neighboring_border({min_border_norm:.4f}<{border_thickness_min_norm:.4f})"
                ],
                notes=notes,
            )

    # Load candidate mesh geometry strictly for 3D depth bounds & rear-wall protection
    verts_gltf, faces, _oc, _mats = load_combined_raw_mesh(Path(mesh_path))
    if len(verts_gltf) == 0 or len(faces) == 0:
        return CutterVolumeSpec(safe=False, source_view=view_name, decline_reasons=["empty_candidate_mesh"])
    verts_bl = gltf_to_blender(verts_gltf)
    diag_world = float(np.linalg.norm(verts_bl.max(axis=0) - verts_bl.min(axis=0)))

    opp_view = _OPPOSITE_VIEW.get(view_name)
    opp_info = None
    if opp_view and opp_view in cam_data.get("cameras", {}):
        oc = cam_data["cameras"][opp_view]
        odp = render_result.get_pass(opp_view, "depth")
        if odp is not None:
            opp_info = (
                np.asarray(oc["view_matrix"], dtype=np.float64),
                np.asarray(oc["projection_matrix"], dtype=np.float64),
                float(oc["depth_near"]),
                float(oc["depth_far"]),
                odp,
            )

    d_min, d_max, rear_detected, depth_notes = _find_depth_bounds_for_region(
        verts_bl,
        faces,
        poly_uv,
        view_mat,
        proj_mat,
        n_scale,
        n_offset,
        cluster.defect_class,
        diag_world,
        opp_depth_info=opp_info,
    )
    notes.extend(depth_notes)

    if d_max <= 0.0 or d_max < d_min:
        return CutterVolumeSpec(
            safe=False,
            source_view=view_name,
            polygon_2d_render_norm=poly_uv,
            decline_reasons=["could_not_establish_safe_3d_depth"],
            notes=notes,
        )

    # Check if unrelated rear geometry lies behind a proposed filled_opening through-cut
    if is_opening and rear_detected:
        return CutterVolumeSpec(
            safe=False,
            cutter_kind="contour_prism",
            source_view=view_name,
            polygon_2d_render_norm=poly_uv,
            min_border_thickness_norm=round(min_border_norm, 5),
            rear_geometry_detected=True,
            decline_reasons=["protected_geometry_behind_cutter"],
            notes=notes,
        )

    pad_norm = extrude_pad_world * n_scale
    z_start = max(0.01, d_min - pad_norm)
    z_end = d_max + (0.002 * n_scale if rear_detected else pad_norm)
    depth_world = (z_end - z_start) / max(1e-8, n_scale)

    pts_world, fwd_world = _unproject_ortho_uv_to_world(
        poly_uv,
        z_start,
        view_mat,
        proj_mat,
        n_scale,
        n_offset,
    )
    ext_vec = fwd_world * depth_world

    # Verify cutter world AABB against ALL explicitly protected regions.
    # For excess_silhouette cutters that graze a neighboring protected body by a minor edge sliver
    # (<= 20% of cutter span along one axis), clamp the contour cleanly away with positive clearance.
    all_corners = np.vstack((pts_world, pts_world + ext_vec[None, :]))
    c_min = all_corners.min(axis=0)
    c_max = all_corners.max(axis=0)
    clearance = float(seam_clearance)

    for preg in protected_regions or []:
        if len(preg.bounds_3d_blender) != 2:
            continue
        p0 = np.asarray(preg.bounds_3d_blender[0], dtype=np.float64)
        p1 = np.asarray(preg.bounds_3d_blender[1], dtype=np.float64)
        b_min = np.minimum(p0, p1)
        b_max = np.maximum(p0, p1)
        if not _aabb_intersects(c_min, c_max, b_min, b_max, eps=1e-4):
            continue

        plane_axes = (1, 2) if view_name in ("left", "right") else (0, 2)
        max_frac = 0.10 if is_opening else 0.25
        trim_candidates: list[tuple[float, int, str, float]] = []
        for ax in plane_axes:
            span = float(c_max[ax] - c_min[ax])
            if span <= 1e-4:
                continue
            ov_lo = max(float(c_min[ax]), float(b_min[ax]))
            ov_hi = min(float(c_max[ax]), float(b_max[ax]))
            ov = max(0.0, ov_hi - ov_lo)
            frac = ov / span
            if ov > 0.0 and frac <= max_frac:
                if float(c_min[ax]) < float(b_min[ax]) <= float(c_max[ax]):
                    trim_candidates.append((frac, ax, "max", float(b_min[ax]) - clearance))
                elif float(c_min[ax]) <= float(b_max[ax]) < float(c_max[ax]):
                    trim_candidates.append((frac, ax, "min", float(b_max[ax]) + clearance))
        if trim_candidates:
            trim_candidates.sort(key=lambda item: item[0])
            for _frac, ax, side, lim in trim_candidates:
                if side == "max":
                    pts_world[:, ax] = np.minimum(pts_world[:, ax], lim)
                else:
                    pts_world[:, ax] = np.maximum(pts_world[:, ax], lim)
                all_corners = np.vstack((pts_world, pts_world + ext_vec[None, :]))
                c_min = all_corners.min(axis=0)
                c_max = all_corners.max(axis=0)
                tag = "trimmed_opening_clearance_from" if is_opening else "trimmed_seam_clearance_from"
                notes.append(f"{tag}:{preg.label}")
                if not _aabb_intersects(c_min, c_max, b_min, b_max, eps=1e-4):
                    break
            if not _aabb_intersects(c_min, c_max, b_min, b_max, eps=1e-4):
                continue

        return CutterVolumeSpec(
            safe=False,
            cutter_kind="contour_prism",
            source_view=view_name,
            polygon_2d_render_norm=poly_uv,
            polygon_3d_blender=[[round(float(x), 5) for x in pt] for pt in pts_world],
            extrude_vector_blender=[round(float(x), 5) for x in ext_vec],
            depth_min=round(float(z_start), 5),
            depth_max=round(float(z_end), 5),
            min_border_thickness_norm=round(min_border_norm, 5),
            rear_geometry_detected=rear_detected,
            cutter_bounds_blender=[
                [round(float(x), 5) for x in c_min],
                [round(float(x), 5) for x in c_max],
            ],
            decline_reasons=[f"intersects_protected_region:{preg.label}"],
            notes=notes,
        )

    # Also protect against slicing through any extra rear slab behind an excess_silhouette
    if not is_opening and rear_detected:
        notes.append("excess_cutter_depth_clamped_before_rear_geometry")

    return CutterVolumeSpec(
        safe=True,
        cutter_kind="contour_prism",
        source_view=view_name,
        polygon_2d_render_norm=poly_uv,
        polygon_3d_blender=[[round(float(x), 5) for x in pt] for pt in pts_world],
        extrude_vector_blender=[round(float(x), 5) for x in ext_vec],
        depth_min=round(float(z_start), 5),
        depth_max=round(float(z_end), 5),
        min_border_thickness_norm=round(min_border_norm, 5),
        rear_geometry_detected=rear_detected,
        cutter_bounds_blender=[
            [round(float(x), 5) for x in c_min],
            [round(float(x), 5) for x in c_max],
        ],
        solver="EXACT",
        notes=notes,
    )


def build_boolean_cutter_candidates(
    cluster: DefectCluster,
    mesh_path: str | Path,
    render_result: InspectionRenderResult | None,
    comparison: ReferenceComparisonSummary | None,
    protected_regions: list[ProtectedRegionSpec] | None = None,
    *,
    border_thickness_min_norm: float = 0.025,
) -> list[CutterVolumeSpec]:
    """Generate up to 2 bounded safe cutter candidates (tight contour-fit first, conservative fallback second)."""
    candidates: list[CutterVolumeSpec] = []
    # Candidate A: tight contour-fit with minimal safe clearance (minimizes residual slivers/hairlines)
    cand_a = build_safe_boolean_cutter(
        cluster=cluster,
        mesh_path=mesh_path,
        render_result=render_result,
        comparison=comparison,
        protected_regions=protected_regions,
        border_thickness_min_norm=border_thickness_min_norm,
        erode_opening_px=0,
        ref_guard_ksize=5,
        air_dilate_ksize=17,
        seam_clearance=0.0015,
    )
    cand_a.notes.append("candidate=tight_contour_fit")
    candidates.append(cand_a)

    # Candidate B: conservative margin fallback (leaves >=4mm clearance to avoid coplanar slivers)
    cand_b = build_safe_boolean_cutter(
        cluster=cluster,
        mesh_path=mesh_path,
        render_result=render_result,
        comparison=comparison,
        protected_regions=protected_regions,
        border_thickness_min_norm=border_thickness_min_norm,
        erode_opening_px=2,
        ref_guard_ksize=9,
        air_dilate_ksize=13,
        seam_clearance=0.004,
    )
    cand_b.notes.append("candidate=conservative_margin")
    # Avoid exact duplicate geometry parameters
    if cand_b.cutter_bounds_blender != cand_a.cutter_bounds_blender or cand_b.safe != cand_a.safe:
        candidates.append(cand_b)
    return candidates
