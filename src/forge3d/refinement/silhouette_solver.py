"""Multi-view deterministic silhouette-to-geometry correction solver (Milestone 4B).

Combines aligned reference masks, distance-transform magnitudes, camera projection matrices,
and 16-bit depth visibility maps to build safe, scale-relative DeformationMaskSpec + 3D
control anchors. Rejects conflicting multi-view evidence and unconstrained single-view edits.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from forge3d.inspection.comparison import (
    _transform_mask_isotropic,
    extract_foreground_mask,
)
from forge3d.inspection.geometry import load_combined_raw_mesh, load_per_object_raw_meshes
from forge3d.inspection.regions import gltf_to_blender
from forge3d.inspection.renderer import InspectionRenderResult
from forge3d.inspection.schemas import (
    ReferenceComparisonSummary,
    ViewComparisonResult,
)
from forge3d.refinement.schemas import (
    DefectCluster,
    DeformationControlPoint,
    DeformationMaskSpec,
    FalloffProfile,
    ProtectedRegionSpec,
    SilhouetteCorrectionPlan,
    TubeSliceTarget,
)

logger = logging.getLogger(__name__)

# Canonical camera viewing axes in Blender Z-up space (pointing camera -> subject)
_VIEW_FWD: dict[str, np.ndarray] = {
    "front": np.array([0.0, 1.0, 0.0], dtype=np.float64),
    "back": np.array([0.0, -1.0, 0.0], dtype=np.float64),
    "left": np.array([-1.0, 0.0, 0.0], dtype=np.float64),
    "right": np.array([1.0, 0.0, 0.0], dtype=np.float64),
}


def _aabb_intersects(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray, eps: float = 1e-4) -> bool:
    return bool(np.all(a1 >= b0 - eps) and np.all(b1 >= a0 - eps))


def _project_blender_to_view_px(
    pts_bl: np.ndarray,
    cam: dict[str, Any],
    n_scale: float,
    n_offset: np.ndarray,
    vr: ViewComparisonResult,
    ref_h: int,
    ref_w: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (rx, ry, z_cam) mapping Blender world points into registered reference pixel coords."""
    hom = np.hstack((pts_bl * n_scale + n_offset, np.ones((len(pts_bl), 1), dtype=np.float64)))
    vm = np.asarray(cam["view_matrix"], dtype=np.float64)
    pm = np.asarray(cam["projection_matrix"], dtype=np.float64)
    cam_pts = (vm @ hom.T).T
    clip = (pm @ cam_pts.T).T
    w = np.where(np.abs(clip[:, 3]) > 1e-8, clip[:, 3], 1.0)
    u_ren = (clip[:, 0] / w + 1.0) * 0.5
    v_ren = (1.0 - clip[:, 1] / w) * 0.5
    ren_res = float(cam.get("resolution", 512))
    rx = u_ren * ren_res * vr.registration.scale + vr.registration.tx
    ry = v_ren * ren_res * vr.registration.scale + vr.registration.ty
    return rx, ry, -cam_pts[:, 2]


def _resolve_aligned_masks(
    vr: ViewComparisonResult,
    *,
    known_aligned_camera: bool = False,
) -> tuple[np.ndarray, np.ndarray, float, float, float] | None:
    """Return (ref_mask, aligned_ren_mask, scale, tx, ty), avoiding fake registration scaling on known ortho cameras."""
    ref_p = Path(vr.reference_path)
    sil_p = Path(vr.silhouette_path or vr.render_path)
    if not ref_p.exists() or not sil_p.exists():
        return None
    ref_m = extract_foreground_mask(ref_p)
    ren_m = extract_foreground_mask(sil_p)
    rh, rw = ref_m.shape
    sc, tx, ty = float(vr.registration.scale), float(vr.registration.tx), float(vr.registration.ty)
    aligned = _transform_mask_isotropic(ren_m, sc, tx, ty, rh, rw)
    if known_aligned_camera and abs(sc - 1.0) > 0.03:
        raw_m = (
            cv2.resize(ren_m.astype(np.uint8) * 255, (rw, rh), interpolation=cv2.INTER_NEAREST) > 127
            if ren_m.shape != ref_m.shape
            else ren_m
        )
        ys_r = np.nonzero(np.any(ref_m, axis=1))[0]
        ys_a = np.nonzero(np.any(aligned, axis=1))[0]
        ys_raw = np.nonzero(np.any(raw_m, axis=1))[0]
        if len(ys_r) and len(ys_a) and len(ys_raw):
            err_reg = abs(int(ys_a[-1]) - int(ys_r[-1])) + abs(int(ys_a[0]) - int(ys_r[0]))
            err_raw = abs(int(ys_raw[-1]) - int(ys_r[-1])) + abs(int(ys_raw[0]) - int(ys_r[0]))
            if err_raw <= err_reg:
                return ref_m, raw_m, float(rw) / float(max(1, ren_m.shape[1])), 0.0, 0.0
    return ref_m, aligned, sc, tx, ty


def check_reference_lr_symmetry(comparison: ReferenceComparisonSummary | None) -> tuple[bool, float]:
    """Return (is_symmetric, mean_flip_iou) across front/back reference silhouettes (preserves intentional asymmetry!)."""
    if comparison is None or not comparison.views:
        return False, 0.0
    scores: list[float] = []
    for vr in comparison.views:
        if vr.view not in ("front", "back"):
            continue
        rp = Path(vr.reference_path)
        if not rp.exists():
            continue
        m = extract_foreground_mask(rp)
        mf = np.fliplr(m)
        u = int(np.sum(m | mf))
        if u > 0:
            scores.append(float(np.sum(m & mf)) / float(u))
    if not scores:
        return False, 0.0
    mean_sym = float(np.mean(scores))
    return (mean_sym >= 0.94), mean_sym


def _extract_view_displacement_estimate(
    vr: ViewComparisonResult,
    cam: dict[str, Any],
    n_scale: float,
    n_offset: np.ndarray,
    bbox_norm: list[float],
    mode_sign: int,
    ren_res: int,
    known_aligned_camera: bool = False,
) -> dict[str, Any] | None:
    """Compute world-space lateral displacement vector & magnitude from one aligned view."""
    resolved = _resolve_aligned_masks(vr, known_aligned_camera=known_aligned_camera)
    if resolved is None:
        return None
    ref_m, aligned, reg_sc, _reg_tx, _reg_ty = resolved
    rh, rw = ref_m.shape

    bx0, by0, bx1, by1 = bbox_norm
    rx0 = max(0, int((bx0 - 0.03) * rw))
    ry0 = max(0, int((by0 - 0.03) * rh))
    rx1 = min(rw, int((bx1 + 0.03) * rw) + 1)
    ry1 = min(rh, int((by1 + 0.03) * rh) + 1)
    roi = np.zeros((rh, rw), dtype=bool)
    roi[ry0:ry1, rx0:rx1] = True

    diff = (ref_m & (~aligned) & roi) if mode_sign > 0 else (aligned & (~ref_m) & roi)
    px_cnt = int(np.sum(diff))
    if px_cnt < 12:
        return None

    # Signed Euclidean distance transform + gradients for exact local boundary-normal direction
    if mode_sign > 0:
        # Missing: push from nearest rendered silhouette boundary outward to far edge of missing region
        dt_map = cv2.distanceTransform((~aligned).astype(np.uint8), cv2.DIST_L2, 5)
        gx = cv2.Sobel(dt_map, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(dt_map, cv2.CV_64F, 0, 1, ksize=3)
        sgn_grad = 1.0
    else:
        # Excess: pull inward toward nearest reference silhouette boundary (-grad(dist outside ref))
        dt_map = cv2.distanceTransform((~ref_m).astype(np.uint8), cv2.DIST_L2, 5)
        gx = cv2.Sobel(dt_map, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(dt_map, cv2.CV_64F, 0, 1, ksize=3)
        sgn_grad = -1.0

    dists_px = dt_map[diff]
    if len(dists_px) == 0:
        return None
    shift_px = float(np.percentile(dists_px, 90))
    if shift_px < 1.0:
        return None

    # Convert reference pixel shift -> world meters via ortho_scale / (resolution * reg.scale * norm.scale)
    ortho_scale = float(cam.get("ortho_scale", 1.28))
    world_per_px = ortho_scale / max(1e-5, ren_res * max(0.05, reg_sc) * n_scale)
    shift_world = shift_px * world_per_px

    # Compute DT-weighted unit gradient direction & radial coherence across diff pixels
    ys, xs = np.nonzero(diff)
    cx_d, cy_d = float(np.mean(xs)), float(np.mean(ys))
    gxv = sgn_grad * gx[ys, xs]
    gyv = sgn_grad * gy[ys, xs]
    gn = np.hypot(gxv, gyv)
    valid_g = gn > 1e-4
    radial_coherence = 1.0
    vx_img = vy_img = 0.0
    if np.any(valid_g):
        ux = gxv[valid_g] / gn[valid_g]
        uy = gyv[valid_g] / gn[valid_g]
        radial_coherence = float(np.hypot(float(np.mean(ux)), float(np.mean(uy))))
        gw = np.maximum(0.5, dists_px[valid_g])
        mx = float(np.sum(ux * gw) / np.sum(gw))
        my = float(np.sum(uy * gw) / np.sum(gw))
        mn = float(np.hypot(mx, my))
        if mn > 1e-4:
            vx_img = mx / mn
            vy_img = my / mn

    if abs(vx_img) < 1e-4 and abs(vy_img) < 1e-4:
        # Fallback to band centroid only if DT gradient is degenerate
        band = np.zeros((rh, rw), dtype=bool)
        band[max(0, int(ys.min())):min(rh, int(ys.max()) + 1), :] = True
        body_ref = (ref_m & band) if np.any(ref_m & band) else ref_m
        by_s, bx_s = np.nonzero(body_ref)
        if len(bx_s) == 0:
            return None
        vx_img = cx_d - float(np.mean(bx_s))
        vy_img = cy_d - float(np.mean(by_s))
        vnorm = float(np.hypot(vx_img, vy_img))
        if vnorm < 1e-4:
            return None
        vx_img /= vnorm
        vy_img /= vnorm
        if mode_sign < 0:
            vx_img = -vx_img
            vy_img = -vy_img

    # Map image (right, down) axes into Blender world axes using camera matrix_world
    mw = np.asarray(cam["matrix_world"], dtype=np.float64)
    cam_right = mw[:3, 0]
    cam_up = mw[:3, 1]
    dir_w = cam_right * vx_img + cam_up * (-vy_img)
    dn = float(np.linalg.norm(dir_w))
    if dn < 1e-6:
        return None
    dir_w = dir_w / dn

    return {
        "view": vr.view,
        "pixel_count": px_cnt,
        "shift_px": shift_px,
        "shift_world": shift_world,
        "world_per_px": world_per_px,
        "dir_world": dir_w,
        "dir_img": (vx_img, vy_img),
        "radial_coherence": radial_coherence,
        "dt_map": dt_map,
        "gx": sgn_grad * gx,
        "gy": sgn_grad * gy,
        "diff_mask": diff,
        "ref_mask": ref_m,
        "aligned_mask": aligned,
        "diff_centroid_px": (cx_d, cy_d),
        "diff_bbox_px": (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())),
    }


def _extract_visible_anchor_vertices(
    verts_bl: np.ndarray,
    faces: np.ndarray,
    view_est: dict[str, Any],
    vr: ViewComparisonResult,
    cam: dict[str, Any],
    n_scale: float,
    n_offset: np.ndarray,
    mode_sign: int,
    diag_world: float,
    comb_dir_world: np.ndarray,
    max_displacement_world: float,
    max_anchors: int = 64,
) -> tuple[np.ndarray, np.ndarray, list[list[float]] | None]:
    """Select visible surface vertices & per-anchor local displacement vectors (pure NumPy, zero SciPy).

    For ``mode_sign > 0`` (missing/dent), ALSO detects depressed interior concave bowl
    vertices sitting behind the rim plane whose normal aligns with ``comb_dir_world`` so
    the entire dent cavity recovers cleanly in 3/4 and side views (not just the silhouette rim!).
    """
    rh, rw = view_est["ref_mask"].shape
    rx, ry, _zc = _project_blender_to_view_px(verts_bl, cam, n_scale, n_offset, vr, rh, rw)
    x0, y0, x1, y1 = view_est["diff_bbox_px"]
    pad = max(6, int(0.03 * max(rh, rw)))
    ix = np.clip(np.round(rx).astype(np.int64), 0, rw - 1)
    iy = np.clip(np.round(ry).astype(np.int64), 0, rh - 1)

    in_bbox = (rx >= x0 - pad) & (rx <= x1 + pad) & (ry >= y0 - pad) & (ry <= y1 + pad)
    diff_m = view_est["diff_mask"]
    if mode_sign < 0:
        # Excess: sample strictly INSIDE diff_mask (no dilation into unaffected ref_mask!)
        cand_idx = np.flatnonzero(in_bbox & diff_m[iy, ix])
        if len(cand_idx) == 0:
            dil = cv2.dilate(diff_m.astype(np.uint8) * 255, np.ones((3, 3), np.uint8)) > 127
            cand_idx = np.flatnonzero(in_bbox & dil[iy, ix])
    else:
        # Missing: pick rendered silhouette vertices immediately adjacent to the missing region
        dil = cv2.dilate(diff_m.astype(np.uint8) * 255, np.ones((7, 7), np.uint8)) > 127
        cand_idx = np.flatnonzero(in_bbox & dil[iy, ix] & view_est["aligned_mask"][iy, ix])

    if len(cand_idx) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64), None

    pts = verts_bl[cand_idx]
    bmin = pts.min(axis=0)
    bmax = pts.max(axis=0)
    aabb = [[round(float(x), 5) for x in bmin], [round(float(x), 5) for x in bmax]]

    # 2D spatial grid sampling across (rx, ry) so tip, flanks & center are evenly represented
    if len(cand_idx) > max_anchors:
        cx_arr = rx[cand_idx]
        cy_arr = ry[cand_idx]
        gx_span = max(1.0, float(cx_arr.max() - cx_arr.min()))
        gy_span = max(1.0, float(cy_arr.max() - cy_arr.min()))
        grid_n = max(4, int(math.ceil(math.sqrt(max_anchors))))
        gx_bin = np.clip(((cx_arr - cx_arr.min()) / gx_span * (grid_n - 1)).astype(np.int64), 0, grid_n - 1)
        gy_bin = np.clip(((cy_arr - cy_arr.min()) / gy_span * (grid_n - 1)).astype(np.int64), 0, grid_n - 1)
        dt_scores = view_est["dt_map"][iy[cand_idx], ix[cand_idx]]
        cell_best: dict[tuple[int, int], tuple[float, int]] = {}
        for pos_i in range(len(cand_idx)):
            ck = (int(gx_bin[pos_i]), int(gy_bin[pos_i]))
            sc_v = float(dt_scores[pos_i])
            if ck not in cell_best or sc_v > cell_best[ck][0]:
                cell_best[ck] = (sc_v, int(cand_idx[pos_i]))
        sel_idx_list = [vi for _sc, vi in cell_best.values()]
        peak_vi = int(cand_idx[int(np.argmax(dt_scores))])
        if peak_vi not in sel_idx_list:
            sel_idx_list.append(peak_vi)
        if len(sel_idx_list) > max_anchors:
            sel_idx_list = sel_idx_list[: max_anchors - 1] + ([peak_vi] if peak_vi not in sel_idx_list[: max_anchors - 1] else [])
        sel_idx = np.asarray(sel_idx_list, dtype=np.int64)
    else:
        sel_idx = cand_idx

    mw = np.asarray(cam["matrix_world"], dtype=np.float64)
    cam_right = mw[:3, 0]
    cam_up = mw[:3, 1]
    dt_map = view_est["dt_map"]
    gx = view_est["gx"]
    gy = view_est["gy"]
    world_per_px = float(view_est["world_per_px"])
    vx_i, vy_i = view_est["dir_img"]
    max_gap_px = float(view_est["shift_px"]) * 1.15
    min_mag = 0.004 * diag_world

    anchors_list: list[np.ndarray] = []
    disps_list: list[np.ndarray] = []
    for vi in sel_idx.tolist():
        px_x = int(ix[vi])
        px_y = int(iy[vi])
        if mode_sign < 0:
            local_px = float(dt_map[px_y, px_x])
            gxv = float(gx[px_y, px_x])
            gyv = float(gy[px_y, px_x])
            gn = float(np.hypot(gxv, gyv))
            if gn > 1e-4:
                dw_dir = cam_right * (gxv / gn) + cam_up * (-(gyv / gn))
                dwn = float(np.linalg.norm(dw_dir))
                dw_dir = (dw_dir / dwn) if dwn > 1e-6 else comb_dir_world
            else:
                dw_dir = comb_dir_world
            mag = min(max_displacement_world, local_px * world_per_px)
            dvec = dw_dir * mag
        else:
            # March 1px steps from rendered edge through diff_mask to measure local gap width
            fx = float(rx[vi])
            fy = float(ry[vi])
            gap_px = 0.0
            entered = False
            max_steps = max(4, int(math.ceil(max_gap_px)) + 8)
            for s in range(1, max_steps + 1):
                sx = int(round(fx + vx_i * s))
                sy = int(round(fy + vy_i * s))
                if sx < 0 or sx >= rw or sy < 0 or sy >= rh:
                    break
                if diff_m[sy, sx]:
                    entered = True
                    gap_px = float(s)
                elif entered:
                    break
            gap_px = min(gap_px, max_gap_px)
            mag = min(max_displacement_world, gap_px * world_per_px)
            dvec = comb_dir_world * mag

        if mag >= min_mag:
            anchors_list.append(verts_bl[vi])
            disps_list.append(dvec)

    # Concave dent bowl recovery (mode_sign > 0): include depressed interior cavity floor vertices
    if mode_sign > 0 and anchors_list and len(faces) > 0:
        rim_arr = np.asarray(anchors_list, dtype=np.float64)
        rim_ctr = rim_arr.mean(axis=0)
        rim_span = max(0.06 * diag_world, float(np.linalg.norm(rim_arr.max(axis=0) - rim_arr.min(axis=0))))
        rim_proj = float(np.percentile(rim_arr @ comb_dir_world, 85))
        # Fast O(F) vertex normals via bincount (pure NumPy, zero SciPy)
        v0, v1, v2 = verts_bl[faces[:, 0]], verts_bl[faces[:, 1]], verts_bl[faces[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        vn = np.zeros_like(verts_bl)
        for ax in range(3):
            vn[:, ax] = (
                np.bincount(faces[:, 0], weights=fn[:, ax], minlength=len(verts_bl))
                + np.bincount(faces[:, 1], weights=fn[:, ax], minlength=len(verts_bl))
                + np.bincount(faces[:, 2], weights=fn[:, ax], minlength=len(verts_bl))
            )
        vn_len = np.linalg.norm(vn, axis=1)
        vn_ok = vn_len > 1e-8
        vn_u = np.zeros_like(vn)
        vn_u[vn_ok] = vn[vn_ok] / vn_len[vn_ok, None]
        v_proj = verts_bl @ comb_dir_world
        v_dist = np.linalg.norm(verts_bl - rim_ctr[None, :], axis=1)
        gap_world = min(max_displacement_world, float(view_est["shift_px"]) * world_per_px)
        bowl_mask = (
            (v_dist <= rim_span * 1.35)
            & (v_proj < rim_proj - 0.004 * diag_world)
            & (v_proj >= rim_proj - max_displacement_world * 1.6)
            & (vn_u @ comb_dir_world > 0.25)
        )
        bowl_idx = np.flatnonzero(bowl_mask)
        if len(bowl_idx) > 0:
            pick_n = min(16, len(bowl_idx))
            depth_order = np.argsort(v_proj[bowl_idx])  # deepest crater vertices first
            step_b = max(1, len(bowl_idx) // pick_n)
            sel_bowl = bowl_idx[depth_order[::step_b][:pick_n]]
            for bvi in sel_bowl.tolist():
                # Progressive bounded concave lift (avoids yanking deepest crater vertex >2x edge length in 1 step)
                lift = min(
                    max_displacement_world * 0.65,
                    max(min_mag, gap_world * 1.10),
                    max(min_mag, (rim_proj + gap_world * 0.45) - float(v_proj[bvi])),
                )
                if lift >= min_mag:
                    anchors_list.append(verts_bl[bvi])
                    disps_list.append(comb_dir_world * lift)
            b_all = np.asarray(anchors_list, dtype=np.float64)
            aabb = [[round(float(x), 5) for x in b_all.min(axis=0)], [round(float(x), 5) for x in b_all.max(axis=0)]]

    if not anchors_list:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64), None
    return np.asarray(anchors_list, dtype=np.float64), np.asarray(disps_list, dtype=np.float64), aabb


def check_multiview_displacement_conflict(
    view_estimates: list[dict[str, Any]],
    diag_world: float,
) -> tuple[bool, list[str]]:
    """Detect conflicting displacement directions across multiple views (conservative rejection)."""
    if len(view_estimates) < 2:
        return False, []
    reasons: list[str] = []
    min_mag = 0.008 * max(diag_world, 1e-4)
    for i in range(len(view_estimates)):
        ei = view_estimates[i]
        if ei["shift_world"] < min_mag:
            continue
        di = ei["dir_world"]
        for j in range(i + 1, len(view_estimates)):
            ej = view_estimates[j]
            if ej["shift_world"] < min_mag:
                continue
            dj = ej["dir_world"]
            dot = float(np.dot(di, dj))
            if dot < -0.25:
                reasons.append(f"conflicting_multiview_evidence:{ei['view']}_vs_{ej['view']}(dot={dot:.2f})")
    return (len(reasons) > 0), reasons


def build_silhouette_correction_plan(
    *,
    cluster: DefectCluster,
    mesh_path: str | Path,
    render_result: InspectionRenderResult | None,
    comparison: ReferenceComparisonSummary | None,
    protected_regions: list[ProtectedRegionSpec] | None = None,
    max_displacement_norm: float = 0.14,
    require_multiview: bool = True,
    known_aligned_camera: bool = False,
) -> SilhouetteCorrectionPlan:
    """Build a multi-view constrained geometric silhouette deformation plan from CV evidence."""
    dcls = cluster.defect_class
    pview = cluster.primary_view
    if render_result is None or comparison is None or not pview:
        return SilhouetteCorrectionPlan(
            safe=False, defect_class=dcls, primary_view=pview,
            decline_reasons=["missing_render_or_comparison"],
        )
    if not render_result.cameras_json_path.exists():
        return SilhouetteCorrectionPlan(
            safe=False, defect_class=dcls, primary_view=pview,
            decline_reasons=["missing_cameras_json"],
        )

    cam_data = json.loads(render_result.cameras_json_path.read_text(encoding="utf-8"))
    norm = cam_data.get("normalization", {})
    n_scale = float(norm.get("scale", 1.0))
    n_offset = np.asarray(norm.get("offset", [0.0, 0.0, 0.0]), dtype=np.float64)
    cams = cam_data.get("cameras") or {}

    if dcls in ("missing_silhouette", "silhouette_dent"):
        mode_sign = +1
    elif dcls in ("excess_silhouette", "silhouette_protrusion", "duplicated_asymmetry", "unintentional_symmetry"):
        mode_sign = -1
    else:
        return SilhouetteCorrectionPlan(
            safe=False, defect_class=dcls, primary_view=pview,
            decline_reasons=[f"defect_class_not_deform_eligible:{dcls}"],
        )

    # Check ALL available views where the cluster has a bbox OR opposite view exists
    bboxes = dict(cluster.bboxes_by_view)
    if pview not in bboxes and cluster.bbox_2d_norm is not None:
        bboxes[pview] = list(cluster.bbox_2d_norm)
    # Mirror bbox horizontally when checking opposite orthographic view so conflicts are always caught!
    opp_map = {"front": "back", "back": "front", "left": "right", "right": "left"}
    if pview in bboxes and pview in opp_map:
        ov = opp_map[pview]
        if ov not in bboxes:
            x0, y0, x1, y1 = bboxes[pview]
            bboxes[ov] = [max(0.0, 1.0 - x1), y0, min(1.0, 1.0 - x0), y1]

    view_ests: list[dict[str, Any]] = []
    for vw, bbox in bboxes.items():
        vr = next((v for v in comparison.views if v.view == vw), None)
        cam = cams.get(vw)
        if vr is None or cam is None:
            continue
        if str(cam.get("camera_type", "ORTHO")).upper() != "ORTHO":
            return SilhouetteCorrectionPlan(
                safe=False, defect_class=dcls, primary_view=pview,
                decline_reasons=["non_orthographic_camera"],
            )
        est = _extract_view_displacement_estimate(
            vr, cam, n_scale, n_offset, bbox, mode_sign, int(cam.get("resolution", render_result.resolution)),
            known_aligned_camera=known_aligned_camera,
        )
        if est is not None:
            view_ests.append(est)

    # Also detect opposite-sign conflict on the SAME region (e.g. front says EXCESS while back says MISSING!)
    opp_sign_ests: list[dict[str, Any]] = []
    for vw, bbox in bboxes.items():
        vr = next((v for v in comparison.views if v.view == vw), None)
        cam = cams.get(vw)
        if vr is None or cam is None:
            continue
        o_est = _extract_view_displacement_estimate(
            vr, cam, n_scale, n_offset, bbox, -mode_sign, int(cam.get("resolution", render_result.resolution)),
            known_aligned_camera=known_aligned_camera,
        )
        if o_est is not None and o_est["pixel_count"] >= 40:
            opp_sign_ests.append(o_est)

    verts_gltf, faces, _oc, _mats = load_combined_raw_mesh(Path(mesh_path))
    if len(verts_gltf) == 0 or len(faces) == 0:
        return SilhouetteCorrectionPlan(
            safe=False, defect_class=dcls, primary_view=pview,
            decline_reasons=["empty_candidate_mesh"],
        )
    verts_bl = gltf_to_blender(verts_gltf)
    diag_world = max(1e-5, float(np.linalg.norm(verts_bl.max(axis=0) - verts_bl.min(axis=0))))

    if not view_ests:
        return SilhouetteCorrectionPlan(
            safe=False, defect_class=dcls, primary_view=pview,
            decline_reasons=["no_measurable_silhouette_discrepancy"],
        )

    # Conflict check 1: opposing push/pull signs across SAME-AXIS opposite view pairs
    # (front<->back, left<->right) where contradictory references genuinely conflict.
    # Orthogonal views (e.g. front vs left of a vertically bent curved limb) are checked
    # by the 3D vector dot check and projection exit guard below instead of false sign blocks!
    same_sign_by_view = {e["view"]: int(e["pixel_count"]) for e in view_ests}
    same_axis_pairs = {("front", "back"), ("back", "front"), ("left", "right"), ("right", "left")}
    for e_pos in view_ests:
        for e_neg in opp_sign_ests:
            if (e_pos["view"], e_neg["view"]) in same_axis_pairs:
                ratio = float(e_neg["pixel_count"]) / float(max(1, e_pos["pixel_count"]))
                same_in_neg_view = same_sign_by_view.get(e_neg["view"], 0)
                if ratio >= 0.35 and (
                    e_neg["view"] not in same_sign_by_view
                    or float(e_neg["pixel_count"]) > 1.5 * float(same_in_neg_view)
                ):
                    return SilhouetteCorrectionPlan(
                        safe=False, defect_class=dcls, primary_view=pview,
                        corroborating_views=[e["view"] for e in view_ests],
                        conflict_detected=True,
                        decline_reasons=[
                            f"conflicting_multiview_evidence:{e_pos['view']}_vs_{e_neg['view']}_opposite_sign"
                        ],
                    )

    # Check perpendicular views in the same vertical band to detect radial / circumferential bloat
    perp_ests: list[dict[str, Any]] = []
    perp_views = ("left", "right") if pview in ("front", "back") else ("front", "back")
    if pview in bboxes:
        _bx0, by0, _bx1, by1 = bboxes[pview]
        band_bbox = [0.0, by0, 1.0, by1]
        for pv in perp_views:
            vr_p = next((v for v in comparison.views if v.view == pv), None)
            cam_p = cams.get(pv)
            if vr_p is None or cam_p is None or str(cam_p.get("camera_type", "ORTHO")).upper() != "ORTHO":
                continue
            p_est_side = _extract_view_displacement_estimate(
                vr_p, cam_p, n_scale, n_offset, band_bbox, mode_sign, int(cam_p.get("resolution", render_result.resolution)),
                known_aligned_camera=known_aligned_camera,
            )
            if (
                p_est_side is not None
                and p_est_side["pixel_count"] >= 120
                and p_est_side["shift_world"] >= 0.012 * diag_world
            ):
                perp_ests.append(p_est_side)

    # Conflict check 2: opposing 3D displacement vectors across corroborating views
    has_conflict, conf_reasons = check_multiview_displacement_conflict(view_ests, diag_world)
    if has_conflict:
        return SilhouetteCorrectionPlan(
            safe=False, defect_class=dcls, primary_view=pview,
            corroborating_views=[e["view"] for e in view_ests],
            conflict_detected=True,
            decline_reasons=conf_reasons,
        )

    # Require >=2 corroborating views unless explicitly allowed (conservative default!)
    corrob_views = [e["view"] for e in view_ests]
    if require_multiview and len(corrob_views) < 2:
        return SilhouetteCorrectionPlan(
            safe=False, defect_class=dcls, primary_view=pview,
            corroborating_views=corrob_views,
            decline_reasons=["single_view_unconstrained_depth"],
        )

    # Primary view estimate & radial/circumferential bloat detection
    p_est = next((e for e in view_ests if e["view"] == pview), view_ests[0])
    is_radial = (len(perp_ests) >= 2) or (float(p_est.get("radial_coherence", 1.0)) < 0.55)

    # Combine displacement vector & magnitude weighted by discrepancy pixel count
    tot_w = sum(float(e["pixel_count"]) for e in view_ests)
    comb_dir = sum(e["dir_world"] * float(e["pixel_count"]) for e in view_ests) / max(1.0, tot_w)
    dn = float(np.linalg.norm(comb_dir))
    if dn < 1e-6:
        if is_radial:
            comb_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            return SilhouetteCorrectionPlan(
                safe=False, defect_class=dcls, primary_view=pview,
                corroborating_views=corrob_views,
                decline_reasons=["degenerate_combined_direction"],
            )
    else:
        comb_dir = comb_dir / dn
    mean_shift_world = sum(float(e["shift_world"]) * float(e["pixel_count"]) for e in view_ests) / max(1.0, tot_w)
    shift_norm = min(float(max_displacement_norm), mean_shift_world / diag_world)
    clamped_shift_world = shift_norm * diag_world

    # Extract visible surface anchors & per-anchor local displacements from primary view
    p_vr = next(v for v in comparison.views if v.view == p_est["view"])
    anchors, local_disps, target_aabb = _extract_visible_anchor_vertices(
        verts_bl, faces, p_est, p_vr, cams[p_est["view"]], n_scale, n_offset, mode_sign,
        diag_world, comb_dir, max_displacement_world=float(max_displacement_norm) * diag_world,
    )
    if len(anchors) == 0 or target_aabb is None:
        return SilhouetteCorrectionPlan(
            safe=False, defect_class=dcls, primary_view=pview,
            corroborating_views=corrob_views,
            decline_reasons=["no_visible_surface_anchors"],
        )

    # Check if all target anchors sit inside hard-locked protected regions
    editable_anchors: list[np.ndarray] = []
    editable_disps: list[np.ndarray] = []
    prot_boxes = [p.bounds_3d_blender for p in (protected_regions or []) if len(p.bounds_3d_blender) == 2]
    for ap, dv in zip(anchors, local_disps):
        in_prot = False
        for pb in prot_boxes:
            b0 = np.minimum(np.asarray(pb[0]), np.asarray(pb[1]))
            b1 = np.maximum(np.asarray(pb[0]), np.asarray(pb[1]))
            if bool(np.all(ap >= b0 - 1e-4) and np.all(ap <= b1 + 1e-4)):
                in_prot = True
                break
        if not in_prot:
            editable_anchors.append(ap)
            editable_disps.append(dv)
    if not editable_anchors:
        return SilhouetteCorrectionPlan(
            safe=False, defect_class=dcls, primary_view=pview,
            corroborating_views=corrob_views,
            decline_reasons=["target_fully_protected"],
        )

    ed_arr = np.asarray(editable_anchors, dtype=np.float64)
    dv_arr = np.asarray(editable_disps, dtype=np.float64)
    dv_mags = np.linalg.norm(dv_arr, axis=1)
    max_local_d = max(1e-6, float(np.max(dv_mags)))

    if is_radial:
        # Radial/circumferential bloat (e.g., incorrect taper, swollen curved horn) -> normal_push_pull
        all_radial_shifts = [float(e["shift_world"]) for e in view_ests] + [float(e["shift_world"]) for e in perp_ests]
        med_shift_norm = min(float(max_displacement_norm), float(np.median(all_radial_shifts)) / diag_world)
        signed_disp_norm = round(float(mode_sign) * med_shift_norm, 5)
        t_min = ed_arr.min(axis=0)
        t_max = ed_arr.max(axis=0)
        # Span around the affected band (keep tight so base/head protected boxes stay untouched)
        falloff_norm = float(np.clip(0.08, 0.05, 0.12))
        plan_mode = "normal_push_pull"
        core_seeds = ed_arr
        target_box_bl = [
            [round(float(x), 5) for x in t_min - 0.01 * diag_world],
            [round(float(x), 5) for x in t_max + 0.01 * diag_world],
        ]
        notes = [
            f"mode=normal_push_pull(radial, perp={len(perp_ests)}, coh={p_est.get('radial_coherence', 1.0):.2f})",
            f"views={','.join(corrob_views)}",
            f"signed_shift_norm={signed_disp_norm:.4f}",
            f"falloff_norm={falloff_norm:.4f}",
        ]
        out_disp_norm = signed_disp_norm
        ctrl_pts: list[DeformationControlPoint] = []
    else:
        # Directional bulge, dent, protrusion, tail bend -> contour_pull with per-anchor local displacements
        core_mask = dv_mags >= 0.25 * max_local_d
        core_seeds = ed_arr[core_mask] if np.any(core_mask) else ed_arr
        t_min = core_seeds.min(axis=0)
        t_max = core_seeds.max(axis=0)
        span_norm = float(np.linalg.norm(t_max - t_min)) / diag_world
        min_fn = 0.08
        max_fn = 0.24 if mode_sign > 0 else 0.20
        falloff_norm = float(np.clip(max(span_norm * (1.10 if mode_sign > 0 else 0.65), shift_norm * 1.85), min_fn, max_fn))
        plan_mode = "contour_pull"
        target_box_bl = [
            [round(float(x), 5) for x in t_min - 0.005 * diag_world],
            [round(float(x), 5) for x in t_max + 0.005 * diag_world],
        ]
        # Cross-view projection sanity check: verify moving anchors outward won't exit ref_mask in perpendicular views
        moved_pts = ed_arr + dv_arr
        notes = [
            f"mode=contour_pull(coh={p_est.get('radial_coherence', 1.0):.2f})",
            f"views={','.join(corrob_views)}",
            f"shift_norm={shift_norm:.4f}",
            f"falloff_norm={falloff_norm:.4f}",
        ]
        if mode_sign > 0:
            for vw in ("front", "back", "left", "right"):
                if vw == p_est["view"] or vw not in cams:
                    continue
                vr_c = next((v for v in comparison.views if v.view == vw), None)
                if vr_c is None or not Path(vr_c.reference_path).exists():
                    continue
                ref_c = extract_foreground_mask(Path(vr_c.reference_path))
                rc_h, rc_w = ref_c.shape
                rx_m, ry_m, _ = _project_blender_to_view_px(moved_pts, cams[vw], n_scale, n_offset, vr_c, rc_h, rc_w)
                ix_m = np.clip(np.round(rx_m).astype(np.int64), 0, rc_w - 1)
                iy_m = np.clip(np.round(ry_m).astype(np.int64), 0, rc_h - 1)
                ref_dil = cv2.dilate(ref_c.astype(np.uint8) * 255, np.ones((7, 7), np.uint8)) > 127
                outside_frac = float(np.mean(~ref_dil[iy_m, ix_m]))
                if outside_frac > 0.35 and vw not in corrob_views:
                    return SilhouetteCorrectionPlan(
                        safe=False, defect_class=dcls, primary_view=pview,
                        corroborating_views=corrob_views,
                        conflict_detected=True,
                        decline_reasons=[f"conflicting_multiview_evidence:projection_exits_ref_{vw}({outside_frac:.2f})"],
                    )
        out_disp_norm = round(shift_norm, 5)
        ctrl_pts = [
            DeformationControlPoint(
                position_blender=[round(float(x), 5) for x in ap],
                displacement_blender=[round(float(x), 5) for x in dv],
                radius_norm=round(max(0.05, falloff_norm * 0.85), 4),
            )
            for ap, dv in zip(ed_arr, dv_arr)
        ]

    # Ensure tip AND all significant excess-region anchors are included in core_seeds (prevents pinching!)
    if not is_radial and mode_sign < 0 and len(ed_arr) > 0:
        peak_i = int(np.argmax(dv_mags))
        peak_pt = ed_arr[peak_i]
        keep_mask = dv_mags >= 0.12 * max_local_d
        if np.any(keep_mask):
            core_seeds = ed_arr[keep_mask]
        if not any(float(np.linalg.norm(s - peak_pt)) < 1e-5 for s in core_seeds):
            core_seeds = np.vstack([core_seeds, peak_pt[None, :]])
        t_min = core_seeds.min(axis=0)
        t_max = core_seeds.max(axis=0)
        target_box_bl = [
            [round(float(x), 5) for x in t_min - 0.008 * diag_world],
            [round(float(x), 5) for x in t_max + 0.008 * diag_world],
        ]

    # Enable guarded local adaptive subdivision on coarse high-strain meshes
    use_subdiv_std = (len(faces) < 2500) and ((max_local_d / diag_world) >= 0.05)

    mask_spec = DeformationMaskSpec(
        target_bounds_blender=target_box_bl,
        target_seed_points_blender=[[round(float(x), 5) for x in ap] for ap in core_seeds],
        falloff_radius_norm=round(falloff_norm, 4),
        falloff_profile=FalloffProfile.SMOOTHSTEP,
        protected_bounds_blender=prot_boxes,
        respect_component_boundaries=True,
        preserve_sharp_edges=True,
        preserve_material_boundaries=True,
        preserve_uv_seams=True,
        preserve_thin_features=True,
    )
    is_sym, _sym_iou = check_reference_lr_symmetry(comparison)
    return SilhouetteCorrectionPlan(
        safe=True,
        defect_class=dcls,
        primary_view=pview,
        corroborating_views=corrob_views,
        mode=plan_mode,
        mask_spec=mask_spec,
        control_points=ctrl_pts,
        direction_blender=[round(float(x), 5) for x in comb_dir],
        displacement_scale_norm=out_disp_norm,
        target_bounds_blender=mask_spec.target_bounds_blender,
        symmetry_paired=is_sym,
        adaptive_subdivide=use_subdiv_std,
        notes=notes,
    )


def _find_matching_1d_run(
    row_mask: np.ndarray,
    u_min: float,
    u_max: float,
    u_pad: float = 18.0,
) -> tuple[float, float] | None:
    """Isolate the single contiguous foreground run overlapping [u_min - u_pad, u_max + u_pad]."""
    nz = np.flatnonzero(row_mask)
    if len(nz) == 0:
        return None
    splits = np.flatnonzero(np.diff(nz) > 2) + 1
    runs = np.split(nz, splits)
    best: tuple[float, float] | None = None
    best_ov = -1.0
    for run in runs:
        r0, r1 = float(run[0]), float(run[-1])
        ov = min(r1, u_max + u_pad) - max(r0, u_min - u_pad)
        if ov > best_ov:
            best_ov = ov
            best = (r0, r1)
    if best is None or best_ov < -2.0:
        return None
    return best


def build_tube_slice_correction_plan(
    *,
    clusters: list[DefectCluster],
    mesh_path: str | Path,
    render_result: InspectionRenderResult | None,
    comparison: ReferenceComparisonSummary | None,
    protected_regions: list[ProtectedRegionSpec] | None = None,
    known_aligned_camera: bool = False,
    n_slices: int = 12,
) -> SilhouetteCorrectionPlan | None:
    """Build a multi-flank transverse scaling + centerline shift plan for tubular/curved/tapered limbs."""
    if render_result is None or comparison is None or not clusters:
        return None
    if not render_result.cameras_json_path.exists():
        return None

    per_obj = load_per_object_raw_meshes(Path(mesh_path))
    if not per_obj:
        return None

    cam_data = json.loads(render_result.cameras_json_path.read_text(encoding="utf-8"))
    norm = cam_data.get("normalization", {})
    n_scale = float(norm.get("scale", 1.0))
    n_offset = np.asarray(norm.get("offset", [0.0, 0.0, 0.0]), dtype=np.float64)
    cams = cam_data.get("cameras") or {}
    ren_res = int(render_result.resolution)

    prot_boxes = [
        (np.minimum(np.asarray(p.bounds_3d_blender[0]), np.asarray(p.bounds_3d_blender[1])),
         np.maximum(np.asarray(p.bounds_3d_blender[0]), np.asarray(p.bounds_3d_blender[1])))
        for p in (protected_regions or [])
        if len(p.bounds_3d_blender) == 2
    ]

    all_v_bl = np.vstack([gltf_to_blender(v) for _nm, v, _f in per_obj if len(v) > 0])
    diag_world = max(1e-5, float(np.linalg.norm(all_v_bl.max(axis=0) - all_v_bl.min(axis=0))))

    masks_by_v: dict[str, tuple[np.ndarray, np.ndarray, float, float, float]] = {}
    for vr in comparison.views:
        if vr.view not in ("front", "back", "left", "right") or vr.view not in cams:
            continue
        if str(cams[vr.view].get("camera_type", "ORTHO")).upper() != "ORTHO":
            continue
        rm = _resolve_aligned_masks(vr, known_aligned_camera=known_aligned_camera)
        if rm is not None:
            masks_by_v[vr.view] = rm
    if "front" not in masks_by_v and "left" not in masks_by_v:
        return None

    best_obj: tuple[str, np.ndarray, int, float] | None = None
    for obj_nm, v_g, f in per_obj:
        if len(v_g) < 12 or len(f) < 12:
            continue
        v_bl = gltf_to_blender(v_g)
        in_p_cnt = 0
        for p0, p1 in prot_boxes:
            in_p_cnt += int(np.sum(np.all((v_bl >= p0 - 1e-3) & (v_bl <= p1 + 1e-3), axis=1)))
        if in_p_cnt >= int(len(v_bl) * 0.85):
            continue
        diff_hits = 0
        for vw in ("front", "left"):
            if vw not in masks_by_v:
                continue
            ref_m, aligned, rsc, rtx, rty = masks_by_v[vw]
            rh, rw = ref_m.shape
            diff_m = ref_m ^ aligned
            if not np.any(diff_m):
                continue
            hom = np.hstack((v_bl * n_scale + n_offset, np.ones((len(v_bl), 1), dtype=np.float64)))
            cam = cams[vw]
            cp = (np.asarray(cam["projection_matrix"]) @ (np.asarray(cam["view_matrix"]) @ hom.T)).T
            ww = np.where(np.abs(cp[:, 3]) > 1e-8, cp[:, 3], 1.0)
            ur = (cp[:, 0] / ww + 1.0) * 0.5
            vr_y = (1.0 - cp[:, 1] / ww) * 0.5
            px = np.clip(np.round(ur * ren_res * rsc + rtx).astype(np.int64), 0, rw - 1)
            py = np.clip(np.round(vr_y * ren_res * rsc + rty).astype(np.int64), 0, rh - 1)
            dil = cv2.dilate(diff_m.astype(np.uint8) * 255, np.ones((9, 9), np.uint8)) > 127
            diff_hits += int(np.sum(dil[py, px]))
        if diff_hits > 0:
            dims = v_bl.max(axis=0) - v_bl.min(axis=0)
            sd = np.sort(dims)
            elong = float(sd[2] / max(1e-4, sd[1]))
            score = float(diff_hits) * (1.2 if elong >= 1.35 else 1.0)
            if best_obj is None or score > best_obj[3]:
                best_obj = (obj_nm, v_bl, len(f), score)

    if best_obj is None:
        return None
    obj_nm, v_bl, obj_face_cnt, _sc = best_obj

    editable_mask = np.ones(len(v_bl), dtype=bool)
    for p0, p1 in prot_boxes:
        editable_mask &= ~np.all((v_bl >= p0 - 1e-4) & (v_bl <= p1 + 1e-4), axis=1)
    v_ed = v_bl[editable_mask]
    if len(v_ed) < 12:
        return None

    dims_obj = v_bl.max(axis=0) - v_bl.min(axis=0)
    sd = np.sort(dims_obj)
    elong = float(sd[2] / max(1e-4, sd[1]))
    front_multi_flank = len(clusters) >= 2 and (
        any(c.defect_class == "excess_silhouette" for c in clusters)
        and (
            any(c.defect_class == "missing_silhouette" for c in clusters)
            or sum(1 for c in clusters if c.defect_class == "excess_silhouette") >= 2
        )
    )
    if elong < 1.35 and not front_multi_flank:
        return None

    ctr_all = v_bl.mean(axis=0)
    _u_m, _s_m, vt_m = np.linalg.svd(v_bl - ctr_all, full_matrices=False)
    axis = vt_m[0]
    dom_i = int(np.argmax(np.abs(axis)))
    if axis[dom_i] < 0:
        axis = -axis
    axis = axis / max(1e-8, float(np.linalg.norm(axis)))

    if abs(float(axis[1])) < 0.85:
        t1 = np.cross(np.array([0.0, 1.0, 0.0]), axis)
    else:
        t1 = np.cross(np.array([1.0, 0.0, 0.0]), axis)
    t1 = t1 / max(1e-8, float(np.linalg.norm(t1)))
    t2 = np.cross(axis, t1)
    t2 = t2 / max(1e-8, float(np.linalg.norm(t2)))

    u_all = (v_bl - ctr_all) @ axis
    u_ed = (v_ed - ctr_all) @ axis
    u_min = float(np.percentile(u_ed, 2))
    u_max = float(np.percentile(u_ed, 98))
    if (u_max - u_min) < 0.08 * diag_world:
        return None

    # Axial protrusion guard: skip objects whose silhouette discrepancy sits primarily beyond
    # the longitudinal tip (requires axial pull via contour_pull, NOT transverse diameter scaling!).
    if "front" in masks_by_v and "front" in cams:
        ref_f, al_f, rsc_f, rtx_f, rty_f = masks_by_v["front"]
        diff_f = ref_f ^ al_f
        ys_d, xs_d = np.nonzero(diff_f)
        if len(xs_d) >= 30:
            cam_f = cams["front"]
            mw_f = np.asarray(cam_f["matrix_world"], dtype=np.float64)
            ax_fx = float(np.dot(axis, mw_f[:3, 0]))
            ax_fy = -float(np.dot(axis, mw_f[:3, 1]))
            an_f = float(np.hypot(ax_fx, ax_fy))
            if an_f > 0.3:
                ax_fx /= an_f
                ax_fy /= an_f
                rh_f, rw_f = ref_f.shape
                hom_c = np.array([[ctr_all[0] * n_scale + n_offset[0], ctr_all[1] * n_scale + n_offset[1], ctr_all[2] * n_scale + n_offset[2], 1.0]])
                cp_c = (np.asarray(cam_f["projection_matrix"]) @ (np.asarray(cam_f["view_matrix"]) @ hom_c.T)).T[0]
                wc = cp_c[3] if abs(cp_c[3]) > 1e-8 else 1.0
                ocx = ((cp_c[0] / wc + 1.0) * 0.5) * ren_res * rsc_f + rtx_f
                ocy = ((1.0 - cp_c[1] / wc) * 0.5) * ren_res * rsc_f + rty_f
                dx_d = xs_d.astype(np.float64) - ocx
                dy_d = ys_d.astype(np.float64) - ocy
                along = np.abs(dx_d * ax_fx + dy_d * ax_fy)
                perp = np.abs(-dx_d * ax_fy + dy_d * ax_fx)
                # If discrepancy extends predominantly along the longitudinal axis AND away from mid-length flanks
                if float(np.mean(along)) > 1.8 * max(1.0, float(np.mean(perp))) and float(np.percentile(along, 75)) > 0.08 * max(rh_f, rw_f):
                    # Check if there is a multi-object body nearby (attached axial boss/pod)
                    if len(per_obj) >= 2 and elong < 1.85:
                        return None

    slice_edges = np.linspace(u_min, u_max, n_slices + 1)
    half_th = 0.5 * (u_max - u_min) / float(n_slices)
    slices_out: list[TubeSliceTarget] = []
    any_meaningful = False

    def _measure_view_slice(vw: str, slice_pts: np.ndarray) -> tuple[float, float, np.ndarray] | None:
        if vw not in masks_by_v or len(slice_pts) < 3:
            return None
        ref_m, aligned, rsc, rtx, rty = masks_by_v[vw]
        rh, rw = ref_m.shape
        cam = cams[vw]
        hom = np.hstack((slice_pts * n_scale + n_offset, np.ones((len(slice_pts), 1), dtype=np.float64)))
        cp = (np.asarray(cam["projection_matrix"]) @ (np.asarray(cam["view_matrix"]) @ hom.T)).T
        ww = np.where(np.abs(cp[:, 3]) > 1e-8, cp[:, 3], 1.0)
        ur = (cp[:, 0] / ww + 1.0) * 0.5
        vr_y = (1.0 - cp[:, 1] / ww) * 0.5
        px = ur * ren_res * rsc + rtx
        py = vr_y * ren_res * rsc + rty
        cam_mw = np.asarray(cam["matrix_world"], dtype=np.float64)
        cam_r = cam_mw[:3, 0]
        cam_u = cam_mw[:3, 1]
        ax_sx = float(np.dot(axis, cam_r))
        ax_sy = -float(np.dot(axis, cam_u))
        use_row = abs(ax_sy) >= abs(ax_sx)

        if use_row:
            mid_idx = int(np.clip(round(float(np.median(py))), 0, rh - 1))
            u0, u1 = float(px.min()), float(px.max())
            ren_run = _find_matching_1d_run(aligned[mid_idx, :], u0, u1)
            ref_run = _find_matching_1d_run(ref_m[mid_idx, :], u0, u1)
        else:
            mid_idx = int(np.clip(round(float(np.median(px))), 0, rw - 1))
            u0, u1 = float(py.min()), float(py.max())
            ren_run = _find_matching_1d_run(aligned[:, mid_idx], u0, u1)
            ref_run = _find_matching_1d_run(ref_m[:, mid_idx], u0, u1)

        if ren_run is None or ref_run is None:
            return None
        w_ren = max(2.0, ren_run[1] - ren_run[0])
        w_ref = max(2.0, ref_run[1] - ref_run[0])
        c_ren = 0.5 * (ren_run[0] + ren_run[1])
        c_ref = 0.5 * (ref_run[0] + ref_run[1])
        scale_r = float(np.clip(w_ref / w_ren, 0.35, 2.2))
        ortho_sc = float(cam.get("ortho_scale", 1.28))
        w_per_px = ortho_sc / max(1e-5, ren_res * max(0.05, rsc) * n_scale)
        shift_px = c_ref - c_ren
        tr_world = cam_r if use_row else (-cam_u)
        return scale_r, shift_px * w_per_px, tr_world

    corrob_used: set[str] = set()
    for si in range(n_slices):
        u0, u1 = float(slice_edges[si]), float(slice_edges[si + 1])
        u_mid = 0.5 * (u0 + u1)
        in_sl = (u_all >= u0 - half_th * 0.25) & (u_all <= u1 + half_th * 0.25)
        pts_sl = v_bl[in_sl]
        if len(pts_sl) < 3:
            continue
        ctr_sl = pts_sl.mean(axis=0)
        s1_vals: list[float] = []
        s2_vals: list[float] = []
        shift_vec = np.zeros(3, dtype=np.float64)

        for vw in ("front", "back", "left", "right"):
            mres = _measure_view_slice(vw, pts_sl)
            if mres is None:
                continue
            sc_v, sh_w, tr_w = mres
            corrob_used.add(vw)
            if abs(float(np.dot(tr_w, t1))) >= abs(float(np.dot(tr_w, t2))):
                s1_vals.append(sc_v)
            else:
                s2_vals.append(sc_v)
            if vw in ("front", "left"):
                shift_vec += tr_w * float(np.clip(sh_w, -0.14 * diag_world, 0.14 * diag_world))

        if not s1_vals and not s2_vals:
            continue
        sc1 = float(np.median(s1_vals)) if s1_vals else 1.0
        sc2 = float(np.median(s2_vals)) if s2_vals else 1.0
        # Opposite-view consistency check: reject slice if front/back or left/right shifts contradict
        shifts_by_v: dict[str, np.ndarray] = {}
        for vw in ("front", "back", "left", "right"):
            mres_c = _measure_view_slice(vw, pts_sl)
            if mres_c is None:
                continue
            _sc_c, sh_c, tr_c = mres_c
            sv_c = tr_c * float(np.clip(sh_c, -0.14 * diag_world, 0.14 * diag_world))
            if float(np.linalg.norm(sv_c)) >= 0.015 * diag_world:
                shifts_by_v[vw] = sv_c / float(np.linalg.norm(sv_c))
        for va, vb in (("front", "back"), ("left", "right")):
            if va in shifts_by_v and vb in shifts_by_v:
                if float(np.dot(shifts_by_v[va], shifts_by_v[vb])) < -0.25:
                    return None
        if abs(sc1 - 1.0) >= 0.04 or abs(sc2 - 1.0) >= 0.04 or float(np.linalg.norm(shift_vec)) >= 0.008 * diag_world:
            any_meaningful = True
        slices_out.append(
            TubeSliceTarget(
                center_blender=[round(float(x), 5) for x in ctr_sl],
                axis_blender=[round(float(x), 5) for x in axis],
                trans1_blender=[round(float(x), 5) for x in t1],
                trans2_blender=[round(float(x), 5) for x in t2],
                shift_blender=[round(float(x), 5) for x in shift_vec],
                scale1=round(sc1, 4),
                scale2=round(sc2, 4),
                u_coord=round(u_mid, 5),
                half_thickness=round(half_th, 5),
            )
        )

    if not any_meaningful or len(slices_out) < 3:
        return None

    t_min = v_ed.min(axis=0) - 0.01 * diag_world
    t_max = v_ed.max(axis=0) + 0.01 * diag_world
    target_box_bl = [[round(float(x), 5) for x in t_min], [round(float(x), 5) for x in t_max]]
    pick_s = np.linspace(0, len(v_ed) - 1, min(16, len(v_ed)), dtype=int)
    seeds_bl = [[round(float(x), 5) for x in pt] for pt in v_ed[pick_s]]
    is_sym, _sym_iou = check_reference_lr_symmetry(comparison)
    use_subdiv = (
        obj_face_cnt < 2500
        and any(abs(sl.scale1 - 1.0) > 0.25 or abs(sl.scale2 - 1.0) > 0.25 for sl in slices_out)
    )

    mask_spec = DeformationMaskSpec(
        target_bounds_blender=target_box_bl,
        target_seed_points_blender=seeds_bl,
        falloff_radius_norm=0.22,
        falloff_profile=FalloffProfile.SMOOTHSTEP,
        protected_bounds_blender=[p.bounds_3d_blender for p in (protected_regions or []) if len(p.bounds_3d_blender) == 2],
        respect_component_boundaries=True,
        preserve_sharp_edges=True,
        preserve_material_boundaries=True,
        preserve_uv_seams=True,
        preserve_thin_features=True,
    )
    return SilhouetteCorrectionPlan(
        safe=True,
        defect_class=clusters[0].defect_class,
        primary_view=clusters[0].primary_view or "front",
        corroborating_views=sorted(corrob_used),
        mode="tube_slice_correct",
        mask_spec=mask_spec,
        slice_targets=slices_out,
        displacement_scale_norm=1.0,
        target_bounds_blender=target_box_bl,
        symmetry_paired=is_sym,
        adaptive_subdivide=use_subdiv,
        notes=[
            f"mode=tube_slice_correct(obj={obj_nm}, elong={elong:.2f}, slices={len(slices_out)}, subdiv={use_subdiv})",
            f"views={','.join(sorted(corrob_used))}",
        ],
    )
