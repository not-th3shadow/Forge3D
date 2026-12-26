"""Depth-aware 2D-to-3D region localization preventing hidden back-side surface selection."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import cv2
import numpy as np

from forge3d.core.models import AssetCategory
from forge3d.inspection.geometry import load_combined_raw_mesh
from forge3d.inspection.schemas import AssetRegion

logger = logging.getLogger(__name__)


def gltf_to_blender(pts_gltf: np.ndarray) -> np.ndarray:
    """Convert glTF Y-up coordinates (gx, gy, gz) -> Blender Z-up (gx, -gz, gy)."""
    out = np.empty_like(pts_gltf, dtype=np.float64)
    out[..., 0] = pts_gltf[..., 0]
    out[..., 1] = -pts_gltf[..., 2]
    out[..., 2] = pts_gltf[..., 1]
    return out


def blender_to_gltf(pts_bl: np.ndarray) -> np.ndarray:
    """Convert Blender Z-up coordinates (bx, by, bz) -> glTF Y-up (bx, bz, -by)."""
    out = np.empty_like(pts_bl, dtype=np.float64)
    out[..., 0] = pts_bl[..., 0]
    out[..., 1] = pts_bl[..., 2]
    out[..., 2] = -pts_bl[..., 1]
    return out


def project_bbox_to_3d_surface(
    mesh_path: str | Path,
    cameras_json_path: str | Path,
    view_name: str,
    bbox_2d_norm: list[float],
    depth_png_path: str | Path | None = None,
    depth_tolerance: float = 0.045,
    max_indices: int = 4000,
    preloaded_mesh: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[list[int], list[int], list[list[float]] | None, list[list[float]] | None, float]:
    """Project a normalized 2D bbox [x0,y0,x1,y1] onto VISIBLE front-facing 3D surface faces only.

    Uses saved Blender camera view/projection matrices AND the linear 16-bit depth map so
    opposite-side occluded geometry is never selected.

    Returns:
        (face_indices, vertex_indices, bounds_3d_gltf, bounds_3d_blender, confidence)
    """
    cam_data = json.loads(Path(cameras_json_path).read_text(encoding="utf-8"))
    if view_name not in cam_data.get("cameras", {}):
        return [], [], None, None, 0.0

    cam = cam_data["cameras"][view_name]
    norm = cam_data["normalization"]
    n_scale = float(norm["scale"])
    n_offset = np.asarray(norm["offset"], dtype=np.float64)

    view_mat = np.asarray(cam["view_matrix"], dtype=np.float64)
    proj_mat = np.asarray(cam["projection_matrix"], dtype=np.float64)
    depth_near = float(cam["depth_near"])
    depth_far = float(cam["depth_far"])

    if preloaded_mesh is not None:
        verts_gltf, faces = preloaded_mesh
    else:
        verts_gltf, faces, _oc, _mats = load_combined_raw_mesh(Path(mesh_path))
    if len(verts_gltf) == 0 or len(faces) == 0:
        return [], [], None, None, 0.0

    # Transform mesh vertices from glTF Y-up -> Blender Z-up -> normalized inspection space
    verts_bl = gltf_to_blender(verts_gltf)
    verts_norm = verts_bl * n_scale + n_offset

    v0 = verts_norm[faces[:, 0]]
    v1 = verts_norm[faces[:, 1]]
    v2 = verts_norm[faces[:, 2]]
    centroids_norm = (v0 + v1 + v2) / 3.0
    fn = np.cross(v1 - v0, v2 - v0)
    fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
    fn_unit = np.where(fn_len > 1e-12, fn / np.maximum(fn_len, 1e-12), 0.0)

    # Transform centroids & normals to camera space (Blender camera looks along local -Z)
    ones = np.ones((len(centroids_norm), 1), dtype=np.float64)
    c_hom = np.hstack((centroids_norm, ones))
    c_cam = (view_mat @ c_hom.T).T  # (F, 4)
    n_cam = (view_mat[:3, :3] @ fn_unit.T).T

    # Positive distance in front of camera
    z_view = -c_cam[:, 2]
    facing_cam = n_cam[:, 2] > 0.05  # visible front-facing triangles only

    # Project to NDC [-1, 1] then normalized image space [0, 1] (top-left origin)
    clip = (proj_mat @ c_cam.T).T
    w = np.where(np.abs(clip[:, 3]) > 1e-8, clip[:, 3], 1.0)
    ndc_x = clip[:, 0] / w
    ndc_y = clip[:, 1] / w
    u = (ndc_x + 1.0) * 0.5
    v = (1.0 - ndc_y) * 0.5  # flip Y: NDC +1 is top of image (v=0)

    x0, y0, x1, y1 = [float(val) for val in bbox_2d_norm]
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    in_box = (u >= x0) & (u <= x1) & (v >= y0) & (v <= y1) & (z_view > 0.0) & facing_cam

    # Apply depth-buffer occlusion test when depth map is available
    depth_used = False
    if depth_png_path and Path(depth_png_path).exists():
        d_img = cv2.imread(str(depth_png_path), cv2.IMREAD_UNCHANGED)
        if d_img is not None and d_img.ndim == 2:
            dh, dw = d_img.shape
            cand_idx = np.flatnonzero(in_box)
            if len(cand_idx) > 0:
                px = np.clip((u[cand_idx] * (dw - 1)).astype(np.int64), 0, dw - 1)
                py = np.clip((v[cand_idx] * (dh - 1)).astype(np.int64), 0, dh - 1)
                d_raw = d_img[py, px].astype(np.float64)
                max_val = 65535.0 if d_img.dtype == np.uint16 else 255.0
                # Background pixels are 0 (or empty)
                valid_d = d_raw > 0.5
                # Linearly invert shader mapping: 1.0 -> depth_near, 0.0 -> depth_far
                z_buf = depth_near + (1.0 - (d_raw / max_val)) * (depth_far - depth_near)
                visible = valid_d & (np.abs(z_view[cand_idx] - z_buf) <= depth_tolerance)
                selected_faces = cand_idx[visible]
                depth_used = True
            else:
                selected_faces = np.zeros(0, dtype=np.int64)
        else:
            selected_faces = np.flatnonzero(in_box)
    else:
        selected_faces = np.flatnonzero(in_box)

    if len(selected_faces) == 0:
        return [], [], None, None, 0.0

    sel_verts_idx = np.unique(faces[selected_faces])
    sel_v_gltf = verts_gltf[sel_verts_idx]
    sel_v_bl = verts_bl[sel_verts_idx]

    g_min = [round(float(x), 5) for x in sel_v_gltf.min(axis=0)]
    g_max = [round(float(x), 5) for x in sel_v_gltf.max(axis=0)]
    b_min = [round(float(x), 5) for x in sel_v_bl.min(axis=0)]
    b_max = [round(float(x), 5) for x in sel_v_bl.max(axis=0)]

    conf = 0.88 if depth_used else 0.62
    return (
        selected_faces[:max_indices].tolist(),
        sel_verts_idx[:max_indices].tolist(),
        [g_min, g_max],
        [b_min, b_max],
        conf,
    )


def build_default_geometric_regions(
    mesh_path: str | Path,
    category: AssetCategory,
    mesh_version_id: str = "",
) -> list[AssetRegion]:
    """Build deterministic geometric band regions as fallback when VLM localization is unavailable."""
    verts_gltf, faces, _oc, _mats = load_combined_raw_mesh(Path(mesh_path))
    if len(verts_gltf) == 0:
        return []
    bmin = verts_gltf.min(axis=0)
    bmax = verts_gltf.max(axis=0)
    h = max(float(bmax[1] - bmin[1]), 1e-4)
    w = max(float(bmax[0] - bmin[0]), 1e-4)
    cx = float(0.5 * (bmin[0] + bmax[0]))

    def _band(label: str, y0: float, y1: float, x0: float = 0.0, x1: float = 1.0, recon: bool = False, why: str = "") -> AssetRegion:
        gmin = [round(float(bmin[0] + w * x0), 5), round(float(bmin[1] + h * y0), 5), round(float(bmin[2]), 5)]
        gmax = [round(float(bmin[0] + w * x1), 5), round(float(bmin[1] + h * y1), 5), round(float(bmax[2]), 5)]
        bl_pts = gltf_to_blender(np.array([gmin, gmax], dtype=np.float64))
        bl_min = [round(float(x), 5) for x in bl_pts.min(axis=0)]
        bl_max = [round(float(x), 5) for x in bl_pts.max(axis=0)]
        return AssetRegion(
            label=label,
            detection_method="geometric_band",
            source_views=["front"],
            bounds_3d_gltf=[gmin, gmax],
            bounds_3d_blender=[bl_min, bl_max],
            localization_confidence=0.55,
            mesh_version_id=mesh_version_id,
            suitable_for_regional_reconstruction=recon,
            reconstruction_rationale=why,
        )

    if category == AssetCategory.CHARACTER:
        return [
            _band("Head & Face", 0.80, 1.00, 0.25, 0.75, recon=True, why="High-detail focal region ideal for dedicated Phase 4.5 reconstruction."),
            _band("Torso & Chest", 0.48, 0.82, 0.22, 0.78),
            _band("Left Hand / Arm", 0.36, 0.62, 0.62, 1.00, recon=True, why="Fingers frequently benefit from independent high-res generation."),
            _band("Right Hand / Arm", 0.36, 0.62, 0.00, 0.38, recon=True, why="Fingers frequently benefit from independent high-res generation."),
            _band("Belt & Accessories", 0.40, 0.56, 0.20, 0.80),
            _band("Feet & Boots", 0.00, 0.18, 0.15, 0.85),
        ]
    if category == AssetCategory.ORGANIC:
        return [
            _band("Head & Face", 0.65, 1.00, 0.15, 0.85, recon=True, why="Facial anatomy & horns benefit from dedicated close-up inspection/reconstruction."),
            _band("Body & Torso", 0.30, 0.75, 0.15, 0.85),
            _band("Limbs & Claws", 0.00, 0.38, 0.00, 1.00),
        ]
    # PROP / PRECISION
    return [
        _band("Upper Section", 0.60, 1.00, 0.0, 1.0),
        _band("Middle Body", 0.25, 0.68, 0.0, 1.0),
        _band("Base / Lower Section", 0.00, 0.30, 0.0, 1.0),
        _band("Left Side (+X)", 0.0, 1.0, 0.55 if cx >= bmin[0] else 0.5, 1.0),
        _band("Right Side (-X)", 0.0, 1.0, 0.0, 0.45),
    ]
