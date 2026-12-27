"""Reference-to-model visual silhouette comparison engine (no RGB-vs-clay distortion, no ref warping)."""

from __future__ import annotations

from functools import lru_cache
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from forge3d.inspection.schemas import (
    AsymmetryComparisonResult,
    DiscrepancyRegion,
    FindingSeverity,
    FindingSourceType,
    InspectionFinding,
    ReferenceComparisonSummary,
    RegistrationTransform,
    ViewComparisonResult,
)

logger = logging.getLogger(__name__)

# Canonical RGBA color semantics shared across ALL overlays, visual proofs, and proposal cards.
# Red = MISSING geometry (present in reference, absent in model -> push/fill outward)
# Blue = EXCESS geometry (present in model, absent in reference -> pull/carve inward)
OVERLAY_OVERLAP_RGBA: tuple[int, int, int, int] = (175, 182, 190, 210)
OVERLAY_MISSING_RGBA: tuple[int, int, int, int] = (235, 64, 52, 235)
OVERLAY_EXCESS_RGBA: tuple[int, int, int, int] = (52, 132, 235, 235)
OVERLAY_LEGEND_TEXT: str = "Ref Diff (Red=Missing, Blue=Excess)"


def map_ref_bbox_to_render_bbox(
    bbox_ref_norm: list[float],
    reg: RegistrationTransform,
    ref_shape: tuple[int, int],
    ren_shape: tuple[int, int],
) -> list[float]:
    """Map a normalized [x0, y0, x1, y1] ROI from reference-image space into raw clay render space."""
    if len(bbox_ref_norm) != 4:
        return [0.0, 0.0, 1.0, 1.0]
    rh, rw = max(1, int(ref_shape[0])), max(1, int(ref_shape[1]))
    mh, mw = max(1, int(ren_shape[0])), max(1, int(ren_shape[1]))
    sc = float(reg.scale) if abs(float(reg.scale)) > 1e-6 else 1.0
    tx, ty = float(reg.tx), float(reg.ty)
    x0 = (float(bbox_ref_norm[0]) * rw - tx) / (sc * mw)
    y0 = (float(bbox_ref_norm[1]) * rh - ty) / (sc * mh)
    x1 = (float(bbox_ref_norm[2]) * rw - tx) / (sc * mw)
    y1 = (float(bbox_ref_norm[3]) * rh - ty) / (sc * mh)
    lx0, lx1 = min(x0, x1), max(x0, x1)
    ly0, ly1 = min(y0, y1), max(y0, y1)
    return [
        round(max(0.0, min(1.0, lx0)), 4),
        round(max(0.0, min(1.0, ly0)), 4),
        round(max(0.0, min(1.0, lx1)), 4),
        round(max(0.0, min(1.0, ly1)), 4),
    ]


@lru_cache(maxsize=256)
def _extract_foreground_mask_cached(path_str: str, mtime_ns: int, size_bytes: int) -> np.ndarray:
    """Cached pure foreground mask extraction keyed by (path, mtime_ns, size_bytes)."""
    _ = (mtime_ns, size_bytes)
    p = Path(path_str)
    img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {p}")

    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[:, :, 3]
        if int(np.min(alpha)) < 245 and int(np.max(alpha)) > 15:
            mask = (alpha > 20).astype(np.uint8)
            out = _clean_mask(mask)
            out.flags.writeable = False
            return out

    if img.ndim == 2:
        bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        bgr = img[:, :, :3]

    # Sample border pixels as background reference color
    h, w = bgr.shape[:2]
    border = max(4, min(h, w) // 24)
    samples = np.concatenate(
        [
            bgr[:border, :].reshape(-1, 3),
            bgr[-border:, :].reshape(-1, 3),
            bgr[:, :border].reshape(-1, 3),
            bgr[:, -border:].reshape(-1, 3),
        ],
        axis=0,
    ).astype(np.float32)
    bg_med = np.median(samples, axis=0)
    diff = np.linalg.norm(bgr.astype(np.float32) - bg_med[None, None, :], axis=2)
    # Adaptive threshold based on border variance
    border_dist = np.linalg.norm(samples - bg_med[None, :], axis=1)
    thresh = max(18.0, float(np.percentile(border_dist, 98)) * 2.1)
    mask = (diff > thresh).astype(np.uint8)
    if mask.sum() < (h * w * 0.01) or mask.sum() > (h * w * 0.98):
        # Fallback to Otsu threshold on grayscale luminance difference
        gray_d = np.clip(diff, 0, 255).astype(np.uint8)
        _, mask = cv2.threshold(gray_d, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    out = _clean_mask(mask)
    out.flags.writeable = False
    return out


def extract_foreground_mask(image_path: str | Path) -> np.ndarray:
    """Extract clean boolean foreground mask from a reference or rendered image without modifying source."""
    p = Path(image_path).resolve()
    st = p.stat()
    return _extract_foreground_mask_cached(str(p), int(st.st_mtime_ns), int(st.st_size)).copy()


def _clean_mask(mask: np.ndarray) -> np.ndarray:
    m = (mask > 0).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    return m > 127


def _mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _transform_mask_isotropic(mask: np.ndarray, scale: float, tx: float, ty: float, out_h: int, out_w: int) -> np.ndarray:
    """Apply uniform isotropic scale + translation ONLY (never stretches aspect ratio)."""
    M = np.array([[scale, 0.0, tx], [0.0, scale, ty]], dtype=np.float32)
    warped = cv2.warpAffine(
        mask.astype(np.uint8) * 255,
        M,
        (out_w, out_h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return warped > 127


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.sum(a & b))
    union = int(np.sum(a | b))
    return float(inter) / float(union) if union > 0 else 0.0


def _align_render_to_reference(
    ref_mask: np.ndarray,
    ren_mask: np.ndarray,
    *,
    known_aligned_camera: bool = False,
) -> tuple[np.ndarray, RegistrationTransform]:
    """Align rendered silhouette mask isotropically onto reference canvas without warping reference.

    NOTE: Even for known orthographic cameras, reference and candidate scenes may have
    slightly different bounding-box auto-normalization scales when a protrusion or bulge
    changes the asset's AABB — so we ALWAYS run uniform isotropic scale+translation search.
    """
    _ = known_aligned_camera
    rh, rw = ref_mask.shape
    rb = _mask_bbox(ref_mask)
    mb = _mask_bbox(ren_mask)
    if rb is None or mb is None:
        return np.zeros_like(ref_mask, dtype=bool), RegistrationTransform(
            scale=1.0, tx=0.0, ty=0.0, confidence=0.0, low_confidence=True
        )

    rx0, ry0, rx1, ry1 = rb
    mx0, my0, mx1, my1 = mb
    ref_w, ref_h = max(1, rx1 - rx0), max(1, ry1 - ry0)
    ren_w, ren_h = max(1, mx1 - mx0), max(1, my1 - my0)
    ref_cx, ref_cy = (rx0 + rx1) * 0.5, (ry0 + ry1) * 0.5
    ren_cx, ren_cy = (mx0 + mx1) * 0.5, (my0 + my1) * 0.5

    # Multi-start isotropic scale seeds so missing/extra protrusions along ONE axis
    # never drag the main body into scale drift (strictly uniform scale + translation, zero warping).
    ref_area = max(1, int(np.sum(ref_mask)))
    ren_area = max(1, int(np.sum(ren_mask)))
    s_h = ref_h / ren_h
    s_w = ref_w / ren_w
    s_area = float(np.sqrt(ref_area / ren_area))
    s_mid = 0.5 * (s_h + s_w)

    # Evaluate on a downsampled canvas using the SAME pixel scale factor for both ref and render
    work_scale = min(1.0, 160.0 / max(rh, rw))
    wh, ww = max(32, int(round(rh * work_scale))), max(32, int(round(rw * work_scale)))
    rsh, rsw = max(16, int(round(ren_mask.shape[0] * work_scale))), max(16, int(round(ren_mask.shape[1] * work_scale)))
    ref_sm = cv2.resize(ref_mask.astype(np.uint8) * 255, (ww, wh), interpolation=cv2.INTER_NEAREST) > 127
    ren_sm = cv2.resize(ren_mask.astype(np.uint8) * 255, (rsw, rsh), interpolation=cv2.INTER_NEAREST) > 127

    seeds = [s_h, s_w, s_area, s_mid]
    s_lo = max(0.05, min(seeds) * 0.90)
    s_hi = min(20.0, max(seeds) * 1.08)
    raw_scales = sorted(set([round(float(x), 4) for x in list(np.linspace(s_lo, s_hi, 6)) + seeds]))
    # Keep at most 9 well-spaced scales including exact s_h, s_w, s_area
    if len(raw_scales) > 9:
        exact = sorted(set(round(float(x), 4) for x in (s_h, s_w, s_area)))
        extras = [s for s in raw_scales if s not in exact]
        keep_n = max(0, 9 - len(exact))
        step = max(1, len(extras) // max(1, keep_n)) if keep_n > 0 else 1
        raw_scales = sorted(exact + extras[::step][:keep_n])

    shift_range = max(8.0, max(ref_w, ref_h) * 0.18) * work_scale
    coarse_hits: list[tuple[float, float, float, float]] = []
    for sc in raw_scales:
        base_tx = (ref_cx - sc * ren_cx) * work_scale
        base_ty = (ref_cy - sc * ren_cy) * work_scale
        for dtx in np.linspace(-shift_range, shift_range, 9):
            for dty in np.linspace(-shift_range, shift_range, 9):
                w_m = _transform_mask_isotropic(ren_sm, float(sc), float(base_tx + dtx), float(base_ty + dty), wh, ww)
                score = _iou(ref_sm, w_m)
                coarse_hits.append((
                    score,
                    float(sc),
                    float((base_tx + dtx) / work_scale),
                    float((base_ty + dty) / work_scale),
                ))

    coarse_hits.sort(key=lambda t: t[0], reverse=True)
    best_iou = coarse_hits[0][0] if coarse_hits else -1.0
    best_params = (
        (coarse_hits[0][1], coarse_hits[0][2], coarse_hits[0][3])
        if coarse_hits
        else (s_mid, ref_cx - s_mid * ren_cx, ref_cy - s_mid * ren_cy)
    )

    # Fine local refinement around the top-2 coarse candidates (±3% scale, ±3% shift)
    fine_shift = max(2.0, max(ref_w, ref_h) * 0.03) * work_scale
    for _, sc0, tx0, ty0 in coarse_hits[:2]:
        for sc in np.linspace(max(0.05, sc0 * 0.97), min(20.0, sc0 * 1.03), 5):
            # Re-anchor translation shift relative to candidate center delta
            tx_base = tx0 * work_scale - (sc - sc0) * ren_cx * work_scale
            ty_base = ty0 * work_scale - (sc - sc0) * ren_cy * work_scale
            for dtx in np.linspace(-fine_shift, fine_shift, 5):
                for dty in np.linspace(-fine_shift, fine_shift, 5):
                    w_m = _transform_mask_isotropic(ren_sm, float(sc), float(tx_base + dtx), float(ty_base + dty), wh, ww)
                    score = _iou(ref_sm, w_m)
                    if score > best_iou:
                        best_iou = score
                        best_params = (
                            float(sc),
                            float((tx_base + dtx) / work_scale),
                            float((ty_base + dty) / work_scale),
                        )

    sc, tx, ty = best_params
    aligned_full = _transform_mask_isotropic(ren_mask, sc, tx, ty, rh, rw)
    full_iou = _iou(ref_mask, aligned_full)

    ref_ar = ref_w / ref_h
    ren_ar = ren_w / ren_h
    ar_ratio = min(ref_ar, ren_ar) / max(ref_ar, ren_ar, 1e-5)
    # Confidence reflects both silhouette agreement and pose/aspect consistency
    conf = float(np.clip(0.65 * full_iou + 0.35 * ar_ratio, 0.0, 1.0))
    low_conf = full_iou < 0.50 or ar_ratio < 0.65
    return aligned_full, RegistrationTransform(
        scale=round(sc, 5),
        tx=round(tx, 2),
        ty=round(ty, 2),
        confidence=round(conf, 3),
        low_confidence=low_conf,
        method="isotropic_multistart_iou",
    )


def _boundary_distances(ref_mask: np.ndarray, ren_mask: np.ndarray) -> tuple[float, float]:
    """Symmetric normalized boundary distance (mean & 95th percentile Hausdorff) via distanceTransform."""
    def _edges(m: np.ndarray) -> np.ndarray:
        u8 = m.astype(np.uint8) * 255
        er = cv2.erode(u8, np.ones((3, 3), dtype=np.uint8))
        return (u8 > 0) & (er == 0)

    e_ref = _edges(ref_mask)
    e_ren = _edges(ren_mask)
    if not np.any(e_ref) or not np.any(e_ren):
        return 1.0, 1.0

    rb = _mask_bbox(ref_mask)
    assert rb is not None
    diag = float(np.hypot(rb[2] - rb[0], rb[3] - rb[1]))
    diag = max(diag, 1.0)

    dt_ref = cv2.distanceTransform((~e_ref).astype(np.uint8), cv2.DIST_L2, 3)
    dt_ren = cv2.distanceTransform((~e_ren).astype(np.uint8), cv2.DIST_L2, 3)
    d_ren_to_ref = dt_ref[e_ren]
    d_ref_to_ren = dt_ren[e_ref]
    all_d = np.concatenate((d_ren_to_ref, d_ref_to_ren))
    return float(np.mean(all_d) / diag), float(np.percentile(all_d, 95) / diag)


def _proportion_bands(ref_mask: np.ndarray, ren_mask: np.ndarray, n_bands: int = 5) -> tuple[float, list[float], list[float]]:
    rb = _mask_bbox(ref_mask)
    mb = _mask_bbox(ren_mask)
    if rb is None or mb is None:
        return 0.0, [], []

    def _widths(mask: np.ndarray, bbox: tuple[int, int, int, int]) -> list[float]:
        x0, y0, x1, y1 = bbox
        bw = max(1.0, float(x1 - x0))
        bh = max(1.0, float(y1 - y0))
        out: list[float] = []
        for i in range(n_bands):
            sy = int(round(y0 + bh * (i / n_bands)))
            ey = int(round(y0 + bh * ((i + 1) / n_bands)))
            strip = mask[sy : max(sy + 1, ey), x0:x1]
            row_w = np.sum(strip, axis=1)
            out.append(round(float(np.mean(row_w)) / bw, 3))
        return out

    w_ref = _widths(ref_mask, rb)
    w_ren = _widths(ren_mask, mb)
    diffs = [abs(a - b) for a, b in zip(w_ref, w_ren)]
    agreement = float(np.clip(1.0 - np.mean(diffs), 0.0, 1.0))
    return round(agreement, 3), w_ref, w_ren


def _contour_similarity(ref_mask: np.ndarray, ren_mask: np.ndarray) -> float:
    def _largest_contour(m: np.ndarray):
        cnts, _ = cv2.findContours(m.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            return None
        return max(cnts, key=cv2.contourArea)

    c1 = _largest_contour(ref_mask)
    c2 = _largest_contour(ren_mask)
    if c1 is None or c2 is None:
        return 0.0
    dist = float(cv2.matchShapes(c1, c2, cv2.CONTOURS_MATCH_I1, 0.0))
    # Map Hu distance [0..inf) cleanly to [1..0]
    return round(float(1.0 / (1.0 + dist * 2.0)), 3)


def _tag_anatomical_side(bbox_norm: list[float], view: str, ref_bbox: tuple[int, int, int, int] | None, img_w: int, img_h: int) -> str:
    """Tag discrepancy side using Forge3D canonical anatomical axes (+X left, -X right)."""
    cx = 0.5 * (bbox_norm[0] + bbox_norm[2])
    cy = 0.5 * (bbox_norm[1] + bbox_norm[3])
    if ref_bbox is not None and img_w > 0 and img_h > 0:
        rx0, ry0, rx1, ry1 = ref_bbox
        obj_cx = 0.5 * (rx0 + rx1) / img_w
        obj_cy = 0.5 * (ry0 + ry1) / img_h
        obj_w = max(1e-4, (rx1 - rx0) / img_w)
        obj_h = max(1e-4, (ry1 - ry0) / img_h)
    else:
        obj_cx, obj_cy, obj_w, obj_h = 0.5, 0.5, 1.0, 1.0

    parts: list[str] = []
    if cy < obj_cy - 0.15 * obj_h:
        parts.append("upper")
    elif cy > obj_cy + 0.15 * obj_h:
        parts.append("lower")

    vl = view.lower()
    if vl == "front":
        if cx > obj_cx + 0.08 * obj_w:
            parts.append("anatomical_left")
        elif cx < obj_cx - 0.08 * obj_w:
            parts.append("anatomical_right")
        else:
            parts.append("center")
    elif vl == "back":
        if cx < obj_cx - 0.08 * obj_w:
            parts.append("anatomical_left")
        elif cx > obj_cx + 0.08 * obj_w:
            parts.append("anatomical_right")
        else:
            parts.append("center")
    elif vl in ("left", "right"):
        parts.append(f"anatomical_{vl}")
    return "_".join(parts) if parts else "center"


def detect_paired_contour_shift(
    ref_mask: np.ndarray,
    aligned_ren: np.ndarray,
    bbox_norm: list[float],
    *,
    primary_kind: str = "excess",
    expand_norm: float = 0.05,
) -> dict[str, Any]:
    """Detect whether a silhouette discrepancy is paired with opposite-side error (bend/shift vs pure excess).

    For example, a tail drooping downward produces ventral Blue (excess) paired with dorsal Red (missing).
    Trimming such a region would thin the geometry instead of shifting/bending it back to the reference.
    """
    h, w = ref_mask.shape[:2]
    if len(bbox_norm) != 4 or h < 4 or w < 4:
        return {"is_paired_shift": False, "paired_opposite_ratio": 0.0, "shift_direction_2d": []}

    x0 = max(0, int(np.floor((float(bbox_norm[0]) - expand_norm) * w)))
    y0 = max(0, int(np.floor((float(bbox_norm[1]) - expand_norm) * h)))
    x1 = min(w, int(np.ceil((float(bbox_norm[2]) + expand_norm) * w)))
    y1 = min(h, int(np.ceil((float(bbox_norm[3]) + expand_norm) * h)))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return {"is_paired_shift": False, "paired_opposite_ratio": 0.0, "shift_direction_2d": []}

    m_roi = ref_mask[y0:y1, x0:x1] & (~aligned_ren[y0:y1, x0:x1])
    e_roi = aligned_ren[y0:y1, x0:x1] & (~ref_mask[y0:y1, x0:x1])
    m_px = int(np.sum(m_roi))
    e_px = int(np.sum(e_roi))
    if m_px < 20 or e_px < 20:
        return {"is_paired_shift": False, "paired_opposite_ratio": 0.0, "shift_direction_2d": []}

    primary_px = e_px if primary_kind == "excess" else m_px
    opposite_px = m_px if primary_kind == "excess" else e_px
    paired_ratio = float(opposite_px) / float(max(1, primary_px))

    my, mx = np.where(m_roi)
    ey, ex = np.where(e_roi)
    dx = float(mx.mean()) - float(ex.mean())
    dy = float(my.mean()) - float(ey.mean())
    diag = max(1.0, float(np.hypot(x1 - x0, y1 - y0)))
    shift_dist_norm = float(np.hypot(dx, dy)) / diag
    mag = max(1e-6, float(np.hypot(dx, dy)))
    dir_2d = [round(dx / mag, 4), round(dy / mag, 4)]

    is_shift = (paired_ratio >= 0.22) and (shift_dist_norm >= 0.08)
    return {
        "is_paired_shift": bool(is_shift),
        "paired_opposite_ratio": round(paired_ratio, 4),
        "shift_dist_norm": round(shift_dist_norm, 4),
        "missing_px": m_px,
        "excess_px": e_px,
        "shift_direction_2d": dir_2d if is_shift else [],
    }


def _extract_discrepancy_regions(
    diff_mask: np.ndarray,
    ref_area: int,
    kind: str,
    *,
    view: str = "",
    ref_bbox: tuple[int, int, int, int] | None = None,
    min_ratio: float = 0.012,
    min_thickness_px: float | None = None,
    ref_mask: np.ndarray | None = None,
    aligned_ren: np.ndarray | None = None,
) -> list[DiscrepancyRegion]:
    if ref_area <= 0 or not np.any(diff_mask):
        return []
    h, w = diff_mask.shape
    if ref_bbox is not None:
        obj_diag = float(np.hypot(max(1, ref_bbox[2] - ref_bbox[0]), max(1, ref_bbox[3] - ref_bbox[1])))
    else:
        obj_diag = float(np.hypot(w, h))
    obj_diag = max(1.0, obj_diag)
    eff_min_radius = max(3.5, 0.011 * obj_diag) if min_thickness_px is None else float(min_thickness_px)

    num_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(diff_mask.astype(np.uint8), connectivity=8)
    dt_all = cv2.distanceTransform(diff_mask.astype(np.uint8), cv2.DIST_L2, 3)
    regions: list[DiscrepancyRegion] = []
    for i in range(1, num_lbl):
        area = int(stats[i, cv2.CC_STAT_AREA])
        ratio = float(area) / float(ref_area)
        if ratio < min_ratio:
            continue
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        sub_lbl = lbls[y : y + bh, x : x + bw]
        sub_dt = dt_all[y : y + bh, x : x + bw]
        peak_radius = float(np.max(sub_dt[sub_lbl == i])) if np.any(sub_lbl == i) else 0.0
        # Filter thin antialiasing/perspective fringes while preserving genuine thick protrusions/gaps
        if peak_radius < eff_min_radius:
            continue
        bbox_norm = [round(x / w, 4), round(y / h, 4), round((x + bw) / w, 4), round((y + bh) / h, 4)]
        local_iou: float | None = None
        if ref_mask is not None and aligned_ren is not None:
            local_iou = round(_iou(ref_mask[y : y + bh, x : x + bw], aligned_ren[y : y + bh, x : x + bw]), 3)
        paired_info: dict[str, Any] = {}
        if ref_mask is not None and aligned_ren is not None and kind in ("missing", "excess"):
            paired_info = detect_paired_contour_shift(
                ref_mask,
                aligned_ren,
                bbox_norm,
                primary_kind=kind,
            )
        regions.append(
            DiscrepancyRegion(
                kind=kind,  # type: ignore[arg-type]
                bbox_norm=bbox_norm,
                area_ratio=round(ratio, 4),
                pixel_count=area,
                thickness_norm=round((2.0 * peak_radius) / obj_diag, 4),
                anatomical_side=_tag_anatomical_side(bbox_norm, view, ref_bbox, w, h),
                local_iou=local_iou,
                paired_opposite_ratio=float(paired_info.get("paired_opposite_ratio", 0.0)),
                is_positional_or_curvature_shift=bool(paired_info.get("is_paired_shift", False)),
                shift_direction_2d=list(paired_info.get("shift_direction_2d", [])),
            )
        )
    regions.sort(key=lambda r: r.area_ratio, reverse=True)
    return regions[:10]


def _extract_interior_holes_mask(mask: np.ndarray, ref_area: int) -> tuple[np.ndarray, int]:
    """Return binary mask of genuine interior holes (negative-space openings) and their count."""
    h, w = mask.shape
    holes = np.zeros((h, w), dtype=bool)
    u8 = mask.astype(np.uint8) * 255
    cnts, hier = cv2.findContours(u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None or not cnts:
        return holes, 0
    min_hole_area = max(64.0, 0.003 * max(1, ref_area))
    count = 0
    for idx, cnt in enumerate(cnts):
        parent = int(hier[0][idx][3])
        if parent == -1:
            continue
        area = float(cv2.contourArea(cnt))
        if area < min_hole_area:
            continue
        tmp = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(tmp, [cnt], -1, 255, thickness=-1)
        holes |= tmp > 127
        count += 1
    return holes, count


def _extract_opening_discrepancies(
    ref_mask: np.ndarray,
    aligned_ren: np.ndarray,
    ref_area: int,
    *,
    view: str = "",
    ref_bbox: tuple[int, int, int, int] | None = None,
) -> tuple[int, int, list[DiscrepancyRegion]]:
    """Detect through-openings present in reference that were filled solid in clay (or vice versa)."""
    ref_holes, ref_cnt = _extract_interior_holes_mask(ref_mask, ref_area)
    ren_holes, ren_cnt = _extract_interior_holes_mask(aligned_ren, ref_area)
    filled_mask = ref_holes & (~ren_holes) & aligned_ren
    extra_mask = ren_holes & (~ref_holes) & ref_mask
    out: list[DiscrepancyRegion] = []
    if np.any(filled_mask):
        out.extend(
            _extract_discrepancy_regions(
                filled_mask,
                ref_area,
                "filled_opening",
                view=view,
                ref_bbox=ref_bbox,
                min_ratio=0.004,
                min_thickness_px=2.5,
            )
        )
    if np.any(extra_mask):
        out.extend(
            _extract_discrepancy_regions(
                extra_mask,
                ref_area,
                "extra_opening",
                view=view,
                ref_bbox=ref_bbox,
                min_ratio=0.004,
                min_thickness_px=2.5,
            )
        )
    return ref_cnt, ren_cnt, out


def analyze_clay_surface_relief(
    depth_png_path: str | Path | None,
    normal_png_path: str | Path | None,
    bbox_norm: list[float] | None,
    silhouette_path: str | Path | None = None,
) -> dict[str, Any]:
    """Measure geometric relief strictly from rendered 3D clay depth/normal passes.

    NEVER assumes RGB reference images contain ground-truth depth or normals.
    """
    if bbox_norm is None or len(bbox_norm) != 4:
        return {"available": False, "normal_edge_density": 0.0, "depth_step_density": 0.0, "is_geometrically_smooth": False}
    n_path = Path(normal_png_path) if normal_png_path else None
    d_path = Path(depth_png_path) if depth_png_path else None
    if (n_path is None or not n_path.exists()) and (d_path is None or not d_path.exists()):
        return {"available": False, "normal_edge_density": 0.0, "depth_step_density": 0.0, "is_geometrically_smooth": False}

    normal_edge_density = 0.0
    depth_step_density = 0.0
    h = w = 0
    fg_roi: np.ndarray | None = None

    if n_path is not None and n_path.exists():
        nrm = cv2.imread(str(n_path), cv2.IMREAD_COLOR)
        if nrm is not None:
            h, w = nrm.shape[:2]
            x0, y0 = max(0, int(bbox_norm[0] * w)), max(0, int(bbox_norm[1] * h))
            x1, y1 = min(w, int(bbox_norm[2] * w)), min(h, int(bbox_norm[3] * h))
            if x1 - x0 >= 6 and y1 - y0 >= 6:
                if silhouette_path and Path(silhouette_path).exists():
                    sm = extract_foreground_mask(silhouette_path)
                    if sm.shape[:2] == (h, w):
                        sub_s = sm[y0:y1, x0:x1].astype(np.uint8) * 255
                        fg_roi = cv2.erode(sub_s, np.ones((3, 3), dtype=np.uint8)) > 127
                roi_n = nrm[y0:y1, x0:x1].astype(np.float32)
                gx = cv2.Sobel(roi_n, cv2.CV_32F, 1, 0, ksize=3)
                gy = cv2.Sobel(roi_n, cv2.CV_32F, 0, 1, ksize=3)
                mag = np.linalg.norm(gx, axis=2) + np.linalg.norm(gy, axis=2)
                vals = mag[fg_roi] if (fg_roi is not None and np.any(fg_roi)) else mag.reshape(-1)
                if len(vals) > 0:
                    normal_edge_density = float(np.mean(vals > 35.0))

    if d_path is not None and d_path.exists():
        dep = cv2.imread(str(d_path), cv2.IMREAD_UNCHANGED)
        if dep is not None:
            if dep.ndim == 3:
                dep = dep[:, :, 0]
            dh, dw = dep.shape[:2]
            x0, y0 = max(0, int(bbox_norm[0] * dw)), max(0, int(bbox_norm[1] * dh))
            x1, y1 = min(dw, int(bbox_norm[2] * dw)), min(dh, int(bbox_norm[3] * dh))
            if x1 - x0 >= 6 and y1 - y0 >= 6:
                roi_d = dep[y0:y1, x0:x1].astype(np.float32)
                dmax = float(np.max(roi_d))
                if dmax > 0:
                    roi_d = roi_d / dmax
                    gx = cv2.Sobel(roi_d, cv2.CV_32F, 1, 0, ksize=3)
                    gy = cv2.Sobel(roi_d, cv2.CV_32F, 0, 1, ksize=3)
                    dmag = np.hypot(gx, gy)
                    valid = (roi_d > 0.01) & (roi_d < 0.995)
                    if fg_roi is not None and fg_roi.shape == roi_d.shape:
                        valid = valid & fg_roi
                    vals = dmag[valid] if np.any(valid) else dmag.reshape(-1)
                    if len(vals) > 0:
                        depth_step_density = float(np.mean(vals > 0.03))

    is_smooth = (normal_edge_density < 0.08) and (depth_step_density < 0.05)
    return {
        "available": True,
        "normal_edge_density": round(normal_edge_density, 4),
        "depth_step_density": round(depth_step_density, 4),
        "is_geometrically_smooth": bool(is_smooth),
    }


def _render_overlay_png(ref_mask: np.ndarray, aligned_ren_mask: np.ndarray, out_path: Path) -> None:
    """Save RGBA comparison overlay: Red=missing, Blue=excess, Neutral Gray=overlap."""
    h, w = ref_mask.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    overlap = ref_mask & aligned_ren_mask
    missing = ref_mask & (~aligned_ren_mask)
    excess = aligned_ren_mask & (~ref_mask)

    rgba[overlap] = OVERLAY_OVERLAP_RGBA  # Neutral gray overlap
    rgba[missing] = OVERLAY_MISSING_RGBA  # Red: missing geometry (in reference, absent in model)
    rgba[excess] = OVERLAY_EXCESS_RGBA    # Blue: excess geometry (in model, absent in reference)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # OpenCV expects BGRA
    bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
    cv2.imwrite(str(out_path), bgra)


def compare_view_silhouette(
    view: str,
    reference_path: str | Path,
    render_path: str | Path,
    silhouette_path: str | Path | None = None,
    overlay_output_path: str | Path | None = None,
    *,
    known_aligned_camera: bool = False,
) -> ViewComparisonResult:
    """Compare one canonical reference image against its matching rendered orthographic view."""
    ref_p = Path(reference_path)
    ren_p = Path(render_path)
    sil_p = Path(silhouette_path) if silhouette_path else ren_p

    ref_mask = extract_foreground_mask(ref_p)
    ren_mask = extract_foreground_mask(sil_p if sil_p.exists() else ren_p)
    aligned_ren, reg = _align_render_to_reference(ref_mask, ren_mask, known_aligned_camera=known_aligned_camera)

    inter = int(np.sum(ref_mask & aligned_ren))
    union = int(np.sum(ref_mask | aligned_ren))
    ref_area = int(np.sum(ref_mask))
    ren_area = int(np.sum(aligned_ren))

    iou = float(inter) / float(union) if union > 0 else 0.0
    precision = float(inter) / float(ren_area) if ren_area > 0 else 0.0
    recall = float(inter) / float(ref_area) if ref_area > 0 else 0.0

    bd_mean, bd_p95 = _boundary_distances(ref_mask, aligned_ren)
    prop_agree, w_ref, w_ren = _proportion_bands(ref_mask, aligned_ren)
    contour_sim = _contour_similarity(ref_mask, aligned_ren)

    rb = _mask_bbox(ref_mask)
    mb = _mask_bbox(ren_mask)
    ref_ar = ((rb[2] - rb[0]) / max(1.0, rb[3] - rb[1])) if rb else 1.0
    ren_ar = ((mb[2] - mb[0]) / max(1.0, mb[3] - mb[1])) if mb else 1.0
    ar_diff = abs(ref_ar - ren_ar)

    missing_regs = _extract_discrepancy_regions(
        ref_mask & (~aligned_ren),
        ref_area,
        "missing",
        view=view,
        ref_bbox=rb,
        ref_mask=ref_mask,
        aligned_ren=aligned_ren,
    )
    excess_regs = _extract_discrepancy_regions(
        aligned_ren & (~ref_mask),
        ref_area,
        "excess",
        view=view,
        ref_bbox=rb,
        ref_mask=ref_mask,
        aligned_ren=aligned_ren,
    )
    ref_op_cnt, ren_op_cnt, opening_regs = _extract_opening_discrepancies(
        ref_mask,
        aligned_ren,
        ref_area,
        view=view,
        ref_bbox=rb,
    )

    notes: list[str] = []
    if reg.low_confidence:
        notes.append(
            "Low alignment confidence (possible camera angle, perspective, or pose mismatch between reference and orthographic render)."
        )

    overlay_str = ""
    if overlay_output_path is not None:
        out_p = Path(overlay_output_path)
        _render_overlay_png(ref_mask, aligned_ren, out_p)
        overlay_str = str(out_p)

    return ViewComparisonResult(
        view=view,
        reference_path=str(ref_p),
        render_path=str(ren_p),
        silhouette_path=str(sil_p) if sil_p.exists() else "",
        overlay_path=overlay_str,
        registration=reg,
        silhouette_iou=round(iou, 4),
        precision=round(precision, 4),
        recall=round(recall, 4),
        boundary_distance_mean_norm=round(bd_mean, 4),
        boundary_distance_p95_norm=round(bd_p95, 4),
        ref_aspect_ratio=round(ref_ar, 3),
        render_aspect_ratio=round(ren_ar, 3),
        aspect_ratio_diff=round(ar_diff, 3),
        proportion_band_agreement=prop_agree,
        proportion_band_widths_ref=w_ref,
        proportion_band_widths_render=w_ren,
        contour_similarity=contour_sim,
        missing_regions=missing_regs,
        excess_regions=excess_regs,
        ref_opening_count=ref_op_cnt,
        render_opening_count=ren_op_cnt,
        opening_regions=opening_regs,
        alignment_confidence=reg.confidence,
        low_confidence=reg.low_confidence,
        confidence_notes=notes,
    )


def _crop_and_resize_mask(mask: np.ndarray, size: int = 192) -> np.ndarray | None:
    b = _mask_bbox(mask)
    if b is None:
        return None
    x0, y0, x1, y1 = b
    crop = mask[y0:y1, x0:x1].astype(np.uint8) * 255
    # Fit isotropically inside square canvas (no stretching)
    ch, cw = crop.shape
    sc = (size * 0.88) / max(ch, cw, 1)
    nh, nw = max(1, int(round(ch * sc))), max(1, int(round(cw * sc)))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_NEAREST) > 127
    canvas = np.zeros((size, size), dtype=bool)
    oy = (size - nh) // 2
    ox = (size - nw) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


def _self_lr_asymmetry(mask: np.ndarray) -> float | None:
    """Measure horizontal reflection asymmetry of a single silhouette mask (0=symmetric, 1=disjoint)."""
    m = _crop_and_resize_mask(mask, size=192)
    if m is None:
        return None
    flipped = np.fliplr(m)
    return round(1.0 - _iou(m, flipped), 4)


def _pair_lr_asymmetry(left_mask: np.ndarray, right_mask: np.ndarray) -> float | None:
    """Compare mirrored anatomical Left vs Right silhouettes (0=symmetric sides, 1=completely different)."""
    lm = _crop_and_resize_mask(left_mask, size=192)
    rm = _crop_and_resize_mask(right_mask, size=192)
    if lm is None or rm is None:
        return None
    rm_flip = np.fliplr(rm)
    return round(1.0 - _iou(lm, rm_flip), 4)


def analyze_asymmetry_consistency(
    reference_paths: dict[str, Path],
    render_silhouette_paths: dict[str, Path],
) -> AsymmetryComparisonResult:
    """Compare intentional asymmetry in references against the generated model's asymmetry."""
    ref_lr: float | None = None
    ren_lr: float | None = None
    ref_front_lr: float | None = None
    ren_front_lr: float | None = None
    ref_back_lr: float | None = None
    ren_back_lr: float | None = None

    if "left" in reference_paths and "right" in reference_paths:
        ref_lr = _pair_lr_asymmetry(
            extract_foreground_mask(reference_paths["left"]),
            extract_foreground_mask(reference_paths["right"]),
        )
    if "left" in render_silhouette_paths and "right" in render_silhouette_paths:
        ren_lr = _pair_lr_asymmetry(
            extract_foreground_mask(render_silhouette_paths["left"]),
            extract_foreground_mask(render_silhouette_paths["right"]),
        )
    if "front" in reference_paths:
        ref_front_lr = _self_lr_asymmetry(extract_foreground_mask(reference_paths["front"]))
    if "front" in render_silhouette_paths:
        ren_front_lr = _self_lr_asymmetry(extract_foreground_mask(render_silhouette_paths["front"]))
    if "back" in reference_paths:
        ref_back_lr = _self_lr_asymmetry(extract_foreground_mask(reference_paths["back"]))
    if "back" in render_silhouette_paths:
        ren_back_lr = _self_lr_asymmetry(extract_foreground_mask(render_silhouette_paths["back"]))

    if ref_lr is None and ref_front_lr is None and ref_back_lr is None:
        return AsymmetryComparisonResult(available=False, summary="Insufficient side/front views for asymmetry analysis.")

    # Evaluate BOTH axes independently — never let a symmetric side pair (~0.003)
    # mask a large front/back reflection asymmetry drop (e.g., 0.184 -> 0.011)!
    side_drop = (
        ref_lr is not None
        and ren_lr is not None
        and (ref_lr >= 0.08)
        and (ren_lr < ref_lr * 0.45)
        and ((ref_lr - ren_lr) >= 0.05)
    )
    front_drop = (
        ref_front_lr is not None
        and ren_front_lr is not None
        and (ref_front_lr >= 0.08)
        and (ren_front_lr < ref_front_lr * 0.45)
        and ((ref_front_lr - ren_front_lr) >= 0.05)
    )
    back_drop = (
        ref_back_lr is not None
        and ren_back_lr is not None
        and (ref_back_lr >= 0.08)
        and (ren_back_lr < ref_back_lr * 0.45)
        and ((ref_back_lr - ren_back_lr) >= 0.05)
    )
    fb_drop = front_drop or back_drop
    if side_drop and fb_drop:
        asym_axis = "both"
    elif fb_drop:
        asym_axis = "front_back"
    elif side_drop:
        asym_axis = "left_right"
    else:
        asym_axis = ""

    # Pick dominant measurable axis for headline consistency summary
    candidates: list[tuple[float, float]] = []
    if ref_lr is not None and ren_lr is not None:
        candidates.append((ref_lr, ren_lr))
    if ref_front_lr is not None and ren_front_lr is not None:
        candidates.append((ref_front_lr, ren_front_lr))
    if ref_back_lr is not None and ren_back_lr is not None:
        candidates.append((ref_back_lr, ren_back_lr))
    if candidates:
        ref_asym, ren_asym = max(candidates, key=lambda pair: abs(pair[0] - pair[1]))
    else:
        ref_asym = ref_lr or ref_front_lr or ref_back_lr or 0.0
        ren_asym = ren_lr or ren_front_lr or ren_back_lr or 0.0

    diff = abs(ref_asym - ren_asym)
    consistency = round(float(np.clip(1.0 - diff * 2.0, 0.0, 1.0)), 3)

    # Flag ONLY when references clearly have asymmetry and the render lost it (never flag matched asymmetry)
    pot_dup = side_drop or fb_drop
    pot_missing = any(
        (ra >= 0.12 and rb < 0.05)
        for ra, rb in candidates
    )

    if pot_dup:
        summary = (
            f"Reference exhibits asymmetry on '{asym_axis}' axis ({ref_asym:.2f}) whereas the rendered model "
            f"appears more symmetric ({ren_asym:.2f}) — possible mirrored duplication or lost one-sided feature."
        )
    elif max((p[0] for p in candidates), default=0.0) >= 0.08:
        summary = (
            f"Intentional reference asymmetry preserved ({ref_asym:.2f} ref vs {ren_asym:.2f} render, "
            f"consistency {consistency:.2f})."
        )
    else:
        summary = f"References are largely symmetric ({ref_asym:.2f}); rendered model asymmetry is {ren_asym:.2f}."

    return AsymmetryComparisonResult(
        available=True,
        ref_lr_asymmetry_score=ref_lr,
        render_lr_asymmetry_score=ren_lr,
        ref_front_lr_asymmetry=ref_front_lr,
        render_front_lr_asymmetry=ren_front_lr,
        ref_back_lr_asymmetry=ref_back_lr,
        render_back_lr_asymmetry=ren_back_lr,
        asymmetry_axis=asym_axis,
        asymmetry_consistency=consistency,
        potential_mirrored_duplication=pot_dup,
        potential_missing_asymmetry=pot_missing,
        summary=summary,
    )


def compare_references_to_renders(
    reference_paths: dict[str, Path],
    rendered_files: dict[str, dict[str, str]],
    overlay_dir: str | Path,
    *,
    known_aligned_camera: bool = False,
) -> ReferenceComparisonSummary:
    """Run quantitative silhouette & asymmetry comparisons across all matching canonical views."""
    out_dir = Path(overlay_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[ViewComparisonResult] = []
    sil_paths: dict[str, Path] = {}

    for view_key, ref_path in reference_paths.items():
        if view_key not in rendered_files or not ref_path.exists():
            continue
        vf = rendered_files[view_key]
        clay_p = vf.get("clay")
        sil_p = vf.get("silhouette") or clay_p
        if not clay_p or not Path(clay_p).exists():
            continue
        if sil_p and Path(sil_p).exists():
            sil_paths[view_key] = Path(sil_p)
        overlay_p = out_dir / f"{view_key}_overlay.png"
        try:
            res = compare_view_silhouette(
                view=view_key,
                reference_path=ref_path,
                render_path=clay_p,
                silhouette_path=sil_p,
                overlay_output_path=overlay_p,
                known_aligned_camera=known_aligned_camera,
            )
            results.append(res)
        except Exception as exc:
            logger.warning("Reference comparison failed for view '%s': %s", view_key, exc)

    asym = analyze_asymmetry_consistency(reference_paths, sil_paths)
    hi_conf = [r for r in results if not r.low_confidence]
    basis = hi_conf if hi_conf else results

    mean_iou = round(float(np.mean([r.silhouette_iou for r in basis])), 4) if basis else None
    mean_prop = round(float(np.mean([r.proportion_band_agreement for r in basis])), 4) if basis else None
    mean_bd = round(float(np.mean([r.boundary_distance_mean_norm for r in basis])), 4) if basis else None
    low_cnt = sum(1 for r in results if r.low_confidence)
    notes: list[str] = []
    if low_cnt > 0:
        notes.append(
            f"{low_cnt}/{len(results)} view(s) had low alignment confidence; treat those silhouette scores as indicative only."
        )
    notes.append("Comparisons use isotropic silhouette masks only (no RGB-vs-clay scoring, no reference stretching).")

    return ReferenceComparisonSummary(
        views=results,
        asymmetry=asym,
        mean_silhouette_iou=mean_iou,
        mean_proportion_agreement=mean_prop,
        mean_boundary_distance_norm=mean_bd,
        low_confidence_view_count=low_cnt,
        notes=notes,
    )


def comparison_to_findings(summary: ReferenceComparisonSummary) -> list[InspectionFinding]:
    """Emit structured quantitative findings for significant silhouette discrepancies."""
    findings: list[InspectionFinding] = []
    for vr in summary.views:
        if vr.low_confidence:
            findings.append(
                InspectionFinding(
                    category="reference_alignment",
                    region_label=f"{vr.view.title()} View",
                    description=(
                        f"Low silhouette alignment confidence on '{vr.view}' view "
                        f"(IoU={vr.silhouette_iou:.2f}, confidence={vr.alignment_confidence:.2f}). "
                        "Reference camera angle or perspective may differ from orthographic render."
                    ),
                    severity=FindingSeverity.INFORMATIONAL,
                    confidence=vr.alignment_confidence,
                    source_type=FindingSourceType.QUANTITATIVE_REFERENCE,
                    detection_method="isotropic_silhouette_alignment",
                    insufficient_evidence=True,
                    supporting_evidence=[
                        f"silhouette_iou={vr.silhouette_iou:.3f}",
                        f"aspect_ratio_diff={vr.aspect_ratio_diff:.3f}",
                    ],
                    relevant_reference_image=vr.reference_path,
                    relevant_rendered_view=vr.render_path,
                    overlay_image=vr.overlay_path,
                    view_name=vr.view,
                    recommended_correction="Inspect overlay visually; supply matching orthographic view if precise silhouette metrics are needed.",
                )
            )
            continue

        if vr.silhouette_iou < 0.80:
            sev = FindingSeverity.HIGH if vr.silhouette_iou < 0.65 else FindingSeverity.MEDIUM
            findings.append(
                InspectionFinding(
                    category="silhouette_mismatch",
                    region_label=f"{vr.view.title()} View",
                    description=(
                        f"Silhouette disagreement on '{vr.view}' view: IoU={vr.silhouette_iou:.2f}, "
                        f"proportion agreement={vr.proportion_band_agreement:.2f}, "
                        f"boundary distance={vr.boundary_distance_mean_norm:.3f}."
                    ),
                    severity=sev,
                    confidence=vr.alignment_confidence,
                    source_type=FindingSourceType.QUANTITATIVE_REFERENCE,
                    detection_method="silhouette_iou",
                    confirmed_defect=False,
                    supporting_evidence=[
                        f"silhouette_iou={vr.silhouette_iou:.3f}",
                        f"precision={vr.precision:.3f}",
                        f"recall={vr.recall:.3f}",
                        f"boundary_mean_norm={vr.boundary_distance_mean_norm:.4f}",
                    ],
                    relevant_reference_image=vr.reference_path,
                    relevant_rendered_view=vr.render_path,
                    overlay_image=vr.overlay_path,
                    view_name=vr.view,
                    recommended_correction="Review red (missing) and blue (excess) overlay regions against reference.",
                    suggested_blender_tool="sculpt_grab",
                )
            )

        for mr in vr.missing_regions[:3]:
            if mr.area_ratio >= 0.022 and (mr.thickness_norm == 0.0 or mr.thickness_norm >= 0.022):
                side_lbl = f" ({mr.anatomical_side.replace('_', ' ')})" if mr.anatomical_side else ""
                findings.append(
                    InspectionFinding(
                        category="missing_silhouette",
                        region_label=f"{vr.view.title()} View{side_lbl}",
                        description=(
                            f"Potentially missing silhouette region in '{vr.view}' view{side_lbl} "
                            f"(red overlay, {mr.area_ratio * 100:.1f}% of reference area, thickness={mr.thickness_norm:.3f})."
                        ),
                        severity=FindingSeverity.MEDIUM if mr.area_ratio < 0.08 else FindingSeverity.HIGH,
                        confidence=round(min(0.95, vr.alignment_confidence * 0.9), 3),
                        source_type=FindingSourceType.QUANTITATIVE_REFERENCE,
                        detection_method="silhouette_diff_missing",
                        supporting_evidence=[
                            f"area_ratio={mr.area_ratio:.4f}",
                            f"thickness_norm={mr.thickness_norm:.4f}",
                            f"side={mr.anatomical_side}",
                            f"bbox_norm={mr.bbox_norm}",
                        ],
                        relevant_reference_image=vr.reference_path,
                        relevant_rendered_view=vr.render_path,
                        overlay_image=vr.overlay_path,
                        view_name=vr.view,
                        bbox_2d_norm=mr.bbox_norm,
                        evidence_provenance=["channel:deterministic_visual_cv", "silhouette_diff_missing"],
                        recommended_correction="Compare red region against reference to verify if geometry is missing or occluded.",
                        suggested_blender_tool="sculpt_draw",
                    )
                )

        for er in vr.excess_regions[:3]:
            if er.area_ratio >= 0.025 and (er.thickness_norm == 0.0 or er.thickness_norm >= 0.022):
                side_lbl = f" ({er.anatomical_side.replace('_', ' ')})" if er.anatomical_side else ""
                if er.is_positional_or_curvature_shift:
                    ev = [
                        f"area_ratio={er.area_ratio:.4f}",
                        f"thickness_norm={er.thickness_norm:.4f}",
                        f"side={er.anatomical_side}",
                        f"bbox_norm={er.bbox_norm}",
                        "paired_contour_shift=true",
                        f"paired_opposite_ratio={er.paired_opposite_ratio:.3f}",
                        f"shift_direction_2d={er.shift_direction_2d}",
                    ]
                    findings.append(
                        InspectionFinding(
                            category="contour_deviation",
                            region_label=f"{vr.view.title()} View{side_lbl}",
                            description=(
                                f"Paired contour shift / curvature offset in '{vr.view}' view{side_lbl} "
                                f"(Blue excess + Red missing opposite edge, ratio={er.paired_opposite_ratio:.2f}, "
                                f"{er.area_ratio * 100:.1f}% of reference area). "
                                "Likely positional or bend discrepancy — do NOT trim as pure excess volume."
                            ),
                            severity=FindingSeverity.MEDIUM if er.area_ratio < 0.08 else FindingSeverity.HIGH,
                            confidence=round(min(0.95, vr.alignment_confidence * 0.88), 3),
                            source_type=FindingSourceType.QUANTITATIVE_REFERENCE,
                            detection_method="paired_contour_shift_cv",
                            supporting_evidence=ev,
                            relevant_reference_image=vr.reference_path,
                            relevant_rendered_view=vr.render_path,
                            overlay_image=vr.overlay_path,
                            view_name=vr.view,
                            bbox_2d_norm=er.bbox_norm,
                            evidence_provenance=["channel:deterministic_visual_cv", "paired_contour_shift_cv"],
                            recommended_correction=(
                                "Inspect paired Red (missing) and Blue (excess) edges. "
                                "Use localized bend/deformation rather than trimming or boolean carving."
                            ),
                            suggested_blender_tool="deform_localized_region",
                        )
                    )
                    continue
                findings.append(
                    InspectionFinding(
                        category="excess_silhouette",
                        region_label=f"{vr.view.title()} View{side_lbl}",
                        description=(
                            f"Potentially excessive silhouette region in '{vr.view}' view{side_lbl} "
                            f"(blue overlay, {er.area_ratio * 100:.1f}% of reference area, thickness={er.thickness_norm:.3f})."
                        ),
                        severity=FindingSeverity.LOW if er.area_ratio < 0.08 else FindingSeverity.MEDIUM,
                        confidence=round(min(0.95, vr.alignment_confidence * 0.85), 3),
                        source_type=FindingSourceType.QUANTITATIVE_REFERENCE,
                        detection_method="silhouette_diff_excess",
                        supporting_evidence=[
                            f"area_ratio={er.area_ratio:.4f}",
                            f"thickness_norm={er.thickness_norm:.4f}",
                            f"side={er.anatomical_side}",
                            f"bbox_norm={er.bbox_norm}",
                        ],
                        relevant_reference_image=vr.reference_path,
                        relevant_rendered_view=vr.render_path,
                        overlay_image=vr.overlay_path,
                        view_name=vr.view,
                        bbox_2d_norm=er.bbox_norm,
                        evidence_provenance=["channel:deterministic_visual_cv", "silhouette_diff_excess"],
                        recommended_correction="Compare blue region against reference to verify unintended protrusion or extra volume.",
                        suggested_blender_tool="sculpt_grab",
                    )
                )

        for op in vr.opening_regions[:3]:
            side_lbl = f" ({op.anatomical_side.replace('_', ' ')})" if op.anatomical_side else ""
            is_filled = op.kind == "filled_opening"
            findings.append(
                InspectionFinding(
                    category=op.kind,
                    region_label=f"{vr.view.title()} Opening{side_lbl}",
                    description=(
                        f"{'Through-opening visible in reference appears filled solid' if is_filled else 'Extra interior opening not present in reference'} "
                        f"in '{vr.view}' view ({op.area_ratio * 100:.1f}% of reference area)."
                    ),
                    severity=FindingSeverity.HIGH if is_filled else FindingSeverity.MEDIUM,
                    confidence=round(min(0.95, vr.alignment_confidence * 0.9), 3),
                    source_type=FindingSourceType.QUANTITATIVE_REFERENCE,
                    detection_method=f"negative_space_{op.kind}",
                    supporting_evidence=[
                        f"area_ratio={op.area_ratio:.4f}",
                        f"ref_openings={vr.ref_opening_count}",
                        f"render_openings={vr.render_opening_count}",
                        f"bbox_norm={op.bbox_norm}",
                    ],
                    relevant_reference_image=vr.reference_path,
                    relevant_rendered_view=vr.render_path,
                    overlay_image=vr.overlay_path,
                    view_name=vr.view,
                    bbox_2d_norm=op.bbox_norm,
                    evidence_provenance=["channel:deterministic_visual_cv", f"negative_space_{op.kind}"],
                    recommended_correction="Compare opening silhouette against reference; carve/boolean opening if geometry was filled." if is_filled else "Verify whether interior hole is unintended.",
                    suggested_blender_tool="boolean_diff" if is_filled else "",
                )
            )

    if summary.asymmetry.available and summary.asymmetry.potential_mirrored_duplication:
        ev = [
            f"axis={summary.asymmetry.asymmetry_axis or 'left_right'}",
            f"ref_lr_asymmetry={summary.asymmetry.ref_lr_asymmetry_score}",
            f"render_lr_asymmetry={summary.asymmetry.render_lr_asymmetry_score}",
            f"ref_front_lr_asymmetry={summary.asymmetry.ref_front_lr_asymmetry}",
            f"render_front_lr_asymmetry={summary.asymmetry.render_front_lr_asymmetry}",
        ]
        if summary.asymmetry.ref_back_lr_asymmetry is not None:
            ev.append(f"ref_back_lr_asymmetry={summary.asymmetry.ref_back_lr_asymmetry}")
            ev.append(f"render_back_lr_asymmetry={summary.asymmetry.render_back_lr_asymmetry}")
        findings.append(
            InspectionFinding(
                category="asymmetry_consistency",
                region_label=f"Asymmetry ({summary.asymmetry.asymmetry_axis or 'left_right'})",
                description=summary.asymmetry.summary,
                severity=FindingSeverity.HIGH,
                confidence=0.78,
                source_type=FindingSourceType.QUANTITATIVE_REFERENCE,
                detection_method="silhouette_asymmetry_axis",
                supporting_evidence=ev,
                evidence_provenance=["channel:deterministic_visual_cv", "silhouette_asymmetry_axis"],
                recommended_correction="Verify whether a one-sided feature was duplicated symmetrically or lost during generation.",
                suggested_blender_tool="separate_components",
            )
        )
    return findings
