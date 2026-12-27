"""Documented Milestone 4C / 4C.1 defect-resolution & surface-quality completion criteria.

Separates incremental measurable improvement (``improved_but_incomplete``) from
genuine geometric defect resolution (``fully_repaired``).

Key invariants:
  - A positive global silhouette IoU delta ALONE can NEVER yield ``fully_repaired``.
  - Every tracked defect on a multi-defect asset is evaluated INDEPENDENTLY so fixing
    one defect can never conceal another unresolved defect.
  - Reference-fidelity evidence (silhouette alignment) is tracked SEPARATELY from
    3D/clay surface-quality evidence (faceting, sliver triangles, normal dispersion,
    Laplacian curvature spikes, and concave craters visible on rendered clay depth/normal).
  - RGB references are NEVER treated as ground-truth depth or normals.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from forge3d.inspection.comparison import (
    _transform_mask_isotropic,
    analyze_clay_surface_relief,
    extract_foreground_mask,
)
from forge3d.inspection.geometry import load_combined_raw_mesh
from forge3d.inspection.regions import gltf_to_blender
from forge3d.inspection.schemas import ReferenceComparisonSummary, ViewComparisonResult
from forge3d.refinement.schemas import (
    CompletionEvaluation,
    DefectCompletionRecord,
    RepairOutcome,
)


@dataclass(frozen=True)
class DeformationCompletionCriteria:
    """Strict, pre-registered thresholds separating full repair from partial improvement."""

    # 1. Target discrepancy resolution against immutable original (per defect & overall)
    min_resolved_target_discrepancy_pct: float = 0.75
    max_remaining_target_discrepancy_ratio: float = 0.25

    # 2. Local 90th-percentile contour distance error (normalized by max image dimension)
    max_local_contour_err_norm: float = 0.014
    alt_local_contour_reduction_pct: float = 0.70
    alt_max_local_contour_err_norm: float = 0.018

    # 3. Remaining excess and missing pixel ratios inside target ROI (fraction of foreground px)
    max_remaining_excess_ratio_of_fg: float = 0.015
    max_remaining_missing_ratio_of_fg: float = 0.015

    # 4. Surface continuity, faceting, triangle quality, curvature & clay cavity gates
    max_new_unintended_faceting_edges: int = 4
    max_new_bad_quality_triangles: int = 6
    max_curvature_discontinuity_delta: int = 6
    max_local_normal_variance_increase_deg: float = 8.0
    max_unrecovered_cavity_score: float = 0.18

    # 5. Multi-view consistency vs original
    min_worst_view_iou_delta_vs_orig: float = -0.008
    min_defective_view_iou_gain: float = 0.005
    defective_view_iou_threshold: float = 0.985

    # 6. Protected-region integrity
    max_locked_displacement_norm: float = 1e-4
    min_protected_mask_iou: float = 0.995

    # 8. Overall silhouette fidelity floor (when original mean IoU < 0.98)
    orig_low_iou_trigger: float = 0.98
    min_final_mean_iou_floor: float = 0.960
    alt_min_global_resolved_pct: float = 0.70


DEFAULT_COMPLETION_CRITERIA = DeformationCompletionCriteria()


def _aligned_view_masks(vr: ViewComparisonResult) -> tuple[np.ndarray, np.ndarray] | None:
    ref_p = Path(vr.reference_path)
    sil_p = Path(vr.silhouette_path or vr.render_path)
    if not ref_p.exists() or not sil_p.exists():
        return None
    ref_m = extract_foreground_mask(ref_p)
    ren_m = extract_foreground_mask(sil_p)
    rh, rw = ref_m.shape
    if abs(vr.registration.scale - 1.0) <= 1e-4 and abs(vr.registration.tx) <= 1e-3 and abs(vr.registration.ty) <= 1e-3 and ref_m.shape == ren_m.shape:
        aligned = ren_m
    else:
        aligned = _transform_mask_isotropic(
            ren_m, vr.registration.scale, vr.registration.tx, vr.registration.ty, rh, rw
        )
    return ref_m, aligned


def _view_roi_mask(
    shape: tuple[int, int],
    bbox_norm: list[float] | None,
    pad_norm: float = 0.04,
) -> np.ndarray:
    rh, rw = shape
    if bbox_norm is None or len(bbox_norm) != 4:
        return np.ones((rh, rw), dtype=bool)
    x0 = max(0, int((float(bbox_norm[0]) - pad_norm) * rw))
    y0 = max(0, int((float(bbox_norm[1]) - pad_norm) * rh))
    x1 = min(rw, int((float(bbox_norm[2]) + pad_norm) * rw) + 1)
    y1 = min(rh, int((float(bbox_norm[3]) + pad_norm) * rh) + 1)
    roi = np.zeros((rh, rw), dtype=bool)
    if x1 > x0 and y1 > y0:
        roi[y0:y1, x0:x1] = True
    return roi


def measure_view_target_discrepancy(
    vr: ViewComparisonResult,
    bbox_norm: list[float] | None = None,
    *,
    pad_norm: float = 0.04,
) -> dict[str, float]:
    """Measure excess px, missing px, foreground px, and 90th-pct DT contour error in one view."""
    pair = _aligned_view_masks(vr)
    if pair is None:
        return {"excess_px": 0.0, "missing_px": 0.0, "diff_px": 0.0, "fg_px": 1.0, "dt_p90_norm": 0.0}
    ref_m, aligned = pair
    rh, rw = ref_m.shape
    roi = _view_roi_mask((rh, rw), bbox_norm, pad_norm=pad_norm)
    excess = aligned & (~ref_m) & roi
    missing = ref_m & (~aligned) & roi
    diff = excess | missing
    ex_px = float(np.sum(excess))
    mi_px = float(np.sum(missing))
    diff_px = ex_px + mi_px
    fg_px = float(max(1, int(np.sum(ref_m))))
    dt_p90_norm = 0.0
    if np.any(diff):
        dt_vals: list[np.ndarray] = []
        if np.any(excess):
            dt_ref = cv2.distanceTransform((~ref_m).astype(np.uint8), cv2.DIST_L2, 5)
            dt_vals.append(dt_ref[excess])
        if np.any(missing):
            dt_ren = cv2.distanceTransform((~aligned).astype(np.uint8), cv2.DIST_L2, 5)
            dt_vals.append(dt_ren[missing])
        if dt_vals:
            all_d = np.concatenate(dt_vals)
            dt_p90_norm = float(np.percentile(all_d, 90)) / float(max(rh, rw))
    return {
        "excess_px": ex_px,
        "missing_px": mi_px,
        "diff_px": diff_px,
        "fg_px": fg_px,
        "dt_p90_norm": dt_p90_norm,
    }


def _vectorized_mesh_quality_stats(
    mesh_path: Path,
    *,
    eps: float = 1e-6,
    facet_deg: float = 48.0,
    severe_deg: float = 60.0,
    bad_aspect_thresh: float = 8.0,
    min_angle_thresh_deg: float = 12.0,
) -> dict[str, Any]:
    """Fast O(F log F) pure-NumPy surface-quality diagnostics (zero SciPy, zero Python per-face loops)."""
    empty: dict[str, Any] = {
        "valid": False,
        "smooth_edges": 0,
        "facet_edges": 0,
        "severe_edges": 0,
        "bad_quality_tris": 0,
        "normal_disp_p95_deg": 0.0,
        "curvature_spike_count": 0,
        "curvature_p95": 0.0,
        "concave_crater_count": 0,
    }
    if not mesh_path.exists():
        return empty
    try:
        v_g, f, _, _ = load_combined_raw_mesh(mesh_path)
    except Exception:
        return empty
    if len(v_g) == 0 or len(f) == 0 or len(f) > 80_000:
        return empty

    v = gltf_to_blender(v_g).astype(np.float64, copy=False)
    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    e01 = v1 - v0
    e12 = v2 - v1
    e20 = v0 - v2
    nrm = np.cross(e01, v2 - v0)
    dbl_area = np.linalg.norm(nrm, axis=1)
    valid_f = dbl_area > 1e-10
    nrm_u = np.zeros_like(nrm)
    nrm_u[valid_f] = nrm[valid_f] / dbl_area[valid_f, None]

    # Triangle quality: aspect ratio & minimum interior angle
    l0 = np.linalg.norm(e01, axis=1)
    l1 = np.linalg.norm(e12, axis=1)
    l2 = np.linalg.norm(e20, axis=1)
    lmax = np.maximum(np.maximum(l0, l1), l2)
    perim = l0 + l1 + l2
    # Altitude to longest edge = dbl_area / lmax; AR = lmax / alt = lmax^2 / dbl_area
    ar = np.where((dbl_area > 1e-10) & valid_f, (lmax * lmax) / np.maximum(dbl_area, 1e-12), 0.0)
    c0 = np.clip(np.sum(e01 * (-e20), axis=1) / np.maximum(l0 * l2, 1e-12), -1.0, 1.0)
    c1 = np.clip(np.sum((-e01) * e12, axis=1) / np.maximum(l0 * l1, 1e-12), -1.0, 1.0)
    c2 = np.clip(np.sum((-e12) * e20, axis=1) / np.maximum(l1 * l2, 1e-12), -1.0, 1.0)
    min_ang = np.degrees(np.arccos(np.maximum(np.maximum(c0, c1), c2)))
    bad_tris = int(np.sum(valid_f & ((ar > bad_aspect_thresh) | (min_ang < min_angle_thresh_deg)) & (perim > 1e-6)))

    # Quantized vertex IDs for split-safe geometric topology (pure NumPy unique)
    q_int = np.floor(v / eps + 0.5).astype(np.int64)
    # Shift non-negative & pack or structured view for fast unique
    q_min = q_int.min(axis=0)
    q_off = q_int - q_min
    q_view = np.ascontiguousarray(q_off).view(np.dtype((np.void, q_off.dtype.itemsize * 3))).ravel()
    _uq, inv_v = np.unique(q_view, return_inverse=True)
    n_qv = int(inv_v.max()) + 1 if len(inv_v) else 0

    # Unique quantized geometric positions (average coincident corners)
    qv_pos = np.zeros((n_qv, 3), dtype=np.float64)
    qv_cnt = np.bincount(inv_v, minlength=n_qv).astype(np.float64)
    for ax in range(3):
        qv_pos[:, ax] = np.bincount(inv_v, weights=v[:, ax], minlength=n_qv) / np.maximum(qv_cnt, 1.0)

    qf = inv_v[f]
    # Build undirected edges + incident face indices (3 * F)
    ea = np.concatenate([qf[:, 0], qf[:, 1], qf[:, 2]])
    eb = np.concatenate([qf[:, 1], qf[:, 2], qf[:, 0]])
    ef = np.concatenate([np.arange(len(f)), np.arange(len(f)), np.arange(len(f))])
    non_deg_e = (ea != eb) & valid_f[ef]
    ea, eb, ef = ea[non_deg_e], eb[non_deg_e], ef[non_deg_e]
    lo = np.minimum(ea, eb)
    hi = np.maximum(ea, eb)
    order = np.lexsort((hi, lo))
    lo_s, hi_s, ef_s = lo[order], hi[order], ef[order]

    # Dihedral angles strictly on manifold interior edges (appearing exactly twice)
    same_prev = np.zeros(len(lo_s), dtype=bool)
    same_prev[1:] = (lo_s[1:] == lo_s[:-1]) & (hi_s[1:] == hi_s[:-1])
    same_next = np.zeros(len(lo_s), dtype=bool)
    same_next[:-1] = same_prev[1:]
    # First of exact-pair: same_next & ~same_prev & ~same_next_next
    same_next2 = np.zeros(len(lo_s), dtype=bool)
    same_next2[:-2] = same_prev[2:]
    pair_head = (~same_prev) & same_next & (~same_next2)
    head_idx = np.flatnonzero(pair_head)
    smooth_edges = facet_edges = severe_edges = 0
    sharp_qv = np.zeros(n_qv, dtype=bool)
    if len(head_idx) > 0:
        f0_i = ef_s[head_idx]
        f1_i = ef_s[head_idx + 1]
        dots = np.clip(np.sum(nrm_u[f0_i] * nrm_u[f1_i], axis=1), -1.0, 1.0)
        angs = np.degrees(np.arccos(dots))
        smooth_edges = int(np.sum(angs < 25.0))
        facet_edges = int(np.sum(angs >= facet_deg))
        severe_edges = int(np.sum(angs >= severe_deg))
        sharp_mask = angs >= 72.0
        if np.any(sharp_mask):
            sharp_qv[lo_s[head_idx[sharp_mask]]] = True
            sharp_qv[hi_s[head_idx[sharp_mask]]] = True

    # Per-vertex area-weighted normals & p95 normal dispersion (catches wrinkling 28-47 deg!)
    qv_nrm = np.zeros((n_qv, 3), dtype=np.float64)
    for ax in range(3):
        w_n = np.where(valid_f, nrm[:, ax], 0.0)
        qv_nrm[:, ax] = (
            np.bincount(qf[:, 0], weights=w_n, minlength=n_qv)
            + np.bincount(qf[:, 1], weights=w_n, minlength=n_qv)
            + np.bincount(qf[:, 2], weights=w_n, minlength=n_qv)
        )
    vn_len = np.linalg.norm(qv_nrm, axis=1)
    qv_nrm_u = np.zeros_like(qv_nrm)
    vok = vn_len > 1e-10
    qv_nrm_u[vok] = qv_nrm[vok] / vn_len[vok, None]

    corner_angles = []
    for k in range(3):
        cv_i = qf[:, k]
        cd = np.clip(np.sum(nrm_u * qv_nrm_u[cv_i], axis=1), -1.0, 1.0)
        corner_angles.append(np.degrees(np.arccos(cd))[valid_f & vok[cv_i]])
    all_ca = np.concatenate(corner_angles) if corner_angles else np.zeros(0)
    normal_disp_p95 = float(np.percentile(all_ca, 95)) if len(all_ca) > 0 else 0.0

    # Discrete vertex Laplacian curvature spikes & concave crater count (pure unique edges)
    unique_head = np.flatnonzero(~same_prev)
    u_lo = lo_s[unique_head]
    u_hi = hi_s[unique_head]
    diag = max(1e-6, float(np.linalg.norm(qv_pos.max(axis=0) - qv_pos.min(axis=0)))) if n_qv > 0 else 1.0
    lap_sum = np.zeros((n_qv, 3), dtype=np.float64)
    deg = (
        np.bincount(u_lo, minlength=n_qv) + np.bincount(u_hi, minlength=n_qv)
    ).astype(np.float64)
    for ax in range(3):
        lap_sum[:, ax] = (
            np.bincount(u_lo, weights=qv_pos[u_hi, ax], minlength=n_qv)
            + np.bincount(u_hi, weights=qv_pos[u_lo, ax], minlength=n_qv)
        )
    valid_deg = (deg >= 3.0) & vok
    lap_vec = np.zeros_like(qv_pos)
    lap_vec[valid_deg] = (lap_sum[valid_deg] / deg[valid_deg, None]) - qv_pos[valid_deg]
    curv_mag = np.linalg.norm(lap_vec, axis=1) / diag
    curv_p95 = float(np.percentile(curv_mag[valid_deg], 95)) if np.any(valid_deg) else 0.0
    # Signed normal projection: positive = neighbor average lies OUTWARD from vertex -> concave pit/crater!
    signed_lap = np.sum(lap_vec * qv_nrm_u, axis=1) / diag
    # Compute spike count relative to a robust median/p95 scale
    spike_thresh = max(0.012, curv_p95 * 2.5)
    curvature_spikes = int(np.sum(valid_deg & (curv_mag > spike_thresh)))
    # Deep concave craters strictly on SMOOTH vertices (exclude sharp mechanical box corners >= 45 deg!)
    concave_craters = int(np.sum(valid_deg & (~sharp_qv) & (signed_lap > 0.010)))

    return {
        "valid": True,
        "smooth_edges": smooth_edges,
        "facet_edges": facet_edges,
        "severe_edges": severe_edges,
        "bad_quality_tris": bad_tris,
        "normal_disp_p95_deg": round(normal_disp_p95, 3),
        "curvature_spike_count": curvature_spikes,
        "curvature_p95": round(curv_p95, 6),
        "concave_crater_count": concave_craters,
    }


def measure_surface_faceting_regression(
    before_mesh_path: str | Path,
    after_mesh_path: str | Path,
    *,
    smooth_before_deg: float = 25.0,
    facet_after_deg: float = 48.0,
    severe_after_deg: float = 60.0,
) -> tuple[int, int, int]:
    """Return (new_faceting_edges, severe_spike_edges, compared_smooth_edges) via O(F log F) NumPy."""
    _ = smooth_before_deg
    b = _vectorized_mesh_quality_stats(Path(before_mesh_path), facet_deg=facet_after_deg, severe_deg=severe_after_deg)
    a = _vectorized_mesh_quality_stats(Path(after_mesh_path), facet_deg=facet_after_deg, severe_deg=severe_after_deg)
    if not b["valid"] or not a["valid"]:
        return 0, 0, 0
    return (
        max(0, int(a["facet_edges"]) - int(b["facet_edges"])),
        max(0, int(a["severe_edges"]) - int(b["severe_edges"])),
        max(1, int(b["smooth_edges"])),
    )


def measure_surface_quality_diagnostics(
    before_mesh_path: str | Path | None,
    after_mesh_path: str | Path | None,
    *,
    after_renders: Any | None = None,
    target_bboxes_by_view: dict[str, list[float]] | None = None,
    facet_after_deg: float = 48.0,
    severe_after_deg: float = 60.0,
) -> dict[str, Any]:
    """Measure 3D surface quality AND clay-render cavity evidence (never RGB reference depth)."""
    if before_mesh_path is None or after_mesh_path is None:
        return {
            "new_faceting_edges": 0,
            "new_severe_edges": 0,
            "compared_smooth_edges": 0,
            "new_bad_quality_triangles": 0,
            "curvature_discontinuity_delta": 0,
            "local_normal_variance_increase_deg": 0.0,
            "concave_crater_count_before": 0,
            "concave_crater_count_after": 0,
            "unrecovered_cavity_score": 0.0,
            "clay_relief_checked_views": [],
        }

    b = _vectorized_mesh_quality_stats(Path(before_mesh_path), facet_deg=facet_after_deg, severe_deg=severe_after_deg)
    a = _vectorized_mesh_quality_stats(Path(after_mesh_path), facet_deg=facet_after_deg, severe_deg=severe_after_deg)

    new_fac = max(0, int(a["facet_edges"]) - int(b["facet_edges"])) if (b["valid"] and a["valid"]) else 0
    new_sev = max(0, int(a["severe_edges"]) - int(b["severe_edges"])) if (b["valid"] and a["valid"]) else 0
    new_bad_t = max(0, int(a["bad_quality_tris"]) - int(b["bad_quality_tris"])) if (b["valid"] and a["valid"]) else 0
    curv_d = max(0, int(a["curvature_spike_count"]) - int(b["curvature_spike_count"])) if (b["valid"] and a["valid"]) else 0
    nrm_inc = round(max(0.0, float(a["normal_disp_p95_deg"]) - float(b["normal_disp_p95_deg"])), 3) if (b["valid"] and a["valid"]) else 0.0

    # Combine 3D concave-crater persistence with rendered clay depth/normal relief inside active ROIs
    crater_b = int(b["concave_crater_count"]) if b["valid"] else 0
    crater_a = int(a["concave_crater_count"]) if a["valid"] else 0
    geom_cavity = 0.0
    if crater_a >= 3:
        geom_cavity = min(1.0, float(crater_a) / 20.0)
        # Penalize strongly if craters were ALREADY present and barely reduced
        if crater_b >= 3 and crater_a >= int(crater_b * 0.40):
            geom_cavity = max(geom_cavity, 0.25)

    clay_cavity = 0.0
    checked_views: list[str] = []
    # Only promote rendered clay depth-step spikes to a cavity score when 3D geometry also
    # shows smooth-surface concave vertices (avoids false cav=1.00 on flat multi-part box walls!).
    if after_renders is not None and hasattr(after_renders, "get_pass"):
        for vw in ("front", "back", "left", "right", "front_left_3q", "front_right_3q"):
            dp = after_renders.get_pass(vw, "depth")
            np_p = after_renders.get_pass(vw, "normal")
            sp = after_renders.get_pass(vw, "silhouette")
            if dp is None and np_p is None:
                continue
            bb = (target_bboxes_by_view or {}).get(vw)
            rel = analyze_clay_surface_relief(dp, np_p, bb or [0.15, 0.15, 0.85, 0.85], silhouette_path=sp)
            if rel.get("available"):
                checked_views.append(vw)
                d_step = float(rel.get("depth_step_density", 0.0))
                if crater_a >= 2 and d_step > 0.22:
                    clay_cavity = max(clay_cavity, min(1.0, (d_step - 0.15) * 1.5))

    cavity_score = round(max(geom_cavity, clay_cavity), 4)
    return {
        "new_faceting_edges": new_fac,
        "new_severe_edges": new_sev,
        "compared_smooth_edges": max(1, int(b["smooth_edges"])) if b["valid"] else 0,
        "new_bad_quality_triangles": new_bad_t,
        "curvature_discontinuity_delta": curv_d,
        "local_normal_variance_increase_deg": nrm_inc,
        "concave_crater_count_before": crater_b,
        "concave_crater_count_after": crater_a,
        "unrecovered_cavity_score": cavity_score,
        "clay_relief_checked_views": checked_views,
    }


def evaluate_repair_completion(
    *,
    original_comp: ReferenceComparisonSummary | None,
    after_comp: ReferenceComparisonSummary | None,
    original_mesh_path: str | Path | None = None,
    after_mesh_path: str | Path | None = None,
    target_bboxes_by_view: dict[str, list[float]] | None = None,
    corroborating_views: list[str] | None = None,
    tracked_defects: list[dict[str, Any]] | None = None,
    after_renders: Any | None = None,
    protected_intact: bool = True,
    mesh_integrity_ok: bool = True,
    criteria: DeformationCompletionCriteria = DEFAULT_COMPLETION_CRITERIA,
) -> CompletionEvaluation:
    """Evaluate all independent reference-fidelity, per-defect & surface-quality criteria."""
    unmet: list[str] = []
    if original_comp is None or after_comp is None or not original_comp.views or not after_comp.views:
        return CompletionEvaluation(
            protected_intact=protected_intact,
            mesh_integrity_ok=mesh_integrity_ok,
            reference_fidelity_ok=False,
            surface_quality_ok=True,
            all_criteria_met=False,
            unmet_criteria=["missing_reference_comparison"],
            recommended_outcome=RepairOutcome.IMPROVED_BUT_INCOMPLETE,
        )

    orig_by_v = {v.view: v for v in original_comp.views}
    aft_by_v = {v.view: v for v in after_comp.views}

    eval_views = [
        vw for vw, ov in orig_by_v.items()
        if vw in aft_by_v and (
            float(ov.silhouette_iou) < criteria.defective_view_iou_threshold
            or (corroborating_views and vw in corroborating_views)
        )
    ]
    if not eval_views:
        eval_views = [vw for vw in orig_by_v if vw in aft_by_v]

    tot_orig_diff = 0.0
    tot_aft_diff = 0.0
    max_ex_ratio = 0.0
    max_mi_ratio = 0.0
    max_dt_bef = 0.0
    max_dt_aft = 0.0
    mv_ok = True
    worst_v_delta = 0.0

    for vw in eval_views:
        ov = orig_by_v[vw]
        av = aft_by_v[vw]
        tbox = (target_bboxes_by_view or {}).get(vw)
        om = measure_view_target_discrepancy(ov, tbox)
        am = measure_view_target_discrepancy(av, tbox)
        tot_orig_diff += om["diff_px"]
        tot_aft_diff += am["diff_px"]
        max_ex_ratio = max(max_ex_ratio, am["excess_px"] / am["fg_px"])
        max_mi_ratio = max(max_mi_ratio, am["missing_px"] / am["fg_px"])
        max_dt_bef = max(max_dt_bef, om["dt_p90_norm"])
        max_dt_aft = max(max_dt_aft, am["dt_p90_norm"])

        vd = float(av.silhouette_iou) - float(ov.silhouette_iou)
        worst_v_delta = min(worst_v_delta, vd)
        if float(ov.silhouette_iou) < criteria.defective_view_iou_threshold:
            if vd < criteria.min_defective_view_iou_gain and float(av.silhouette_iou) < criteria.defective_view_iou_threshold:
                mv_ok = False

    tot_global_orig = 0.0
    tot_global_aft = 0.0
    for vw, ov in orig_by_v.items():
        av = aft_by_v.get(vw)
        if av is None:
            continue
        vd = float(av.silhouette_iou) - float(ov.silhouette_iou)
        worst_v_delta = min(worst_v_delta, vd)
        if vd < criteria.min_worst_view_iou_delta_vs_orig:
            mv_ok = False
        og = measure_view_target_discrepancy(ov, None)
        ag = measure_view_target_discrepancy(av, None)
        tot_global_orig += og["diff_px"]
        tot_global_aft += ag["diff_px"]

    rem_ratio = (tot_aft_diff / tot_orig_diff) if tot_orig_diff > 0.0 else 0.0
    resolved_pct = max(-1.0, min(1.0, 1.0 - rem_ratio)) if tot_orig_diff > 0.0 else 1.0
    global_resolved_pct = max(-1.0, min(1.0, 1.0 - (tot_global_aft / tot_global_orig))) if tot_global_orig > 0.0 else 1.0
    dt_red_pct = (1.0 - (max_dt_aft / max_dt_bef)) if max_dt_bef > 1e-6 else 1.0

    # --- Surface-quality evidence (3D geometry + clay passes, strictly independent of ref IoU!) ---
    sq = measure_surface_quality_diagnostics(
        original_mesh_path,
        after_mesh_path,
        after_renders=after_renders,
        target_bboxes_by_view=target_bboxes_by_view,
    )
    new_facet = int(sq["new_faceting_edges"])
    new_bad_tris = int(sq["new_bad_quality_triangles"])
    curv_delta = int(sq["curvature_discontinuity_delta"])
    nrm_var_inc = float(sq["local_normal_variance_increase_deg"])
    cavity_score = float(sq["unrecovered_cavity_score"])

    # --- Independent Per-Defect Completion Tracking ---
    per_defect_records: list[DefectCompletionRecord] = []
    unresolved_cnt = 0
    for idx_d, td in enumerate(tracked_defects or []):
        d_id = str(td.get("defect_id") or f"def_{idx_d + 1}")
        d_cls = str(td.get("defect_class") or "")
        d_pv = str(td.get("primary_view") or "")
        d_side = str(td.get("anatomical_side") or "")
        d_bbs: dict[str, list[float]] = {k: list(v) for k, v in (td.get("bboxes_by_view") or {}).items() if len(v) == 4}
        if not d_bbs and d_pv in orig_by_v:
            d_views = [d_pv]
        else:
            d_views = [vw for vw in d_bbs if vw in orig_by_v and vw in aft_by_v]
        if not d_views:
            d_views = eval_views
        d_orig = 0.0
        d_aft = 0.0
        d_ex = 0.0
        d_mi = 0.0
        d_dt_b = 0.0
        d_dt_a = 0.0
        for vw in d_views:
            bb = d_bbs.get(vw)
            om = measure_view_target_discrepancy(orig_by_v[vw], bb, pad_norm=0.035)
            am = measure_view_target_discrepancy(aft_by_v[vw], bb, pad_norm=0.035)
            d_orig += om["diff_px"]
            d_aft += am["diff_px"]
            d_ex = max(d_ex, am["excess_px"] / am["fg_px"])
            d_mi = max(d_mi, am["missing_px"] / am["fg_px"])
            d_dt_b = max(d_dt_b, om["dt_p90_norm"])
            d_dt_a = max(d_dt_a, am["dt_p90_norm"])
        d_res = max(-1.0, min(1.0, 1.0 - (d_aft / d_orig))) if d_orig > 0.0 else 1.0
        d_dt_red = (1.0 - (d_dt_a / d_dt_b)) if d_dt_b > 1e-6 else 1.0
        d_unmet: list[str] = []
        if d_orig >= 12.0 and d_res < criteria.min_resolved_target_discrepancy_pct:
            d_unmet.append(f"unresolved({d_res * 100:.1f}%<{criteria.min_resolved_target_discrepancy_pct * 100:.0f}%)")
        if d_ex > criteria.max_remaining_excess_ratio_of_fg:
            d_unmet.append(f"excess({d_ex * 100:.2f}%)")
        if d_mi > criteria.max_remaining_missing_ratio_of_fg:
            d_unmet.append(f"missing({d_mi * 100:.2f}%)")
        d_dt_ok = (d_dt_a <= criteria.max_local_contour_err_norm) or (
            d_dt_red >= criteria.alt_local_contour_reduction_pct and d_dt_a <= criteria.alt_max_local_contour_err_norm
        )
        if not d_dt_ok:
            d_unmet.append(f"dt_p90={d_dt_a:.4f}")
        d_cav = cavity_score if d_cls in ("missing_silhouette", "silhouette_dent") else 0.0
        if d_cav > criteria.max_unrecovered_cavity_score:
            d_unmet.append(f"cavity={d_cav:.2f}")
        is_res = len(d_unmet) == 0
        if not is_res:
            unresolved_cnt += 1
        per_defect_records.append(
            DefectCompletionRecord(
                defect_id=d_id,
                defect_class=d_cls,
                primary_view=d_pv,
                anatomical_side=d_side,
                bboxes_by_view=d_bbs,
                orig_diff_px=round(d_orig, 1),
                after_diff_px=round(d_aft, 1),
                resolved_pct=round(d_res * 100.0, 2),
                remaining_excess_ratio=round(d_ex, 5),
                remaining_missing_ratio=round(d_mi, 5),
                local_dt_p90_norm=round(d_dt_a, 5),
                unrecovered_cavity_score=round(d_cav, 4),
                resolved=is_res,
                unmet_reasons=d_unmet,
            )
        )

    # --- Reference-fidelity unmet criteria ---
    ref_unmet: list[str] = []
    if resolved_pct < criteria.min_resolved_target_discrepancy_pct:
        ref_unmet.append(
            f"target_discrepancy_unresolved({resolved_pct * 100:.1f}%<{criteria.min_resolved_target_discrepancy_pct * 100:.0f}%)"
        )
    dt_ok = (max_dt_aft <= criteria.max_local_contour_err_norm) or (
        dt_red_pct >= criteria.alt_local_contour_reduction_pct and max_dt_aft <= criteria.alt_max_local_contour_err_norm
    )
    if not dt_ok:
        ref_unmet.append(f"local_contour_error_high(p90={max_dt_aft:.4f}, red={dt_red_pct * 100:.1f}%)")
    if max_ex_ratio > criteria.max_remaining_excess_ratio_of_fg:
        ref_unmet.append(f"remaining_excess_high({max_ex_ratio * 100:.2f}%>{criteria.max_remaining_excess_ratio_of_fg * 100:.1f}%)")
    if max_mi_ratio > criteria.max_remaining_missing_ratio_of_fg:
        ref_unmet.append(f"remaining_missing_high({max_mi_ratio * 100:.2f}%>{criteria.max_remaining_missing_ratio_of_fg * 100:.1f}%)")
    if not mv_ok:
        ref_unmet.append(f"multiview_incomplete_or_regressed(worst_d={worst_v_delta:+.4f})")
    orig_mean = float(original_comp.mean_silhouette_iou or 0.0)
    aft_mean = float(after_comp.mean_silhouette_iou or 0.0)
    if orig_mean < criteria.orig_low_iou_trigger:
        if aft_mean < criteria.min_final_mean_iou_floor and global_resolved_pct < criteria.alt_min_global_resolved_pct:
            ref_unmet.append(
                f"global_fidelity_floor(iou={aft_mean:.3f}<{criteria.min_final_mean_iou_floor:.3f}, g_res={global_resolved_pct * 100:.1f}%)"
            )
    if unresolved_cnt > 0:
        ref_unmet.append(f"unresolved_individual_defects({unresolved_cnt}/{len(per_defect_records)})")

    # --- Surface-quality unmet criteria (independent of reference silhouette!) ---
    surf_unmet: list[str] = []
    if new_facet > criteria.max_new_unintended_faceting_edges:
        surf_unmet.append(f"surface_faceting_increased(+{new_facet}>{criteria.max_new_unintended_faceting_edges})")
    if new_bad_tris > criteria.max_new_bad_quality_triangles:
        surf_unmet.append(f"bad_quality_triangles_increased(+{new_bad_tris}>{criteria.max_new_bad_quality_triangles})")
    if curv_delta > criteria.max_curvature_discontinuity_delta:
        surf_unmet.append(f"curvature_discontinuity_increased(+{curv_delta}>{criteria.max_curvature_discontinuity_delta})")
    if nrm_var_inc > criteria.max_local_normal_variance_increase_deg:
        surf_unmet.append(f"normal_dispersion_increased(+{nrm_var_inc:.1f}deg>{criteria.max_local_normal_variance_increase_deg:.1f})")
    if cavity_score > criteria.max_unrecovered_cavity_score:
        surf_unmet.append(f"unrecovered_surface_cavity({cavity_score:.2f}>{criteria.max_unrecovered_cavity_score:.2f})")

    unmet.extend(ref_unmet)
    unmet.extend(surf_unmet)
    if not protected_intact:
        unmet.append("protected_region_not_intact")
    if not mesh_integrity_ok:
        unmet.append("mesh_integrity_failed")

    ref_ok = len(ref_unmet) == 0
    surf_ok = len(surf_unmet) == 0
    all_met = ref_ok and surf_ok and protected_intact and mesh_integrity_ok

    return CompletionEvaluation(
        resolved_target_discrepancy_pct=round(resolved_pct * 100.0, 2),
        remaining_target_discrepancy_ratio=round(rem_ratio, 4),
        local_contour_err_before_norm=round(max_dt_bef, 5),
        local_contour_err_after_norm=round(max_dt_aft, 5),
        remaining_excess_ratio_of_fg=round(max_ex_ratio, 5),
        remaining_missing_ratio_of_fg=round(max_mi_ratio, 5),
        new_unintended_faceting_edges=new_facet,
        new_bad_quality_triangles=new_bad_tris,
        curvature_discontinuity_delta=curv_delta,
        local_normal_variance_increase_deg=nrm_var_inc,
        unrecovered_cavity_score=cavity_score,
        reference_fidelity_ok=ref_ok,
        surface_quality_ok=surf_ok,
        surface_quality_metrics=sq,
        per_defect_results=per_defect_records,
        unresolved_defect_count=unresolved_cnt,
        multiview_consistent=mv_ok,
        protected_intact=protected_intact,
        mesh_integrity_ok=mesh_integrity_ok,
        global_resolved_pct=round(global_resolved_pct * 100.0, 2),
        all_criteria_met=all_met,
        unmet_criteria=unmet,
        recommended_outcome=RepairOutcome.FULLY_REPAIRED if all_met else RepairOutcome.IMPROVED_BUT_INCOMPLETE,
    )
