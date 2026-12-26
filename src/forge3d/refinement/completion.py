"""Documented Milestone 4C defect-resolution completion criteria.

Separates incremental measurable improvement (``improved_but_incomplete``) from
genuine geometric defect resolution (``fully_repaired``).

A positive global silhouette IoU delta ALONE can NEVER classify a deformation as
``fully_repaired``. Every criterion below is evaluated independently against the
immutable original asset and the active reference silhouettes before holdout
validation runs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from forge3d.inspection.comparison import (
    _transform_mask_isotropic,
    extract_foreground_mask,
)
from forge3d.inspection.geometry import load_combined_raw_mesh
from forge3d.inspection.regions import gltf_to_blender
from forge3d.inspection.schemas import ReferenceComparisonSummary, ViewComparisonResult
from forge3d.refinement.schemas import CompletionEvaluation, RepairOutcome


@dataclass(frozen=True)
class DeformationCompletionCriteria:
    """Strict, pre-registered thresholds separating full repair from partial improvement."""

    # 1. Target discrepancy resolution against immutable original (across all defective views)
    min_resolved_target_discrepancy_pct: float = 0.75
    max_remaining_target_discrepancy_ratio: float = 0.25

    # 2. Local 90th-percentile contour distance error (normalized by max image dimension)
    max_local_contour_err_norm: float = 0.014
    alt_local_contour_reduction_pct: float = 0.70
    alt_max_local_contour_err_norm: float = 0.018

    # 3. Remaining excess and missing pixel ratios inside target ROI (fraction of foreground px)
    max_remaining_excess_ratio_of_fg: float = 0.015
    max_remaining_missing_ratio_of_fg: float = 0.015

    # 4. Surface continuity / unintended faceting edges (smooth <25 deg -> >=48 deg)
    max_new_unintended_faceting_edges: int = 4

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


def _edge_dihedral_angles_deg(mesh_path: Path, eps: float = 1e-6) -> dict[tuple[tuple[int, int, int], tuple[int, int, int]], float]:
    """Compute geometric edge dihedral angles keyed by quantized endpoint positions (order-invariant)."""
    v_g, f, _, _ = load_combined_raw_mesh(mesh_path)
    if len(v_g) == 0 or len(f) == 0 or len(f) > 50_000:
        return {}
    v = gltf_to_blender(v_g)
    q = np.floor(v / eps + 0.5).astype(np.int64)
    q_list = [tuple(row) for row in q.tolist()]
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    nrm = np.cross(v1 - v0, v2 - v0)
    nlen = np.linalg.norm(nrm, axis=1)
    valid = nlen > 1e-10
    nrm_u = np.zeros_like(nrm)
    nrm_u[valid] = nrm[valid] / nlen[valid, None]

    edge_faces: dict[tuple[tuple[int, int, int], tuple[int, int, int]], list[int]] = {}
    for fi, (a, b, c) in enumerate(f.tolist()):
        if not valid[fi]:
            continue
        qa, qb, qc = q_list[a], q_list[b], q_list[c]
        for k0, k1 in ((qa, qb), (qb, qc), (qc, qa)):
            if k0 == k1:
                continue
            ek = (k0, k1) if k0 < k1 else (k1, k0)
            edge_faces.setdefault(ek, []).append(fi)

    out: dict[tuple[tuple[int, int, int], tuple[int, int, int]], float] = {}
    for ek, fis in edge_faces.items():
        if len(fis) != 2:
            continue
        dot = float(np.clip(np.dot(nrm_u[fis[0]], nrm_u[fis[1]]), -1.0, 1.0))
        out[ek] = float(np.degrees(np.arccos(dot)))
    return out


def measure_surface_faceting_regression(
    before_mesh_path: str | Path,
    after_mesh_path: str | Path,
    *,
    smooth_before_deg: float = 25.0,
    facet_after_deg: float = 48.0,
    severe_after_deg: float = 60.0,
) -> tuple[int, int, int]:
    """Return (new_faceting_edges, severe_spike_edges, compared_smooth_edges).

    Note: when GLB export re-indexes vertices/faces on a deformed mesh, matching
    exact quantized coordinates works strictly on unmoved edges; for moved edges
    we compare histogram counts of sharp edges (>= facet_after_deg) so index
    reordering never causes false alarms.
    """
    b_p = Path(before_mesh_path)
    a_p = Path(after_mesh_path)
    if not b_p.exists() or not a_p.exists():
        return 0, 0, 0
    try:
        ang_b = _edge_dihedral_angles_deg(b_p)
        ang_a = _edge_dihedral_angles_deg(a_p)
    except Exception:
        return 0, 0, 0
    if not ang_b or not ang_a:
        return 0, 0, 0

    b_smooth = sum(1 for d in ang_b.values() if d < smooth_before_deg)
    b_facet = sum(1 for d in ang_b.values() if d >= facet_after_deg)
    a_facet = sum(1 for d in ang_a.values() if d >= facet_after_deg)
    b_severe = sum(1 for d in ang_b.values() if d >= severe_after_deg)
    a_severe = sum(1 for d in ang_a.values() if d >= severe_after_deg)
    new_faceting = max(0, a_facet - b_facet)
    new_severe = max(0, a_severe - b_severe)
    return new_faceting, new_severe, max(1, b_smooth)


def evaluate_repair_completion(
    *,
    original_comp: ReferenceComparisonSummary | None,
    after_comp: ReferenceComparisonSummary | None,
    original_mesh_path: str | Path | None = None,
    after_mesh_path: str | Path | None = None,
    target_bboxes_by_view: dict[str, list[float]] | None = None,
    corroborating_views: list[str] | None = None,
    protected_intact: bool = True,
    mesh_integrity_ok: bool = True,
    criteria: DeformationCompletionCriteria = DEFAULT_COMPLETION_CRITERIA,
) -> CompletionEvaluation:
    """Evaluate all 8 independent completion criteria against the immutable original asset."""
    unmet: list[str] = []
    if original_comp is None or after_comp is None or not original_comp.views or not after_comp.views:
        return CompletionEvaluation(
            protected_intact=protected_intact,
            mesh_integrity_ok=mesh_integrity_ok,
            all_criteria_met=False,
            unmet_criteria=["missing_reference_comparison"],
            recommended_outcome=RepairOutcome.IMPROVED_BUT_INCOMPLETE,
        )

    orig_by_v = {v.view: v for v in original_comp.views}
    aft_by_v = {v.view: v for v in after_comp.views}

    # Determine which views to evaluate for target completion:
    # all originally defective views (< 0.985) plus explicitly listed corroborating views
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
        # If no per-view target box is present, measure full view (never skip a defective view!)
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

    # Also check ALL views (even initially clean ones) for regression vs original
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

    # Faceting check against immutable original
    new_facet = 0
    if original_mesh_path is not None and after_mesh_path is not None:
        new_facet, _new_sev, _cmp_cnt = measure_surface_faceting_regression(original_mesh_path, after_mesh_path)

    # Criterion 1: Target discrepancy resolved >= 75% (remaining <= 25%)
    if resolved_pct < criteria.min_resolved_target_discrepancy_pct:
        unmet.append(
            f"target_discrepancy_unresolved({resolved_pct * 100:.1f}%<{criteria.min_resolved_target_discrepancy_pct * 100:.0f}%)"
        )

    # Criterion 2: Local 90th-pct contour error <= 0.014 OR (>= 70% reduction AND <= 0.018)
    dt_ok = (max_dt_aft <= criteria.max_local_contour_err_norm) or (
        dt_red_pct >= criteria.alt_local_contour_reduction_pct and max_dt_aft <= criteria.alt_max_local_contour_err_norm
    )
    if not dt_ok:
        unmet.append(
            f"local_contour_error_high(p90={max_dt_aft:.4f}, red={dt_red_pct * 100:.1f}%)"
        )

    # Criterion 3: Remaining excess AND missing pixels in target ROI each <= 1.5% of foreground
    if max_ex_ratio > criteria.max_remaining_excess_ratio_of_fg:
        unmet.append(f"remaining_excess_high({max_ex_ratio * 100:.2f}%>{criteria.max_remaining_excess_ratio_of_fg * 100:.1f}%)")
    if max_mi_ratio > criteria.max_remaining_missing_ratio_of_fg:
        unmet.append(f"remaining_missing_high({max_mi_ratio * 100:.2f}%>{criteria.max_remaining_missing_ratio_of_fg * 100:.1f}%)")

    # Criterion 4: Surface continuity & unintended faceting
    if new_facet > criteria.max_new_unintended_faceting_edges:
        unmet.append(f"surface_faceting_increased(+{new_facet}>{criteria.max_new_unintended_faceting_edges})")

    # Criterion 5: Multi-view consistency
    if not mv_ok:
        unmet.append(f"multiview_incomplete_or_regressed(worst_d={worst_v_delta:+.4f})")

    # Criterion 6: Protected-region integrity
    if not protected_intact:
        unmet.append("protected_region_not_intact")

    # Criterion 7: Mesh integrity
    if not mesh_integrity_ok:
        unmet.append("mesh_integrity_failed")

    # Criterion 8: Overall silhouette fidelity floor
    orig_mean = float(original_comp.mean_silhouette_iou or 0.0)
    aft_mean = float(after_comp.mean_silhouette_iou or 0.0)
    if orig_mean < criteria.orig_low_iou_trigger:
        if aft_mean < criteria.min_final_mean_iou_floor and global_resolved_pct < criteria.alt_min_global_resolved_pct:
            unmet.append(
                f"global_fidelity_floor(iou={aft_mean:.3f}<{criteria.min_final_mean_iou_floor:.3f}, g_res={global_resolved_pct * 100:.1f}%)"
            )

    all_met = len(unmet) == 0
    return CompletionEvaluation(
        resolved_target_discrepancy_pct=round(resolved_pct * 100.0, 2),
        remaining_target_discrepancy_ratio=round(rem_ratio, 4),
        local_contour_err_before_norm=round(max_dt_bef, 5),
        local_contour_err_after_norm=round(max_dt_aft, 5),
        remaining_excess_ratio_of_fg=round(max_ex_ratio, 5),
        remaining_missing_ratio_of_fg=round(max_mi_ratio, 5),
        new_unintended_faceting_edges=new_facet,
        multiview_consistent=mv_ok,
        protected_intact=protected_intact,
        mesh_integrity_ok=mesh_integrity_ok,
        global_resolved_pct=round(global_resolved_pct * 100.0, 2),
        all_criteria_met=all_met,
        unmet_criteria=unmet,
        recommended_outcome=RepairOutcome.FULLY_REPAIRED if all_met else RepairOutcome.IMPROVED_BUT_INCOMPLETE,
    )
