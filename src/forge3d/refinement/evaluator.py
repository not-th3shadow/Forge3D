"""Multi-category Accept/Reject Evaluation Oracle with O(N) spatial protected-region checks.

NO aggregate score can mask a regression in any mandatory category.
Uses pure NumPy spatial hashing (zero SciPy, zero stale vertex indices).
Checks acceptance against BOTH the previous accepted version AND the immutable original.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from forge3d.inspection.comparison import (
    _extract_interior_holes_mask,
    _transform_mask_isotropic,
    extract_foreground_mask,
)
from forge3d.inspection.geometry import _tri_tri_intersect_single, load_combined_raw_mesh
from forge3d.inspection.regions import gltf_to_blender
from forge3d.inspection.schemas import (
    GeometryInspectionResult,
    ReferenceComparisonSummary,
)
from forge3d.refinement.completion import evaluate_repair_completion, measure_surface_faceting_regression
from forge3d.refinement.residuals import analyze_post_edit_residuals
from forge3d.refinement.schemas import (
    AcceptanceVerdict,
    CategoryCheckResult,
    CompletionEvaluation,
    DefectCluster,
    ProtectedRegionEvaluation,
    ProtectedRegionSpec,
    RepairOutcome,
    ResidualAnalysisResult,
)

logger = logging.getLogger(__name__)


def _preexisting_intersection_near_point(
    p_bl: np.ndarray,
    vb_bl: np.ndarray,
    fb: np.ndarray,
    b_all_tmin: np.ndarray,
    b_all_tmax: np.ndarray,
    radius: float,
    max_candidates: int = 48,
) -> bool:
    """Return True iff the unmodified ``before`` mesh already has a non-adjacent tri-tri intersection near p_bl."""
    near = np.flatnonzero(
        (b_all_tmax[:, 0] >= p_bl[0] - radius) & (b_all_tmin[:, 0] <= p_bl[0] + radius)
        & (b_all_tmax[:, 1] >= p_bl[1] - radius) & (b_all_tmin[:, 1] <= p_bl[1] + radius)
        & (b_all_tmax[:, 2] >= p_bl[2] - radius) & (b_all_tmin[:, 2] <= p_bl[2] + radius)
    )
    if len(near) < 2:
        return False
    if len(near) > max_candidates:
        ctrs = (b_all_tmin[near] + b_all_tmax[near]) * 0.5
        d2 = np.sum((ctrs - p_bl[None, :]) ** 2, axis=1)
        near = near[np.argsort(d2)[:max_candidates]]
    nb = len(near)
    for i in range(nb):
        fi = int(near[i])
        vi = fb[fi]
        a0, a1, a2 = vb_bl[vi[0]], vb_bl[vi[1]], vb_bl[vi[2]]
        vi_set = (int(vi[0]), int(vi[1]), int(vi[2]))
        for j in range(i + 1, nb):
            fj = int(near[j])
            vj = fb[fj]
            if int(vj[0]) in vi_set or int(vj[1]) in vi_set or int(vj[2]) in vi_set:
                continue
            if (
                b_all_tmax[fi, 0] >= b_all_tmin[fj, 0] and b_all_tmax[fj, 0] >= b_all_tmin[fi, 0]
                and b_all_tmax[fi, 1] >= b_all_tmin[fj, 1] and b_all_tmax[fj, 1] >= b_all_tmin[fi, 1]
                and b_all_tmax[fi, 2] >= b_all_tmin[fj, 2] and b_all_tmax[fj, 2] >= b_all_tmin[fi, 2]
            ):
                if _tri_tri_intersect_single(a0, a1, a2, vb_bl[vj[0]], vb_bl[vj[1]], vb_bl[vj[2]]):
                    return True
    return False


def _pts_in_aabb(pts: np.ndarray, bmin: np.ndarray, bmax: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    return (
        (pts[:, 0] >= bmin[0] - eps) & (pts[:, 0] <= bmax[0] + eps)
        & (pts[:, 1] >= bmin[1] - eps) & (pts[:, 1] <= bmax[1] + eps)
        & (pts[:, 2] >= bmin[2] - eps) & (pts[:, 2] <= bmax[2] + eps)
    )


def _spatial_max_nearest_distance(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    cell_size: float,
    max_samples: int = 8000,
) -> float:
    """Fast O(N) spatial-hash nearest-point distance upper bound (zero SciPy, zero O(N*M))."""
    if len(src_pts) == 0:
        return 0.0
    if len(dst_pts) == 0:
        return float("inf")

    if len(src_pts) > max_samples:
        idx = np.linspace(0, len(src_pts) - 1, max_samples, dtype=int)
        src_pts = src_pts[idx]

    cs = max(cell_size, 1e-5)
    origin = np.minimum(src_pts.min(axis=0), dst_pts.min(axis=0))
    d_cell = np.floor((dst_pts - origin) / cs).astype(np.int64)
    # Build cell -> array of destination indices (fast exact check across 27 neighboring cells)
    buckets: dict[tuple[int, int, int], list[int]] = {}
    for i, (cx, cy, cz) in enumerate(d_cell.tolist()):
        buckets.setdefault((cx, cy, cz), []).append(i)

    s_cell = np.floor((src_pts - origin) / cs).astype(np.int64)
    max_d = 0.0
    for si in range(len(src_pts)):
        p = src_pts[si]
        sx, sy, sz = int(s_cell[si, 0]), int(s_cell[si, 1]), int(s_cell[si, 2])
        best_sq = float("inf")
        # Check home cell first (instant exact match for unchanged vertices!)
        home = buckets.get((sx, sy, sz))
        if home is not None:
            diff = dst_pts[home] - p
            d2 = float(np.min(np.sum(diff * diff, axis=1)))
            if d2 < best_sq:
                best_sq = d2
        if best_sq > 1e-12:
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        if dx == 0 and dy == 0 and dz == 0:
                            continue
                        nb = buckets.get((sx + dx, sy + dy, sz + dz))
                        if nb is None:
                            continue
                        diff = dst_pts[nb] - p
                        d2 = float(np.min(np.sum(diff * diff, axis=1)))
                        if d2 < best_sq:
                            best_sq = d2
        if best_sq == float("inf"):
            return float("inf")
        d = float(best_sq ** 0.5)
        if d > max_d:
            max_d = d
    return max_d


def compute_spatial_protected_evaluation(
    *,
    before_mesh_path: str | Path,
    after_mesh_path: str | Path,
    original_mesh_path: str | Path | None = None,
    protected_regions: list[ProtectedRegionSpec] | None = None,
    before_geo: GeometryInspectionResult | None = None,
    after_geo: GeometryInspectionResult | None = None,
    before_silhouettes: dict[str, Path] | None = None,
    after_silhouettes: dict[str, Path] | None = None,
    target_bboxes_by_view: dict[str, list[float]] | None = None,
    target_region_aabb_blender: list[list[float]] | None = None,
    extra_target_aabbs_blender: list[list[list[float]]] | None = None,
    protected_mask_iou_min: float = 0.995,
    max_locked_displacement_norm: float = 1e-4,
) -> ProtectedRegionEvaluation:
    """Verify protected regions, unrelated masks, and intentional components via spatial correspondence."""
    failures: list[str] = []
    vb_g, _fb, _, _ = load_combined_raw_mesh(Path(before_mesh_path))
    va_g, _fa, _, _ = load_combined_raw_mesh(Path(after_mesh_path))
    if len(vb_g) == 0 or len(va_g) == 0:
        return ProtectedRegionEvaluation(intact=False, failure_reasons=["empty_mesh_during_protected_check"])

    vb_bl = gltf_to_blender(vb_g)
    va_bl = gltf_to_blender(va_g)
    diag = max(1e-6, float(np.linalg.norm(vb_bl.max(axis=0) - vb_bl.min(axis=0))))
    cell_size = max(1e-4, diag * 0.02)

    # When authorized residual stub/fragment deletion runs, exclude ONLY the vertices belonging
    # to small disconnected components (<15% total area) whose entire AABB sits inside an
    # extra_target_aabbs_blender box so deleting an overlapping stub does not report inf on the
    # untouched protected main body.
    vb_eval = vb_bl
    if extra_target_aabbs_blender:
        try:
            from forge3d.refinement.residuals import _extract_per_object_geometric_components

            b_comps = _extract_per_object_geometric_components(Path(before_mesh_path))
            tot_area = max(1e-8, sum(c["area"] for c in b_comps))
            ex_boxes: list[tuple[np.ndarray, np.ndarray]] = []
            for eb in extra_target_aabbs_blender:
                if len(eb) == 2:
                    ep0 = np.asarray(eb[0], dtype=np.float64)
                    ep1 = np.asarray(eb[1], dtype=np.float64)
                    ex_boxes.append((np.minimum(ep0, ep1), np.maximum(ep0, ep1)))
            stub_pts_list = []
            for comp in b_comps[1:]:
                if (comp["area"] / tot_area) >= 0.15:
                    continue
                if any(
                    bool(np.all(comp["bmin"] >= eb0 - 3e-3) and np.all(comp["bmax"] <= eb1 + 3e-3))
                    for eb0, eb1 in ex_boxes
                ):
                    stub_pts_list.append(comp["pts_bl"])
            if stub_pts_list:
                q_eps = 1e-5
                stub_all = np.vstack(stub_pts_list)
                q_stub = set(map(tuple, np.floor(stub_all / q_eps + 0.5).astype(np.int64).tolist()))
                q_vb = np.floor(vb_bl / q_eps + 0.5).astype(np.int64).tolist()
                keep_mask = np.array([tuple(row) not in q_stub for row in q_vb], dtype=bool)
                if np.any(keep_mask):
                    vb_eval = vb_bl[keep_mask]
        except Exception:
            vb_eval = vb_bl

    region_disps: dict[str, float] = {}
    worst_disp_norm = 0.0

    for preg in protected_regions or []:
        if len(preg.bounds_3d_blender) != 2:
            continue
        p0 = np.asarray(preg.bounds_3d_blender[0], dtype=np.float64)
        p1 = np.asarray(preg.bounds_3d_blender[1], dtype=np.float64)
        bmin, bmax = np.minimum(p0, p1), np.maximum(p0, p1)
        src_mask = _pts_in_aabb(vb_eval, bmin, bmax, eps=1e-4)
        dst_mask = _pts_in_aabb(va_bl, bmin, bmax, eps=max(1e-3, diag * 0.02))
        src_pts = vb_eval[src_mask]
        dst_pts = va_bl[dst_mask] if np.any(dst_mask) else va_bl
        if len(src_pts) == 0:
            region_disps[preg.label] = 0.0
            continue
        max_d = _spatial_max_nearest_distance(src_pts, dst_pts, cell_size=cell_size)
        disp_norm = max_d / diag
        # Also verify no protected volume vanished (compare reverse count/area)
        if np.sum(dst_mask) < max(1, int(len(src_pts) * 0.85)):
            disp_norm = max(disp_norm, 1.0)
        region_disps[preg.label] = round(disp_norm, 6)
        worst_disp_norm = max(worst_disp_norm, disp_norm)
        tol = min(preg.tolerance_displacement_norm, max_locked_displacement_norm)
        if preg.hard_lock and disp_norm > tol:
            failures.append(f"protected_region_damaged:{preg.label}({disp_norm:.6f}>{tol:.6f})")

    # Check 2D silhouette mask invariance strictly OUTSIDE target bboxes
    view_ious: dict[str, float] = {}
    min_mask_iou: float | None = None
    if before_silhouettes and after_silhouettes:
        for view, bp in before_silhouettes.items():
            ap = after_silhouettes.get(view)
            if ap is None or not Path(bp).exists() or not Path(ap).exists():
                continue
            mb = extract_foreground_mask(bp)
            ma = extract_foreground_mask(ap)
            if mb.shape != ma.shape:
                ma = cv2.resize(ma.astype(np.uint8) * 255, (mb.shape[1], mb.shape[0]), interpolation=cv2.INTER_NEAREST) > 127
            eval_mask = np.ones(mb.shape, dtype=bool)
            tbox = (target_bboxes_by_view or {}).get(view)
            if tbox is not None and len(tbox) == 4:
                h, w = mb.shape
                x0 = max(0, int((tbox[0] - 0.025) * w))
                y0 = max(0, int((tbox[1] - 0.025) * h))
                x1 = min(w, int((tbox[2] + 0.025) * w) + 1)
                y1 = min(h, int((tbox[3] + 0.025) * h) + 1)
                eval_mask[y0:y1, x0:x1] = False
            b_out = mb & eval_mask
            a_out = ma & eval_mask
            union = int(np.sum(b_out | a_out))
            inter = int(np.sum(b_out & a_out))
            viou = (float(inter) / float(union)) if union > 0 else 1.0
            view_ious[view] = round(viou, 5)
            min_mask_iou = viou if min_mask_iou is None else min(min_mask_iou, viou)
            if viou < protected_mask_iou_min:
                failures.append(f"protected_mask_iou_breached:{view}({viou:.4f}<{protected_mask_iou_min:.4f})")

    # Spatial component preservation check (all non-target intentional components >= 0.5% faces)
    # Use geometric_components fallback via raw vertices so flat-shaded GLB splits aren't miscounted as lost parts
    preserved_cnt = 0
    lost_labels: list[str] = []
    if before_geo is not None and after_geo is not None and len(before_geo.components) > 1:
        target_boxes_bl: list[tuple[np.ndarray, np.ndarray]] = []
        if target_region_aabb_blender and len(target_region_aabb_blender) == 2:
            p0 = np.asarray(target_region_aabb_blender[0], dtype=np.float64)
            p1 = np.asarray(target_region_aabb_blender[1], dtype=np.float64)
            target_boxes_bl.append((np.minimum(p0, p1), np.maximum(p0, p1)))
        for eb in extra_target_aabbs_blender or []:
            if len(eb) == 2:
                ep0 = np.asarray(eb[0], dtype=np.float64)
                ep1 = np.asarray(eb[1], dtype=np.float64)
                target_boxes_bl.append((np.minimum(ep0, ep1), np.maximum(ep0, ep1)))
        for comp in before_geo.components:
            if comp.is_small_floater:
                continue
            c_min_bl = gltf_to_blender(np.asarray([comp.bounds_min], dtype=np.float64))[0]
            c_max_bl = gltf_to_blender(np.asarray([comp.bounds_max], dtype=np.float64))[0]
            bmin_c, bmax_c = np.minimum(c_min_bl, c_max_bl), np.maximum(c_min_bl, c_max_bl)
            if any(bool(np.all(bmax_c >= tb_min - 1e-3) and np.all(tb_max >= bmin_c - 1e-3)) for tb_min, tb_max in target_boxes_bl):
                continue  # Intentional target component or explicitly authorized residual box being removed
            # Check surface presence of this component inside its Blender AABB in the new mesh
            dst_in = _pts_in_aabb(va_bl, bmin_c, bmax_c, eps=max(1e-3, diag * 0.01))
            if int(np.sum(dst_in)) >= max(1, int(comp.vertex_count * 0.80)):
                preserved_cnt += 1
            else:
                lost_labels.append(f"comp_{comp.component_id}({comp.face_count}f)")
                failures.append(f"intentional_component_lost:comp_{comp.component_id}")

    return ProtectedRegionEvaluation(
        intact=(len(failures) == 0),
        protected_mask_iou=round(min_mask_iou, 5) if min_mask_iou is not None else None,
        view_mask_ious=view_ious,
        max_locked_displacement_norm=round(worst_disp_norm, 6),
        locked_region_displacements=region_disps,
        preserved_component_count=preserved_cnt,
        lost_component_labels=lost_labels,
        failure_reasons=failures,
    )


def _count_total_openings(comparison: ReferenceComparisonSummary | None) -> int:
    if comparison is None:
        return 0
    return sum(len(v.opening_regions) for v in comparison.views)


def _target_metric_pair(
    operation_name: str,
    before_geo: GeometryInspectionResult,
    after_geo: GeometryInspectionResult,
    before_comp: ReferenceComparisonSummary | None,
    after_comp: ReferenceComparisonSummary | None,
    primary_view: str = "",
) -> tuple[str, float, float, bool]:
    """Return (metric_name, before_val, after_val, improved_bool) using strict per-op rules."""
    if operation_name == "clean_degenerate_geometry":
        b, a = float(before_geo.degenerate_triangle_count), float(after_geo.degenerate_triangle_count)
        return "degenerate_triangle_count", b, a, (a < b)

    if operation_name == "remove_doubles_safe":
        b, a = float(before_geo.duplicate_vertex_count), float(after_geo.duplicate_vertex_count)
        return "duplicate_vertex_count", b, a, (a < b)

    if operation_name == "recalculate_normals":
        b = float(before_geo.geometric_inconsistent_normal_edge_count or before_geo.inconsistent_normal_edge_count)
        a = float(after_geo.geometric_inconsistent_normal_edge_count if before_geo.geometric_inconsistent_normal_edge_count else after_geo.inconsistent_normal_edge_count)
        return "inconsistent_normal_edge_count", b, a, (a < b)

    if operation_name == "fill_small_holes":
        b = float(before_geo.geometric_boundary_loop_count or before_geo.boundary_loop_count)
        a = float(after_geo.geometric_boundary_loop_count if before_geo.geometric_boundary_loop_count else after_geo.boundary_loop_count)
        return "boundary_loop_count", b, a, (a < b)

    if operation_name == "remove_small_floaters_guarded":
        b = float(before_geo.geometric_small_floater_count or before_geo.small_floater_count)
        a = float(after_geo.geometric_small_floater_count if before_geo.geometric_small_floater_count else after_geo.small_floater_count)
        return "small_floater_count", b, a, (a < b)

    if operation_name == "clean_boolean_residual_fragments":
        b = float(before_geo.geometric_disconnected_components or before_geo.disconnected_components)
        a = float(after_geo.geometric_disconnected_components or after_geo.disconnected_components)
        return "geometric_disconnected_components", b, a, (a < b)

    if operation_name == "deform_localized_region":
        if before_comp is not None and after_comp is not None:
            b_iou = float(before_comp.mean_silhouette_iou or 0.0)
            a_iou = float(after_comp.mean_silhouette_iou or 0.0)
            if primary_view:
                bv = next((v for v in before_comp.views if v.view == primary_view), None)
                av = next((v for v in after_comp.views if v.view == primary_view), None)
                if bv is not None and av is not None:
                    b_viou, a_viou = float(bv.silhouette_iou), float(av.silhouette_iou)
                    return "primary_view_silhouette_iou", b_viou, a_viou, (
                        ((a_viou - b_viou) >= 0.008 and (a_iou - b_iou) > 0.002)
                        or ((a_viou - b_viou) >= 0.004 and (a_iou - b_iou) >= 0.008)
                        or ((a_viou - b_viou) >= 0.002 and (a_iou - b_iou) >= 0.002)
                    )
            return "mean_silhouette_iou", b_iou, a_iou, ((a_iou - b_iou) >= 0.002)
        return "deform_silhouette_iou", 0.0, 0.0, False

    if operation_name == "relax_and_smooth_region":
        if before_comp is not None and after_comp is not None:
            b_iou = float(before_comp.mean_silhouette_iou or 0.0)
            a_iou = float(after_comp.mean_silhouette_iou or 0.0)
            return "mean_silhouette_iou", b_iou, a_iou, (a_iou >= b_iou - 0.0005)
        return "relax_surface_continuity", 0.0, 0.0, True

    if operation_name == "blend_seam_and_cleanup_residual":
        if before_comp is not None and after_comp is not None:
            b_iou = float(before_comp.mean_silhouette_iou or 0.0)
            a_iou = float(after_comp.mean_silhouette_iou or 0.0)
            if primary_view:
                bv = next((v for v in before_comp.views if v.view == primary_view), None)
                av = next((v for v in after_comp.views if v.view == primary_view), None)
                if bv is not None and av is not None:
                    return "primary_view_silhouette_iou", float(bv.silhouette_iou), float(av.silhouette_iou), (
                        (float(av.silhouette_iou) > float(bv.silhouette_iou) + 0.0005 and a_iou >= b_iou - 0.0005)
                        or (float(av.silhouette_iou) >= float(bv.silhouette_iou) and a_iou >= b_iou)
                    )
            return "mean_silhouette_iou", b_iou, a_iou, (a_iou >= b_iou)
        return "seam_cleanup_iou", 0.0, 0.0, False

    if operation_name == "boolean_carve_region":
        if before_comp is not None and after_comp is not None:
            b_open = _count_total_openings(before_comp)
            a_open = _count_total_openings(after_comp)
            if b_open > 0:
                b_iou = float(before_comp.mean_silhouette_iou or 0.0)
                a_iou = float(after_comp.mean_silhouette_iou or 0.0)
                return "filled_openings_and_iou", float(b_open), float(a_open), (a_open < b_open and a_iou >= b_iou - 0.002)
            # Excess / duplicated asymmetry carve: require measurable IoU gain on primary view & global mean
            b_iou = float(before_comp.mean_silhouette_iou or 0.0)
            a_iou = float(after_comp.mean_silhouette_iou or 0.0)
            if primary_view:
                bv = next((v for v in before_comp.views if v.view == primary_view), None)
                av = next((v for v in after_comp.views if v.view == primary_view), None)
                if bv is not None and av is not None:
                    b_viou, a_viou = float(bv.silhouette_iou), float(av.silhouette_iou)
                    return "primary_view_silhouette_iou", b_viou, a_viou, ((a_viou - b_viou) >= 0.015 and a_iou > b_iou)
            return "mean_silhouette_iou", b_iou, a_iou, ((a_iou - b_iou) >= 0.01)
        return "boolean_carve_iou", 0.0, 0.0, False

    return "unknown_metric", 0.0, 0.0, False


def evaluate_repair_candidate(
    *,
    operation_name: str,
    cluster: DefectCluster,
    before_geo: GeometryInspectionResult,
    after_geo: GeometryInspectionResult,
    original_geo: GeometryInspectionResult,
    before_mesh_path: str | Path,
    after_mesh_path: str | Path,
    original_mesh_path: str | Path,
    before_comp: ReferenceComparisonSummary | None = None,
    after_comp: ReferenceComparisonSummary | None = None,
    original_comp: ReferenceComparisonSummary | None = None,
    protected_regions: list[ProtectedRegionSpec] | None = None,
    before_silhouettes: dict[str, Path] | None = None,
    after_silhouettes: dict[str, Path] | None = None,
    after_renders: Any | None = None,
    reference_paths: dict[str, Path] | None = None,
    target_bboxes_by_view: dict[str, list[float]] | None = None,
    target_region_aabb_blender: list[list[float]] | None = None,
    extra_target_aabbs_blender: list[list[list[float]]] | None = None,
    global_iou_delta_min: float = -0.005,
    protected_mask_iou_min: float = 0.995,
    max_locked_displacement_norm: float = 1e-4,
    allow_partial_repair_acceptance: bool = True,
    deform_diagnostics: dict[str, Any] | None = None,
) -> AcceptanceVerdict:
    """Evaluate all mandatory acceptance categories independently and classify exact RepairOutcome."""
    checks: list[CategoryCheckResult] = []
    rejections: list[str] = []

    def _add(key: str, label: str, passed: bool, measured: str, threshold: str, detail: str = "") -> None:
        checks.append(
            CategoryCheckResult(
                key=key,
                label=label,
                passed=passed,
                mandatory=True,
                measured_value=measured,
                threshold=threshold,
                detail=detail,
            )
        )
        if not passed:
            rejections.append(f"{key}:{detail or f'{measured} (req {threshold})'}")

    # Helper to use geometric topology when populated, falling back to raw counts
    def _g_nm(g: GeometryInspectionResult) -> int:
        return g.geometric_non_manifold_edge_count if g.geometric_vertex_count > 0 else g.non_manifold_edge_count

    def _g_bd_e(g: GeometryInspectionResult) -> int:
        return g.geometric_boundary_edge_count if g.geometric_vertex_count > 0 else g.boundary_edge_count

    def _g_bd_l(g: GeometryInspectionResult) -> int:
        return g.geometric_boundary_loop_count if g.geometric_vertex_count > 0 else g.boundary_loop_count

    def _g_comp(g: GeometryInspectionResult) -> int:
        return g.geometric_disconnected_components if g.geometric_vertex_count > 0 else g.disconnected_components

    def _g_bad_n(g: GeometryInspectionResult) -> int:
        return g.geometric_inconsistent_normal_edge_count if g.geometric_vertex_count > 0 else g.inconsistent_normal_edge_count

    # 1. Target defect measurably improved
    m_name, m_bef, m_aft, improved = _target_metric_pair(
        operation_name, before_geo, after_geo, before_comp, after_comp, primary_view=cluster.primary_view
    )
    _add(
        "target_defect_improved",
        "Target Defect Improvement",
        improved,
        f"{m_bef:.4f} -> {m_aft:.4f}",
        "strict improvement",
        f"{m_name} did not improve" if not improved else f"{m_name} improved",
    )

    # 2. Topology integrity
    topo_ok = bool(after_geo.valid and not after_geo.is_empty and after_geo.face_count > 0)
    _add(
        "topology_integrity_ok",
        "Topology Integrity",
        topo_ok,
        f"valid={after_geo.valid}, faces={after_geo.face_count}",
        "valid=True, faces>0",
        "invalid or empty output mesh" if not topo_ok else "",
    )

    # 3. Non-manifold regression (geometric topology, vs before AND original)
    bnm, anm, onm = _g_nm(before_geo), _g_nm(after_geo), _g_nm(original_geo)
    nm_ok = (anm <= bnm) and (anm <= onm)
    _add(
        "no_non_manifold_regression",
        "Non-Manifold Regression (Geometric)",
        nm_ok,
        f"{bnm} -> {anm} (orig={onm})",
        "<= before & <= orig",
        "non-manifold edges increased" if not nm_ok else "",
    )

    # 3b. Boundary loops & hole-punching regression (distinguishes true holes from GLB render splits!)
    bbe, abe, obe = _g_bd_e(before_geo), _g_bd_e(after_geo), _g_bd_e(original_geo)
    bbl, abl, obl = _g_bd_l(before_geo), _g_bd_l(after_geo), _g_bd_l(original_geo)
    bd_ok = (abe <= bbe) and (abl <= bbl) and (abe <= obe) and (abl <= obl)
    _add(
        "no_boundary_loop_regression",
        "Boundary Loops / No Holes Punched",
        bd_ok,
        f"edges {bbe}->{abe}, loops {bbl}->{abl} (orig {obe}/{obl})",
        "<= before & <= orig",
        f"new boundary opening/hole created ({bbe}->{abe} edges, {bbl}->{abl} loops)" if not bd_ok else "",
    )

    # 3c. Unintended new disconnected components
    bcmp, acmp = _g_comp(before_geo), _g_comp(after_geo)
    new_comp_ok = acmp <= bcmp
    _add(
        "no_unintended_new_components",
        "No New Disconnected Components",
        new_comp_ok,
        f"{bcmp} -> {acmp}",
        "<= before",
        f"created {acmp - bcmp} unintended disconnected component(s)" if not new_comp_ok else "",
    )

    # 4. Degenerate geometry regression (vs before AND original)
    deg_ok = (
        after_geo.degenerate_triangle_count <= before_geo.degenerate_triangle_count
        and after_geo.degenerate_triangle_count <= original_geo.degenerate_triangle_count
    )
    _add(
        "no_degenerate_regression",
        "Degenerate Geometry",
        deg_ok,
        f"{before_geo.degenerate_triangle_count} -> {after_geo.degenerate_triangle_count} (orig={original_geo.degenerate_triangle_count})",
        "<= before & <= orig",
        "degenerate triangles increased" if not deg_ok else "",
    )

    # 5. Invalid (NaN/Inf) coordinates
    inv_ok = after_geo.invalid_coordinate_count == 0
    _add(
        "no_invalid_coordinates",
        "Invalid Coordinates",
        inv_ok,
        str(after_geo.invalid_coordinate_count),
        "== 0",
        "NaN/Inf coordinates present" if not inv_ok else "",
    )

    # 5b. Shading, attribute & export fidelity check (prevents silent GLB vertex explosion / lost UVs/mats)
    rv_bef = before_geo.render_vertex_count or before_geo.vertex_count
    rv_aft = after_geo.render_vertex_count or after_geo.vertex_count
    is_hygiene_op = operation_name in (
        "clean_degenerate_geometry",
        "remove_doubles_safe",
        "recalculate_normals",
        "fill_small_holes",
        "remove_small_floaters_guarded",
    )
    rv_ok = True
    fid_reasons: list[str] = []
    if is_hygiene_op and rv_bef > 0 and rv_aft > int(rv_bef * 1.15) + 16:
        rv_ok = False
        fid_reasons.append(f"render_vertex_inflation({rv_bef}->{rv_aft})")
    if before_geo.has_uv_attr and not after_geo.has_uv_attr:
        rv_ok = False
        fid_reasons.append("lost_uv_attribute")
    if before_geo.material_names and not after_geo.material_names:
        rv_ok = False
        fid_reasons.append("lost_material_assignments")
    bn_b, bn_a = _g_bad_n(before_geo), _g_bad_n(after_geo)
    if bn_a > bn_b:
        rv_ok = False
        fid_reasons.append(f"winding_regressed({bn_b}->{bn_a})")
    _add(
        "shading_and_export_fidelity_ok",
        "Shading & Export Fidelity",
        rv_ok,
        f"render_v={rv_bef}->{rv_aft}, uv={after_geo.has_uv_attr}, nrm={after_geo.has_vertex_normals_attr}, bad_n={bn_b}->{bn_a}",
        "no >15% bloat, preserve UVs/mats/winding",
        "; ".join(fid_reasons),
    )

    # 6. Self-intersections (when measured on both): strictly forbid ANY new SI on SI-free meshes
    # and ANY new SI zone outside preexisting overlapping seams on multi-part assemblies.
    if before_geo.self_intersection_pair_count is not None and after_geo.self_intersection_pair_count is not None:
        b_si = int(before_geo.self_intersection_pair_count)
        a_si = int(after_geo.self_intersection_pair_count)
        si_detail = ""
        if a_si <= b_si:
            si_ok = True
        elif b_si == 0:
            si_ok = False
            si_detail = f"introduced {a_si} new self-intersection(s) on clean mesh"
        elif a_si > max(b_si + 6, int(b_si * 1.75)):
            si_ok = False
            si_detail = f"self_intersection_count_exploded ({b_si}->{a_si})"
        else:
            # Check spatial locality of every after SI face centroid against before SI face centroids
            si_ok = False
            try:
                vb_g, fb, _, _ = load_combined_raw_mesh(Path(before_mesh_path))
                va_g, fa, _, _ = load_combined_raw_mesh(Path(after_mesh_path))
                b_idxs = [i for i in before_geo.self_intersection_face_indices if 0 <= i < len(fb)]
                a_idxs = [i for i in after_geo.self_intersection_face_indices if 0 <= i < len(fa)]
                if b_idxs and a_idxs and len(vb_g) > 0 and len(va_g) > 0:
                    vb_bl = gltf_to_blender(vb_g)
                    b_all_tris = vb_bl[fb]
                    b_all_tmin = b_all_tris.min(axis=1)
                    b_all_tmax = b_all_tris.max(axis=1)

                    b_tmins = b_all_tmin[b_idxs[:1000]]
                    b_tmaxs = b_all_tmax[b_idxs[:1000]]
                    a_pts = gltf_to_blender(va_g[fa[a_idxs[:1000]]].mean(axis=1))
                    diag = max(1e-6, float(np.linalg.norm(vb_g.max(axis=0) - vb_g.min(axis=0))))
                    max_d = 0.0
                    unmatched_far = False
                    preexisting_verified = 0
                    for p in a_pts:
                        dx = np.maximum(0.0, np.maximum(b_tmins[:, 0] - p[0], p[0] - b_tmaxs[:, 0]))
                        dy = np.maximum(0.0, np.maximum(b_tmins[:, 1] - p[1], p[1] - b_tmaxs[:, 1]))
                        dz = np.maximum(0.0, np.maximum(b_tmins[:, 2] - p[2], p[2] - b_tmaxs[:, 2]))
                        min_d = float(np.min(np.sqrt(dx * dx + dy * dy + dz * dz)))
                        if min_d <= 0.03 * diag:
                            if min_d > max_d:
                                max_d = min_d
                        elif _preexisting_intersection_near_point(
                            p, vb_bl, fb, b_all_tmin, b_all_tmax, radius=0.02 * diag
                        ):
                            preexisting_verified += 1
                        else:
                            if min_d > max_d:
                                max_d = min_d
                            unmatched_far = True
                            break
                    if not unmatched_far:
                        si_ok = True
                        si_detail = (
                            f"localized_seam_retriangulation_only (max_d={max_d / diag:.4f}*diag, "
                            f"preexisting_verified={preexisting_verified})"
                        )
                    else:
                        si_detail = f"new_self_intersection_zone_created (max_d={max_d / diag:.4f}*diag>0.03)"
                else:
                    si_detail = "self-intersections increased (could not verify spatial locality)"
            except Exception as si_exc:
                si_detail = f"self-intersections increased ({si_exc})"
        _add(
            "no_self_intersection_regression",
            "Self-Intersections",
            si_ok,
            f"{b_si} -> {a_si}",
            "0 new SI zones",
            si_detail,
        )
    else:
        _add(
            "no_self_intersection_regression",
            "Self-Intersections",
            True,
            "skipped(budget)",
            "<= before",
            "not measured within face budget",
        )

    # 7 & 10. Spatial protected-region preservation & intentional component preservation
    prot_eval = compute_spatial_protected_evaluation(
        before_mesh_path=before_mesh_path,
        after_mesh_path=after_mesh_path,
        original_mesh_path=original_mesh_path,
        protected_regions=protected_regions,
        before_geo=before_geo,
        after_geo=after_geo,
        before_silhouettes=before_silhouettes,
        after_silhouettes=after_silhouettes,
        target_bboxes_by_view=target_bboxes_by_view,
        target_region_aabb_blender=target_region_aabb_blender,
        extra_target_aabbs_blender=extra_target_aabbs_blender,
        protected_mask_iou_min=protected_mask_iou_min,
        max_locked_displacement_norm=max_locked_displacement_norm,
    )
    prot_ok = not any(
        r.startswith("protected_region_damaged:") or r.startswith("protected_mask_iou_breached:")
        for r in prot_eval.failure_reasons
    )
    _add(
        "protected_region_intact",
        "Protected-Region Preservation",
        prot_ok,
        f"disp={prot_eval.max_locked_displacement_norm:.6f}, mask_iou={prot_eval.protected_mask_iou}",
        f"disp<={max_locked_displacement_norm}, iou>={protected_mask_iou_min}",
        "; ".join(r for r in prot_eval.failure_reasons if r.startswith("protected_")) if not prot_ok else "",
    )

    comp_ok = len(prot_eval.lost_component_labels) == 0
    _add(
        "intentional_components_preserved",
        "Intentional Components",
        comp_ok,
        f"preserved={prot_eval.preserved_component_count}, lost={len(prot_eval.lost_component_labels)}",
        "lost == 0",
        f"lost components: {prot_eval.lost_component_labels}" if not comp_ok else "",
    )

    # 8. Unrelated geometry change limits (operation-specific)
    face_drop = float(before_geo.face_count - after_geo.face_count) / float(max(1, before_geo.face_count))
    area_delta = abs(after_geo.surface_area - before_geo.surface_area) / max(1e-6, before_geo.surface_area)
    if operation_name == "clean_degenerate_geometry":
        unrel_ok = face_drop <= 0.01 and area_delta <= 0.005
        thresh_txt = "face_drop<=1%, area_d<=0.5%"
    elif operation_name == "remove_doubles_safe":
        unrel_ok = face_drop <= 0.01 and area_delta <= 0.005
        thresh_txt = "face_drop<=1%, area_d<=0.5%"
    elif operation_name == "recalculate_normals":
        unrel_ok = abs(face_drop) <= 0.001 and area_delta <= 0.001
        thresh_txt = "face_drop<=0.1%, area_d<=0.1%"
    elif operation_name == "fill_small_holes":
        unrel_ok = area_delta <= 0.05
        thresh_txt = "area_d<=5%"
    elif operation_name == "remove_small_floaters_guarded":
        unrel_ok = face_drop <= 0.02 and area_delta <= 0.02
        thresh_txt = "face_drop<=2%, area_d<=2%"
    else:
        # boolean_carve_region, deform_localized_region, relax_and_smooth_region, blend_seam_and_cleanup_residual
        if operation_name == "deform_localized_region":
            allow_sub = bool((deform_diagnostics or {}).get("adaptive_subdivided", False))
            if allow_sub:
                unrel_ok = (
                    after_geo.face_count >= before_geo.face_count
                    and after_geo.face_count <= int(before_geo.face_count * 1.35) + 8
                    and area_delta <= 0.35
                )
                thresh_txt = "adaptive_subdivide<=35% faces, area_d<=35%"
            else:
                unrel_ok = after_geo.face_count == before_geo.face_count and area_delta <= 0.35
                thresh_txt = "topology preserved, area_d<=35%"
        elif operation_name == "relax_and_smooth_region":
            unrel_ok = after_geo.face_count == before_geo.face_count and area_delta <= 0.05
            thresh_txt = "topology preserved, area_d<=5%"
        elif operation_name == "blend_seam_and_cleanup_residual":
            unrel_ok = after_geo.face_count >= max(4, int(before_geo.face_count * 0.25)) and area_delta <= 0.35
            thresh_txt = "no collapse (faces>=25%, area_d<=35%)"
        else:
            unrel_ok = after_geo.face_count >= max(4, int(before_geo.face_count * 0.25)) and area_delta <= 0.50
            thresh_txt = "no collapse (faces>=25%, area_d<=50%)"
    _add(
        "unrelated_geometry_unchanged",
        "Unrelated Geometry Bounds",
        unrel_ok,
        f"face_drop={face_drop * 100:.2f}%, area_d={area_delta * 100:.2f}%",
        thresh_txt,
        f"exceeded bounds ({face_drop * 100:.2f}% faces, {area_delta * 100:.2f}% area)" if not unrel_ok else "",
    )

    # 9. Multi-view reference consistency
    if before_comp is not None and after_comp is not None and before_comp.mean_silhouette_iou is not None and after_comp.mean_silhouette_iou is not None:
        iou_delta = float(after_comp.mean_silhouette_iou) - float(before_comp.mean_silhouette_iou)
        worst_view_d = 0.0
        for bv in before_comp.views:
            av = next((v for v in after_comp.views if v.view == bv.view), None)
            if av is not None:
                worst_view_d = min(worst_view_d, float(av.silhouette_iou) - float(bv.silhouette_iou))
        worst_limit = -0.008 if operation_name == "deform_localized_region" else -0.015
        mv_ok = (iou_delta >= global_iou_delta_min) and (worst_view_d >= worst_limit)
        _add(
            "multiview_reference_consistent",
            "Multi-View Reference Consistency",
            mv_ok,
            f"mean_iou_d={iou_delta:+.4f}, worst_view_d={worst_view_d:+.4f}",
            f"mean>={global_iou_delta_min:+.3f}, worst>={worst_limit:+.3f}",
            "silhouette consistency regressed" if not mv_ok else "",
        )
    else:
        _add(
            "multiview_reference_consistent",
            "Multi-View Reference Consistency",
            True,
            "n/a(no_refs)",
            f"mean>={global_iou_delta_min:+.3f}",
            "no reference comparison provided",
        )

    # 11. Cumulative drift check against immutable original (geometric topology + IoU)
    drift_ok = True
    drift_detail = ""
    if original_comp is not None and after_comp is not None and original_comp.mean_silhouette_iou is not None and after_comp.mean_silhouette_iou is not None:
        orig_iou_d = float(after_comp.mean_silhouette_iou) - float(original_comp.mean_silhouette_iou)
        if orig_iou_d < global_iou_delta_min:
            drift_ok = False
            drift_detail = f"cumulative IoU drift vs original {orig_iou_d:+.4f}"
    if drift_ok and (
        _g_nm(after_geo) > _g_nm(original_geo)
        or after_geo.degenerate_triangle_count > original_geo.degenerate_triangle_count
        or _g_bd_l(after_geo) > _g_bd_l(original_geo)
    ):
        drift_ok = False
        drift_detail = "cumulative topology drift vs original"
    _add(
        "cumulative_drift_within_bounds",
        "Cumulative Drift vs Original",
        drift_ok,
        "ok" if drift_ok else drift_detail,
        "no net regression vs original",
        drift_detail,
    )

    # 12. Residual geometry & target discrepancy analysis (honest FULLY_REPAIRED vs IMPROVED_BUT_INCOMPLETE)
    residual_res: ResidualAnalysisResult | None = None
    if operation_name in ("boolean_carve_region", "clean_boolean_residual_fragments", "blend_seam_and_cleanup_residual"):
        res_before_comp = (original_comp or before_comp) if operation_name == "blend_seam_and_cleanup_residual" else before_comp
        residual_res = analyze_post_edit_residuals(
            before_mesh_path=before_mesh_path,
            after_mesh_path=after_mesh_path,
            before_geo=before_geo,
            after_geo=after_geo,
            before_comp=res_before_comp,
            after_comp=after_comp,
            after_renders=after_renders,
            reference_paths=reference_paths,
            target_bounds_blender=target_region_aabb_blender,
            target_bboxes_by_view=target_bboxes_by_view,
            protected_regions=protected_regions,
        )
        sliver_ok = residual_res.residual_sliver_count <= 8
        _add(
            "no_residual_slivers_regression",
            "Residual Slivers Check",
            sliver_ok,
            f"new_slivers={residual_res.residual_sliver_count}, unref_frags={len(residual_res.detached_unreferenced_fragments)}",
            "new_slivers<=8",
            "excessive new high-aspect sliver triangles in target region" if not sliver_ok else "",
        )

    # 13. Milestone 4B deformation-specific quality gates (inversion, edge distortion, volume drift, contour error)
    deform_metrics: dict[str, Any] = {}
    if before_comp is not None and after_comp is not None:
        b_bd = before_comp.mean_boundary_distance_norm
        a_bd = after_comp.mean_boundary_distance_norm
        if b_bd is not None and a_bd is not None:
            deform_metrics["contour_distance_mean_before"] = round(float(b_bd), 5)
            deform_metrics["contour_distance_mean_after"] = round(float(a_bd), 5)
        deform_metrics["mean_iou_delta"] = round(float((after_comp.mean_silhouette_iou or 0.0) - (before_comp.mean_silhouette_iou or 0.0)), 5)
        worst_d = 0.0
        for bv in before_comp.views:
            av = next((v for v in after_comp.views if v.view == bv.view), None)
            if av is not None:
                worst_d = min(worst_d, float(av.silhouette_iou) - float(bv.silhouette_iou))
        deform_metrics["worst_view_iou_delta"] = round(worst_d, 5)

    if operation_name == "deform_localized_region":
        vb_g, fb_d, _, _ = load_combined_raw_mesh(Path(before_mesh_path))
        va_g, fa_d, _, _ = load_combined_raw_mesh(Path(after_mesh_path))
        inv_cnt = 0
        collapse_cnt = 0
        max_stretch = 1.0
        min_shrink = 1.0
        vol_delta_ratio = 0.0
        if len(fb_d) == len(fa_d) and len(fb_d) > 0 and len(vb_g) == len(va_g):
            vb = gltf_to_blender(vb_g)
            va = gltf_to_blender(va_g)
            # Vectorized signed volume delta on closed meshes (order-invariant!)
            if before_geo.geometric_watertight or before_geo.watertight:
                vol_b = abs(float(np.sum(np.einsum("ij,ij->i", vb[fb_d[:, 0]], np.cross(vb[fb_d[:, 1]], vb[fb_d[:, 2]])) / 6.0)))
                vol_a = abs(float(np.sum(np.einsum("ij,ij->i", va[fa_d[:, 0]], np.cross(va[fa_d[:, 1]], va[fa_d[:, 2]])) / 6.0)))
                if vol_b > 1e-8:
                    vol_delta_ratio = (vol_a - vol_b) / vol_b

            if isinstance(deform_diagnostics, dict) and "inverted_faces_count" in deform_diagnostics:
                # Exact pre/post bmesh metrics captured before Blender GLB export re-indexes vertices/faces,
                # plus independent GLB-level degenerate & winding regression checks.
                inv_cnt = int(deform_diagnostics.get("inverted_faces_count", 0))
                collapse_cnt = int(deform_diagnostics.get("collapsed_faces_count", 0))
                max_stretch = float(deform_diagnostics.get("max_edge_stretch_ratio", 1.0))
                min_shrink = float(deform_diagnostics.get("min_edge_shrink_ratio", 1.0))
                inv_cnt += max(0, _g_bad_n(after_geo) - _g_bad_n(before_geo))
                collapse_cnt += max(0, after_geo.degenerate_triangle_count - before_geo.degenerate_triangle_count)
            elif np.array_equal(fb_d, fa_d):
                # Fallback ONLY when face/vertex ordering is verified identical (e.g., direct unit tests)
                diag_b = max(1e-6, float(np.linalg.norm(vb.max(axis=0) - vb.min(axis=0))))
                v_disp = np.linalg.norm(va - vb, axis=1)
                moved_f = (v_disp[fb_d[:, 0]] > 1e-6 * diag_b) | (v_disp[fb_d[:, 1]] > 1e-6 * diag_b) | (v_disp[fb_d[:, 2]] > 1e-6 * diag_b)
                if np.any(moved_f):
                    fm = fb_d[moved_f]
                    b0, b1, b2 = vb[fm[:, 0]], vb[fm[:, 1]], vb[fm[:, 2]]
                    a0, a1, a2 = va[fm[:, 0]], va[fm[:, 1]], va[fm[:, 2]]
                    nb = np.cross(b1 - b0, b2 - b0)
                    na = np.cross(a1 - a0, a2 - a0)
                    ab = 0.5 * np.linalg.norm(nb, axis=1)
                    aa = 0.5 * np.linalg.norm(na, axis=1)
                    valid_b = ab > 1e-6 * (diag_b * diag_b)
                    collapse_cnt = int(np.sum(valid_b & (aa < 1e-8 * (diag_b * diag_b))))
                    valid_both = valid_b & (aa > 1e-10)
                    if np.any(valid_both):
                        nb_u = nb[valid_both] / np.linalg.norm(nb[valid_both], axis=1, keepdims=True)
                        na_u = na[valid_both] / np.linalg.norm(na[valid_both], axis=1, keepdims=True)
                        dots = np.sum(nb_u * na_u, axis=1)
                        inv_cnt = int(np.sum(dots < -0.1))
                    for i0, i1 in ((0, 1), (1, 2), (2, 0)):
                        lb = np.linalg.norm(vb[fm[:, i1]] - vb[fm[:, i0]], axis=1)
                        la = np.linalg.norm(va[fm[:, i1]] - va[fm[:, i0]], axis=1)
                        ve = lb > 1e-6 * diag_b
                        if np.any(ve):
                            rat = la[ve] / lb[ve]
                            max_stretch = max(max_stretch, float(np.max(rat)))
                            min_shrink = min(min_shrink, float(np.min(rat)))
            else:
                inv_cnt += max(0, _g_bad_n(after_geo) - _g_bad_n(before_geo))
                collapse_cnt += max(0, after_geo.degenerate_triangle_count - before_geo.degenerate_triangle_count)

        deform_metrics.update({
            "inverted_face_count": inv_cnt,
            "collapsed_face_count": collapse_cnt,
            "max_edge_stretch": round(max_stretch, 4),
            "min_edge_shrink": round(min_shrink, 4),
            "volume_delta_ratio": round(vol_delta_ratio, 5),
        })
        _add(
            "no_triangle_inversion",
            "Triangle Inversion & Collapse",
            (inv_cnt == 0 and collapse_cnt == 0),
            f"inverted={inv_cnt}, collapsed={collapse_cnt}",
            "inverted==0, collapsed==0",
            f"triangle inversion ({inv_cnt}) or collapse ({collapse_cnt})" if (inv_cnt > 0 or collapse_cnt > 0) else "",
        )
        ed_ok = (max_stretch <= 2.5 and min_shrink >= 0.35)
        _add(
            "edge_distortion_within_bounds",
            "Edge-Length Distortion",
            ed_ok,
            f"stretch={max_stretch:.3f}, shrink={min_shrink:.3f}",
            "stretch<=2.5, shrink>=0.35",
            f"excessive edge distortion (stretch={max_stretch:.2f}, shrink={min_shrink:.2f})" if not ed_ok else "",
        )
        vol_ok = abs(vol_delta_ratio) <= 0.25
        _add(
            "volume_change_within_bounds",
            "Volume Drift Bounds",
            vol_ok,
            f"vol_delta={vol_delta_ratio * 100:+.2f}%",
            "abs(delta)<=25%",
            f"excessive volume drift ({vol_delta_ratio * 100:+.1f}%)" if not vol_ok else "",
        )
        new_fac, new_sev, cmp_smooth = measure_surface_faceting_regression(before_mesh_path, after_mesh_path)
        deform_metrics["new_faceting_edges"] = new_fac
        deform_metrics["new_severe_faceting_edges"] = new_sev
        sev_limit = max(8, int(cmp_smooth * 0.25))
        fac_ok = new_sev <= sev_limit
        _add(
            "no_severe_faceting_regression",
            "Surface Continuity & Faceting",
            fac_ok,
            f"new_facet={new_fac}, severe_spikes={new_sev}",
            f"severe<={sev_limit}",
            f"severe surface faceting ({new_sev} edges >=60 deg)" if not fac_ok else "",
        )

    # 14. Milestone 4C strict defect-resolution completion check (separates improvement from full repair!)
    completion_eval: CompletionEvaluation | None = None
    all_passed = all(c.passed for c in checks)
    if operation_name == "deform_localized_region":
        completion_eval = evaluate_repair_completion(
            original_comp=original_comp or before_comp,
            after_comp=after_comp,
            original_mesh_path=original_mesh_path,
            after_mesh_path=after_mesh_path,
            target_bboxes_by_view=target_bboxes_by_view,
            corroborating_views=list(cluster.corroborating_views or []),
            after_renders=after_renders,
            protected_intact=prot_ok,
            mesh_integrity_ok=(topo_ok and inv_ok and si_ok and all_passed),
        )
        deform_metrics["resolved_target_discrepancy_pct"] = completion_eval.resolved_target_discrepancy_pct
        deform_metrics["remaining_target_discrepancy_ratio"] = completion_eval.remaining_target_discrepancy_ratio
        deform_metrics["local_contour_err_after_norm"] = completion_eval.local_contour_err_after_norm
        deform_metrics["new_faceting_edges"] = completion_eval.new_unintended_faceting_edges
        deform_metrics["surface_quality_diagnostics"] = dict(completion_eval.surface_quality_metrics)

    if not all_passed:
        outcome = RepairOutcome.REJECTED
        accepted = False
    elif completion_eval is not None:
        outcome = completion_eval.recommended_outcome
        accepted = True if outcome == RepairOutcome.FULLY_REPAIRED else bool(allow_partial_repair_acceptance)
        if not accepted:
            rejections.append("partial_repair_policy:" + ";".join(completion_eval.unmet_criteria[:3]))
    elif residual_res is not None and residual_res.has_visible_residual_remnant:
        outcome = RepairOutcome.IMPROVED_BUT_INCOMPLETE
        accepted = bool(allow_partial_repair_acceptance)
        if not accepted:
            rejections.append("partial_repair_policy:residual_remnant_remains")
    else:
        outcome = RepairOutcome.FULLY_REPAIRED
        accepted = True

    return AcceptanceVerdict(
        accepted=accepted,
        outcome=outcome,
        target_metric_name=m_name,
        target_metric_before=round(m_bef, 5),
        target_metric_after=round(m_aft, 5),
        target_metric_delta=round(m_aft - m_bef, 5),
        category_checks=checks,
        rejection_reasons=rejections,
        protected_eval=prot_eval,
        residual_analysis=residual_res,
        completion_eval=completion_eval,
        deformation_metrics=deform_metrics,
    )


def compute_candidate_rank_score(verdict: AcceptanceVerdict) -> float | None:
    """Rank strictly passing candidates ONLY; returns None if ANY mandatory safety gate failed."""
    if not verdict.accepted or not all(c.passed for c in verdict.category_checks):
        return None
    dm = verdict.deformation_metrics or {}
    iou_d = float(dm.get("mean_iou_delta", 0.0))
    bd_bef = dm.get("contour_distance_mean_before")
    bd_aft = dm.get("contour_distance_mean_after")
    bd_imp = (float(bd_bef) - float(bd_aft)) if (bd_bef is not None and bd_aft is not None) else 0.0
    max_str = float(dm.get("max_edge_stretch", 1.0))
    lock_d = float(verdict.protected_eval.max_locked_displacement_norm)
    rem_ratio = float(verdict.residual_analysis.remaining_target_discrepancy_ratio) if verdict.residual_analysis else 0.0
    disc_imp = max(0.0, 1.0 - rem_ratio) if verdict.residual_analysis else 0.0
    raw_score = iou_d * 100.0 + disc_imp * 10.0 + bd_imp * 50.0 - max(0.0, max_str - 1.2) * 0.5 - lock_d * 1000.0
    if iou_d > 0.0:
        return round(max(0.01, raw_score), 5)
    return round(raw_score, 5)
