"""Ground-truth evaluation utilities for synthetic & holdout inspection validation.

Strictly evaluation-only — NEVER imported by production inference modules.
Distinguishes Localization Coverage from Measured Localization Accuracy and separates
Confirmed-Only metrics from All-Non-Rejected (Confirmed + Probable + Uncertain) metrics.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pydantic import BaseModel, Field

from forge3d.inspection.schemas import FindingSourceType, InspectionFinding


class FindingLocalizationEval(BaseModel):
    finding_region: str
    category: str
    view_name: str
    has_bbox: bool = False
    has_3d_or_honest_missing: bool = False
    bbox_iou_with_gt: float | None = None
    gt_mask_recall: float | None = None
    bbox_precision_on_gt: float | None = None
    correct_side: bool | None = None
    face_3d_overlap_ratio: float | None = None
    unrelated_geometry_ratio: float | None = None
    missing_surface_honest: bool | None = None
    accurate_localization: bool = False


class BinaryEvalMetrics(BaseModel):
    tp: int = 0
    fp: int = 0
    fn: int = 0
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0


def compute_binary_metrics(tp: int, fp: int, fn: int) -> BinaryEvalMetrics:
    p = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    r = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return BinaryEvalMetrics(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=round(p, 4),
        recall=round(r, 4),
        f1=round(f1, 4),
    )


def _side_from_bbox(bbox: list[float], view: str) -> str:
    cx = 0.5 * (bbox[0] + bbox[2])
    vl = view.lower()
    if vl == "front":
        return "left" if cx > 0.54 else ("right" if cx < 0.46 else "center")
    if vl == "back":
        return "left" if cx < 0.46 else ("right" if cx > 0.54 else "center")
    if vl in ("left", "right"):
        return vl
    return "center"


def evaluate_finding_localization(
    finding: InspectionFinding,
    *,
    gt_mask_path: Path | None = None,
    gt_expected_side: str = "",
    gt_aabb_3d_gltf: list[list[float]] | None = None,
    mesh_face_centroids_gltf: np.ndarray | None = None,
    is_missing_defect: bool = False,
) -> FindingLocalizationEval:
    """Evaluate BOTH localization coverage and measured accuracy for one finding against GT."""
    has_bbox = finding.bbox_2d_norm is not None and len(finding.bbox_2d_norm) == 4
    honest_missing = any(
        tag in finding.evidence_provenance
        for tag in (
            "localization:no_generated_surface_at_expected_bbox",
            "localization:2d_bbox_retained_no_depth_hit",
            "localization:expected_missing_region_projected",
        )
    )
    has_3d_or_honest = bool(finding.affected_face_indices) or honest_missing
    ev = FindingLocalizationEval(
        finding_region=finding.region_label,
        category=finding.category,
        view_name=finding.view_name,
        has_bbox=has_bbox,
        has_3d_or_honest_missing=has_3d_or_honest,
        missing_surface_honest=(honest_missing or not finding.affected_face_indices) if is_missing_defect else None,
    )

    if has_bbox and finding.bbox_2d_norm is not None:
        if gt_expected_side:
            pred_side = _side_from_bbox(finding.bbox_2d_norm, finding.view_name)
            ev.correct_side = (pred_side == gt_expected_side) or (gt_expected_side == "center")

        if gt_mask_path is not None and gt_mask_path.exists():
            gm = cv2.imread(str(gt_mask_path), cv2.IMREAD_GRAYSCALE)
            if gm is not None and np.any(gm > 127):
                h, w = gm.shape[:2]
                gt_b = gm > 127
                x0 = max(0, min(w - 1, int(finding.bbox_2d_norm[0] * w)))
                y0 = max(0, min(h - 1, int(finding.bbox_2d_norm[1] * h)))
                x1 = max(x0 + 1, min(w, int(finding.bbox_2d_norm[2] * w)))
                y1 = max(y0 + 1, min(h, int(finding.bbox_2d_norm[3] * h)))
                pred_b = np.zeros_like(gt_b, dtype=bool)
                pred_b[y0:y1, x0:x1] = True
                inter = int(np.sum(gt_b & pred_b))
                union = int(np.sum(gt_b | pred_b))
                gt_sum = int(np.sum(gt_b))
                pred_sum = int(np.sum(pred_b))
                # Also compute bbox-to-GT-bbox IoU for clean comparison
                ys, xs = np.nonzero(gt_b)
                gx0, gy0, gx1, gy1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
                b_ix = max(0, min(x1, gx1) - max(x0, gx0))
                b_iy = max(0, min(y1, gy1) - max(y0, gy0))
                b_inter = b_ix * b_iy
                b_union = max(1, (x1 - x0) * (y1 - y0) + (gx1 - gx0) * (gy1 - gy0) - b_inter)
                ev.bbox_iou_with_gt = round(float(b_inter) / float(b_union), 4)
                ev.gt_mask_recall = round(float(inter) / float(max(1, gt_sum)), 4)
                ev.bbox_precision_on_gt = round(float(inter) / float(max(1, pred_sum)), 4)

    if (
        gt_aabb_3d_gltf is not None
        and mesh_face_centroids_gltf is not None
        and finding.affected_face_indices
    ):
        lo = np.asarray(gt_aabb_3d_gltf[0], dtype=np.float32)
        hi = np.asarray(gt_aabb_3d_gltf[1], dtype=np.float32)
        margin = np.maximum(0.02, (hi - lo) * 0.08)
        lo_m, hi_m = lo - margin, hi + margin
        valid_idx = [i for i in finding.affected_face_indices if 0 <= i < len(mesh_face_centroids_gltf)]
        if valid_idx:
            pts = mesh_face_centroids_gltf[valid_idx]
            inside = np.all((pts >= lo_m) & (pts <= hi_m), axis=1)
            ov = float(np.mean(inside))
            ev.face_3d_overlap_ratio = round(ov, 4)
            ev.unrelated_geometry_ratio = round(1.0 - ov, 4)

    # Consider localization accurate if GT bbox IoU >= 0.25 OR GT mask recall >= 0.50 (with matching side when known)
    if ev.bbox_iou_with_gt is not None or ev.gt_mask_recall is not None:
        iou_ok = (ev.bbox_iou_with_gt or 0.0) >= 0.25
        rec_ok = (ev.gt_mask_recall or 0.0) >= 0.50
        side_ok = True if ev.correct_side is None else bool(ev.correct_side)
        ev.accurate_localization = (iou_ok or rec_ok) and side_ok
    elif ev.correct_side is not None:
        ev.accurate_localization = bool(ev.correct_side)
    return ev


def summarize_visual_findings(findings: list[InspectionFinding]) -> dict[str, Any]:
    """Filter strictly to visual/reference findings (excluding topology mesh_integrity notes) by status."""
    vis = [f for f in findings if f.source_type != FindingSourceType.MEASURED_GEOMETRY]
    by_status: dict[str, int] = {}
    for f in vis:
        by_status[f.verification_status] = by_status.get(f.verification_status, 0) + 1
    return {
        "total_visual": len(vis),
        "by_status": by_status,
        "confirmed_count": sum(1 for f in vis if f.verification_status == "confirmed" or f.confirmed_defect),
        "non_rejected_count": sum(1 for f in vis if f.verification_status != "rejected"),
        "bbox_coverage": sum(1 for f in vis if f.bbox_2d_norm is not None),
        "face_3d_coverage": sum(1 for f in vis if f.affected_face_indices),
    }


def load_gt_metadata(asset_dir: Path) -> dict[str, Any] | None:
    p = asset_dir / "gt_metadata.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))
