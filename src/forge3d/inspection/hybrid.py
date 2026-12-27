"""Hybrid evidence fusion engine combining deterministic geometry, CV discrepancy detection,
and domain-neutral VLM semantic observations & targeted neutral probes.

Supports 3 explicit inspection tiers:
  - ``quick_deterministic``: Geometry + Phase 3B+ CV silhouettes/openings/asymmetry (no VLM).
  - ``standard_hybrid``: Deterministic + evidence-driven Observe-Then-Compare + hybrid CV probes.
  - ``deep_comprehensive``: Full 10-view/high-res renders + full regional crops + hybrid fusion.

Strictly read-only and advisory. Never allows unsupported VLM output to silently erase
strong mathematically measured discrepancies, and never double-counts overlapping detections.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from forge3d.core.models import AssetCategory
from forge3d.inspection.comparison import analyze_clay_surface_relief
from forge3d.inspection.geometry import load_combined_raw_mesh
from forge3d.inspection.regional import RegionalCropSpec, _save_crop, propose_regional_inspection_crops
from forge3d.inspection.regions import project_bbox_to_3d_surface
from forge3d.inspection.renderer import InspectionRenderResult
from forge3d.inspection.schemas import (
    DiscrepancyRegion,
    FindingSeverity,
    FindingSourceType,
    GeometryInspectionResult,
    InspectionFinding,
    ReferenceComparisonSummary,
)
from forge3d.vision.backends.base import VisionBackendAdapter, VisionCancelledError, VisionOOMError

logger = logging.getLogger(__name__)

InspectionTier = Literal["quick_deterministic", "standard_hybrid", "deep_comprehensive"]

_MISSING_CATS = frozenset({"missing_silhouette", "missing_component", "missing_feature", "lost_intentional_asymmetry", "filled_opening"})
_EXCESS_CATS = frozenset({"excess_silhouette", "extra_or_duplicated_component", "asymmetry_duplication", "unintentional_symmetry", "extra_opening"})


class DeterministicVisualCandidate(BaseModel):
    """Cross-view clustered, thickness-filtered discrepancy candidate from Phase 3B+ CV."""

    candidate_id: str
    view_name: str
    corroborating_views: list[str] = Field(default_factory=list)
    kind: Literal["missing_silhouette", "excess_silhouette", "contour_deviation", "filled_opening", "extra_opening", "asymmetry_loss"]
    bbox_2d_norm: list[float] | None = None
    area_ratio: float = 0.0
    thickness_norm: float = 0.0
    anatomical_side: str = ""
    alignment_confidence: float = 0.0
    asymmetry_corroborated: bool = False
    paired_opposite_ratio: float = 0.0
    shift_direction_2d: list[float] = Field(default_factory=list)
    clay_relief: dict[str, Any] = Field(default_factory=dict)
    reference_path: str = ""
    render_path: str = ""
    overlay_path: str = ""


class CVProbeResult(BaseModel):
    """Compact neutral single-image probe used to interpret a CV discrepancy candidate."""

    component_desc: str = Field(default="", max_length=100)
    structure_state: Literal["present", "absent", "occluded", "unclear"] = "unclear"
    opening_visible: bool = False
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)


class HybridCandidateRecord(BaseModel):
    """Audit record preserving how each deterministic CV candidate was interpreted & classified."""

    candidate_id: str
    kind: str
    view_name: str
    corroborating_views: list[str] = Field(default_factory=list)
    area_ratio: float = 0.0
    verdict: Literal["confirmed", "probable", "uncertain", "rejected"]
    evidence_class: str
    ref_desc: str = ""
    clay_desc: str = ""
    ref_state: str = ""
    clay_state: str = ""
    rationale: str = ""


class HybridFusionOutcome(BaseModel):
    """Unified output of hybrid deterministic + CV + VLM evidence fusion."""

    inspection_tier: InspectionTier = "standard_hybrid"
    findings: list[InspectionFinding] = Field(default_factory=list)
    cv_candidates: list[DeterministicVisualCandidate] = Field(default_factory=list)
    cv_records: list[HybridCandidateRecord] = Field(default_factory=list)
    vlm_only_filtered_count: int = 0
    deduplicated_merge_count: int = 0
    summary: str = ""


def _bbox_iou(a: list[float] | None, b: list[float] | None) -> float:
    if a is None or b is None or len(a) != 4 or len(b) != 4:
        return 0.0
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    iw = max(0.0, ix1 - ix0)
    ih = max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    aa = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1e-6, aa + ab - inter)


def _compatible_category(cat_a: str, cat_b: str) -> bool:
    la, lb = cat_a.lower(), cat_b.lower()
    if la == lb:
        return True
    if la in _MISSING_CATS and lb in _MISSING_CATS:
        return True
    if la in _EXCESS_CATS and lb in _EXCESS_CATS:
        return True
    if ("asymmetry" in la or "symmetry" in la) and (lb in _EXCESS_CATS or "asymmetry" in lb or "symmetry" in lb):
        return True
    return False


def _vertical_overlap(a: list[float] | None, b: list[float] | None) -> float:
    if a is None or b is None or len(a) != 4 or len(b) != 4:
        return 0.0
    inter = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    span = max(1e-5, min(a[3] - a[1], b[3] - b[1]))
    return inter / span


def extract_deterministic_visual_candidates(
    comparison: ReferenceComparisonSummary | None,
    render_result: InspectionRenderResult | None = None,
) -> list[DeterministicVisualCandidate]:
    """Extract and cross-view cluster high-confidence Phase 3B+ CV discrepancy candidates."""
    if comparison is None:
        return []

    raw: list[DeterministicVisualCandidate] = []

    def _relief_for(vname: str, bbox: list[float] | None) -> dict[str, Any]:
        if render_result is None or bbox is None:
            return {"available": False, "normal_edge_density": 0.0, "depth_step_density": 0.0, "is_geometrically_smooth": False}
        return analyze_clay_surface_relief(
            render_result.get_pass(vname, "depth"),
            render_result.get_pass(vname, "normal"),
            bbox,
            silhouette_path=render_result.get_pass(vname, "silhouette"),
        )

    for vr in comparison.views:
        if vr.low_confidence or vr.alignment_confidence < 0.65:
            continue
        for mr in vr.missing_regions[:3]:
            if mr.area_ratio >= 0.022 and (mr.thickness_norm == 0.0 or mr.thickness_norm >= 0.022):
                raw.append(
                    DeterministicVisualCandidate(
                        candidate_id=f"cv{len(raw) + 1}",
                        view_name=vr.view,
                        corroborating_views=[vr.view],
                        kind="missing_silhouette",
                        bbox_2d_norm=list(mr.bbox_norm),
                        area_ratio=mr.area_ratio,
                        thickness_norm=mr.thickness_norm,
                        anatomical_side=mr.anatomical_side,
                        alignment_confidence=vr.alignment_confidence,
                        clay_relief=_relief_for(vr.view, mr.bbox_norm),
                        reference_path=vr.reference_path,
                        render_path=vr.render_path,
                        overlay_path=vr.overlay_path,
                    )
                )
        for er in vr.excess_regions[:3]:
            if er.area_ratio >= 0.025 and (er.thickness_norm == 0.0 or er.thickness_norm >= 0.022):
                is_shift = bool(getattr(er, "is_positional_or_curvature_shift", False))
                raw.append(
                    DeterministicVisualCandidate(
                        candidate_id=f"cv{len(raw) + 1}",
                        view_name=vr.view,
                        corroborating_views=[vr.view],
                        kind="contour_deviation" if is_shift else "excess_silhouette",
                        bbox_2d_norm=list(er.bbox_norm),
                        area_ratio=er.area_ratio,
                        thickness_norm=er.thickness_norm,
                        anatomical_side=er.anatomical_side,
                        alignment_confidence=vr.alignment_confidence,
                        paired_opposite_ratio=float(getattr(er, "paired_opposite_ratio", 0.0)),
                        shift_direction_2d=list(getattr(er, "shift_direction_2d", [])),
                        clay_relief=_relief_for(vr.view, er.bbox_norm),
                        reference_path=vr.reference_path,
                        render_path=vr.render_path,
                        overlay_path=vr.overlay_path,
                    )
                )
        for op in vr.opening_regions[:3]:
            raw.append(
                DeterministicVisualCandidate(
                    candidate_id=f"cv{len(raw) + 1}",
                    view_name=vr.view,
                    corroborating_views=[vr.view],
                    kind=op.kind,  # type: ignore[arg-type]
                    bbox_2d_norm=list(op.bbox_norm),
                    area_ratio=op.area_ratio,
                    thickness_norm=op.thickness_norm,
                    anatomical_side=op.anatomical_side,
                    alignment_confidence=vr.alignment_confidence,
                    clay_relief=_relief_for(vr.view, op.bbox_norm),
                    reference_path=vr.reference_path,
                    render_path=vr.render_path,
                    overlay_path=vr.overlay_path,
                )
            )

    # Cross-view cluster opposite views (front <-> back) depicting the SAME physical defect
    clustered: list[DeterministicVisualCandidate] = []
    for cand in raw:
        merged = False
        for ex in clustered:
            if ex.kind != cand.kind:
                continue
            opp_views = {ex.view_name, cand.view_name} in ({"front", "back"}, {"left", "right"})
            same_side = bool(ex.anatomical_side and ex.anatomical_side == cand.anatomical_side)
            if opp_views and same_side and _vertical_overlap(ex.bbox_2d_norm, cand.bbox_2d_norm) >= 0.55:
                if cand.view_name not in ex.corroborating_views:
                    ex.corroborating_views.append(cand.view_name)
                if cand.area_ratio > ex.area_ratio:
                    ex.area_ratio = cand.area_ratio
                    ex.thickness_norm = max(ex.thickness_norm, cand.thickness_norm)
                merged = True
                break
        if not merged:
            clustered.append(cand)

    # Corroborate localized silhouette candidates with measured asymmetry drop instead of duplicating as unlocalized asymmetry_loss
    if comparison.asymmetry.available and comparison.asymmetry.potential_mirrored_duplication:
        axis = comparison.asymmetry.asymmetry_axis or "left_right"
        axis_views = {"front", "back"} if axis == "front_back" else ({"left", "right"} if axis == "left_right" else {"front", "back", "left", "right"})
        matched_any = False
        for c in clustered:
            if c.kind in ("missing_silhouette", "excess_silhouette") and any(v in axis_views for v in c.corroborating_views):
                c.asymmetry_corroborated = True
                matched_any = True
        if not matched_any:
            anchor_view = "front" if axis in ("front_back", "both") else "right"
            clustered.append(
                DeterministicVisualCandidate(
                    candidate_id=f"cv{len(clustered) + 1}",
                    view_name=anchor_view,
                    corroborating_views=["front", "back"] if axis == "front_back" else ["left", "right"],
                    kind="asymmetry_loss",
                    bbox_2d_norm=None,
                    area_ratio=round(
                        max(
                            abs((comparison.asymmetry.ref_front_lr_asymmetry or 0.0) - (comparison.asymmetry.render_front_lr_asymmetry or 0.0)),
                            abs((comparison.asymmetry.ref_lr_asymmetry_score or 0.0) - (comparison.asymmetry.render_lr_asymmetry_score or 0.0)),
                        ),
                        4,
                    ),
                    anatomical_side=axis,
                    alignment_confidence=0.82,
                    asymmetry_corroborated=True,
                )
            )

    for idx, c in enumerate(clustered, start=1):
        c.candidate_id = f"cv{idx}"
    return clustered


def is_outer_silhouette_clean(comparison: ReferenceComparisonSummary | None) -> bool:
    """Return True strictly when ALL canonical views show near-identical outer silhouettes & asymmetry."""
    if comparison is None or not comparison.views:
        return False
    if comparison.low_confidence_view_count > 0:
        return False
    if comparison.mean_silhouette_iou is None or comparison.mean_silhouette_iou < 0.985:
        return False
    if any(vr.boundary_distance_p95_norm > 0.008 or vr.opening_regions for vr in comparison.views):
        return False
    a = comparison.asymmetry
    if a.available:
        for ra, rb in (
            (a.ref_lr_asymmetry_score, a.render_lr_asymmetry_score),
            (a.ref_front_lr_asymmetry, a.render_front_lr_asymmetry),
            (a.ref_back_lr_asymmetry, a.render_back_lr_asymmetry),
        ):
            if ra is not None and rb is not None and abs(ra - rb) > 0.03:
                return False
    return True


def build_evidence_driven_crops(
    *,
    category: AssetCategory,
    reference_paths: dict[str, Path],
    render_result: InspectionRenderResult,
    output_dir: Path,
    comparison: ReferenceComparisonSummary | None,
    candidates: list[DeterministicVisualCandidate] | None = None,
    tier: InspectionTier = "standard_hybrid",
) -> list[RegionalCropSpec]:
    """Build targeted inspection crops; skips redundant crops on clean identical views in standard_hybrid."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if tier == "deep_comprehensive":
        return propose_regional_inspection_crops(
            category=category,
            reference_paths=reference_paths,
            render_result=render_result,
            output_dir=output_dir,
            comparison=comparison,
        )

    crops: list[RegionalCropSpec] = []
    # 1. Always generate crops around deterministic CV discrepancy bboxes
    cands = candidates if candidates is not None else extract_deterministic_visual_candidates(comparison, render_result)
    for cand in cands[:4]:
        if cand.bbox_2d_norm is None or cand.kind == "asymmetry_loss":
            continue
        x0, y0, x1, y1 = cand.bbox_2d_norm
        pad_box = [max(0.0, x0 - 0.12), max(0.0, y0 - 0.12), min(1.0, x1 + 0.12), min(1.0, y1 + 0.12)]
        clay_p = render_result.get_pass(cand.view_name, "clay")
        if clay_p is None or not clay_p.exists():
            continue
        safe_id = cand.candidate_id
        c_crop = _save_crop(clay_p, pad_box, output_dir / f"{safe_id}_{cand.view_name}_clay.png")
        r_src = reference_paths.get(cand.view_name)
        r_crop = _save_crop(r_src, pad_box, output_dir / f"{safe_id}_{cand.view_name}_ref.png") if (r_src and r_src.exists()) else None
        crops.append(
            RegionalCropSpec(
                view_name=cand.view_name,
                region_label=f"CV Discrepancy {cand.candidate_id} ({cand.anatomical_side or cand.view_name})",
                crop_bbox_norm_render=pad_box,
                crop_bbox_norm_ref=pad_box,
                clay_crop_path=c_crop,
                ref_crop_path=r_crop,
                rationale=f"Deterministic {cand.kind} ({cand.area_ratio * 100:.1f}% area).",
            )
        )

    # 2. For character/organic assets (or when silhouette has mild/moderate disagreement), include focal category crops
    if category in (AssetCategory.CHARACTER, AssetCategory.ORGANIC) or (comparison is not None and not is_outer_silhouette_clean(comparison)):
        cat_crops = propose_regional_inspection_crops(
            category=category,
            reference_paths=reference_paths,
            render_result=render_result,
            output_dir=output_dir,
            comparison=comparison,
        )
        max_extra = 2 if tier == "standard_hybrid" else 4
        for cc in cat_crops:
            if len(crops) >= 4:
                break
            if any(c.view_name == cc.view_name and _bbox_iou(c.crop_bbox_norm_render, cc.crop_bbox_norm_render) > 0.45 for c in crops):
                continue
            crops.append(cc)
            max_extra -= 1
            if max_extra <= 0:
                break
    return crops


def _extract_json_obj(raw: str) -> dict[str, Any]:
    txt = (raw or "").strip()
    if txt.startswith("```"):
        parts = txt.split("```")
        txt = parts[1].strip() if len(parts) >= 2 else txt
        if txt.lower().startswith("json"):
            txt = txt[4:].strip()
    s, e = txt.find("{"), txt.rfind("}")
    if s != -1 and e > s:
        txt = txt[s : e + 1]
    obj = json.loads(txt)
    if not isinstance(obj, dict):
        raise ValueError("Expected JSON object.")
    return obj


def _probe_cv_crop(
    backend: VisionBackendAdapter,
    image_path: Path,
    image_role: str,
    is_opening: bool,
    cancel_event: threading.Event | None = None,
) -> CVProbeResult | None:
    medium = "untextured neutral gray clay 3D render" if "clay" in image_role else "reference image"
    if is_opening:
        q = (
            f"Inspect the central area of this {medium}. "
            "Is there a clear through-opening/hole showing background through the object? "
            "Set 'opening_visible' true/false and 'structure_state' to 'present' if solid geometry fills the area, "
            "'absent' if open background, else 'unclear'. Describe what you see in 'component_desc' (<= 8 words)."
        )
    else:
        q = (
            f"Inspect the primary 3D structural component (if any) centered inside this {medium}. "
            "Ignore background color or paint. Is a distinct protruding/separate 3D structure 'present', "
            "'absent' (only empty background or flat main wall), 'occluded', or 'unclear'? "
            "Provide a short factual 'component_desc' (<= 8 words, NO color names)."
        )
    sys_p = (
        "You are an impartial visual verifier looking at ONE isolated close-up image with zero knowledge of any other image. "
        "Respond ONLY with valid JSON matching the schema."
    )
    schema = CVProbeResult.model_json_schema()
    try:
        raw = backend.analyze_images(
            [(f"cv_probe {image_role}", image_path)],
            sys_p,
            q,
            json_schema=schema,
            max_tokens=160,
            temperature=0.0,
            cancel_event=cancel_event,
        )
        return CVProbeResult.model_validate(_extract_json_obj(raw))
    except (VisionOOMError, VisionCancelledError):
        raise
    except Exception as exc:
        logger.warning("CV candidate probe failed (%s): %s", image_role, exc)
        return None


def fuse_hybrid_evidence(
    *,
    tier: InspectionTier,
    geometry_findings: list[InspectionFinding],
    comparison: ReferenceComparisonSummary | None,
    render_result: InspectionRenderResult | None,
    reference_paths: dict[str, Path],
    mesh_path: Path | None = None,
    vlm_findings: list[InspectionFinding] | None = None,
    vision_backend: VisionBackendAdapter | None = None,
    probe_dir: Path | None = None,
    cancel_event: threading.Event | None = None,
) -> HybridFusionOutcome:
    """Fuse Channel A (geometry), Channel B (CV discrepancies), and Channels C+D (VLM + probes)."""
    cv_cands = extract_deterministic_visual_candidates(comparison, render_result)
    out_findings: list[InspectionFinding] = []

    # Channel A — Deterministic Mesh Geometry (always preserved verbatim)
    for gf in geometry_findings:
        f_copy = gf.model_copy(deep=True)
        if "channel:measured_geometry" not in f_copy.evidence_provenance:
            f_copy.evidence_provenance = ["channel:measured_geometry"] + list(f_copy.evidence_provenance)
        out_findings.append(f_copy)

    # Preload mesh once for strict honest 3D localization
    preloaded_mesh = None
    if mesh_path is not None and Path(mesh_path).exists():
        try:
            vg, fc, _oc, _mats = load_combined_raw_mesh(Path(mesh_path))
            preloaded_mesh = (vg, fc)
        except Exception as exc:
            logger.warning("Hybrid fusion could not preload mesh (%s).", exc)

    # Channel B — Deterministic Visual CV Candidates (never silently erased on strong evidence!)
    cv_records: list[HybridCandidateRecord] = []
    cv_findings: list[InspectionFinding] = []
    eff_probe_dir = probe_dir or ((render_result.output_dir / "_hybrid_cv_probes") if render_result else None)

    for cand in cv_cands:
        if cancel_event and cancel_event.is_set():
            raise VisionCancelledError("Hybrid evidence fusion cancelled.")

        ref_pr: CVProbeResult | None = None
        clay_pr: CVProbeResult | None = None
        ref_crop_str = cand.reference_path
        clay_crop_str = cand.render_path

        if (
            vision_backend is not None
            and cand.bbox_2d_norm is not None
            and cand.kind != "asymmetry_loss"
            and eff_probe_dir is not None
            and render_result is not None
        ):
            x0, y0, x1, y1 = cand.bbox_2d_norm
            pad = [max(0.0, x0 - 0.04), max(0.0, y0 - 0.04), min(1.0, x1 + 0.04), min(1.0, y1 + 0.04)]
            r_src = reference_paths.get(cand.view_name)
            c_src = render_result.get_pass(cand.view_name, "clay")
            is_open = cand.kind in ("filled_opening", "extra_opening")
            if r_src and r_src.exists():
                rcp = _save_crop(r_src, pad, eff_probe_dir / f"{cand.candidate_id}_{cand.view_name}_ref.png")
                ref_crop_str = str(rcp)
                ref_pr = _probe_cv_crop(vision_backend, rcp, "reference", is_open, cancel_event=cancel_event)
            if c_src and c_src.exists():
                ccp = _save_crop(c_src, pad, eff_probe_dir / f"{cand.candidate_id}_{cand.view_name}_clay.png")
                clay_crop_str = str(ccp)
                clay_pr = _probe_cv_crop(vision_backend, ccp, "clay", is_open, cancel_event=cancel_event)

        strong_math = (
            cand.kind in ("asymmetry_loss", "filled_opening", "extra_opening")
            or cand.asymmetry_corroborated
            or (cand.area_ratio >= 0.06 and cand.alignment_confidence >= 0.65)
            or (cand.area_ratio >= 0.045 and cand.alignment_confidence >= 0.75)
            or len(cand.corroborating_views) >= 2
        )
        very_strong_math = cand.asymmetry_corroborated or (len(cand.corroborating_views) >= 2 and cand.area_ratio >= 0.08)

        ver_status: Literal["confirmed", "probable", "uncertain", "rejected"] = "probable"
        ev_class = "measured_reference_discrepancy"
        rationale = "Mathematically measured discrepancy (no VLM probe run)."
        ref_desc = ref_pr.component_desc if ref_pr else ""
        clay_desc = clay_pr.component_desc if clay_pr else ""

        if ref_pr is not None and clay_pr is not None:
            if cand.kind == "missing_silhouette":
                if ref_pr.structure_state == "present" and clay_pr.structure_state == "absent":
                    ver_status, ev_class = "confirmed", "semantically_supported_measured_discrepancy"
                    rationale = f"CV missing region corroborated by isolated probes (ref='{ref_desc}' present, clay absent)."
                elif ref_pr.structure_state == clay_pr.structure_state and min(ref_pr.confidence, clay_pr.confidence) >= 0.60:
                    if very_strong_math:
                        ver_status, ev_class = "probable", "measured_reference_discrepancy"
                        rationale = f"Multi-view/asymmetry-corroborated CV missing region retained (probes saw '{ref_pr.structure_state}' on overlapping crop)."
                    elif strong_math:
                        ver_status, ev_class = "uncertain", "measured_discrepancy_vlm_disagreement"
                        rationale = f"Strong CV missing region retained despite VLM reporting '{ref_pr.structure_state}' on both."
                    else:
                        ver_status, ev_class = "rejected", "weak_cv_contradicted_by_vlm"
                        rationale = "Marginal single-view CV discrepancy contradicted by clear isolated probes."
                else:
                    ver_status, ev_class = "probable", "measured_reference_discrepancy"
                    rationale = f"CV missing region retained; probes inconclusive (ref={ref_pr.structure_state}, clay={clay_pr.structure_state})."
            elif cand.kind == "contour_deviation":
                ver_status = "probable" if (strong_math or very_strong_math) else "uncertain"
                ev_class = "measured_reference_discrepancy"
                rationale = (
                    f"Paired contour shift / curvature offset (Red missing + Blue excess opposite edges, "
                    f"ratio={cand.paired_opposite_ratio:.2f}). Positional or bend discrepancy — do NOT trim."
                )
            elif cand.kind == "excess_silhouette":
                if ref_pr.structure_state == "absent" and clay_pr.structure_state == "present":
                    ver_status, ev_class = "confirmed", "semantically_supported_measured_discrepancy"
                    rationale = f"CV excess region corroborated by isolated probes (ref absent, clay='{clay_desc}' present)."
                elif ref_pr.structure_state == clay_pr.structure_state and min(ref_pr.confidence, clay_pr.confidence) >= 0.60:
                    if very_strong_math:
                        ver_status, ev_class = "probable", "measured_reference_discrepancy"
                        rationale = f"Multi-view/asymmetry-corroborated CV excess region retained (probes saw '{clay_pr.structure_state}' on overlapping crop)."
                    elif strong_math:
                        ver_status, ev_class = "uncertain", "measured_discrepancy_vlm_disagreement"
                        rationale = f"Strong CV excess region retained despite VLM reporting '{clay_pr.structure_state}' on both."
                    else:
                        ver_status, ev_class = "rejected", "weak_cv_contradicted_by_vlm"
                        rationale = "Marginal single-view CV excess contradicted by clear isolated probes."
                else:
                    ver_status, ev_class = "probable", "measured_reference_discrepancy"
                    rationale = f"CV excess region retained; probes inconclusive (ref={ref_pr.structure_state}, clay={clay_pr.structure_state})."
            elif cand.kind == "filled_opening":
                if ref_pr.opening_visible and not clay_pr.opening_visible:
                    ver_status, ev_class = "confirmed", "semantically_supported_measured_discrepancy"
                    rationale = "Filled through-opening confirmed mathematically AND visually (ref open, clay solid)."
                else:
                    ver_status, ev_class = "probable", "measured_reference_discrepancy"
                    rationale = "Mathematically detected filled opening retained regardless of probe ambiguity."
            elif cand.kind == "extra_opening":
                if not ref_pr.opening_visible and clay_pr.opening_visible:
                    ver_status, ev_class = "confirmed", "semantically_supported_measured_discrepancy"
                    rationale = "Extra opening confirmed mathematically AND visually."
                else:
                    ver_status, ev_class = "probable", "measured_reference_discrepancy"
                    rationale = "Mathematically detected extra opening retained."
        elif cand.kind == "asymmetry_loss":
            ver_status, ev_class = "probable", "measured_reference_discrepancy"
            rationale = f"Measured asymmetry drop across '{cand.anatomical_side}' axis."

        cv_records.append(
            HybridCandidateRecord(
                candidate_id=cand.candidate_id,
                kind=cand.kind,
                view_name=cand.view_name,
                corroborating_views=list(cand.corroborating_views),
                area_ratio=cand.area_ratio,
                verdict=ver_status,
                evidence_class=ev_class,
                ref_desc=ref_desc,
                clay_desc=clay_desc,
                ref_state=ref_pr.structure_state if ref_pr else "",
                clay_state=clay_pr.structure_state if clay_pr else "",
                rationale=rationale,
            )
        )
        if ver_status == "rejected":
            continue

        # 3D localization with strict missing-geometry honesty
        fidx: list[int] = []
        vidx: list[int] = []
        g_bounds = None
        loc_tag = ""
        if cand.bbox_2d_norm is not None and preloaded_mesh is not None and mesh_path is not None and render_result is not None:
            dp = render_result.get_pass(cand.view_name, "depth")
            fidx, vidx, g_bounds, _bb, _pc = project_bbox_to_3d_surface(
                Path(mesh_path),
                render_result.cameras_json_path,
                cand.view_name,
                cand.bbox_2d_norm,
                depth_png_path=dp,
                preloaded_mesh=preloaded_mesh,
            )
            if cand.kind in ("missing_silhouette", "filled_opening"):
                if not fidx:
                    loc_tag = "localization:no_generated_surface_at_expected_bbox"
                elif cand.kind == "missing_silhouette":
                    # Missing protrusion expected region lies outside candidate mesh — don't falsely report unrelated wall faces
                    loc_tag = "localization:expected_missing_region_projected"
            elif fidx:
                loc_tag = f"localization:depth_projected_faces={len(fidx)}"
            else:
                loc_tag = "localization:2d_bbox_retained_no_depth_hit"

        comp_name = (ref_desc if cand.kind in ("missing_silhouette", "filled_opening") else clay_desc) or ""
        side_str = cand.anatomical_side.replace("_", " ").strip()
        reg_lbl = (
            f"{comp_name.title()} ({cand.view_name.upper()})"
            if comp_name
            else f"{cand.kind.replace('_', ' ').title()} ({side_str or cand.view_name.upper()})"
        )
        views_txt = "/".join(cand.corroborating_views)
        desc = (
            f"Measured {cand.kind.replace('_', ' ')} ({views_txt}, {cand.area_ratio * 100:.1f}% area"
            + (f", thickness={cand.thickness_norm:.3f}" if cand.thickness_norm > 0 else "")
            + (f", component≈'{comp_name}'" if comp_name else "")
            + f"): {rationale}"
        )
        sev = (
            FindingSeverity.HIGH
            if (cand.kind in ("missing_silhouette", "filled_opening", "asymmetry_loss") and cand.area_ratio >= 0.06)
            else FindingSeverity.MEDIUM
        )
        prov = ["channel:deterministic_visual_cv", f"cv:{cand.candidate_id}", f"evidence:{ev_class}"]
        if cand.asymmetry_corroborated:
            prov.append("asymmetry_corroborated")
        if ref_pr or clay_pr:
            prov.append("channel:stage3_targeted_probe")
        if loc_tag:
            prov.append(loc_tag)
        ev_list = [
            f"views={views_txt}",
            f"area_ratio={cand.area_ratio:.4f}",
            f"thickness_norm={cand.thickness_norm:.4f}",
            f"side={cand.anatomical_side}",
            f"alignment_conf={cand.alignment_confidence:.3f}",
        ]
        if cand.asymmetry_corroborated:
            ev_list.append("asymmetry_corroborated=True")
        if cand.kind == "contour_deviation":
            ev_list.append("paired_contour_shift=true")
            ev_list.append(f"paired_opposite_ratio={cand.paired_opposite_ratio:.3f}")
            if cand.shift_direction_2d:
                ev_list.append(f"shift_direction_2d={cand.shift_direction_2d}")
        if cand.clay_relief.get("available"):
            ev_list.append(
                f"clay_relief(nrm_edge={cand.clay_relief['normal_edge_density']}, depth_step={cand.clay_relief['depth_step_density']})"
            )

        cv_findings.append(
            InspectionFinding(
                category=cand.kind,
                region_label=reg_lbl,
                description=desc,
                severity=sev,
                confidence=round(min(0.95, max(0.55, cand.alignment_confidence * (0.95 if ver_status == "confirmed" else 0.80))), 3),
                source_type=FindingSourceType.QUANTITATIVE_REFERENCE,
                detection_method=f"hybrid_cv:{cand.kind}",
                confirmed_defect=(ver_status == "confirmed"),
                insufficient_evidence=(ver_status == "uncertain"),
                supporting_evidence=ev_list,
                relevant_reference_image=ref_crop_str,
                relevant_rendered_view=clay_crop_str,
                overlay_image=cand.overlay_path,
                view_name=cand.view_name,
                bbox_2d_norm=cand.bbox_2d_norm,
                affected_face_indices=[] if (cand.kind == "missing_silhouette" and loc_tag == "localization:no_generated_surface_at_expected_bbox") else fidx[:500],
                affected_vertex_indices=[] if (cand.kind == "missing_silhouette" and loc_tag == "localization:no_generated_surface_at_expected_bbox") else vidx[:500],
                focus_bounds_gltf=g_bounds,
                verification_status=ver_status,
                evidence_provenance=prov,
                recommended_correction=(
                    "Use localized contour shift / bend deformation toward the reference — NOT trimming or boolean carving."
                    if cand.kind == "contour_deviation"
                    else (
                        "Restore missing/filled geometry matching the reference silhouette region."
                        if cand.kind in ("missing_silhouette", "filled_opening")
                        else "Remove excess/duplicated volume deviating from the reference silhouette."
                    )
                ),
                suggested_blender_tool=(
                    "deform_localized_region"
                    if cand.kind == "contour_deviation"
                    else ("boolean_diff" if cand.kind == "filled_opening" else ("sculpt_draw" if cand.kind == "missing_silhouette" else "sculpt_grab"))
                ),
            )
        )

    # Channel C+D — Merge VLM Observe-Then-Compare findings with deduplication & clean-control guard
    clean_sil = is_outer_silhouette_clean(comparison)
    vlm_filtered = 0
    merged_dups = 0
    out_findings.extend(cv_findings)

    for vf in (vlm_findings or []):
        f_copy = vf.model_copy(deep=True)
        # Clean-control high-specificity guard: unconfirmed outer missing/extra claims contradicted by identical outer silhouette
        if (
            clean_sil
            and f_copy.verification_status != "confirmed"
            and f_copy.category.lower() in ("missing_component", "extra_or_duplicated_component")
        ):
            vlm_filtered += 1
            continue

        # Attach 3D clay relief metrics on VLM surface/fusion findings
        if (
            render_result is not None
            and f_copy.bbox_2d_norm is not None
            and f_copy.view_name
            and f_copy.category.lower() in ("lost_surface_detail", "surface_definition", "fused_geometry", "anatomical_deficiency")
        ):
            rel = analyze_clay_surface_relief(
                render_result.get_pass(f_copy.view_name, "depth"),
                render_result.get_pass(f_copy.view_name, "normal"),
                f_copy.bbox_2d_norm,
                silhouette_path=render_result.get_pass(f_copy.view_name, "silhouette"),
            )
            if rel.get("available"):
                f_copy.supporting_evidence = list(f_copy.supporting_evidence) + [
                    f"clay_relief(nrm_edge={rel['normal_edge_density']}, depth_step={rel['depth_step_density']}, smooth={rel['is_geometrically_smooth']})"
                ]
                f_copy.evidence_provenance = list(dict.fromkeys(list(f_copy.evidence_provenance) + ["channel:clay_depth_normal_relief"]))

        # Deduplicate against already-present Channel B hybrid findings (same physical defect = 1 entry!)
        matched_cv: InspectionFinding | None = None
        for cf in cv_findings:
            if not _compatible_category(cf.category, f_copy.category):
                continue
            same_view = (cf.view_name == f_copy.view_name) or (
                f_copy.view_name in ("front", "back") and cf.category == "asymmetry_loss"
            )
            if not same_view:
                continue
            if _bbox_iou(cf.bbox_2d_norm, f_copy.bbox_2d_norm) >= 0.20 or cf.category == "asymmetry_loss":
                matched_cv = cf
                break
        if matched_cv is not None:
            merged_dups += 1
            matched_cv.evidence_provenance = list(
                dict.fromkeys(list(matched_cv.evidence_provenance) + ["channel:vlm_isolated_observation"] + list(f_copy.evidence_provenance))
            )[:12]
            matched_cv.supporting_evidence = list(dict.fromkeys(list(matched_cv.supporting_evidence) + list(f_copy.supporting_evidence[:3])))[:10]
            if f_copy.verification_status == "confirmed" and matched_cv.verification_status != "confirmed":
                matched_cv.verification_status = "confirmed"
                matched_cv.confirmed_defect = True
            continue

        if "channel:vlm_isolated_observation" not in f_copy.evidence_provenance:
            f_copy.evidence_provenance = ["channel:vlm_isolated_observation"] + list(f_copy.evidence_provenance)
        out_findings.append(f_copy)

    del preloaded_mesh

    n_cv = len(cv_findings)
    n_conf = sum(1 for f in out_findings if f.verification_status == "confirmed" or f.confirmed_defect)
    summary = (
        f"Hybrid inspection ({tier}): {len(out_findings)} total finding(s) "
        f"({n_conf} confirmed, {n_cv} CV-backed, {merged_dups} merged overlap(s), {vlm_filtered} unconfirmed silhouette-contradicted filtered)."
    )
    return HybridFusionOutcome(
        inspection_tier=tier,
        findings=out_findings,
        cv_candidates=cv_cands,
        cv_records=cv_records,
        vlm_only_filtered_count=vlm_filtered,
        deduplicated_merge_count=merged_dups,
        summary=summary,
    )
