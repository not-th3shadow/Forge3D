"""DefectCluster consolidation and decoupled evidence-tier classification."""

from __future__ import annotations

from typing import Any

from forge3d.inspection.schemas import (
    FindingSourceType,
    FindingStatus,
    GeometryInspectionResult,
    InspectionFinding,
    ReferenceComparisonSummary,
)
from forge3d.refinement.schemas import (
    DefectCluster,
    EvidenceQuality,
    EvidenceTier,
    LocalizationAccuracyClass,
)

_MISSING_VISUAL = frozenset(
    {
        "missing_silhouette",
        "missing_component",
        "missing_feature",
        "lost_intentional_asymmetry",
        "filled_opening",
    }
)
_EXCESS_VISUAL = frozenset(
    {
        "excess_silhouette",
        "extra_or_duplicated_component",
        "asymmetry_duplication",
        "unintentional_symmetry",
        "duplicated_asymmetry",
        "extra_opening",
    }
)
_OPPOSITE_VIEW_PAIRS = ({"front", "back"}, {"left", "right"})


def _bbox_iou(a: list[float] | None, b: list[float] | None) -> float:
    if a is None or b is None or len(a) != 4 or len(b) != 4:
        return 0.0
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    aa = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1e-6, aa + ab - inter)


def _vertical_overlap(a: list[float] | None, b: list[float] | None) -> float:
    if a is None or b is None or len(a) != 4 or len(b) != 4:
        return 0.0
    inter = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    span = max(1e-5, min(a[3] - a[1], b[3] - b[1]))
    return inter / span


def _index_overlap(a: list[int], b: list[int]) -> float:
    if not a or not b:
        return 0.0
    sa, sb = set(a), set(b)
    inter = len(sa & sb)
    denom = min(len(sa), len(sb))
    return float(inter) / float(max(1, denom))


def _infer_defect_class(f: InspectionFinding) -> str:
    cat = f.category.lower()
    dm = f.detection_method.lower()
    desc = f.description.lower()

    if f.source_type == FindingSourceType.MEASURED_GEOMETRY:
        if "triangle_area" in dm or "degenerate" in desc:
            return "degenerate_triangles"
        if "quantized_vertex" in dm or "duplicate vertex" in desc:
            return "duplicate_vertices"
        if "half_edge_winding" in dm or "inconsistent face winding" in desc:
            return "inconsistent_normals"
        if "boundary_loop" in dm or "boundary edge" in desc:
            return "boundary_holes"
        if cat == "floating_geometry" or "floating" in desc:
            return "small_floaters"
        if "edge_incidence" in dm or "non-manifold" in desc:
            return "non_manifold"
        if "finite_vertex" in dm or "nan/inf" in desc:
            return "invalid_coordinates"
        if cat == "self_intersection":
            return "self_intersection"
        return cat

    if "contour_deviation" in cat or "paired_contour_shift" in dm:
        return "contour_deviation"
    if "filled_opening" in cat or "filled_opening" in dm:
        return "filled_opening"
    if "extra_opening" in cat or "extra_opening" in dm:
        return "extra_opening"
    if "excess_silhouette" in cat or "excess_silhouette" in dm:
        return "excess_silhouette"
    if "missing_silhouette" in cat or "missing_silhouette" in dm:
        return "missing_silhouette"
    if "asymmetry" in cat or "unintentional_symmetry" in cat:
        return "asymmetry_loss"
    return cat


def _compatible_visual_class(a: str, b: str) -> bool:
    la, lb = a.lower(), b.lower()
    if la == lb:
        return True
    if la in _MISSING_VISUAL and lb in _MISSING_VISUAL:
        return True
    if la in _EXCESS_VISUAL and lb in _EXCESS_VISUAL:
        return True
    if "asymmetry" in la and (lb in _EXCESS_VISUAL or "asymmetry" in lb):
        return True
    if "asymmetry" in lb and (la in _EXCESS_VISUAL or "asymmetry" in la):
        return True
    return False


def _parse_ev_float(evidence: list[str], key: str, default: float = 0.0) -> float:
    prefix = f"{key}="
    for item in evidence:
        if item.startswith(prefix):
            try:
                return float(item[len(prefix) :])
            except ValueError:
                pass
    return default


def _parse_ev_str(evidence: list[str], key: str, default: str = "") -> str:
    prefix = f"{key}="
    for item in evidence:
        if item.startswith(prefix):
            return item[len(prefix) :].strip()
    return default


def _is_primary_cv(f: InspectionFinding) -> bool:
    return f.source_type == FindingSourceType.QUANTITATIVE_REFERENCE


def _is_ai_only(f: InspectionFinding) -> bool:
    return f.source_type == FindingSourceType.AI_VISUAL_INFERENCE


def _has_geometric_corroboration(cluster: DefectCluster, findings_by_id: dict[str, InspectionFinding]) -> bool:
    for fid in cluster.linked_finding_ids:
        f = findings_by_id.get(fid)
        if f is not None and f.source_type in (
            FindingSourceType.MEASURED_GEOMETRY,
            FindingSourceType.QUANTITATIVE_REFERENCE,
        ):
            return True
    return False


def _has_non_symmetry_small_floater(geometry: GeometryInspectionResult | None) -> bool:
    if geometry is None or (geometry.geometric_small_floater_count <= 0 and geometry.small_floater_count <= 0):
        return False
    comps = geometry.components
    if len(comps) <= 1:
        return False
    gmin = [min(c.bounds_min[k] for c in comps) for k in range(3)]
    gmax = [max(c.bounds_max[k] for c in comps) for k in range(3)]
    gdiag = max(1e-6, sum((gmax[k] - gmin[k]) ** 2 for k in range(3)) ** 0.5)
    sym_tol = 0.08 * gdiag
    for idx, c in enumerate(comps[1:], start=1):
        if not c.is_small_floater:
            continue
        cx = 0.5 * (c.bounds_min[0] + c.bounds_max[0])
        cy = 0.5 * (c.bounds_min[1] + c.bounds_max[1])
        cz = 0.5 * (c.bounds_min[2] + c.bounds_max[2])
        has_sym = False
        for j, o in enumerate(comps):
            if j == idx or j == 0:
                continue
            ox = 0.5 * (o.bounds_min[0] + o.bounds_max[0])
            oy = 0.5 * (o.bounds_min[1] + o.bounds_max[1])
            oz = 0.5 * (o.bounds_min[2] + o.bounds_max[2])
            dist = ((ox + cx) ** 2 + (oy - cy) ** 2 + (oz - cz) ** 2) ** 0.5
            ratio = float(o.face_count) / float(max(1, c.face_count))
            if dist <= sym_tol and 0.45 <= ratio <= 2.2:
                has_sym = True
                break
        if not has_sym:
            return True
    return False


def classify_cluster_evidence(
    cluster: DefectCluster,
    geometry: GeometryInspectionResult | None,
    comparison: ReferenceComparisonSummary | None,
    findings_by_id: dict[str, InspectionFinding],
) -> DefectCluster:
    """Assign decoupled evidence_tier, evidence_quality, localization_class, and confidence."""
    linked = [findings_by_id[fid] for fid in cluster.linked_finding_ids if fid in findings_by_id]
    human_confirmed = any(f.status == FindingStatus.CONFIRMED for f in linked)
    cluster.human_confirmed = human_confirmed

    has_geo = any(f.source_type == FindingSourceType.MEASURED_GEOMETRY for f in linked)
    has_cv = any(f.source_type == FindingSourceType.QUANTITATIVE_REFERENCE for f in linked)
    has_ai = any(f.source_type == FindingSourceType.AI_VISUAL_INFERENCE for f in linked)

    if linked:
        cluster.detector_confidence = max(float(f.confidence) for f in linked)

    # Human promotion overrides tier to TIER_1_VERIFIED while preserving honest localization class
    if human_confirmed:
        cluster.evidence_tier = EvidenceTier.TIER_1_VERIFIED
        cluster.evidence_quality = EvidenceQuality.HUMAN_CONFIRMED
        if has_geo and (cluster.affected_face_indices or cluster.affected_vertex_indices):
            cluster.localization_class = LocalizationAccuracyClass.EXACT_INDICES
        elif has_cv and cluster.bbox_2d_norm is not None:
            cluster.localization_class = (
                LocalizationAccuracyClass.PROJECTED_DEPTH_VERIFIED
                if cluster.affected_face_indices
                else LocalizationAccuracyClass.CV_MASK_ANCHORED
            )
        elif cluster.bbox_2d_norm is not None:
            cluster.localization_class = LocalizationAccuracyClass.COARSE_BBOX_ONLY
        else:
            cluster.localization_class = LocalizationAccuracyClass.UNLOCALIZED
        return cluster

    # Hard rule: Pure AI-only findings are ALWAYS Tier 3 advisory-only
    if has_ai and not has_geo and not has_cv:
        cluster.evidence_tier = EvidenceTier.TIER_3_AI_OBSERVATION
        cluster.evidence_quality = EvidenceQuality.AI_SEMANTIC_ONLY
        cluster.localization_class = (
            LocalizationAccuracyClass.COARSE_BBOX_ONLY
            if cluster.bbox_2d_norm is not None
            else LocalizationAccuracyClass.UNLOCALIZED
        )
        return cluster

    # Channel A — Deterministic Measured Geometry
    if has_geo and not has_cv:
        dcls = cluster.defect_class
        if dcls in (
            "degenerate_triangles",
            "inconsistent_normals",
            "non_manifold",
            "invalid_coordinates",
            "self_intersection",
        ):
            cluster.evidence_tier = EvidenceTier.TIER_1_VERIFIED
            cluster.evidence_quality = EvidenceQuality.MEASURED_EXACT
            cluster.localization_class = LocalizationAccuracyClass.EXACT_INDICES
            return cluster

        if dcls == "duplicate_vertices":
            # Raw glTF splits vertices along UV/hard-normal seams (confirmed_defect=False).
            # Only promote to TIER_1_VERIFIED when explicitly confirmed as a defect.
            if any(f.confirmed_defect for f in linked):
                cluster.evidence_tier = EvidenceTier.TIER_1_VERIFIED
            else:
                cluster.evidence_tier = EvidenceTier.TIER_2_SUSPECTED
            cluster.evidence_quality = EvidenceQuality.MEASURED_EXACT
            cluster.localization_class = LocalizationAccuracyClass.EXACT_INDICES
            return cluster

        if dcls == "boundary_holes":
            if geometry is not None:
                use_geom = geometry.geometric_vertex_count > 0
                bd_e = geometry.geometric_boundary_edge_count if use_geom else geometry.boundary_edge_count
                bd_l = geometry.geometric_boundary_loop_count if use_geom else geometry.boundary_loop_count
                if bd_l > 0:
                    b_ratio = float(bd_e) / float(max(1, geometry.unique_edge_count))
                    is_small_closed = (
                        b_ratio <= 0.15
                        and bd_l <= 8
                        and bd_e <= 16 * bd_l
                    )
                    if is_small_closed:
                        cluster.evidence_tier = EvidenceTier.TIER_1_VERIFIED
                        cluster.evidence_quality = EvidenceQuality.MEASURED_EXACT
                        cluster.localization_class = LocalizationAccuracyClass.EXACT_INDICES
                        return cluster
            cluster.evidence_tier = EvidenceTier.TIER_2_SUSPECTED
            cluster.evidence_quality = EvidenceQuality.MEASURED_EXACT
            cluster.localization_class = LocalizationAccuracyClass.EXACT_INDICES
            return cluster

        if dcls == "small_floaters":
            if _has_non_symmetry_small_floater(geometry):
                cluster.evidence_tier = EvidenceTier.TIER_1_VERIFIED
                cluster.evidence_quality = EvidenceQuality.MEASURED_EXACT
                cluster.localization_class = LocalizationAccuracyClass.EXACT_INDICES
            else:
                cluster.evidence_tier = EvidenceTier.TIER_2_SUSPECTED
                cluster.evidence_quality = EvidenceQuality.MEASURED_EXACT
                cluster.localization_class = LocalizationAccuracyClass.EXACT_INDICES
            return cluster

        # Informational/non-actionable geometry items (components, thin_regions, polygon_efficiency)
        cluster.evidence_tier = EvidenceTier.TIER_2_SUSPECTED
        cluster.evidence_quality = EvidenceQuality.MEASURED_EXACT
        cluster.localization_class = (
            LocalizationAccuracyClass.EXACT_INDICES
            if (cluster.affected_face_indices or cluster.affected_vertex_indices)
            else LocalizationAccuracyClass.UNLOCALIZED
        )
        return cluster

    # Channel B — Deterministic Reference / Silhouette CV
    if has_cv:
        dcls = cluster.defect_class
        align_ok = cluster.alignment_confidence >= 0.72
        if comparison is not None and cluster.primary_view:
            vr = next((v for v in comparison.views if v.view == cluster.primary_view), None)
            if vr is not None:
                cluster.alignment_confidence = max(cluster.alignment_confidence, float(vr.alignment_confidence))
                align_ok = (not vr.low_confidence) and vr.alignment_confidence >= 0.72

        has_depth = any("depth_projected" in p for p in cluster.evidence_provenance) or bool(
            cluster.affected_face_indices and dcls in ("excess_silhouette", "duplicated_asymmetry", "extra_opening")
        )
        loc_cls = (
            LocalizationAccuracyClass.PROJECTED_DEPTH_VERIFIED
            if has_depth
            else (
                LocalizationAccuracyClass.CV_MASK_ANCHORED
                if cluster.bbox_2d_norm is not None
                else LocalizationAccuracyClass.UNLOCALIZED
            )
        )
        cluster.localization_class = loc_cls

        is_opening = dcls in ("filled_opening", "extra_opening") and cluster.area_ratio >= 0.004
        multi_corrob = (
            len(cluster.corroborating_views) >= 2
            or cluster.asymmetry_corroborated
            or any(f.confirmed_defect for f in linked if f.source_type == FindingSourceType.QUANTITATIVE_REFERENCE)
        )
        strong_area = cluster.area_ratio >= 0.04
        strong_corrob_asym = (
            cluster.area_ratio >= 0.025
            and len(cluster.corroborating_views) >= 2
            and cluster.asymmetry_corroborated
        )
        if align_ok and (is_opening or (strong_area and multi_corrob) or strong_corrob_asym):
            cluster.evidence_tier = EvidenceTier.TIER_1_VERIFIED
            cluster.evidence_quality = EvidenceQuality.CV_CORROBORATED
        else:
            cluster.evidence_tier = EvidenceTier.TIER_2_SUSPECTED
            cluster.evidence_quality = EvidenceQuality.CV_SINGLE_VIEW
        return cluster

    cluster.evidence_tier = EvidenceTier.TIER_2_SUSPECTED
    cluster.evidence_quality = EvidenceQuality.CV_SINGLE_VIEW
    cluster.localization_class = LocalizationAccuracyClass.UNLOCALIZED
    return cluster


def consolidate_findings_to_clusters(
    findings: list[InspectionFinding],
    geometry: GeometryInspectionResult | None = None,
    comparison: ReferenceComparisonSummary | None = None,
    mesh_version_id: str = "",
) -> list[DefectCluster]:
    """Consolidate findings across channels and views into non-lossy DefectCluster targets."""
    findings_by_id = {f.id: f for f in findings}
    # Deterministic anchors FIRST so CV/Geometry always win localization over VLM bboxes
    ordered = sorted(
        findings,
        key=lambda f: (
            0
            if f.source_type == FindingSourceType.MEASURED_GEOMETRY
            else (1 if f.source_type == FindingSourceType.QUANTITATIVE_REFERENCE else 2)
        ),
    )

    clusters: list[DefectCluster] = []
    for f in ordered:
        dcls = _infer_defect_class(f)
        ev = list(f.supporting_evidence)
        align_conf = _parse_ev_float(ev, "alignment_conf", 0.0)
        area_ratio = _parse_ev_float(ev, "area_ratio", 0.0)
        thick_norm = _parse_ev_float(ev, "thickness_norm", 0.0)
        side = _parse_ev_str(ev, "side", "")
        asym_c = any("asymmetry_corroborated" in s.lower() for s in ev + list(f.evidence_provenance))
        if align_conf == 0.0 and comparison is not None and f.view_name:
            vr = next((v for v in comparison.views if v.view == f.view_name), None)
            if vr is not None:
                align_conf = float(vr.alignment_confidence)

        matched: DefectCluster | None = None
        for ex in clusters:
            # Rule 1: Exact geometry defect type + index overlap >= 0.50
            if f.source_type == FindingSourceType.MEASURED_GEOMETRY and ex.defect_class == dcls:
                f_ov = _index_overlap(ex.affected_face_indices, f.affected_face_indices)
                v_ov = _index_overlap(ex.affected_vertex_indices, f.affected_vertex_indices)
                if f_ov >= 0.50 or v_ov >= 0.50 or (not f.affected_face_indices and not f.affected_vertex_indices):
                    matched = ex
                    break
                continue

            # Rule 2 & 3 apply to visual / semantic findings
            if f.source_type == FindingSourceType.MEASURED_GEOMETRY:
                continue
            if not _compatible_visual_class(ex.defect_class, dcls):
                continue

            # Rule 2: Opposite orthographic views (front<->back, left<->right)
            if (
                ex.primary_view
                and f.view_name
                and {ex.primary_view, f.view_name} in _OPPOSITE_VIEW_PAIRS
                and side
                and ex.anatomical_side == side
                and _vertical_overlap(ex.bbox_2d_norm, f.bbox_2d_norm) >= 0.55
            ):
                matched = ex
                break

            # Rule 3: Same view with 2D bbox IoU >= 0.25 (or unlocalized asymmetry_loss)
            if ex.primary_view and f.view_name and ex.primary_view == f.view_name:
                if _bbox_iou(ex.bbox_2d_norm, f.bbox_2d_norm) >= 0.25:
                    matched = ex
                    break
            elif (
                f.view_name in ("front", "back")
                and ex.defect_class == "asymmetry_loss"
                and dcls in _EXCESS_VISUAL
            ):
                matched = ex
                break

        if matched is not None:
            if f.id not in matched.linked_finding_ids:
                matched.linked_finding_ids.append(f.id)
            if f.view_name and f.view_name not in matched.corroborating_views:
                matched.corroborating_views.append(f.view_name)
            if f.view_name and f.bbox_2d_norm is not None and f.view_name not in matched.bboxes_by_view:
                matched.bboxes_by_view[f.view_name] = list(f.bbox_2d_norm)
            matched.evidence_provenance = list(
                dict.fromkeys(matched.evidence_provenance + list(f.evidence_provenance))
            )
            if area_ratio > matched.area_ratio:
                matched.area_ratio = area_ratio
            if thick_norm > matched.thickness_norm:
                matched.thickness_norm = thick_norm
            if align_conf > matched.alignment_confidence:
                matched.alignment_confidence = align_conf
            if asym_c:
                matched.asymmetry_corroborated = True
            # Never overwrite deterministic CV anchor with a VLM coarse bbox
            if _is_ai_only(f):
                matched.ai_notes.append(f"[{f.view_name or 'global'}] {f.description}")
            elif matched.bbox_2d_norm is None and f.bbox_2d_norm is not None:
                matched.bbox_2d_norm = list(f.bbox_2d_norm)
            continue

        # Create new cluster
        ai_notes: list[str] = []
        if _is_ai_only(f):
            ai_notes.append(f"[{f.view_name or 'global'}] {f.description}")
        corrob = [f.view_name] if f.view_name else []
        views_txt = _parse_ev_str(ev, "views", "")
        if views_txt:
            for vw in views_txt.split("/"):
                vw = vw.strip()
                if vw and vw not in corrob:
                    corrob.append(vw)
        bboxes_map = {f.view_name: list(f.bbox_2d_norm)} if (f.view_name and f.bbox_2d_norm is not None) else {}
        clusters.append(
            DefectCluster(
                defect_class=dcls,
                region_label=f.region_label,
                primary_view=f.view_name,
                corroborating_views=corrob,
                anatomical_side=side,
                bbox_2d_norm=list(f.bbox_2d_norm) if f.bbox_2d_norm is not None else None,
                bboxes_by_view=bboxes_map,
                bounds_3d_gltf=f.focus_bounds_gltf,
                affected_face_indices=list(f.affected_face_indices),
                affected_vertex_indices=list(f.affected_vertex_indices),
                area_ratio=area_ratio,
                thickness_norm=thick_norm,
                alignment_confidence=align_conf,
                asymmetry_corroborated=asym_c,
                detector_confidence=float(f.confidence),
                linked_finding_ids=[f.id],
                evidence_provenance=list(f.evidence_provenance),
                ai_notes=ai_notes,
                mesh_version_id=mesh_version_id,
                description=f.description,
            )
        )

    for idx, c in enumerate(clusters, start=1):
        c.cluster_id = f"cls_{idx:03d}"
        classify_cluster_evidence(c, geometry, comparison, findings_by_id)
    return clusters
