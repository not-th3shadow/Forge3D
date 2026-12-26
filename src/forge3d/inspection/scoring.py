"""Transparent, evidence-backed quality indicator scoring and report comparison diffs."""

from __future__ import annotations

from collections import Counter

from forge3d.inspection.schemas import (
    FindingSourceType,
    FindingStatus,
    GeometryInspectionResult,
    IndicatorDelta,
    InspectionFinding,
    InspectionReport,
    QualityIndicator,
    QualityScorecard,
    ReferenceComparisonSummary,
    ReportComparisonDiff,
)


def compute_quality_scorecard(
    geo: GeometryInspectionResult | None,
    comparison: ReferenceComparisonSummary | None,
    findings: list[InspectionFinding],
    vision_ran: bool = False,
) -> QualityScorecard:
    """Compute 8 transparent quality indicators; unavailable metrics always display N/A."""
    indicators: list[QualityIndicator] = []

    # 1. Mesh Integrity (Measured)
    if geo is not None and not geo.is_empty:
        score = 100.0
        reasons: list[str] = []
        if geo.invalid_coordinate_count > 0:
            score -= 60.0
            reasons.append(f"{geo.invalid_coordinate_count} NaN/Inf verts")
        if geo.non_manifold_edge_count > 0:
            pen = min(30.0, 5.0 + geo.non_manifold_edge_count * 0.5)
            score -= pen
            reasons.append(f"{geo.non_manifold_edge_count} non-manifold edges")
        if geo.boundary_edge_count > 0:
            pen = min(20.0, 4.0 + geo.boundary_loop_count * 2.0)
            score -= pen
            reasons.append(f"{geo.boundary_edge_count} boundary edges")
        if geo.inconsistent_normal_edge_count > 0:
            score -= min(25.0, 8.0 + geo.inconsistent_normal_edge_count * 0.25)
            reasons.append(f"{geo.inconsistent_normal_edge_count} inconsistent normal edges")
        if geo.degenerate_triangle_count > 0:
            score -= min(12.0, 1.0 + geo.degenerate_triangle_count * 0.02)
            reasons.append(f"{geo.degenerate_triangle_count} degenerate tris")
        if geo.self_intersection_pair_count:
            score -= min(18.0, 3.0 + geo.self_intersection_pair_count * 0.5)
            reasons.append(f"{geo.self_intersection_pair_count} self-intersections")
        score = max(0.0, round(score, 1))
        detail = "; ".join(reasons) if reasons else "Clean closed manifold mesh."
        indicators.append(
            QualityIndicator(
                key="mesh_integrity",
                label="Mesh Integrity",
                value=score,
                display_text=f"{score:.0f}%",
                basis="Measured",
                explanation=f"Deductions for NaN verts, non-manifold, boundary, winding, degenerate & self-intersections. {detail}",
                measurable=True,
            )
        )
    else:
        indicators.append(
            QualityIndicator(
                key="mesh_integrity",
                label="Mesh Integrity",
                display_text="N/A",
                basis="Unavailable",
                explanation="Run geometry inspection to measure topology integrity.",
            )
        )

    # 2. Silhouette Agreement (Quantitative)
    if comparison is not None and comparison.mean_silhouette_iou is not None:
        val = round(comparison.mean_silhouette_iou * 100.0, 1)
        indicators.append(
            QualityIndicator(
                key="silhouette_agreement",
                label="Silhouette Agreement",
                value=val,
                display_text=f"{val:.0f}% (IoU {comparison.mean_silhouette_iou:.2f})",
                basis="Quantitative",
                explanation="Mean isotropic silhouette IoU across high-confidence canonical reference views.",
                measurable=True,
            )
        )
    else:
        indicators.append(
            QualityIndicator(
                key="silhouette_agreement",
                label="Silhouette Agreement",
                display_text="N/A",
                basis="Unavailable",
                explanation="Requires matching canonical reference images and rendered orthographic silhouettes.",
            )
        )

    # 3. Proportion Agreement (Quantitative)
    if comparison is not None and comparison.mean_proportion_agreement is not None:
        val = round(comparison.mean_proportion_agreement * 100.0, 1)
        indicators.append(
            QualityIndicator(
                key="proportion_agreement",
                label="Proportion Agreement",
                value=val,
                display_text=f"{val:.0f}%",
                basis="Quantitative",
                explanation="1 - mean absolute relative width difference across 5 vertical height bands.",
                measurable=True,
            )
        )
    else:
        indicators.append(
            QualityIndicator(
                key="proportion_agreement",
                label="Proportion Agreement",
                display_text="N/A",
                basis="Unavailable",
                explanation="Requires reference-to-render silhouette comparison.",
            )
        )

    # 4. Feature Completeness (Requires AI visual analysis — N/A when VLM has not run!)
    ai_findings = [
        f for f in findings
        if f.source_type == FindingSourceType.AI_VISUAL_INFERENCE
        and f.status != FindingStatus.DISMISSED
        and f.verification_status != "rejected"
        and not f.insufficient_evidence
    ]
    if vision_ran:
        # Advisory indicator clearly labeled as AI-inferred, never objective truth
        miss_pen = 0.0
        for f in ai_findings:
            if f.category in (
                "missing_feature",
                "missing_component",
                "feature_completeness",
                "facial_features",
                "hands_fingers",
                "fused_geometry",
                "extra_or_duplicated_component",
                "asymmetry_duplication",
                "unintentional_symmetry",
                "lost_intentional_asymmetry",
                "anatomical_deficiency",
                "accessories",
            ):
                w = {"critical": 25.0, "high": 14.0, "medium": 8.0, "low": 4.0}.get(f.severity.value, 2.0)
                miss_pen += w * max(0.3, f.confidence)
        val = max(0.0, round(100.0 - min(90.0, miss_pen), 1))
        indicators.append(
            QualityIndicator(
                key="feature_completeness",
                label="Feature Completeness",
                value=val,
                display_text=f"{val:.0f}% (AI est.)",
                basis="AI-Advisory",
                explanation="Advisory indicator derived from local VLM visual findings (weighted by severity × confidence); verify visually.",
                measurable=True,
            )
        )
    else:
        indicators.append(
            QualityIndicator(
                key="feature_completeness",
                label="Feature Completeness",
                display_text="N/A",
                basis="Unavailable",
                explanation="Requires local AI vision-language model inspection (not yet run).",
            )
        )

    # 5. Surface Definition (AI-Advisory when VLM ran; else curvature summary N/A)
    if vision_ran:
        surf_pen = 0.0
        for f in ai_findings:
            if f.category in ("surface_definition", "lost_surface_detail", "detail_loss", "sculpt_detail", "smoothing"):
                w = {"critical": 22.0, "high": 12.0, "medium": 7.0, "low": 3.0}.get(f.severity.value, 2.0)
                surf_pen += w * max(0.3, f.confidence)
        val = max(0.0, round(100.0 - min(90.0, surf_pen), 1))
        indicators.append(
            QualityIndicator(
                key="surface_definition",
                label="Surface Definition",
                value=val,
                display_text=f"{val:.0f}% (AI est.)",
                basis="AI-Advisory",
                explanation="Advisory indicator from VLM observations of surface sharpness, creases, and relief detail.",
                measurable=True,
            )
        )
    else:
        indicators.append(
            QualityIndicator(
                key="surface_definition",
                label="Surface Definition",
                display_text="N/A",
                basis="Unavailable",
                explanation="Requires local AI vision inspection to evaluate semantic surface detail quality.",
            )
        )

    # 6. Symmetry Consistency (Quantitative)
    if comparison is not None and comparison.asymmetry.available and comparison.asymmetry.asymmetry_consistency is not None:
        val = round(comparison.asymmetry.asymmetry_consistency * 100.0, 1)
        indicators.append(
            QualityIndicator(
                key="symmetry_consistency",
                label="Symmetry Consistency",
                value=val,
                display_text=f"{val:.0f}%",
                basis="Quantitative",
                explanation=(
                    f"Agreement between reference L/R asymmetry and rendered L/R asymmetry. "
                    f"{comparison.asymmetry.summary}"
                ),
                measurable=True,
            )
        )
    else:
        indicators.append(
            QualityIndicator(
                key="symmetry_consistency",
                label="Symmetry Consistency",
                display_text="N/A",
                basis="Unavailable",
                explanation="Requires left/right or front reference views and silhouette renders.",
            )
        )

    # 7. Polygon Efficiency (Measured against typical game-ready budget)
    if geo is not None and not geo.is_empty:
        tris = geo.triangle_count
        if tris <= 25000:
            val = 100.0
        elif tris <= 100000:
            val = 100.0 - ((tris - 25000) / 75000.0) * 30.0
        elif tris <= 400000:
            val = 70.0 - ((tris - 100000) / 300000.0) * 35.0
        else:
            val = max(10.0, 35.0 - ((tris - 400000) / 1000000.0) * 25.0)
        val = round(val, 1)
        indicators.append(
            QualityIndicator(
                key="polygon_efficiency",
                label="Polygon Efficiency",
                value=val,
                display_text=f"{val:.0f}% ({tris:,} tris)",
                basis="Measured",
                explanation="Triangle budget curve: <=25k tris = 100%, 100k = 70%, 400k = 35% (raw marching-cubes meshes are optimized in Phase 7).",
                measurable=True,
            )
        )
    else:
        indicators.append(
            QualityIndicator(
                key="polygon_efficiency",
                label="Polygon Efficiency",
                display_text="N/A",
                basis="Unavailable",
                explanation="Run geometry inspection to count triangles.",
            )
        )

    # 8. Game-Readiness Checks (Measured checklist for Godot export)
    if geo is not None and not geo.is_empty:
        checks = [
            geo.invalid_coordinate_count == 0,
            geo.non_manifold_edge_count == 0,
            geo.inconsistent_normal_edge_count == 0,
            geo.degenerate_triangle_count <= 10,
            geo.triangle_count <= 50000,
        ]
        passed = sum(1 for c in checks if c)
        val = round((passed / len(checks)) * 100.0, 1)
        indicators.append(
            QualityIndicator(
                key="game_readiness",
                label="Game Readiness",
                value=val,
                display_text=f"{passed}/{len(checks)} checks",
                basis="Measured",
                explanation="Checks: no NaN verts, 0 non-manifold edges, consistent winding, <=10 degenerate tris, <=50k tris.",
                measurable=True,
            )
        )
    else:
        indicators.append(
            QualityIndicator(
                key="game_readiness",
                label="Game Readiness",
                display_text="N/A",
                basis="Unavailable",
                explanation="Run geometry inspection to evaluate Godot game-readiness checks.",
            )
        )

    return QualityScorecard(indicators=indicators)


def compare_inspection_reports(
    before: InspectionReport,
    after: InspectionReport,
    before_label: str = "Before",
    after_label: str = "After",
) -> ReportComparisonDiff:
    """Compare two inspection reports and highlight improvements and regressions."""
    deltas: list[IndicatorDelta] = []
    improvements: list[str] = []
    regressions: list[str] = []

    b_map = {i.key: i for i in before.scorecard.indicators}
    a_map = {i.key: i for i in after.scorecard.indicators}
    for key in [i.key for i in after.scorecard.indicators] or list(b_map.keys()):
        bi = b_map.get(key)
        ai = a_map.get(key)
        label = (ai or bi).label if (ai or bi) else key
        b_txt = bi.display_text if bi else "N/A"
        a_txt = ai.display_text if ai else "N/A"
        if bi and ai and bi.value is not None and ai.value is not None:
            d = round(ai.value - bi.value, 2)
            if d > 0.5:
                outcome = "improved"
                improvements.append(f"{label}: {bi.value:.1f} → {ai.value:.1f} (+{d:.1f})")
            elif d < -0.5:
                outcome = "regressed"
                regressions.append(f"{label}: {bi.value:.1f} → {ai.value:.1f} ({d:.1f})")
            else:
                outcome = "unchanged"
            deltas.append(
                IndicatorDelta(
                    key=key,
                    label=label,
                    before_text=b_txt,
                    after_text=a_txt,
                    delta=d,
                    outcome=outcome,  # type: ignore[arg-type]
                )
            )
        else:
            deltas.append(
                IndicatorDelta(
                    key=key,
                    label=label,
                    before_text=b_txt,
                    after_text=a_txt,
                    delta=None,
                    outcome="unavailable",
                )
            )

    b_active = [f for f in before.findings if f.status != FindingStatus.DISMISSED]
    a_active = [f for f in after.findings if f.status != FindingStatus.DISMISSED]
    b_reg = Counter(f.region_label for f in b_active)
    a_reg = Counter(f.region_label for f in a_active)
    all_regs = sorted(set(b_reg.keys()) | set(a_reg.keys()))
    reg_deltas = {r: int(a_reg.get(r, 0) - b_reg.get(r, 0)) for r in all_regs if a_reg.get(r, 0) != b_reg.get(r, 0)}

    b_keys = {(f.category, f.region_label) for f in b_active}
    a_keys = {(f.category, f.region_label) for f in a_active}
    new_cnt = len(a_keys - b_keys)
    resolved_cnt = len(b_keys - a_keys)

    return ReportComparisonDiff(
        before_report_id=before.report_id,
        after_report_id=after.report_id,
        before_label=before_label,
        after_label=after_label,
        indicator_deltas=deltas,
        improvements=improvements,
        regressions=regressions,
        region_finding_deltas=reg_deltas,
        new_finding_count=new_cnt,
        resolved_finding_count=resolved_cnt,
    )
