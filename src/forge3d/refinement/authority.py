"""Deterministic-First Authority Gate & reference alignment compatibility safeguards.

Keeps EvidenceTier (Tier 1/2/3) strictly decoupled from OperationRiskTier (T0-T4).
AI-only observations (Tier 3) can NEVER independently authorize geometry edits.
"""

from __future__ import annotations

from forge3d.inspection.agent_interface import CorrectionAttemptTracker
from forge3d.inspection.schemas import ReferenceComparisonSummary
from forge3d.refinement.schemas import (
    AlignmentCompatibilityResult,
    ApprovalMode,
    AuthorizationDecision,
    DefectCluster,
    EvidenceTier,
    LocalizationAccuracyClass,
    OperationRiskTier,
    RefinementBudget,
    RepairProposal,
)

# Strict operation risk classification (Phase 4A scope)
OPERATION_RISK_TIERS: dict[str, OperationRiskTier] = {
    "clean_degenerate_geometry": OperationRiskTier.T0,
    "remove_doubles_safe": OperationRiskTier.T0,
    "recalculate_normals": OperationRiskTier.T0,
    "fill_small_holes": OperationRiskTier.T1,
    "remove_small_floaters_guarded": OperationRiskTier.T1,
    "boolean_carve_region": OperationRiskTier.T2,
    "clean_boolean_residual_fragments": OperationRiskTier.T2,
    "build_deformation_mask": OperationRiskTier.T0,
    "deform_localized_region": OperationRiskTier.T2,
    "relax_and_smooth_region": OperationRiskTier.T1,
    "blend_seam_and_cleanup_residual": OperationRiskTier.T2,
}

# Operation-specific defect eligibility (a Verified defect does NOT authorize every tool!)
ELIGIBLE_OPERATIONS_BY_DEFECT: dict[str, frozenset[str]] = {
    "degenerate_triangles": frozenset({"clean_degenerate_geometry"}),
    "duplicate_vertices": frozenset({"remove_doubles_safe"}),
    "inconsistent_normals": frozenset({"recalculate_normals"}),
    "boundary_holes": frozenset({"fill_small_holes"}),
    "small_floaters": frozenset({"remove_small_floaters_guarded"}),
    "filled_opening": frozenset({"boolean_carve_region", "clean_boolean_residual_fragments", "blend_seam_and_cleanup_residual"}),
    "excess_silhouette": frozenset({"boolean_carve_region", "clean_boolean_residual_fragments", "deform_localized_region", "relax_and_smooth_region", "blend_seam_and_cleanup_residual"}),
    "missing_silhouette": frozenset({"deform_localized_region", "relax_and_smooth_region"}),
    "contour_deviation": frozenset({"deform_localized_region", "relax_and_smooth_region"}),
    "silhouette_protrusion": frozenset({"deform_localized_region", "boolean_carve_region", "relax_and_smooth_region"}),
    "silhouette_dent": frozenset({"deform_localized_region", "relax_and_smooth_region"}),
    "duplicated_asymmetry": frozenset({"boolean_carve_region", "clean_boolean_residual_fragments", "deform_localized_region", "blend_seam_and_cleanup_residual"}),
    "unintentional_symmetry": frozenset({"boolean_carve_region", "clean_boolean_residual_fragments", "deform_localized_region", "blend_seam_and_cleanup_residual"}),
    "embedded_carved_stub": frozenset({"blend_seam_and_cleanup_residual"}),
    "surface_faceting": frozenset({"relax_and_smooth_region"}),
}

_ALLOWED_LOCALIZATIONS = frozenset(
    {
        LocalizationAccuracyClass.EXACT_INDICES,
        LocalizationAccuracyClass.CV_MASK_ANCHORED,
        LocalizationAccuracyClass.PROJECTED_DEPTH_VERIFIED,
    }
)


def check_reference_alignment_compatibility(
    comparison: ReferenceComparisonSummary | None,
    view_names: list[str] | None = None,
    *,
    known_aligned_camera: bool = False,
) -> AlignmentCompatibilityResult:
    """Enforce camera alignment and perspective compatibility before reference-driven repairs."""
    if comparison is None or not comparison.views:
        return AlignmentCompatibilityResult(
            compatible=False,
            known_aligned_camera=known_aligned_camera,
            reasons=["missing_reference_comparison"],
        )

    targets = [
        vr
        for vr in comparison.views
        if (not view_names or vr.view in view_names)
    ]
    if not targets:
        return AlignmentCompatibilityResult(
            compatible=False,
            known_aligned_camera=known_aligned_camera,
            reasons=["no_matching_comparison_views"],
        )

    reasons: list[str] = []
    min_align = 1.0
    min_ar_ratio = 1.0
    min_prop = 1.0
    max_persp = 0.0

    for vr in targets:
        min_align = min(min_align, float(vr.alignment_confidence))
        min_prop = min(min_prop, float(vr.proportion_band_agreement))
        ref_ar = max(1e-4, float(vr.ref_aspect_ratio))
        ren_ar = max(1e-4, float(vr.render_aspect_ratio))
        ar_ratio = min(ref_ar, ren_ar) / max(ref_ar, ren_ar)
        min_ar_ratio = min(min_ar_ratio, ar_ratio)

        # Estimate vertical perspective taper (top-vs-bottom width ratio divergence)
        wr = vr.proportion_band_widths_ref
        wm = vr.proportion_band_widths_render
        if len(wr) >= 3 and len(wm) >= 3:
            if wr[0] > 0.05 and wr[-1] > 0.05:
                top_scale = wm[0] / wr[0]
                bot_scale = wm[-1] / wr[-1]
                taper = abs(top_scale - bot_scale)
                max_persp = max(max_persp, taper)

        if vr.low_confidence:
            reasons.append(f"low_confidence_view:{vr.view}")
        if vr.alignment_confidence < 0.72:
            reasons.append(f"alignment_confidence_too_low:{vr.view}({vr.alignment_confidence:.3f}<0.72)")
        if not known_aligned_camera and ar_ratio < 0.80:
            reasons.append(f"aspect_ratio_mismatch:{vr.view}({ar_ratio:.3f}<0.80)")
        if not known_aligned_camera and vr.proportion_band_agreement < 0.75:
            reasons.append(f"proportion_band_mismatch:{vr.view}({vr.proportion_band_agreement:.3f}<0.75)")
        if not known_aligned_camera and max_persp > 0.22:
            reasons.append(f"perspective_distortion_detected:{vr.view}({max_persp:.3f}>0.22)")

    # Deduplicate preserving order
    dedup_reasons = list(dict.fromkeys(reasons))
    return AlignmentCompatibilityResult(
        compatible=(len(dedup_reasons) == 0),
        views_checked=[v.view for v in targets],
        min_alignment_confidence=round(min_align, 4),
        min_aspect_ratio_ratio=round(min_ar_ratio, 4),
        min_proportion_agreement=round(min_prop, 4),
        perspective_distortion_score=round(max_persp, 4),
        known_aligned_camera=known_aligned_camera,
        reasons=dedup_reasons,
    )


def authorize_repair(
    cluster: DefectCluster,
    proposal: RepairProposal,
    approval_mode: ApprovalMode,
    tracker: CorrectionAttemptTracker,
    budget: RefinementBudget,
    *,
    steps_taken: int = 0,
    elapsed_seconds: float = 0.0,
    sandbox_disk_mb: float = 0.0,
    alignment_result: AlignmentCompatibilityResult | None = None,
    is_isolated_validation_fixture: bool = False,
    human_approved_proposal: bool = False,
) -> AuthorizationDecision:
    """Evaluate every independent authorization gate for one proposed repair."""
    op_name = proposal.operation_name
    risk_tier = OPERATION_RISK_TIERS.get(op_name, OperationRiskTier.T4)
    blocking: list[str] = []

    # Gate 1: Evidence authority tier (AI-only NEVER independently authorizes edits)
    if cluster.evidence_tier == EvidenceTier.TIER_3_AI_OBSERVATION:
        blocking.append("ai_only_never_authorized")
    elif cluster.evidence_tier != EvidenceTier.TIER_1_VERIFIED:
        blocking.append(f"evidence_tier_not_verified:{cluster.evidence_tier.value}")

    # Gate 2: Operation-specific eligibility for this defect class
    allowed_ops = ELIGIBLE_OPERATIONS_BY_DEFECT.get(cluster.defect_class, frozenset())
    if op_name not in allowed_ops:
        blocking.append(f"operation_not_eligible_for_defect:{op_name}:{cluster.defect_class}")

    # Gate 3: Reliable localization class
    if cluster.localization_class not in _ALLOWED_LOCALIZATIONS:
        blocking.append(f"localization_not_repair_grade:{cluster.localization_class.value}")

    # Gate 4: Reference alignment & safe cutter volume for reference-driven T2 edits
    if proposal.requires_reference_alignment or op_name == "boolean_carve_region":
        if alignment_result is None or not alignment_result.compatible:
            al_rs = alignment_result.reasons if alignment_result else ["alignment_not_evaluated"]
            blocking.append("reference_alignment_incompatible:" + ",".join(al_rs))
        if op_name == "boolean_carve_region":
            if proposal.cutter_spec is None or not proposal.cutter_spec.safe:
                c_rs = proposal.cutter_spec.decline_reasons if proposal.cutter_spec else ["missing_cutter_spec"]
                blocking.append("unsafe_or_missing_cutter:" + ",".join(c_rs))

    # Gate 5: Attempt stall & resource budgets
    target_key = f"{cluster.cluster_id}:{op_name}"
    if tracker.is_stalled(target_key):
        blocking.append(f"target_stalled:{target_key}")
    if steps_taken >= budget.max_steps_per_run:
        blocking.append(f"step_budget_exhausted:{steps_taken}>={budget.max_steps_per_run}")
    if elapsed_seconds >= budget.max_wall_seconds:
        blocking.append(f"wall_time_budget_exhausted:{elapsed_seconds:.1f}>={budget.max_wall_seconds:.1f}")
    if sandbox_disk_mb >= budget.max_disk_mb:
        blocking.append(f"disk_budget_exhausted:{sandbox_disk_mb:.1f}>={budget.max_disk_mb:.1f}")

    # Gate 6: Risk tier authorization under active ApprovalMode
    if approval_mode == ApprovalMode.SUGGEST_ONLY:
        blocking.append("suggest_only_mode")
    elif approval_mode == ApprovalMode.APPROVE_EACH:
        if not human_approved_proposal:
            blocking.append("awaiting_human_approval")
    elif approval_mode == ApprovalMode.SUPERVISED_AUTO_SAFE:
        if risk_tier != OperationRiskTier.T0:
            blocking.append(f"risk_tier_blocked_by_mode:{risk_tier.value}:{approval_mode.value}")
    elif approval_mode == ApprovalMode.BOUNDED_AUTO_VERIFIED:
        if risk_tier not in (OperationRiskTier.T0, OperationRiskTier.T1):
            blocking.append(f"risk_tier_blocked_by_mode:{risk_tier.value}:{approval_mode.value}")
    elif approval_mode == ApprovalMode.CONTROLLED_VALIDATION_T2:
        if not is_isolated_validation_fixture:
            blocking.append("t2_blocked_on_real_user_project")
        elif risk_tier not in (OperationRiskTier.T0, OperationRiskTier.T1, OperationRiskTier.T2):
            blocking.append(f"risk_tier_blocked_by_mode:{risk_tier.value}:{approval_mode.value}")
    else:
        blocking.append(f"unknown_approval_mode:{approval_mode}")

    # Tier 3 AI-only observations are preserved as advisory notes, not repair proposals
    eligible_suggest = cluster.evidence_tier != EvidenceTier.TIER_3_AI_OBSERVATION
    return AuthorizationDecision(
        authorized=(len(blocking) == 0),
        eligible_for_suggestion=eligible_suggest,
        evidence_tier=cluster.evidence_tier,
        risk_tier=risk_tier,
        approval_mode=approval_mode,
        operation_name=op_name,
        cluster_id=cluster.cluster_id,
        blocking_reasons=blocking,
    )
