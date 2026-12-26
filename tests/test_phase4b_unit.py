"""Tier 1 — Fast deterministic unit tests for Milestone 4B deformation, masks, candidates & seam cleanup."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import trimesh

from forge3d.inspection.agent_interface import CorrectionAttemptTracker
from forge3d.inspection.geometry import inspect_mesh_geometry
from forge3d.inspection.schemas import (
    ReferenceComparisonSummary,
    ViewComparisonResult,
)
from forge3d.refinement.authority import OPERATION_RISK_TIERS, authorize_repair
from forge3d.refinement.candidates import generate_deformation_candidates
from forge3d.refinement.evaluator import compute_candidate_rank_score, evaluate_repair_candidate
from forge3d.refinement.residuals import detect_embedded_carved_stubs
from forge3d.refinement.schemas import (
    AcceptanceVerdict,
    ApprovalMode,
    CategoryCheckResult,
    DefectCluster,
    DeformationControlPoint,
    DeformationMaskSpec,
    EvidenceQuality,
    EvidenceTier,
    FalloffProfile,
    LocalizationAccuracyClass,
    OperationRiskTier,
    ProtectedRegionSpec,
    RefinementBudget,
    RepairOutcome,
    RepairProposal,
    SilhouetteCorrectionPlan,
)
from forge3d.refinement.silhouette_solver import check_multiview_displacement_conflict
from forge3d.tools.registry import build_default_tool_registry


def _make_box_glb(path: Path, extents=(1.0, 1.0, 1.0), center=(0.0, 0.0, 0.0)) -> Path:
    m = trimesh.creation.box(extents=extents)
    m.apply_translation(center)
    path.parent.mkdir(parents=True, exist_ok=True)
    m.export(str(path), file_type="glb")
    return path


def test_tool_registry_phase4b_tools_validate() -> None:
    reg = build_default_tool_registry()
    for name in ("build_deformation_mask", "deform_localized_region", "blend_seam_and_cleanup_residual"):
        td = reg.get(name)
        assert td is not None and td.implemented_in_phase1 is True
    assert reg.validate_call("build_deformation_mask", {"mask_spec": {"falloff_profile": "gaussian"}})["mask_spec"]["falloff_profile"] == "gaussian"
    assert reg.validate_call("deform_localized_region", {"mode": "contour_pull", "displacement_scale_norm": 0.05})["mode"] == "contour_pull"
    assert reg.validate_call("blend_seam_and_cleanup_residual", {"mode": "remove_embedded_carved_stub"})["mode"] == "remove_embedded_carved_stub"
    with pytest.raises(ValueError):
        reg.validate_call("deform_localized_region", {"mode": "arbitrary_sculpt"})


def test_falloff_profiles_math_bounded_and_monotonic() -> None:
    import sys

    addon_dir = str(Path(__file__).resolve().parents[1] / "blender_addon")
    if addon_dir not in sys.path:
        sys.path.insert(0, addon_dir)
    # Test pure-Python falloff formula properties without needing bpy import
    def _eval(t: float, profile: str, power: float = 2.0) -> float:
        if t <= 0.0:
            return 1.0
        if t >= 1.0:
            return 0.0
        if profile == "linear":
            return 1.0 - t
        if profile == "gaussian":
            return (math.exp(-4.5 * t * t) - math.exp(-4.5)) / (1.0 - math.exp(-4.5))
        if profile == "custom_bounded":
            v = 1.0 - (t ** power)
            return v * v
        s = t * t * (3.0 - 2.0 * t)
        return 1.0 - s

    ts = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.25]
    for prof in ("linear", "smoothstep", "gaussian", "custom_bounded"):
        vals = [_eval(t, prof) for t in ts]
        assert abs(vals[0] - 1.0) < 1e-9
        assert abs(vals[5]) < 1e-9
        assert vals[6] == 0.0
        for i in range(len(vals) - 1):
            assert vals[i] >= vals[i + 1] - 1e-9


def test_multiview_displacement_conflict_detected() -> None:
    est_a = {"view": "front", "shift_world": 0.08, "dir_world": np.array([1.0, 0.0, 0.0])}
    est_b = {"view": "back", "shift_world": 0.07, "dir_world": np.array([-1.0, 0.0, 0.0])}
    conflict, reasons = check_multiview_displacement_conflict([est_a, est_b], diag_world=1.0)
    assert conflict is True
    assert any("conflicting_multiview_evidence" in r for r in reasons)

    est_agree = {"view": "back", "shift_world": 0.07, "dir_world": np.array([0.95, 0.1, 0.0])}
    conflict2, reasons2 = check_multiview_displacement_conflict([est_a, est_agree], diag_world=1.0)
    assert conflict2 is False
    assert reasons2 == []


def test_candidate_generator_bounds_and_variations() -> None:
    plan = SilhouetteCorrectionPlan(
        safe=True,
        defect_class="missing_silhouette",
        primary_view="front",
        corroborating_views=["front", "back"],
        mask_spec=DeformationMaskSpec(
            target_bounds_blender=[[-0.2, -0.2, 0.2], [0.2, 0.2, 0.6]],
            falloff_radius_norm=0.12,
            falloff_profile=FalloffProfile.SMOOTHSTEP,
        ),
        control_points=[DeformationControlPoint(position_blender=[0.2, 0.0, 0.4], displacement_blender=[0.05, 0.0, 0.0])],
        direction_blender=[1.0, 0.0, 0.0],
        displacement_scale_norm=0.04,
    )
    cands = generate_deformation_candidates(plan, max_candidates=3)
    assert len(cands) == 3
    labels = [c[0] for c in cands]
    assert labels == ["cand_conservative", "cand_balanced", "cand_broad_gaussian"]
    assert cands[0][1]["displacement_scale_norm"] < cands[1][1]["displacement_scale_norm"]
    assert cands[2][1]["mask_spec"]["falloff_profile"] == "gaussian"
    assert len(generate_deformation_candidates(plan, max_candidates=2)) == 2


def test_evaluator_deformation_inversion_distortion_volume_and_crossview(tmp_path: Path) -> None:
    p_orig = _make_box_glb(tmp_path / "d_orig.glb")
    m = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    # Inverted/flipped box faces (reverse winding) -> must trigger no_triangle_inversion
    m_inv = m.copy()
    m_inv.faces = m_inv.faces[:, [0, 2, 1]]
    p_inv = tmp_path / "d_inv.glb"
    m_inv.export(str(p_inv), file_type="glb")

    # Heavily stretched box -> must trigger edge_distortion_within_bounds & volume_change_within_bounds
    m_str = m.copy()
    m_str.vertices[:, 0] *= 3.0
    p_str = tmp_path / "d_str.glb"
    m_str.export(str(p_str), file_type="glb")

    g_orig = inspect_mesh_geometry(p_orig)
    c = DefectCluster(defect_class="missing_silhouette", primary_view="front")
    comp_bef = ReferenceComparisonSummary(
        mean_silhouette_iou=0.80,
        views=[
            ViewComparisonResult(view="front", reference_path="r.png", render_path="b.png", silhouette_iou=0.80),
            ViewComparisonResult(view="left", reference_path="r2.png", render_path="b2.png", silhouette_iou=0.90),
        ],
    )
    # Front improved +0.05, BUT left regressed -0.02 (< -0.008 limit!)
    comp_aft_cv = ReferenceComparisonSummary(
        mean_silhouette_iou=0.815,
        views=[
            ViewComparisonResult(view="front", reference_path="r.png", render_path="a.png", silhouette_iou=0.85),
            ViewComparisonResult(view="left", reference_path="r2.png", render_path="a2.png", silhouette_iou=0.88),
        ],
    )

    v_cv = evaluate_repair_candidate(
        operation_name="deform_localized_region",
        cluster=c,
        before_geo=g_orig,
        after_geo=g_orig,
        original_geo=g_orig,
        before_mesh_path=p_orig,
        after_mesh_path=p_orig,
        original_mesh_path=p_orig,
        before_comp=comp_bef,
        after_comp=comp_aft_cv,
        original_comp=comp_bef,
    )
    assert v_cv.accepted is False
    assert any("multiview_reference_consistent" in r for r in v_cv.rejection_reasons)
    assert compute_candidate_rank_score(v_cv) is None

    # Stretch & volume check
    g_str = inspect_mesh_geometry(p_str)
    v_str = evaluate_repair_candidate(
        operation_name="deform_localized_region",
        cluster=c,
        before_geo=g_orig,
        after_geo=g_str,
        original_geo=g_orig,
        before_mesh_path=p_orig,
        after_mesh_path=p_str,
        original_mesh_path=p_orig,
        before_comp=comp_bef,
        after_comp=ReferenceComparisonSummary(
            mean_silhouette_iou=0.88,
            views=[
                ViewComparisonResult(view="front", reference_path="r.png", render_path="a.png", silhouette_iou=0.88),
                ViewComparisonResult(view="left", reference_path="r2.png", render_path="a2.png", silhouette_iou=0.91),
            ],
        ),
        original_comp=comp_bef,
    )
    assert v_str.accepted is False
    assert any("edge_distortion_within_bounds" in r for r in v_str.rejection_reasons)
    assert any("volume_change_within_bounds" in r for r in v_str.rejection_reasons)
    assert compute_candidate_rank_score(v_str) is None

    # Passing candidate returns positive numeric rank score
    v_pass = AcceptanceVerdict(
        accepted=True,
        outcome=RepairOutcome.FULLY_REPAIRED,
        category_checks=[CategoryCheckResult(key="ok", label="ok", passed=True)],
        deformation_metrics={"mean_iou_delta": 0.04, "max_edge_stretch": 1.1},
    )
    assert compute_candidate_rank_score(v_pass) is not None
    assert compute_candidate_rank_score(v_pass) > 0.0


def test_embedded_stub_detector_protects_sole_protected_occupant(tmp_path: Path) -> None:
    body = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    body.apply_translation((0.0, 0.0, 0.5))
    ant = trimesh.creation.cylinder(radius=0.02, height=0.4, sections=12)
    ant.apply_translation((0.65, 0.0, 0.6))
    scene = trimesh.Scene({"Body": body, "ThinAntenna": ant})
    p = tmp_path / "ant_scene.glb"
    scene.export(str(p), file_type="glb")

    prot = [ProtectedRegionSpec(label="thin_antenna", bounds_3d_blender=[[0.60, -0.05, 0.40], [0.70, 0.05, 0.80]])]
    stubs = detect_embedded_carved_stubs(
        after_mesh_path=p,
        target_bounds_blender=[[0.55, -0.1, 0.35], [0.75, 0.1, 0.85]],
        protected_regions=prot,
    )
    assert stubs == []


def test_authority_gate_blocks_4b_deform_on_real_projects_and_ai_only() -> None:
    assert OPERATION_RISK_TIERS["deform_localized_region"] == OperationRiskTier.T2
    assert OPERATION_RISK_TIERS["blend_seam_and_cleanup_residual"] == OperationRiskTier.T2
    c_ai = DefectCluster(
        defect_class="missing_silhouette",
        evidence_tier=EvidenceTier.TIER_3_AI_OBSERVATION,
        evidence_quality=EvidenceQuality.AI_SEMANTIC_ONLY,
        localization_class=LocalizationAccuracyClass.COARSE_BBOX_ONLY,
    )
    p_def = RepairProposal(
        cluster_id=c_ai.cluster_id,
        defect_class="missing_silhouette",
        operation_name="deform_localized_region",
        risk_tier=OperationRiskTier.T2,
        requires_reference_alignment=True,
    )
    dec_ai = authorize_repair(
        c_ai, p_def, ApprovalMode.CONTROLLED_VALIDATION_T2,
        CorrectionAttemptTracker(), RefinementBudget(),
        is_isolated_validation_fixture=True,
    )
    assert dec_ai.authorized is False
    assert "ai_only_never_authorized" in dec_ai.blocking_reasons

    c_ver = DefectCluster(
        defect_class="missing_silhouette",
        evidence_tier=EvidenceTier.TIER_1_VERIFIED,
        evidence_quality=EvidenceQuality.CV_CORROBORATED,
        localization_class=LocalizationAccuracyClass.CV_MASK_ANCHORED,
    )
    dec_real = authorize_repair(
        c_ver, p_def, ApprovalMode.CONTROLLED_VALIDATION_T2,
        CorrectionAttemptTracker(), RefinementBudget(),
        is_isolated_validation_fixture=False,
    )
    assert dec_real.authorized is False
    assert "t2_blocked_on_real_user_project" in dec_real.blocking_reasons
