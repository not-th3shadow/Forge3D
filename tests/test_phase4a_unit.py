"""Tier 1 — Fast deterministic & unit tests for Milestone 4A refinement architecture."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import trimesh

from forge3d.inspection.agent_interface import CorrectionAttemptTracker
from forge3d.inspection.geometry import inspect_mesh_geometry
from forge3d.inspection.schemas import (
    AsymmetryComparisonResult,
    FindingSeverity,
    FindingSourceType,
    FindingStatus,
    GeometryInspectionResult,
    InspectionFinding,
    ReferenceComparisonSummary,
    RegistrationTransform,
    ViewComparisonResult,
)
from forge3d.project.manager import ProjectManager
from forge3d.project.recovery import apply_project_recovery, scan_project_for_recovery
from forge3d.refinement.authority import (
    OPERATION_RISK_TIERS,
    authorize_repair,
    check_reference_alignment_compatibility,
)
from forge3d.refinement.clustering import consolidate_findings_to_clusters
from forge3d.refinement.evaluator import evaluate_repair_candidate
from forge3d.refinement.sandbox import WorkingCopySandbox, compute_file_sha256
from forge3d.refinement.schemas import (
    ApprovalMode,
    CutterVolumeSpec,
    DefectCluster,
    EvidenceQuality,
    EvidenceTier,
    LocalizationAccuracyClass,
    OperationRiskTier,
    ProtectedRegionSpec,
    RefinementBudget,
    RepairOutcome,
    RepairProposal,
)
from forge3d.tools.registry import build_default_tool_registry


def _make_box_glb(path: Path, extents=(1.0, 1.0, 1.0), center=(0.0, 0.0, 0.0)) -> Path:
    m = trimesh.creation.box(extents=extents)
    m.apply_translation(center)
    path.parent.mkdir(parents=True, exist_ok=True)
    m.export(str(path), file_type="glb")
    return path


def test_tool_registry_phase4a_tools_validate() -> None:
    reg = build_default_tool_registry()
    for name in (
        "clean_degenerate_geometry",
        "remove_doubles_safe",
        "recalculate_normals",
        "fill_small_holes",
        "remove_small_floaters_guarded",
        "boolean_carve_region",
    ):
        td = reg.get(name)
        assert td is not None and td.implemented_in_phase1 is True
    assert reg.validate_call("clean_degenerate_geometry", {"max_face_drop_ratio": 0.01})["max_face_drop_ratio"] == 0.01
    assert reg.validate_call("remove_doubles_safe", {"preserve_uv_seams": True})["preserve_uv_seams"] is True
    assert reg.validate_call("fill_small_holes", {"max_sides": 12})["max_sides"] == 12
    assert reg.validate_call("boolean_carve_region", {"cutter_kind": "contour_prism", "solver": "EXACT"})["solver"] == "EXACT"
    with pytest.raises(ValueError):
        reg.validate_call("boolean_carve_region", {"solver": "BOGUS"})


def test_ai_only_never_authorized_even_with_high_confidence_and_t2_mode() -> None:
    ai_f = InspectionFinding(
        category="extra_or_duplicated_component",
        region_label="Right ornament",
        description="VLM claims extra gem on right side.",
        severity=FindingSeverity.HIGH,
        confidence=0.99,
        source_type=FindingSourceType.AI_VISUAL_INFERENCE,
        detection_method="observe_compare_v5",
        view_name="front",
        bbox_2d_norm=[0.2, 0.2, 0.4, 0.4],
    )
    clusters = consolidate_findings_to_clusters([ai_f])
    assert len(clusters) == 1
    c = clusters[0]
    assert c.evidence_tier == EvidenceTier.TIER_3_AI_OBSERVATION
    assert c.evidence_quality == EvidenceQuality.AI_SEMANTIC_ONLY
    assert c.localization_class == LocalizationAccuracyClass.COARSE_BBOX_ONLY
    assert len(c.ai_notes) == 1

    prop = RepairProposal(
        cluster_id=c.cluster_id,
        defect_class="extra_or_duplicated_component",
        operation_name="boolean_carve_region",
        risk_tier=OperationRiskTier.T2,
        cutter_spec=CutterVolumeSpec(safe=True),
    )
    dec = authorize_repair(
        c,
        prop,
        ApprovalMode.CONTROLLED_VALIDATION_T2,
        CorrectionAttemptTracker(),
        RefinementBudget(),
        is_isolated_validation_fixture=True,
    )
    assert dec.authorized is False
    assert "ai_only_never_authorized" in dec.blocking_reasons
    assert dec.eligible_for_suggestion is False


def test_suggest_only_default_and_t2_blocked_on_real_user_projects() -> None:
    geo_f = InspectionFinding(
        category="mesh_integrity",
        description="Detected 10 degenerate triangles.",
        severity=FindingSeverity.LOW,
        confidence=1.0,
        source_type=FindingSourceType.MEASURED_GEOMETRY,
        detection_method="triangle_area_check",
        confirmed_defect=True,
        affected_face_indices=[1, 2, 3],
    )
    c = consolidate_findings_to_clusters([geo_f])[0]
    assert c.evidence_tier == EvidenceTier.TIER_1_VERIFIED
    p_t0 = RepairProposal(
        cluster_id=c.cluster_id,
        defect_class=c.defect_class,
        operation_name="clean_degenerate_geometry",
        risk_tier=OPERATION_RISK_TIERS["clean_degenerate_geometry"],
    )
    # Default SUGGEST_ONLY never executes
    d_sug = authorize_repair(c, p_t0, ApprovalMode.SUGGEST_ONLY, CorrectionAttemptTracker(), RefinementBudget())
    assert d_sug.authorized is False
    assert "suggest_only_mode" in d_sug.blocking_reasons

    # Verified defect does NOT authorize unrelated tool!
    p_wrong = RepairProposal(
        cluster_id=c.cluster_id,
        defect_class=c.defect_class,
        operation_name="boolean_carve_region",
        risk_tier=OperationRiskTier.T2,
        cutter_spec=CutterVolumeSpec(safe=True),
    )
    d_wrong = authorize_repair(c, p_wrong, ApprovalMode.CONTROLLED_VALIDATION_T2, CorrectionAttemptTracker(), RefinementBudget(), is_isolated_validation_fixture=True)
    assert d_wrong.authorized is False
    assert any("operation_not_eligible_for_defect" in r for r in d_wrong.blocking_reasons)

    # T2 blocked on real user projects even when defect is Tier 1 Verified
    cv_f = InspectionFinding(
        category="filled_opening",
        description="Measured filled opening",
        confidence=0.9,
        source_type=FindingSourceType.QUANTITATIVE_REFERENCE,
        detection_method="hybrid_cv:filled_opening",
        view_name="front",
        bbox_2d_norm=[0.3, 0.3, 0.7, 0.7],
        supporting_evidence=["area_ratio=0.10", "alignment_conf=0.90"],
    )
    c_cv = consolidate_findings_to_clusters([cv_f])[0]
    p_t2 = RepairProposal(
        cluster_id=c_cv.cluster_id,
        defect_class="filled_opening",
        operation_name="boolean_carve_region",
        risk_tier=OperationRiskTier.T2,
        requires_reference_alignment=True,
        cutter_spec=CutterVolumeSpec(safe=True),
    )
    comp_ok = ReferenceComparisonSummary(
        views=[
            ViewComparisonResult(
                view="front", reference_path="r.png", render_path="c.png",
                registration=RegistrationTransform(confidence=0.92),
                alignment_confidence=0.92, proportion_band_agreement=0.95,
                ref_aspect_ratio=1.0, render_aspect_ratio=1.0,
            )
        ]
    )
    al_ok = check_reference_alignment_compatibility(comp_ok, ["front"], known_aligned_camera=True)
    d_real = authorize_repair(
        c_cv, p_t2, ApprovalMode.CONTROLLED_VALIDATION_T2,
        CorrectionAttemptTracker(), RefinementBudget(),
        alignment_result=al_ok, is_isolated_validation_fixture=False,
    )
    assert d_real.authorized is False
    assert "t2_blocked_on_real_user_project" in d_real.blocking_reasons

    d_fix = authorize_repair(
        c_cv, p_t2, ApprovalMode.CONTROLLED_VALIDATION_T2,
        CorrectionAttemptTracker(), RefinementBudget(),
        alignment_result=al_ok, is_isolated_validation_fixture=True,
    )
    assert d_fix.authorized is True


def test_cluster_consolidation_merges_opposite_views_and_preserves_ai_notes() -> None:
    f_front = InspectionFinding(
        category="excess_silhouette",
        description="Excess on front right",
        source_type=FindingSourceType.QUANTITATIVE_REFERENCE,
        detection_method="hybrid_cv:excess_silhouette",
        view_name="front",
        bbox_2d_norm=[0.1, 0.2, 0.3, 0.6],
        supporting_evidence=["side=anatomical_right", "area_ratio=0.08", "alignment_conf=0.88"],
    )
    f_back = InspectionFinding(
        category="excess_silhouette",
        description="Excess on back right",
        source_type=FindingSourceType.QUANTITATIVE_REFERENCE,
        detection_method="hybrid_cv:excess_silhouette",
        view_name="back",
        bbox_2d_norm=[0.7, 0.22, 0.9, 0.58],
        supporting_evidence=["side=anatomical_right", "area_ratio=0.09", "alignment_conf=0.86"],
    )
    f_vlm = InspectionFinding(
        category="extra_or_duplicated_component",
        description="Duplicate right exhaust stack",
        source_type=FindingSourceType.AI_VISUAL_INFERENCE,
        detection_method="observe_compare_v5",
        view_name="front",
        bbox_2d_norm=[0.12, 0.22, 0.28, 0.56],
    )
    clusters = consolidate_findings_to_clusters([f_vlm, f_front, f_back])
    assert len(clusters) == 1
    c = clusters[0]
    assert set(c.corroborating_views) == {"front", "back"}
    assert len(c.linked_finding_ids) == 3
    assert len(c.ai_notes) == 1
    assert c.evidence_tier == EvidenceTier.TIER_1_VERIFIED
    # Deterministic CV bbox wins over VLM bbox
    assert c.bbox_2d_norm == [0.1, 0.2, 0.3, 0.6]


def test_alignment_rejection_on_perspective_distortion_and_low_conf() -> None:
    bad_comp = ReferenceComparisonSummary(
        views=[
            ViewComparisonResult(
                view="front", reference_path="r.png", render_path="c.png",
                alignment_confidence=0.61, low_confidence=True,
                ref_aspect_ratio=1.0, render_aspect_ratio=0.72,
                proportion_band_agreement=0.68,
                proportion_band_widths_ref=[0.8, 0.8, 0.8, 0.8, 0.8],
                proportion_band_widths_render=[0.4, 0.6, 0.8, 0.9, 1.0],
            )
        ]
    )
    res = check_reference_alignment_compatibility(bad_comp, ["front"], known_aligned_camera=False)
    assert res.compatible is False
    assert any("perspective_distortion" in r for r in res.reasons)
    assert any("alignment_confidence_too_low" in r for r in res.reasons)


def test_sandbox_immutable_guard_atomic_promotion_and_retention(tmp_path: Path) -> None:
    raw_dir = tmp_path / "meshes" / "generated_raw"
    raw_dir.mkdir(parents=True)
    orig = _make_box_glb(raw_dir / "hero.glb")
    orig_sha = compute_file_sha256(orig)

    sb = WorkingCopySandbox(
        work_root=tmp_path / "work",
        run_id="rrun_test",
        original_mesh_path=orig,
        immutable_dirs=[raw_dir],
    )
    with pytest.raises(PermissionError):
        sb.assert_not_immutable_path(orig)
    with pytest.raises(PermissionError):
        sb.assert_not_immutable_path(raw_dir / "tamper.glb")

    cand = _make_box_glb(sb.create_candidate_dir(1) / "cand.glb", extents=(2.0, 1.0, 1.0))
    promoted, new_sha = sb.promote_candidate_atomically(cand, None, step_index=1)
    assert promoted.exists() and new_sha != orig_sha
    assert sb.require_original_intact("unit") == orig_sha

    # Ensure prune never deletes base_snapshot or accepted_current
    for i in range(5):
        (sb.checkpoints_dir / f"step_{i:03d}_pre.blend").write_bytes(b"blend")
    sb.prune_work_artifacts(max_checkpoints_retained=2)
    assert sb.base_glb_path.exists()
    assert sb.accepted_glb_path.exists()
    assert len(list(sb.checkpoints_dir.glob("*.blend"))) == 2


def test_evaluator_blocks_regression_even_when_target_metric_improves(tmp_path: Path) -> None:
    p_orig = _make_box_glb(tmp_path / "orig.glb")
    p_bef = _make_box_glb(tmp_path / "bef.glb")
    p_aft = _make_box_glb(tmp_path / "aft.glb", center=(0.5, 0.0, 0.0))  # shifted -> damages locked region!

    g_orig = inspect_mesh_geometry(p_orig)
    g_bef = g_orig.model_copy(
        update={
            "degenerate_triangle_count": 5,
            "non_manifold_edge_count": 0,
            "geometric_non_manifold_edge_count": 0,
        }
    )
    g_aft = g_orig.model_copy(
        update={
            "degenerate_triangle_count": 0,
            "non_manifold_edge_count": 3,
            "geometric_non_manifold_edge_count": 3,
        }
    )  # regressed!

    c = DefectCluster(defect_class="degenerate_triangles")
    prot = [ProtectedRegionSpec(label="center_box", bounds_3d_blender=[[-0.6, -0.6, -0.6], [0.6, 0.6, 0.6]])]
    verdict = evaluate_repair_candidate(
        operation_name="clean_degenerate_geometry",
        cluster=c,
        before_geo=g_bef,
        after_geo=g_aft,
        original_geo=g_orig,
        before_mesh_path=p_bef,
        after_mesh_path=p_aft,
        original_mesh_path=p_orig,
        protected_regions=prot,
    )
    assert verdict.accepted is False
    assert any(r.startswith("no_non_manifold_regression:") for r in verdict.rejection_reasons)
    assert any(r.startswith("protected_region_intact:") for r in verdict.rejection_reasons)


def test_sqlite_refinement_persistence_and_crash_recovery(tmp_path: Path) -> None:
    proj = ProjectManager.create(tmp_path, "CrashRecoveryTest")
    try:
        orig = _make_box_glb(proj.generated_raw_meshes_dir / "asset.glb")
        sb = WorkingCopySandbox(
            work_root=proj.refinement_work_dir,
            run_id="rrun_crash",
            original_mesh_path=orig,
        )
        sb.create_candidate_dir(1).joinpath("partial.tmp").write_bytes(b"partial")
        sb.update_journal(run_status="running", active_tx_state="executing", active_step_id="rstep_1")
        proj.db.upsert_refinement_run(
            {
                "id": "rrun_crash",
                "project_name": proj.metadata.name,
                "original_mesh_path": str(orig),
                "original_sha256": sb.original_sha256,
                "status": "running",
                "approval_mode": "bounded_auto_verified",
            }
        )
        proj.db.upsert_refinement_step(
            {
                "id": "rstep_1",
                "run_id": "rrun_crash",
                "step_index": 1,
                "operation_name": "clean_degenerate_geometry",
                "tx_state": "executing",
                "verdict": "pending",
            }
        )

        # Simulate restart recovery scan & apply
        rep = scan_project_for_recovery(proj)
        assert rep.has_recoverable_items
        assert len(rep.incomplete_refinement_runs) == 1

        res = apply_project_recovery(proj, rep)
        assert len(res["recovered_refinements"]) == 1
        rec = res["recovered_refinements"][0]
        assert rec["original_integrity_verified"] is True
        assert rec["cleaned_candidate_dirs"] == 1

        run_row = proj.db.get_refinement_run("rrun_crash")
        assert run_row is not None and run_row["status"] == "recovered_rolled_back"
        assert run_row["recovery_count"] == 1
        steps = proj.db.list_refinement_steps("rrun_crash")
        assert steps[0]["tx_state"] == "recovered_rolled_back"
        assert steps[0]["rollback_reason"] == "crash_or_restart_recovery"
    finally:
        proj.close()


def test_prune_checkpoints_preserves_last_recoverable_checkpoint(tmp_path: Path) -> None:
    from forge3d.core.models import CheckpointRecord

    proj = ProjectManager.create(tmp_path, "CkptProtectTest")
    try:
        p1 = proj.checkpoints_dir / "c1.blend"
        p1.write_bytes(b"blend1")
        proj.record_checkpoint(CheckpointRecord(id="c1", label="only", blend_path=str(p1)))
        removed = proj.prune_checkpoints(max_keep=0)
        assert removed == 0
        assert p1.exists()
    finally:
        proj.close()


def test_evaluator_spatial_self_intersection_check(tmp_path: Path) -> None:
    p_orig = _make_box_glb(tmp_path / "si_orig.glb", extents=(1.0, 1.0, 1.0))
    p_bef = _make_box_glb(tmp_path / "si_bef.glb", extents=(1.0, 1.0, 1.0))
    p_aft = _make_box_glb(tmp_path / "si_aft.glb", extents=(1.0, 1.0, 1.0))
    g_base = inspect_mesh_geometry(p_orig)
    c = DefectCluster(defect_class="degenerate_triangles")

    # 1. Strict fail when before_si == 0 and after_si > 0
    g_bef0 = g_base.model_copy(update={"degenerate_triangle_count": 2, "self_intersection_pair_count": 0, "self_intersection_face_indices": []})
    g_aft0 = g_base.model_copy(update={"degenerate_triangle_count": 0, "self_intersection_pair_count": 1, "self_intersection_face_indices": [0]})
    v0 = evaluate_repair_candidate(
        operation_name="clean_degenerate_geometry", cluster=c,
        before_geo=g_bef0, after_geo=g_aft0, original_geo=g_base,
        before_mesh_path=p_bef, after_mesh_path=p_aft, original_mesh_path=p_orig,
    )
    assert not v0.accepted
    assert any("no_self_intersection_regression" in r for r in v0.rejection_reasons)

    # 2. Strict fail when a NEW SI zone appears far from existing SI faces
    p_aft_far = _make_box_glb(tmp_path / "si_aft_far.glb", extents=(1.0, 1.0, 1.0), center=(2.0, 0.0, 0.0))
    g_bef1 = g_base.model_copy(update={"degenerate_triangle_count": 2, "self_intersection_pair_count": 4, "self_intersection_face_indices": [0]})
    g_aft1 = g_base.model_copy(update={"degenerate_triangle_count": 0, "self_intersection_pair_count": 5, "self_intersection_face_indices": [0]})
    v1 = evaluate_repair_candidate(
        operation_name="clean_degenerate_geometry", cluster=c,
        before_geo=g_bef1, after_geo=g_aft1, original_geo=g_base,
        before_mesh_path=p_bef, after_mesh_path=p_aft_far, original_mesh_path=p_orig,
    )
    assert not v1.accepted
    assert any("new_self_intersection_zone_created" in r for r in v1.rejection_reasons)


def test_tool_registry_clean_boolean_residual_fragments() -> None:
    reg = build_default_tool_registry()
    td = reg.get("clean_boolean_residual_fragments")
    assert td is not None and td.implemented_in_phase1 is True
    assert OPERATION_RISK_TIERS["clean_boolean_residual_fragments"] == OperationRiskTier.T2
    validated = reg.validate_call(
        "clean_boolean_residual_fragments",
        {"max_fragment_area_ratio": 0.05, "allowed_fragment_bboxes_blender": [[[0, 0, 0], [0.1, 0.1, 0.1]]]},
    )
    assert validated["max_fragment_area_ratio"] == 0.05


def test_evaluator_boundary_loops_new_components_and_export_fidelity(tmp_path: Path) -> None:
    p_orig = _make_box_glb(tmp_path / "ef_orig.glb", extents=(1.0, 1.0, 1.0))
    p_bef = _make_box_glb(tmp_path / "ef_bef.glb", extents=(1.0, 1.0, 1.0))
    p_aft = _make_box_glb(tmp_path / "ef_aft.glb", extents=(1.0, 1.0, 1.0))
    g_base = inspect_mesh_geometry(p_orig)
    c = DefectCluster(defect_class="degenerate_triangles")

    # Reject hole-punching (geometric_boundary_loop_count regressed) & new disconnected component
    # & fabricated vertex-split explosion
    g_bef = g_base.model_copy(
        update={
            "degenerate_triangle_count": 4,
            "geometric_vertex_count": 8,
            "render_vertex_count": 8,
            "geometric_boundary_loop_count": 0,
            "geometric_boundary_edge_count": 0,
            "geometric_disconnected_components": 1,
            "has_vertex_normals_attr": False,
        }
    )
    g_aft = g_base.model_copy(
        update={
            "degenerate_triangle_count": 0,
            "geometric_vertex_count": 8,
            "render_vertex_count": 36,  # huge fabricated split increase without source normals!
            "geometric_boundary_loop_count": 2,
            "geometric_boundary_edge_count": 6,
            "geometric_disconnected_components": 3,
            "has_vertex_normals_attr": True,
        }
    )
    v = evaluate_repair_candidate(
        operation_name="clean_degenerate_geometry",
        cluster=c,
        before_geo=g_bef,
        after_geo=g_aft,
        original_geo=g_bef,
        before_mesh_path=p_bef,
        after_mesh_path=p_aft,
        original_mesh_path=p_orig,
    )
    assert v.accepted is False
    assert v.outcome == RepairOutcome.REJECTED
    assert any("no_boundary_loop_regression" in r for r in v.rejection_reasons)
    assert any("no_unintended_new_components" in r for r in v.rejection_reasons)
    assert any("shading_and_export_fidelity_ok" in r for r in v.rejection_reasons)


def test_geometry_separates_render_vertices_from_geometric_topology(tmp_path: Path) -> None:
    # Two-cube separate scene exported to GLB: vertices share positions only when duplicated inside object
    box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    # Force per-corner unshared vertices (24 render vertices representing 8 geometric vertices)
    verts_split = box.vertices[box.faces.reshape(-1)]
    faces_split = np.arange(len(verts_split), dtype=np.int64).reshape(-1, 3)
    m_split = trimesh.Trimesh(vertices=verts_split, faces=faces_split, process=False)
    p = tmp_path / "split_box.glb"
    m_split.export(str(p), file_type="glb")

    geo = inspect_mesh_geometry(p)
    assert geo.render_vertex_count == 36
    assert geo.geometric_vertex_count == 8
    assert geo.render_seam_split_vertex_count == 28
    assert geo.geometric_boundary_edge_count == 0
    assert geo.geometric_boundary_loop_count == 0
    assert geo.geometric_disconnected_components == 1
    assert geo.geometric_watertight is True


def test_evaluator_classifies_improved_but_incomplete_honestly(tmp_path: Path) -> None:
    p_orig = _make_box_glb(tmp_path / "inc_orig.glb", extents=(1.0, 1.0, 1.0))
    p_bef = _make_box_glb(tmp_path / "inc_bef.glb", extents=(1.0, 1.0, 1.0))
    p_aft = _make_box_glb(tmp_path / "inc_aft.glb", extents=(1.0, 1.0, 1.0))
    g_base = inspect_mesh_geometry(p_orig)
    c = DefectCluster(defect_class="filled_opening", primary_view="front")

    # Create mock comparison where opening count drops 2 -> 1 (improved, but 1 remains!)
    comp_bef = ReferenceComparisonSummary(
        mean_silhouette_iou=0.80,
        views=[
            ViewComparisonResult(
                view="front", reference_path="r.png", render_path="b.png",
                silhouette_iou=0.80,
                opening_regions=[
                    {"kind": "filled_opening", "bbox_norm": [0.3, 0.3, 0.7, 0.7]},
                    {"kind": "filled_opening", "bbox_norm": [0.1, 0.1, 0.2, 0.2]},
                ],
            )
        ],
    )
    comp_aft = ReferenceComparisonSummary(
        mean_silhouette_iou=0.88,
        views=[
            ViewComparisonResult(
                view="front", reference_path="r.png", render_path="a.png",
                silhouette_iou=0.88,
                opening_regions=[{"kind": "filled_opening", "bbox_norm": [0.1, 0.1, 0.2, 0.2]}],
            )
        ],
    )
    v_allow = evaluate_repair_candidate(
        operation_name="boolean_carve_region",
        cluster=c,
        before_geo=g_base,
        after_geo=g_base,
        original_geo=g_base,
        before_mesh_path=p_bef,
        after_mesh_path=p_aft,
        original_mesh_path=p_orig,
        before_comp=comp_bef,
        after_comp=comp_aft,
        original_comp=comp_bef,
        allow_partial_repair_acceptance=True,
    )
    assert v_allow.accepted is True
    assert v_allow.outcome == RepairOutcome.IMPROVED_BUT_INCOMPLETE

    v_strict = evaluate_repair_candidate(
        operation_name="boolean_carve_region",
        cluster=c,
        before_geo=g_base,
        after_geo=g_base,
        original_geo=g_base,
        before_mesh_path=p_bef,
        after_mesh_path=p_aft,
        original_mesh_path=p_orig,
        before_comp=comp_bef,
        after_comp=comp_aft,
        original_comp=comp_bef,
        allow_partial_repair_acceptance=False,
    )
    assert v_strict.accepted is False
    assert v_strict.outcome == RepairOutcome.IMPROVED_BUT_INCOMPLETE


def test_residuals_protects_reference_supported_thin_structure(tmp_path: Path) -> None:
    from PIL import Image
    from forge3d.refinement.residuals import _project_points_ref_support
    from forge3d.inspection.renderer import InspectionRenderResult

    # Opaque reference silhouette centered on transparent background -> projected points near center are supported
    ref_p = tmp_path / "ref_full.png"
    im_full = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    from PIL import ImageDraw
    ImageDraw.Draw(im_full).rectangle((16, 16, 48, 48), fill=(200, 200, 200, 255))
    im_full.save(ref_p)
    # Empty transparent reference -> point is unsupported (floating unreferenced fragment!)
    ref_empty = tmp_path / "ref_empty.png"
    Image.new("RGBA", (64, 64), (0, 0, 0, 0)).save(ref_empty)

    cam_json = tmp_path / "cameras.json"
    cam_json.write_text(
        json.dumps(
            {
                "normalization": {"scale": 1.0, "offset": [0.0, 0.0, 0.0]},
                "cameras": {
                    "front": {
                        "resolution": 64,
                        "view_matrix": np.eye(4).tolist(),
                        "projection_matrix": np.eye(4).tolist(),
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    renders = InspectionRenderResult(
        cache_key="k", output_dir=tmp_path, cameras_json_path=cam_json,
        resolution=64, views=["front"], passes=["clay"], files={}, cameras={}, normalization={},
    )
    comp = ReferenceComparisonSummary(
        views=[
            ViewComparisonResult(
                view="front", reference_path=str(ref_p), render_path=str(ref_p),
                registration=RegistrationTransform(scale=1.0, tx=0.0, ty=0.0, confidence=1.0),
            )
        ]
    )
    pts = np.array([[0.0, 0.0, 0.0], [0.1, 0.1, 0.0]], dtype=np.float64)
    assert _project_points_ref_support(pts, renders, comp, {"front": ref_p}) == 1.0
    assert _project_points_ref_support(pts, renders, comp, {"front": ref_empty}) == 0.0

    # Multi-view min-support: if excess in front (0.0) even though overlapping body in left (1.0),
    # MUST return 0.0 so detached exhaust/pod chips are NOT misclassified as protected thin structures!
    cam_json.write_text(
        json.dumps(
            {
                "normalization": {"scale": 1.0, "offset": [0.0, 0.0, 0.0]},
                "cameras": {
                    "front": {"resolution": 64, "view_matrix": np.eye(4).tolist(), "projection_matrix": np.eye(4).tolist()},
                    "left": {"resolution": 64, "view_matrix": np.eye(4).tolist(), "projection_matrix": np.eye(4).tolist()},
                },
            }
        ),
        encoding="utf-8",
    )
    comp_mv = ReferenceComparisonSummary(
        views=[
            ViewComparisonResult(
                view="front", reference_path=str(ref_empty), render_path=str(ref_empty),
                registration=RegistrationTransform(scale=1.0, tx=0.0, ty=0.0, confidence=1.0),
            ),
            ViewComparisonResult(
                view="left", reference_path=str(ref_p), render_path=str(ref_p),
                registration=RegistrationTransform(scale=1.0, tx=0.0, ty=0.0, confidence=1.0),
            ),
        ]
    )
    assert _project_points_ref_support(pts, renders, comp_mv, {"front": ref_empty, "left": ref_p}) == 0.0
    comp_mv_ok = ReferenceComparisonSummary(
        views=[
            ViewComparisonResult(
                view="front", reference_path=str(ref_p), render_path=str(ref_p),
                registration=RegistrationTransform(scale=1.0, tx=0.0, ty=0.0, confidence=1.0),
            ),
            ViewComparisonResult(
                view="left", reference_path=str(ref_p), render_path=str(ref_p),
                registration=RegistrationTransform(scale=1.0, tx=0.0, ty=0.0, confidence=1.0),
            ),
        ]
    )
    assert _project_points_ref_support(pts, renders, comp_mv_ok, {"front": ref_p, "left": ref_p}) == 1.0


def test_residuals_needle_sliver_vs_normal_fan_separation(tmp_path: Path) -> None:
    from forge3d.refinement.residuals import _count_sliver_triangles_in_box

    # Normal arch fan triangle: base=0.5, height=0.005 (AR ~ 50? no, AR=0.5*0.5/(2*0.00125)=100, alt=0.005 >= 0.002*diag=0.001)
    # Use diag=1.0 unit box context by adding opposite corner vertex -> alt_thresh = 0.002
    v_fan = np.array([
        [0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.25, 0.005, 0.0],
        [0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
    ], dtype=np.float64)
    p_fan = tmp_path / "fan.glb"
    trimesh.Trimesh(vertices=v_fan, faces=[[0, 1, 2], [3, 4, 5]], process=False).export(str(p_fan), file_type="glb")
    assert _count_sliver_triangles_in_box(p_fan, None) == 0

    # True crushed needle sliver: base=0.5, height=0.0005 (alt=0.0005 < 0.002*diag AND AR > 35)
    v_needle = np.array([
        [0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.25, 0.0005, 0.0],
        [0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
    ], dtype=np.float64)
    p_needle = tmp_path / "needle.glb"
    trimesh.Trimesh(vertices=v_needle, faces=[[0, 1, 2], [3, 4, 5]], process=False).export(str(p_needle), file_type="glb")
    assert _count_sliver_triangles_in_box(p_needle, None) == 1
