"""Tier 1 unit tests for Milestone 4C strict completion criteria, faceting, symmetry & iterative guards."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh

from forge3d.inspection.schemas import (
    ReferenceComparisonSummary,
    RegistrationTransform,
    ViewComparisonResult,
)
from forge3d.refinement.candidates import generate_deformation_candidates
from forge3d.refinement.completion import (
    DeformationCompletionCriteria,
    evaluate_repair_completion,
    measure_surface_faceting_regression,
)
from forge3d.refinement.schemas import (
    DeformationMaskSpec,
    IterativeRefinementConfig,
    RepairOutcome,
    SilhouetteCorrectionPlan,
    TubeSliceTarget,
)
from forge3d.refinement.silhouette_solver import (
    _find_matching_1d_run,
    check_reference_lr_symmetry,
)
from forge3d.tools.registry import build_default_tool_registry


def _save_png_mask(path: Path, mask: np.ndarray) -> Path:
    from PIL import Image

    arr = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.uint8)
    arr[mask] = (200, 180, 160, 255)
    Image.fromarray(arr, mode="RGBA").save(path)
    return path


def _make_vr(view: str, ref_p: Path, ren_p: Path, iou: float) -> ViewComparisonResult:
    return ViewComparisonResult(
        view=view,
        reference_path=str(ref_p),
        render_path=str(ren_p),
        silhouette_path=str(ren_p),
        silhouette_iou=iou,
        registration=RegistrationTransform(scale=1.0, tx=0.0, ty=0.0),
    )


def test_tool_registry_phase4c_tools_and_params() -> None:
    reg = build_default_tool_registry()
    v1 = reg.validate_call(
        "relax_and_smooth_region",
        {"passes": 3, "smoothing_factor": 0.2, "mask_spec": {"falloff_radius_norm": 0.1}},
    )
    assert v1["passes"] == 3
    v2 = reg.validate_call(
        "deform_localized_region",
        {
            "mode": "tube_slice_correct",
            "displacement_scale_norm": 1.0,
            "adaptive_subdivide": True,
            "slice_targets": [
                {
                    "center_blender": [0, 0, 0.5],
                    "axis_blender": [0, 0, 1],
                    "trans1_blender": [1, 0, 0],
                    "trans2_blender": [0, 1, 0],
                    "scale1": 0.8,
                    "scale2": 0.8,
                    "u_coord": 0.5,
                    "half_thickness": 0.05,
                }
            ],
        },
    )
    assert v2["mode"] == "tube_slice_correct"
    assert v2["adaptive_subdivide"] is True


def test_completion_criteria_blocks_positive_iou_with_large_remaining_discrepancy(tmp_path: Path) -> None:
    """A positive global IoU gain MUST NOT classify a substantially incomplete edit as fully_repaired."""
    ref = np.zeros((128, 128), dtype=bool)
    ref[32:96, 40:88] = True
    orig_ren = ref.copy()
    orig_ren[40:88, 88:112] = True  # Large 24px excess protrusion
    partial_ren = ref.copy()
    partial_ren[40:88, 88:106] = True  # Only shaved 6px of 24px -> 75% still remains!

    p_ref = _save_png_mask(tmp_path / "ref.png", ref)
    p_orig = _save_png_mask(tmp_path / "orig.png", orig_ren)
    p_part = _save_png_mask(tmp_path / "part.png", partial_ren)
    p_full = _save_png_mask(tmp_path / "full.png", ref)

    c_orig = ReferenceComparisonSummary(
        mean_silhouette_iou=0.72,
        views=[_make_vr("front", p_ref, p_orig, 0.72)],
    )
    c_part = ReferenceComparisonSummary(
        mean_silhouette_iou=0.78,
        views=[_make_vr("front", p_ref, p_part, 0.78)],
    )
    c_full = ReferenceComparisonSummary(
        mean_silhouette_iou=1.0,
        views=[_make_vr("front", p_ref, p_full, 1.0)],
    )

    ev_part = evaluate_repair_completion(
        original_comp=c_orig,
        after_comp=c_part,
        target_bboxes_by_view={"front": [0.6, 0.25, 0.95, 0.75]},
        corroborating_views=["front"],
    )
    assert not ev_part.all_criteria_met
    assert ev_part.recommended_outcome == RepairOutcome.IMPROVED_BUT_INCOMPLETE
    assert ev_part.resolved_target_discrepancy_pct < 75.0
    assert any("target_discrepancy_unresolved" in u for u in ev_part.unmet_criteria)

    ev_full = evaluate_repair_completion(
        original_comp=c_orig,
        after_comp=c_full,
        target_bboxes_by_view={"front": [0.6, 0.25, 0.95, 0.75]},
        corroborating_views=["front"],
    )
    assert ev_full.all_criteria_met
    assert ev_full.recommended_outcome == RepairOutcome.FULLY_REPAIRED
    assert ev_full.resolved_target_discrepancy_pct >= 99.0


def test_measure_surface_faceting_regression_detects_spike(tmp_path: Path) -> None:
    m1 = trimesh.creation.icosphere(subdivisions=2, radius=0.4)
    p1 = tmp_path / "smooth.glb"
    m1.export(p1)
    m2 = m1.copy()
    # Pull one vertex sharply outward creating a faceted spike
    m2.vertices[0] += np.array([0.0, 0.0, 0.65])
    p2 = tmp_path / "spiked.glb"
    m2.export(p2)

    new_fac, new_sev, _cnt = measure_surface_faceting_regression(p1, p2)
    assert new_fac > 0
    assert new_sev > 0


def test_reference_lr_symmetry_respects_intentional_asymmetry(tmp_path: Path) -> None:
    sym = np.zeros((100, 100), dtype=bool)
    sym[20:80, 30:70] = True
    asym = sym.copy()
    asym[35:60, 70:94] = True  # Intentional wing pod on one side

    p_sym = _save_png_mask(tmp_path / "sym.png", sym)
    p_asym = _save_png_mask(tmp_path / "asym.png", asym)

    is_s, s_iou = check_reference_lr_symmetry(
        ReferenceComparisonSummary(mean_silhouette_iou=1.0, views=[_make_vr("front", p_sym, p_sym, 1.0)])
    )
    assert is_s and s_iou >= 0.99
    is_a, a_iou = check_reference_lr_symmetry(
        ReferenceComparisonSummary(mean_silhouette_iou=1.0, views=[_make_vr("front", p_asym, p_asym, 1.0)])
    )
    assert not is_a and a_iou < 0.94


def test_find_matching_1d_run_isolates_target_from_adjacent_surface() -> None:
    row = np.zeros(128, dtype=bool)
    row[20:52] = True   # Target finger/cylinder A
    row[57:88] = True   # Adjacent protected finger/cylinder B (5px gap!)
    r_a = _find_matching_1d_run(row, 22.0, 50.0)
    assert r_a == (20.0, 51.0)
    r_b = _find_matching_1d_run(row, 58.0, 86.0)
    assert r_b == (57.0, 87.0)


def test_tube_slice_candidates_respect_step_scale_and_subdivide() -> None:
    plan = SilhouetteCorrectionPlan(
        safe=True,
        defect_class="excess_silhouette",
        primary_view="front",
        mode="tube_slice_correct",
        adaptive_subdivide=True,
        mask_spec=DeformationMaskSpec(target_bounds_blender=[[-0.3, -0.3, 0.2], [0.3, 0.3, 0.9]], falloff_radius_norm=0.2),
        slice_targets=[
            TubeSliceTarget(
                center_blender=[0, 0, 0.5],
                axis_blender=[0, 0, 1],
                trans1_blender=[1, 0, 0],
                trans2_blender=[0, 1, 0],
                scale1=0.6,
                scale2=0.6,
                u_coord=0.5,
                half_thickness=0.05,
            )
        ],
        displacement_scale_norm=1.0,
    )
    cands = generate_deformation_candidates(plan, max_candidates=3, step_scale=0.5)
    assert len(cands) == 3
    assert cands[0][1]["mode"] == "tube_slice_correct"
    assert cands[0][1]["displacement_scale_norm"] < 0.5
    assert cands[2][1]["adaptive_subdivide"] is True


def test_iterative_config_defaults_are_bounded() -> None:
    cfg = IterativeRefinementConfig()
    assert 1 <= cfg.max_iterations <= 10
    assert 0.1 < cfg.adaptive_step_decay < 1.0
    assert cfg.max_cumulative_displacement_norm <= 0.4
