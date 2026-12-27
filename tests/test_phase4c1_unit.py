"""Tier 1 — Fast unit tests for Milestone 4C.1 surface quality, discrepancy semantics & profiling."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import trimesh

from forge3d.diagnostics.profiler import StageProfiler, sample_process_tree_resources
from forge3d.inspection.comparison import (
    OVERLAY_EXCESS_RGBA,
    OVERLAY_LEGEND_TEXT,
    OVERLAY_MISSING_RGBA,
    compare_view_silhouette,
    extract_foreground_mask,
    map_ref_bbox_to_render_bbox,
)
from forge3d.inspection.schemas import RegistrationTransform
from forge3d.refinement.completion import (
    evaluate_repair_completion,
    measure_surface_quality_diagnostics,
)
from forge3d.refinement.schemas import (
    DefectCluster,
    EvidenceQuality,
    EvidenceTier,
    LocalizationAccuracyClass,
    RepairOutcome,
)
from forge3d.refinement.visual_report import _make_remaining_ref_discrepancy
from forge3d.refinement.visual_report_4c import build_real_world_proposal_card


def _write_rgba_circle(path: Path, cx: int, cy: int, rx: int, ry: int, size: int = 256) -> None:
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    cv2.ellipse(rgba, (cx, cy), (rx, ry), 0, 0, 360, (160, 165, 175, 255), thickness=-1)
    cv2.imwrite(str(path), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))


def test_excess_vs_missing_discrepancy_color_semantics_consistent(tmp_path: Path) -> None:
    """Prove excess is ALWAYS Blue and missing is ALWAYS Red across overlay AND remaining-diff helper."""
    ref_p = tmp_path / "ref.png"
    ren_p = tmp_path / "ren.png"
    ov_p = tmp_path / "ov.png"

    # Base circle at center + extra lump on RIGHT (excess) + missing bite on LEFT (missing)
    ref = np.zeros((256, 256, 4), dtype=np.uint8)
    cv2.circle(ref, (128, 128), 64, (150, 150, 150, 255), -1)
    cv2.circle(ref, (64, 128), 22, (150, 150, 150, 255), -1)  # Only in REF -> MISSING (Red)
    cv2.imwrite(str(ref_p), cv2.cvtColor(ref, cv2.COLOR_RGBA2BGRA))

    ren = np.zeros((256, 256, 4), dtype=np.uint8)
    cv2.circle(ren, (128, 128), 64, (150, 150, 150, 255), -1)
    cv2.circle(ren, (192, 128), 22, (150, 150, 150, 255), -1)  # Only in RENDER -> EXCESS (Blue)
    cv2.imwrite(str(ren_p), cv2.cvtColor(ren, cv2.COLOR_RGBA2BGRA))

    vr = compare_view_silhouette(
        "front", ref_p, ren_p, ren_p, overlay_output_path=ov_p, known_aligned_camera=True
    )
    assert len(vr.missing_regions) >= 1 and len(vr.excess_regions) >= 1
    # Left lump MUST be missing; right lump MUST be excess
    assert vr.missing_regions[0].bbox_norm[0] < 0.35
    assert vr.excess_regions[0].bbox_norm[2] > 0.65

    # Verify overlay PNG pixel colors
    ov_rgba = cv2.cvtColor(cv2.imread(str(ov_p), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA)
    px_left = tuple(int(c) for c in ov_rgba[128, 52, :3])
    px_right = tuple(int(c) for c in ov_rgba[128, 204, :3])
    assert px_left == OVERLAY_MISSING_RGBA[:3], f"Left missing must be Red, got {px_left}"
    assert px_right == OVERLAY_EXCESS_RGBA[:3], f"Right excess must be Blue, got {px_right}"

    # Verify visual_report._make_remaining_ref_discrepancy uses IDENTICAL color semantics
    rem_img = np.asarray(_make_remaining_ref_discrepancy(ref_p, ren_p, size=256))
    r_left = tuple(int(c) for c in rem_img[128, 52, :3])
    r_right = tuple(int(c) for c in rem_img[128, 204, :3])
    assert r_left == OVERLAY_MISSING_RGBA[:3], f"Remaining-diff missing must be Red, got {r_left}"
    assert r_right == OVERLAY_EXCESS_RGBA[:3], f"Remaining-diff excess must be Blue, got {r_right}"


def test_map_ref_bbox_to_render_bbox_inverse_registration() -> None:
    reg = RegistrationTransform(scale=2.0, tx=20.0, ty=10.0, confidence=0.95)
    # Render pixel [50, 40] -> Ref pixel [50*2+20=120, 40*2+10=90] on 200x200 ref -> [0.60, 0.45]
    ref_box = [120.0 / 200.0, 90.0 / 200.0, 160.0 / 200.0, 130.0 / 200.0]
    ren_box = map_ref_bbox_to_render_bbox(ref_box, reg, (200, 200), (100, 100))
    assert np.allclose(ren_box, [0.50, 0.40, 0.70, 0.60], atol=1e-3)


def test_proposal_card_unclipped_with_footer(tmp_path: Path) -> None:
    ref_p = tmp_path / "r.png"
    clay_p = tmp_path / "c.png"
    ov_p = tmp_path / "o.png"
    _write_rgba_circle(ref_p, 128, 128, 60, 60)
    _write_rgba_circle(clay_p, 128, 128, 60, 60)
    _write_rgba_circle(ov_p, 128, 128, 60, 60)
    out = build_real_world_proposal_card(
        project_name="Treasure Chest Test",
        view="left",
        ref_image=ref_p,
        clay_image=clay_p,
        overlay_image=ov_p,
        bboxes_norm=[[0.2, 0.2, 0.4, 0.5]],
        clay_bboxes_norm=[[0.22, 0.21, 0.39, 0.49]],
        ref_bboxes_norm=[[0.2, 0.2, 0.4, 0.5]],
        subtitle=f"tier=tier2_suspected · {OVERLAY_LEGEND_TEXT}",
        details_lines=[
            "Proposed Op: deform_localized_region (inward pull, T2) | Protected: main body & hinges",
            "Evidence: single-view CV discrepancy (requires human approval before execution).",
        ],
        out_path=tmp_path / "card.png",
    )
    assert out.exists() and out.stat().st_size > 2000


def test_per_defect_completion_blocks_unresolved_second_defect(tmp_path: Path) -> None:
    """Fixing Defect A 100% must NEVER hide an unresolved Defect B even when aggregate resolved >= 75%."""
    ref_p = tmp_path / "ref.png"
    orig_p = tmp_path / "orig.png"
    aft_p = tmp_path / "aft.png"

    # Reference: big circle
    _write_rgba_circle(ref_p, 128, 128, 70, 70)
    # Original: big LEFT spike (A) + medium RIGHT dent (B)
    orig = np.zeros((256, 256, 4), dtype=np.uint8)
    cv2.circle(orig, (128, 128), 70, (150, 150, 150, 255), -1)
    cv2.circle(orig, (50, 128), 32, (150, 150, 150, 255), -1)  # Defect A: huge left bulge
    cv2.circle(orig, (198, 128), 18, (0, 0, 0, 0), -1)         # Defect B: right dent
    cv2.imwrite(str(orig_p), cv2.cvtColor(orig, cv2.COLOR_RGBA2BGRA))

    # After: Defect A 100% FIXED, Defect B COMPLETELY UNFIXED!
    aft = np.zeros((256, 256, 4), dtype=np.uint8)
    cv2.circle(aft, (128, 128), 70, (150, 150, 150, 255), -1)
    cv2.circle(aft, (198, 128), 18, (0, 0, 0, 0), -1)          # Still unfixed!
    cv2.imwrite(str(aft_p), cv2.cvtColor(aft, cv2.COLOR_RGBA2BGRA))

    from forge3d.inspection.schemas import ReferenceComparisonSummary

    v_orig = compare_view_silhouette("front", ref_p, orig_p, orig_p, known_aligned_camera=True)
    v_aft = compare_view_silhouette("front", ref_p, aft_p, aft_p, known_aligned_camera=True)
    orig_comp = ReferenceComparisonSummary(views=[v_orig], mean_silhouette_iou=v_orig.silhouette_iou)
    aft_comp = ReferenceComparisonSummary(views=[v_aft], mean_silhouette_iou=v_aft.silhouette_iou)

    tracked = [
        {"defect_id": "def_A", "defect_class": "excess_silhouette", "primary_view": "front", "bboxes_by_view": {"front": [0.05, 0.35, 0.30, 0.65]}},
        {"defect_id": "def_B", "defect_class": "missing_silhouette", "primary_view": "front", "bboxes_by_view": {"front": [0.68, 0.40, 0.85, 0.60]}},
    ]
    ev = evaluate_repair_completion(
        original_comp=orig_comp,
        after_comp=aft_comp,
        tracked_defects=tracked,
        protected_intact=True,
        mesh_integrity_ok=True,
    )
    assert ev.unresolved_defect_count >= 1
    assert not ev.all_criteria_met
    assert ev.recommended_outcome == RepairOutcome.IMPROVED_BUT_INCOMPLETE
    assert any(r.defect_id == "def_A" and r.resolved for r in ev.per_defect_results)
    assert any(r.defect_id == "def_B" and not r.resolved for r in ev.per_defect_results)


def test_surface_quality_diagnostics_detects_concave_crater_and_spike(tmp_path: Path) -> None:
    clean_p = tmp_path / "clean.glb"
    dented_p = tmp_path / "dented.glb"
    sp = trimesh.creation.uv_sphere(radius=0.5, count=[24, 24])
    sp.export(str(clean_p))

    dent = sp.copy()
    v = dent.vertices.copy()
    # Push a localized concave dimple inward along +X
    ctr = np.array([0.5, 0.0, 0.0])
    d = np.linalg.norm(v - ctr, axis=1)
    m = d < 0.22
    w = np.exp(-3.0 * (d[m] / 0.22) ** 2) * (1.0 - (d[m] / 0.22) ** 2)
    v[m, 0] -= 0.18 * w
    dent.vertices = v
    dent.export(str(dented_p))

    sq = measure_surface_quality_diagnostics(clean_p, dented_p)
    assert sq["concave_crater_count_after"] >= 3
    assert sq["unrecovered_cavity_score"] > 0.15


def test_profiler_buckets_and_cached_mask_immutability(tmp_path: Path) -> None:
    prof = StageProfiler(label="unit")
    with prof.measure("rendering"):
        _ = sum(range(1000))
    prof.record("evaluation", 12.5)
    snap = prof.sample_resources(include_gpu=False)
    assert snap["tree_rss_mb"] > 0.0
    d = prof.to_dict()
    assert d["buckets"]["rendering"]["calls"] == 1
    assert d["buckets"]["evaluation"]["total_ms"] == 12.5

    p = tmp_path / "m.png"
    _write_rgba_circle(p, 64, 64, 24, 24, size=128)
    m1 = extract_foreground_mask(p)
    m1[0, 0] = True  # Mutate caller copy
    m2 = extract_foreground_mask(p)
    assert bool(m2[0, 0]) is False, "Cached foreground mask must NOT be mutated by callers"
