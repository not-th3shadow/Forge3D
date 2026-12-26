"""Unit tests for Phase 3B+ deterministic CV enhancements, hybrid fusion, and GT evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from forge3d.core.models import AssetCategory
from forge3d.inspection.comparison import (
    _align_render_to_reference,
    _extract_discrepancy_regions,
    _extract_opening_discrepancies,
    analyze_asymmetry_consistency,
    analyze_clay_surface_relief,
    compare_view_silhouette,
)
from forge3d.inspection.eval_metrics import compute_binary_metrics, evaluate_finding_localization
from forge3d.inspection.hybrid import (
    build_evidence_driven_crops,
    extract_deterministic_visual_candidates,
    fuse_hybrid_evidence,
    is_outer_silhouette_clean,
)
from forge3d.inspection.renderer import InspectionRenderResult
from forge3d.inspection.schemas import (
    FindingSeverity,
    FindingSourceType,
    InspectionFinding,
    ReferenceComparisonSummary,
    ViewComparisonResult,
)
from forge3d.vision.backends.base import VisionBackendAdapter
from forge3d.vision.observe_compare import (
    CanonicalSlotObservation,
    ExtraObservedComponent,
    SingleImageObservation,
    StoredObservation,
    SuspectedFinding,
    _build_neutral_probe_prompt,
    build_reference_component_inventory,
)


def _rgba_mask_to_png(mask: np.ndarray, path: Path) -> Path:
    h, w = mask.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[mask] = (180, 180, 180, 255)
    Image.fromarray(rgba, mode="RGBA").save(path)
    return path


def test_multistart_alignment_and_thickness_filter() -> None:
    ref = np.zeros((256, 256), dtype=bool)
    ref[60:200, 80:180] = True  # Main body
    ref[95:145, 180:225] = True  # Protruding right arm (missing in candidate)

    ren = np.zeros((256, 256), dtype=bool)
    ren[60:200, 80:180] = True  # Main body identical!

    aligned, reg = _align_render_to_reference(ref, ren)
    assert not reg.low_confidence
    miss = _extract_discrepancy_regions(ref & (~aligned), int(ref.sum()), "missing", view="front")
    exc = _extract_discrepancy_regions(aligned & (~ref), int(ref.sum()), "excess", view="front")
    assert len(miss) == 1
    assert miss[0].anatomical_side == "anatomical_left"  # viewer-right in front view = +X anatomical left
    assert miss[0].thickness_norm >= 0.05
    # Body-anchored multi-start alignment avoids dragging the main body into false excess residuals!
    assert len(exc) == 0

    # 2px thin fringe MUST be filtered out by thickness filter
    fringe = np.zeros((256, 256), dtype=bool)
    fringe[60:240, 78:80] = True
    assert _extract_discrepancy_regions(fringe, int(ref.sum()), "missing", min_ratio=0.001) == []


def test_filled_opening_detection_and_front_asymmetry_drop(tmp_path: Path) -> None:
    # Gantry with through-opening (hole) filled solid in render
    ref = np.zeros((256, 256), dtype=bool)
    ref[40:210, 50:206] = True
    ref[100:180, 95:161] = False  # Through-hole

    ren = np.zeros((256, 256), dtype=bool)
    ren[40:210, 50:206] = True  # Filled solid

    rc, mc, ops = _extract_opening_discrepancies(ref, ren, int(ref.sum()), view="front")
    assert rc == 1 and mc == 0
    assert len(ops) == 1 and ops[0].kind == "filled_opening"

    # Front-only asymmetry drop (side pair symmetric!) MUST still be detected
    rl = _rgba_mask_to_png(ren, tmp_path / "rl.png")
    rr = _rgba_mask_to_png(ren, tmp_path / "rr.png")
    f_asym = np.zeros((256, 256), dtype=bool)
    f_asym[80:200, 60:196] = True
    f_asym[40:90, 65:95] = True  # Single left-side fin in viewer-left (-X anatomical right)
    f_dup = f_asym.copy()
    f_dup[40:90, 161:191] = True  # Duplicated symmetrically!
    rf = _rgba_mask_to_png(f_asym, tmp_path / "rf.png")
    mf = _rgba_mask_to_png(f_dup, tmp_path / "mf.png")

    asym = analyze_asymmetry_consistency({"left": rl, "right": rr, "front": rf}, {"left": rl, "right": rr, "front": mf})
    assert asym.potential_mirrored_duplication is True
    assert asym.asymmetry_axis == "front_back"

    # Intentional preserved asymmetry MUST NOT be flagged
    asym_ok = analyze_asymmetry_consistency({"left": rl, "right": rr, "front": rf}, {"left": rl, "right": rr, "front": rf})
    assert asym_ok.potential_mirrored_duplication is False


def test_clay_relief_helper_and_domain_neutral_inventory_and_probe(tmp_path: Path) -> None:
    # Smooth vs ridged normal map
    nrm_flat = np.full((128, 128, 3), (128, 128, 255), dtype=np.uint8)
    nrm_path = tmp_path / "nrm.png"
    cv2.imwrite(str(nrm_path), nrm_flat)
    rel = analyze_clay_surface_relief(None, nrm_path, [0.1, 0.1, 0.9, 0.9])
    assert rel["available"] is True and rel["is_geometrically_smooth"] is True

    # Reference component inventory built strictly from reference observations
    obs = [
        StoredObservation(
            obs_key="k1",
            image_path="r_l.png",
            image_sha256="a" * 64,
            image_role="reference",
            view_name="left",
            model_id="m",
            observation=SingleImageObservation(
                summary="Left ref view.",
                slots=[
                    CanonicalSlotObservation(
                        slot_key="lateral_attachments_or_protrusions",
                        status="present",
                        visual_desc="horizontal cylindrical exhaust pipe",
                        bbox_2d_norm=[0.2, 0.4, 0.5, 0.6],
                    )
                ],
                extra_components=[
                    ExtraObservedComponent(name="sensor bracket", status="present", visual_desc="angled box sensor arm")
                ],
            ),
        ),
        StoredObservation(
            obs_key="k2",
            image_path="r_r.png",
            image_sha256="b" * 64,
            image_role="reference",
            view_name="right",
            model_id="m",
            observation=SingleImageObservation(
                summary="Right ref view.",
                slots=[
                    CanonicalSlotObservation(slot_key="lateral_attachments_or_protrusions", status="absent")
                ],
            ),
        ),
    ]
    inv = build_reference_component_inventory(obs)
    slot_item = next(i for i in inv if i.slot_key == "lateral_attachments_or_protrusions")
    assert slot_item.is_asymmetric_in_ref is True and slot_item.expected_side == "left"
    assert "horizontal cylindrical exhaust pipe" in slot_item.visual_desc

    # Stage 3 neutral probe MUST use observed visual description, NOT raw slot title
    sf = SuspectedFinding(
        category="missing_component",
        region_label="Lateral Attachments Or Protrusions (LEFT)",
        view_name="left",
        description="missing pipe",
        observed_visual_desc="horizontal cylindrical exhaust pipe",
    )
    prompt = _build_neutral_probe_prompt(AssetCategory.PROP, sf, "regional_clay_crop")
    assert "horizontal cylindrical exhaust pipe" in prompt
    assert "Lateral Attachments Or Protrusions" not in prompt


class _ContradictingProbeBackend(VisionBackendAdapter):
    backend_id = "mock_cv_probe"
    display_name = "Mock CV Probe"

    def __init__(self, state: str = "present") -> None:
        self._state = state
        self.last_usage: dict[str, Any] = {}

    def env_info(self) -> dict[str, Any]:
        return {"ok": True}

    def is_model_loaded(self, model_id: str | None = None) -> bool:
        return True

    def loaded_model_id(self) -> str:
        return "mock"

    def load_model(self, entry, models_dir, **kwargs) -> dict[str, Any]:
        return {}

    def unload_model(self) -> dict[str, Any]:
        return {}

    def analyze_images(self, labeled_images, system_prompt, user_prompt, **kwargs) -> str:
        return json.dumps({
            "component_desc": "side block",
            "structure_state": self._state,
            "opening_visible": False,
            "confidence": 0.85,
        })

    def request_cancel(self) -> None:
        pass

    def shutdown(self) -> None:
        pass

    def emergency_stop(self) -> int:
        return 0


def test_hybrid_non_erasure_dedup_clean_guard_and_gt_metrics(tmp_path: Path) -> None:
    ref = np.zeros((256, 256), dtype=bool)
    ref[60:200, 80:180] = True
    ref[95:145, 180:230] = True
    ren = np.zeros((256, 256), dtype=bool)
    ren[60:200, 80:180] = True
    rf = _rgba_mask_to_png(ref, tmp_path / "rf.png")
    cf = _rgba_mask_to_png(ren, tmp_path / "cf.png")
    vr = compare_view_silhouette("front", rf, cf, cf)
    comp = ReferenceComparisonSummary(
        views=[vr],
        mean_silhouette_iou=vr.silhouette_iou,
        mean_proportion_agreement=vr.proportion_band_agreement,
        mean_boundary_distance_norm=vr.boundary_distance_mean_norm,
    )
    ren_res = InspectionRenderResult(
        cache_key="k",
        output_dir=tmp_path,
        cameras_json_path=tmp_path / "cam.json",
        resolution=256,
        views=["front"],
        passes=["clay", "silhouette"],
        files={"front": {"clay": str(cf), "silhouette": str(cf)}},
        cameras={},
        normalization={},
    )
    cands = extract_deterministic_visual_candidates(comp, ren_res)
    assert len(cands) >= 1 and cands[0].kind == "missing_silhouette"
    ev_crops = build_evidence_driven_crops(
        category=AssetCategory.PROP,
        reference_paths={"front": rf},
        render_result=ren_res,
        output_dir=tmp_path / "ev_crops",
        comparison=comp,
        candidates=cands,
        tier="standard_hybrid",
    )
    assert len(ev_crops) >= 1 and ev_crops[0].crop_bbox_norm_ref == ev_crops[0].crop_bbox_norm_render

    # Strong mathematical discrepancy MUST NOT be erased even when VLM contradicts ('present' on both)!
    vlm_overlap = InspectionFinding(
        category="missing_component",
        region_label="Right Attachment",
        description="overlap",
        severity=FindingSeverity.HIGH,
        confidence=0.8,
        source_type=FindingSourceType.AI_VISUAL_INFERENCE,
        detection_method="observe_compare_v4:m",
        view_name="front",
        bbox_2d_norm=cands[0].bbox_2d_norm,
        verification_status="probable",
    )
    hyb = fuse_hybrid_evidence(
        tier="standard_hybrid",
        geometry_findings=[],
        comparison=comp,
        render_result=ren_res,
        reference_paths={"front": rf},
        vlm_findings=[vlm_overlap],
        vision_backend=_ContradictingProbeBackend(state="present"),
        probe_dir=tmp_path / "probes",
    )
    cv_out = [f for f in hyb.findings if f.category == "missing_silhouette"]
    assert len(cv_out) == 1
    assert cv_out[0].verification_status == "uncertain"
    assert any("measured_discrepancy_vlm_disagreement" in p for p in cv_out[0].evidence_provenance)
    assert hyb.deduplicated_merge_count == 1  # Overlapping VLM finding merged, never double-counted!

    # Clean-control guard filters unconfirmed VLM-only missing_component when outer silhouette is spotless
    clean_vr = compare_view_silhouette("front", cf, cf, cf)
    clean_comp = ReferenceComparisonSummary(
        views=[clean_vr],
        mean_silhouette_iou=clean_vr.silhouette_iou,
        mean_proportion_agreement=clean_vr.proportion_band_agreement,
        mean_boundary_distance_norm=clean_vr.boundary_distance_mean_norm,
    )
    assert is_outer_silhouette_clean(clean_comp) is True
    hyb_clean = fuse_hybrid_evidence(
        tier="standard_hybrid",
        geometry_findings=[],
        comparison=clean_comp,
        render_result=ren_res,
        reference_paths={"front": cf},
        vlm_findings=[vlm_overlap],
    )
    assert hyb_clean.findings == []
    assert hyb_clean.vlm_only_filtered_count == 1

    # GT localization evaluator
    gt_mask = tmp_path / "gt.png"
    gt = np.zeros((256, 256), dtype=np.uint8)
    gt[95:145, 180:230] = 255
    cv2.imwrite(str(gt_mask), gt)
    loc = evaluate_finding_localization(
        cv_out[0],
        gt_mask_path=gt_mask,
        gt_expected_side="left",
        is_missing_defect=True,
    )
    assert loc.has_bbox is True and loc.correct_side is True
    assert (loc.bbox_iou_with_gt or 0.0) >= 0.7
    assert loc.accurate_localization is True
    m = compute_binary_metrics(tp=3, fp=1, fn=1)
    assert m.precision == 0.75 and m.recall == 0.75 and m.f1 == 0.75


def test_surgical_tier2_fixes_non_countable_slot_and_asym_corroboration(tmp_path: Path) -> None:
    from forge3d.vision.observe_compare import CATEGORY_CANONICAL_SLOTS, deterministic_compare_observations

    # No duplicate asymmetry slot in PROP/PRECISION
    prop_slots = CATEGORY_CANONICAL_SLOTS[AssetCategory.PROP]
    assert len(prop_slots) == 7
    assert "asymmetric_or_single_sided_features" not in prop_slots

    # primary_body_structure count=2 vs 1 MUST NOT trigger count_mismatch
    def _mk(role: str) -> StoredObservation:
        return StoredObservation(
            obs_key=role,
            image_path="x.png",
            image_sha256="a" * 64,
            image_role=role,  # type: ignore[arg-type]
            view_name="back",
            model_id="m",
            observation=SingleImageObservation(
                summary="clean prop",
                slots=[
                    CanonicalSlotObservation(slot_key="primary_body_structure", status="present", count=2 if role == "reference" else 1),
                    CanonicalSlotObservation(slot_key="surface_grooves_recesses_and_openings", status="present", count=5 if role == "reference" else 20),
                ],
            ),
        )

    assert [d for d in deterministic_compare_observations([_mk("reference"), _mk("clay")]) if d.kind == "count_mismatch"] == []

    # Large silhouette gap (20.1% area, align_conf=0.74) MUST NEVER be rejected as weak CV
    from forge3d.inspection.schemas import AsymmetryComparisonResult, DiscrepancyRegion, RegistrationTransform

    vr = ViewComparisonResult(
        view="left",
        reference_path="r.png",
        render_path="c.png",
        registration=RegistrationTransform(confidence=0.74),
        alignment_confidence=0.74,
        missing_regions=[DiscrepancyRegion(kind="missing", bbox_norm=[0.3, 0.2, 0.6, 0.5], area_ratio=0.201, thickness_norm=0.22, anatomical_side="upper_anatomical_left")],
    )
    vr_f = ViewComparisonResult(
        view="front",
        reference_path="rf.png",
        render_path="cf.png",
        registration=RegistrationTransform(confidence=0.90),
        alignment_confidence=0.90,
        excess_regions=[DiscrepancyRegion(kind="excess", bbox_norm=[0.0, 0.2, 0.15, 0.55], area_ratio=0.07, thickness_norm=0.18, anatomical_side="upper_anatomical_right")],
    )
    comp = ReferenceComparisonSummary(
        views=[vr, vr_f],
        asymmetry=AsymmetryComparisonResult(available=True, asymmetry_axis="front_back", potential_mirrored_duplication=True, ref_front_lr_asymmetry=0.18, render_front_lr_asymmetry=0.01),
        mean_silhouette_iou=0.85,
    )
    cands = extract_deterministic_visual_candidates(comp)
    assert not any(c.kind == "asymmetry_loss" for c in cands)
    front_c = next(c for c in cands if c.view_name == "front")
    assert front_c.asymmetry_corroborated is True

    rf = _rgba_mask_to_png(np.ones((64, 64), dtype=bool), tmp_path / "rf2.png")
    cf = _rgba_mask_to_png(np.ones((64, 64), dtype=bool), tmp_path / "cf2.png")
    rr = InspectionRenderResult(
        cache_key="k",
        output_dir=tmp_path,
        cameras_json_path=tmp_path / "cam.json",
        resolution=64,
        views=["left", "front"],
        passes=["clay"],
        files={"left": {"clay": str(cf)}, "front": {"clay": str(cf)}},
        cameras={},
        normalization={},
    )
    hyb = fuse_hybrid_evidence(
        tier="standard_hybrid",
        geometry_findings=[],
        comparison=comp,
        render_result=rr,
        reference_paths={"left": rf, "front": rf},
        vision_backend=_ContradictingProbeBackend(state="present"),
        probe_dir=tmp_path / "p2",
    )
    left_f = next(f for f in hyb.findings if f.view_name == "left")
    front_f = next(f for f in hyb.findings if f.view_name == "front")
    assert left_f.verification_status == "uncertain"  # 20.1% gap NEVER rejected as weak CV!
    assert front_f.verification_status == "probable"  # asymmetry-corroborated stays probable!
    assert "asymmetry_corroborated" in front_f.evidence_provenance
