"""Unit tests for Observe-Then-Compare v3 (canonical slots, extras, non-suppression, targeted probes, caching)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image

from forge3d.core.models import AssetCategory
from forge3d.inspection.renderer import InspectionRenderResult
from forge3d.inspection.schemas import FindingSeverity, FindingSourceType, InspectionFinding
from forge3d.inspection.scoring import compute_quality_scorecard
from forge3d.models.catalog import get_model_entry
from forge3d.vision.backends.base import VisionBackendAdapter
from forge3d.vision.observe_compare import (
    CanonicalSlotObservation,
    ExtraObservedComponent,
    ObservationCache,
    SingleImageObservation,
    StoredObservation,
    SuspectedFinding,
    TargetedProbeResponse,
    _canonical_alias_tokens,
    _classify_probe_pair,
    _crop_to_full_bbox,
    _deduplicate_findings,
    deterministic_compare_observations,
    run_observe_then_compare,
)


def test_stemming_and_alias_normalization() -> None:
    assert "ornament" in _canonical_alias_tokens("upper diamond gemstone")
    assert "ornament" in _canonical_alias_tokens("Emblems")
    assert "seam" in _canonical_alias_tokens("horizontal plank grooves")
    assert "digit" in _canonical_alias_tokens("fingers")
    assert "tooth" in _canonical_alias_tokens("teeth")


def test_observation_cache_hits_and_version_invalidation(tmp_path: Path) -> None:
    cache = ObservationCache(tmp_path / "cache")
    k1 = cache.make_key(
        image_sha256="abc",
        model_id="qwen3-vl-8b-gguf-q8",
        prompt_version="obs_v3",
        category="prop",
        image_role="clay",
        view_name="left",
        region_context="full_view",
        config={"temperature": 0.1},
    )
    assert cache.get(k1) is None
    obs = SingleImageObservation(
        summary="Clean panel.",
        slots=[
            CanonicalSlotObservation(slot_key="overall_silhouette_profile", status="present"),
            CanonicalSlotObservation(slot_key="upper_panel_emblem_or_ornament", status="present"),
        ],
    )
    cache.put(k1, obs)
    assert cache.get(k1) is not None
    assert cache.hits == 1
    k2 = cache.make_key(
        image_sha256="abc",
        model_id="qwen3-vl-8b-gguf-q8",
        prompt_version="obs_v2",
        category="prop",
        image_role="clay",
        view_name="left",
        region_context="full_view",
        config={"temperature": 0.1},
    )
    assert k2 != k1 and cache.get(k2) is None


def _mk_obs(
    role: str,
    view: str,
    slots: list[CanonicalSlotObservation],
    extras: list[ExtraObservedComponent] | None = None,
) -> StoredObservation:
    return StoredObservation(
        obs_key=f"{role}_{view}",
        image_path=f"{role}_{view}.png",
        image_sha256="0" * 64,
        image_role=role,  # type: ignore[arg-type]
        view_name=view,
        region_context="full_view",
        model_id="test",
        observation=SingleImageObservation(
            summary="obs",
            slots=slots,
            extra_components=extras or [],
        ),
    )


def test_deterministic_compare_asymmetry_extras_and_occlusion() -> None:
    # 1. Preserved intentional asymmetry + unmatched extra preserved (not auto-confirmed!)
    obs_pres = [
        _mk_obs("reference", "left", [
            CanonicalSlotObservation(slot_key="overall_silhouette_profile", status="present"),
            CanonicalSlotObservation(slot_key="lateral_attachments_or_protrusions", status="present"),
        ], extras=[ExtraObservedComponent(name="custom antenna", status="present")]),
        _mk_obs("reference", "right", [
            CanonicalSlotObservation(slot_key="overall_silhouette_profile", status="present"),
            CanonicalSlotObservation(slot_key="lateral_attachments_or_protrusions", status="absent"),
        ]),
        _mk_obs("clay", "left", [
            CanonicalSlotObservation(slot_key="overall_silhouette_profile", status="present"),
            CanonicalSlotObservation(slot_key="lateral_attachments_or_protrusions", status="present"),
        ]),
        _mk_obs("clay", "right", [
            CanonicalSlotObservation(slot_key="overall_silhouette_profile", status="present"),
            CanonicalSlotObservation(slot_key="lateral_attachments_or_protrusions", status="absent"),
        ]),
    ]
    d1 = deterministic_compare_observations(obs_pres)
    kinds1 = {d.kind for d in d1}
    assert "intentional_asymmetry_preserved" in kinds1
    assert "unmatched_ref_component" in kinds1
    assert "unintentional_symmetry" not in kinds1

    # 2. Duplicated asymmetry + fused geometry + count mismatch + occluded ignored
    obs_def = [
        _mk_obs("reference", "left", [
            CanonicalSlotObservation(slot_key="overall_silhouette_profile", status="present"),
            CanonicalSlotObservation(slot_key="lateral_attachments_or_protrusions", status="present"),
        ]),
        _mk_obs("reference", "right", [
            CanonicalSlotObservation(slot_key="overall_silhouette_profile", status="present"),
            CanonicalSlotObservation(slot_key="lateral_attachments_or_protrusions", status="absent"),
        ]),
        _mk_obs("clay", "left", [
            CanonicalSlotObservation(slot_key="overall_silhouette_profile", status="present"),
            CanonicalSlotObservation(slot_key="lateral_attachments_or_protrusions", status="present"),
        ]),
        _mk_obs("clay", "right", [
            CanonicalSlotObservation(slot_key="overall_silhouette_profile", status="present"),
            CanonicalSlotObservation(slot_key="lateral_attachments_or_protrusions", status="present", bbox_2d_norm=[0.35, 0.25, 0.65, 0.45]),
        ]),
        _mk_obs("reference", "front", [
            CanonicalSlotObservation(slot_key="hands_and_finger_separation", status="present", count=5, separation="distinct"),
            CanonicalSlotObservation(slot_key="rear_hinges_or_fasteners", status="present", visibility="occluded"),
        ]),
        _mk_obs("clay", "front", [
            CanonicalSlotObservation(slot_key="hands_and_finger_separation", status="present", count=1, separation="fused"),
            CanonicalSlotObservation(slot_key="rear_hinges_or_fasteners", status="unclear", visibility="occluded"),
        ]),
    ]
    d2 = deterministic_compare_observations(obs_def)
    k2 = {d.kind for d in d2}
    assert "unintentional_symmetry" in k2
    assert "fused_geometry" in k2
    assert "count_mismatch" in k2
    assert not any(d.slot_or_name == "rear_hinges_or_fasteners" for d in d2)


def test_probe_classification_never_rejects_on_omission_or_unclear() -> None:
    sf = SuspectedFinding(
        category="extra_or_duplicated_component",
        region_label="Upper Ornament",
        view_name="right",
        description="Duplicate ornament.",
    )
    # Omission -> retained (NOT rejected!)
    v1, e1, _ = _classify_probe_pair(sf, None, TargetedProbeResponse(feature_state="present", confidence=0.9))
    assert v1 != "rejected" and e1 == "omitted_observation"

    # Unclear -> uncertain (NOT rejected!)
    v2, e2, _ = _classify_probe_pair(
        sf,
        TargetedProbeResponse(feature_state="unclear", confidence=0.5),
        TargetedProbeResponse(feature_state="present", confidence=0.8),
    )
    assert v2 == "uncertain" and e2 == "insufficient_evidence"

    # Explicit supporting -> confirmed
    v3, e3, _ = _classify_probe_pair(
        sf,
        TargetedProbeResponse(feature_state="absent", confidence=0.9),
        TargetedProbeResponse(feature_state="present", confidence=0.9),
    )
    assert v3 == "confirmed" and e3 == "explicit_supporting"

    # Explicit contradiction -> rejected
    v4, e4, _ = _classify_probe_pair(
        sf,
        TargetedProbeResponse(feature_state="present", confidence=0.85),
        TargetedProbeResponse(feature_state="present", confidence=0.85),
    )
    assert v4 == "rejected" and e4 == "explicit_contradictory"


class _NonSuppressMockBackend(VisionBackendAdapter):
    backend_id = "mock_v3"
    display_name = "Mock v3"

    def __init__(self) -> None:
        self.last_usage: dict[str, Any] = {"prompt_tokens": 50, "completion_tokens": 30, "grammar_fallback_used": False}

    def env_info(self) -> dict[str, Any]:
        return {"ok": True}

    def is_model_loaded(self, model_id: str | None = None) -> bool:
        return True

    def loaded_model_id(self) -> str:
        return "qwen3-vl-8b-gguf-q8"

    def load_model(self, entry, models_dir, **kwargs) -> dict[str, Any]:
        return {"load_seconds": 0.0}

    def unload_model(self) -> dict[str, Any]:
        return {"unloaded": True}

    def analyze_images(self, labeled_images, system_prompt, user_prompt, **kwargs) -> str:
        if not labeled_images:
            # Stage 2B maliciously returns empty suspected_findings!
            return json.dumps({
                "summary": "LLM tried to suppress everything.",
                "facial_or_primary_completeness": "well_defined",
                "suspected_findings": [],
                "regions_of_interest": [],
            })
        assert len(labeled_images) == 1
        lbl = labeled_images[0][0]
        if "probe" in lbl:
            is_clay = "clay" in lbl
            return json.dumps({
                "feature_state": "absent" if is_clay else "present",
                "confidence": 0.9,
                "evidence_note": "Neutral probe result.",
            })
        is_clay = "clay" in lbl
        return json.dumps({
            "summary": "Single image obs.",
            "detail_definition_level": "high",
            "slots": [
                {"slot_key": "overall_silhouette_profile", "status": "present"},
                {
                    "slot_key": "top_lid_or_upper_structure",
                    "status": "absent" if is_clay else "present",
                    "visibility": "clear",
                    "bbox_2d_norm": [0.3, 0.1, 0.7, 0.35],
                },
            ],
            "extra_components": [],
        })

    def request_cancel(self) -> None:
        pass

    def shutdown(self) -> None:
        pass

    def emergency_stop(self) -> int:
        return 0


def test_mandatory_stage2a_non_suppression_and_2d_localization_preserved(tmp_path: Path) -> None:
    ref = tmp_path / "ref.png"
    clay = tmp_path / "clay.png"
    Image.new("RGBA", (128, 128), (150, 150, 150, 255)).save(ref)
    Image.new("RGBA", (128, 128), (128, 128, 128, 255)).save(clay)
    ren = InspectionRenderResult(
        cache_key="k",
        output_dir=tmp_path,
        cameras_json_path=tmp_path / "cameras.json",
        resolution=128,
        views=["front"],
        passes=["clay"],
        files={"front": {"clay": str(clay)}},
        cameras={},
        normalization={},
    )
    entry = get_model_entry("qwen3-vl-8b-gguf-q8")
    assert entry is not None

    out = run_observe_then_compare(
        backend=_NonSuppressMockBackend(),
        entry=entry,
        models_dir=tmp_path,
        category=AssetCategory.PROP,
        reference_paths={"front": ref},
        render_result=ren,
        cache_dir=tmp_path / "oc3",
    )
    # Even though Stage 2B returned [], Stage 2A MUST preserve the missing component AND Stage 3 confirms it!
    # Dedup prefers the tighter regional crop bbox back-projected into full-view coordinates.
    assert len(out.findings) == 1
    assert out.findings[0].verification_status == "confirmed"
    bb = out.findings[0].bbox_2d_norm
    assert bb is not None and len(bb) == 4
    assert 0.0 <= bb[0] < bb[2] <= 1.0 and 0.0 <= bb[1] < bb[3] <= 1.0
    assert "stage2a_mandatory_preserved" in out.findings[0].evidence_provenance
    assert out.localized_bbox_count == 1
    assert out.stage2a_diff_count >= 1
    assert out.stage2b_suspected_count >= 1


def test_crop_back_projection_and_dedup_and_scorecard() -> None:
    assert _crop_to_full_bbox([0.2, 0.4, 0.6, 0.8], [0.25, 0.5, 0.75, 1.0]) == [0.3, 0.6, 0.5, 0.8]
    f1 = InspectionFinding(
        category="extra_or_duplicated_component",
        region_label="Upper Emblem",
        description="dup",
        severity=FindingSeverity.HIGH,
        confidence=0.8,
        source_type=FindingSourceType.AI_VISUAL_INFERENCE,
        detection_method="observe_compare_v3:t",
        view_name="right",
        verification_status="confirmed",
        bbox_2d_norm=[0.3, 0.2, 0.6, 0.4],
    )
    f2 = InspectionFinding(
        category="unintentional_symmetry",
        region_label="Upper Emblem",
        description="dup crop",
        severity=FindingSeverity.MEDIUM,
        confidence=0.6,
        source_type=FindingSourceType.AI_VISUAL_INFERENCE,
        detection_method="observe_compare_v3:t",
        view_name="right",
        verification_status="probable",
    )
    ded = _deduplicate_findings([f2, f1])
    assert len(ded) == 1 and ded[0].bbox_2d_norm == [0.3, 0.2, 0.6, 0.4]

    rej = f1.model_copy(update={"verification_status": "rejected"})
    sc = compute_quality_scorecard(None, None, [rej], vision_ran=True)
    assert sc.get("feature_completeness").value == 100.0  # type: ignore[union-attr]


def test_meta_slots_count_zero_suppression_and_diff_dedup() -> None:
    from forge3d.vision.observe_compare import DeterministicDiffItem, semantic_compare_observations

    def _mk_obs(role: str, reg: str, count_lid: int, meta_status: str, crop: list[float] | None = None) -> StoredObservation:
        return StoredObservation(
            obs_key=f"{role}:{reg}",
            image_path="x.png",
            image_sha256="a" * 64,
            image_role=role,  # type: ignore[arg-type]
            view_name="front",
            region_context=reg,
            crop_bbox_norm_render=crop,
            model_id="m",
            prompt_version="obs_v3",
            observation=SingleImageObservation(
                summary="s" * 190,
                detail_definition_level="moderate",
                slots=[
                    CanonicalSlotObservation(
                        slot_key="overall_silhouette_profile",
                        status=meta_status,  # type: ignore[arg-type]
                        count=0 if role == "clay" else 1,
                        visibility="clear",
                    ),
                    CanonicalSlotObservation(
                        slot_key="surface_grooves_recesses_and_openings",
                        status="present",
                        count=0 if role == "clay" else 4,
                        visibility="clear",
                    ),
                    CanonicalSlotObservation(
                        slot_key="upper_structure_or_crown",
                        status="present",
                        count=count_lid,
                        visibility="clear",
                        bbox_2d_norm=[0.2, 0.1, 0.8, 0.4],
                    ),
                    CanonicalSlotObservation(
                        slot_key="lower_base_or_support",
                        status="outside_visible_area",
                    ),
                ],
            ),
        )

    obs = [
        _mk_obs("reference", "full_view", 1, "present"),
        _mk_obs("clay", "full_view", 2, "absent"),
        _mk_obs("regional_ref_crop", "Top Crop", 1, "present", crop=[0.1, 0.0, 0.9, 0.5]),
        _mk_obs("regional_clay_crop", "Top Crop", 2, "absent", crop=[0.1, 0.0, 0.9, 0.5]),
    ]
    diffs = deterministic_compare_observations(obs)
    # Meta slot and count=0-on-present must produce zero diffs; full+crop lid count_mismatch deduplicates to 1!
    assert len(diffs) == 1
    assert diffs[0].diff_id == "d1"
    assert diffs[0].kind == "count_mismatch"
    assert diffs[0].slot_or_name == "upper_structure_or_crown"
    assert diffs[0].crop_bbox_norm_render == [0.1, 0.0, 0.9, 0.5]

    # Verify probe count_mismatch rejects <= 0 counts as insufficient_evidence
    sf_cnt = SuspectedFinding(
        category="count_mismatch",
        region_label="Lid",
        view_name="front",
        description="cnt",
        severity="medium",
        confidence=0.7,
    )
    vs, ec, _ = _classify_probe_pair(
        sf_cnt,
        TargetedProbeResponse(feature_state="present", visible_count=3, confidence=0.8),
        TargetedProbeResponse(feature_state="present", visible_count=0, confidence=0.8),
    )
    assert vs == "uncertain" and ec == "insufficient_evidence"

    # Verify Stage 2B sends minified compact payload without bbox bloat and hydrates localization from source_diff_ids
    captured_prompts: list[str] = []

    class _HydrateBackend(_NonSuppressMockBackend):
        def analyze_images(self, labeled_images, system_prompt, user_prompt, **kwargs) -> str:
            captured_prompts.append(user_prompt)
            return json.dumps({
                "summary": "Enriched.",
                "facial_or_primary_completeness": "partial",
                "suspected_findings": [
                    {
                        "category": "count_mismatch",
                        "region_label": "Top Lid",
                        "view_name": "front",
                        "description": "Lid count mismatch.",
                        "severity": "medium",
                        "confidence": 0.75,
                        "source_diff_ids": ["d1"],
                    }
                ],
                "regions_of_interest": [],
            })

    dd_list = [
        DeterministicDiffItem(
            diff_id="d1",
            kind="missing_component",
            slot_or_name="top_lid_or_upper_structure",
            view_name="front",
            region_context="Top Crop",
            severity="high",
            description="Missing lid.",
            evidence=["ref:present", "clay:absent"],
            bbox_2d_norm_local=[0.25, 0.1, 0.75, 0.45],
            crop_bbox_norm_render=[0.1, 0.0, 0.9, 0.5],
            expected_surface_missing=True,
        )
    ]
    _res, combined, *_ = semantic_compare_observations(
        backend=_HydrateBackend(),
        category=AssetCategory.PROP,
        observations=obs[:2],
        deterministic_diffs=dd_list,
        valid_views=["front"],
    )
    assert len(captured_prompts) == 1
    p_json = captured_prompts[0]
    assert "outside_visible_area" not in p_json
    assert '"bb":' not in p_json
    assert "bbox_2d_norm" not in p_json.split("{", 1)[1]
    assert "\n  " not in p_json.split("{", 1)[1]
    assert "s" * 141 not in p_json
    assert len(combined) == 1
    sf_out = combined[0]
    assert sf_out.bbox_2d_norm == [0.25, 0.1, 0.75, 0.45]
    assert sf_out.crop_bbox_norm_render == [0.1, 0.0, 0.9, 0.5]
    assert sf_out.expected_surface_missing is True
    assert sf_out.region_context == "Top Crop"
