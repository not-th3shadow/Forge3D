"""3-Stage Observe-Then-Compare v3 local VLM inspection pipeline.

Eliminates multi-image cross-attention prior leakage, shortest-path `findings: []`
suppression, free-form naming mismatches, and false Stage 3 omission rejections:

  Stage 1 — Standardized Independent Observation (canonical slot keys + extensible
            `extra_components`, 1 image per isolated call, content-addressed cache)
  Stage 2 — Mandatory Deterministic Comparison (2A: alias/stem normalized per-slot &
            cross-view L/R asymmetry diff + preserved unmatched extras) paired with
            Non-Suppressive Text-Only Semantic Enrichment (2B)
  Stage 3 — Targeted Non-Leading Verification (independent ref/clay single-image probes,
            explicit 6-way evidence classification, never rejecting on omission,
            cross-view dedup, crop-to-full + depth-aware 2D→3D localization)

Strictly generalizable across arbitrary asset categories (characters, creatures, props,
precision parts, vehicles, buildings, weapons, machinery, imaginary objects).
Strictly read-only & advisory.
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field, ValidationError, model_validator

from forge3d.config.settings import atomic_write_text
from forge3d.core.models import AssetCategory
from forge3d.hardware.gpu_manager import GpuResourceManager
from forge3d.inspection.geometry import load_combined_raw_mesh
from forge3d.inspection.regional import RegionalCropSpec, _save_crop, propose_regional_inspection_crops
from forge3d.inspection.regions import project_bbox_to_3d_surface
from forge3d.inspection.renderer import InspectionRenderResult, render_region_closeup_for_mesh
from forge3d.inspection.schemas import (
    AssetRegion,
    FindingSeverity,
    FindingSourceType,
    GeometryInspectionResult,
    InspectionFinding,
    ReferenceComparisonSummary,
)
from forge3d.models.catalog import LocalModelEntry
from forge3d.vision.backends.base import (
    VisionBackendAdapter,
    VisionCancelledError,
    VisionMalformedOutputError,
    VisionOOMError,
)
from forge3d.vision.inspector import _ALLOWED_SUGGESTED_TOOLS, _GENERIC_REGION_LABELS, _normalize_bbox

logger = logging.getLogger(__name__)

OBS_PROMPT_VERSION = "obs_v5"
DIFF_PROMPT_VERSION = "diff_v3"
VERIFY_PROMPT_VERSION = "verify_v3"

FeatureStatus = Literal[
    "present",
    "absent",
    "unclear",
    "occluded",
    "outside_visible_area",
    "not_applicable",
]
SurfaceDetailQuality = Literal[
    "sharp",
    "moderate",
    "smoothed",
    "fused",
    "absent",
    "unclear",
    "not_applicable",
]
ComponentSeparation = Literal[
    "distinct",
    "partially_fused",
    "fused",
    "not_applicable",
    "unclear",
]
VerificationStatus = Literal["confirmed", "probable", "uncertain", "rejected"]
EvidenceClass = Literal[
    "explicit_supporting",
    "explicit_contradictory",
    "insufficient_evidence",
    "occlusion",
    "uncertain_interpretation",
    "omitted_observation",
]

# Generalizable canonical observation slot keys (category-specific + universal geometric slots)
UNIVERSAL_SLOTS: tuple[str, ...] = (
    "overall_silhouette_profile",
    "surface_relief_and_seams",
    "asymmetric_or_single_sided_elements",
    "floating_stray_artifacts",
)

CATEGORY_CANONICAL_SLOTS: dict[AssetCategory, tuple[str, ...]] = {
    AssetCategory.CHARACTER: (
        "facial_eyes_eyelids",
        "facial_nose_mouth",
        "hair_and_beard",
        "hands_and_finger_separation",
        "clothing_and_equipment",
        "footwear_and_lower_limbs",
    ),
    AssetCategory.ORGANIC: (
        "creature_eyes_and_snout",
        "creature_mouth_and_teeth",
        "horns_crests_and_spines",
        "surface_scales_and_skin",
        "limbs_and_claw_separation",
        "armor_straps_and_tail",
    ),
    AssetCategory.PROP: (
        "primary_body_structure",
        "upper_structure_or_crown",
        "lower_base_or_support",
        "lateral_attachments_or_protrusions",
        "central_or_front_details",
        "surface_grooves_recesses_and_openings",
        "repeated_elements_and_separation",
    ),
    AssetCategory.PRECISION: (
        "primary_body_structure",
        "upper_structure_or_crown",
        "lower_base_or_support",
        "lateral_attachments_or_protrusions",
        "central_or_front_details",
        "surface_grooves_recesses_and_openings",
        "repeated_elements_and_separation",
    ),
}

_ASYMMETRY_CHECK_SLOTS = {
    "lateral_attachments_or_protrusions",
    "upper_structure_or_crown",
    "central_or_front_details",
    "asymmetric_or_single_sided_elements",
    "armor_straps_and_tail",
    "clothing_and_equipment",
}

_FACIAL_SLOTS = {
    "facial_eyes_eyelids",
    "facial_nose_mouth",
    "creature_eyes_and_snout",
    "creature_mouth_and_teeth",
}

_META_SUMMARY_SLOTS = frozenset({
    "overall_silhouette_profile",
    "surface_relief_and_seams",
    "asymmetric_or_single_sided_elements",
    "floating_stray_artifacts",
})

_NON_COUNTABLE_SLOTS = _META_SUMMARY_SLOTS | frozenset({
    "primary_body_structure",
    "surface_grooves_recesses_and_openings",
})

_STOP_WORDS = {
    "the", "and", "for", "with", "from", "left", "right", "upper", "lower", "front",
    "back", "side", "panel", "area", "region", "detail", "details", "surface", "feature",
    "features", "part", "section", "view", "crop", "clay", "render", "reference", "model",
    "object", "shape", "visible", "small", "large", "top", "bottom", "center", "central",
    "body", "main", "of", "on", "in", "to", "a", "an", "single", "one", "extra", "added",
    # Color/material words differ naturally between colored references and untextured clay
    "brown", "brass", "gold", "golden", "silver", "blue", "teal", "green", "red", "orange",
    "yellow", "dark", "light", "gray", "grey", "black", "white", "wooden", "wood", "metal",
    "metallic", "leather", "painted", "textured", "colored", "untextured", "neutral",
}

_IRREGULAR_STEMS = {
    "teeth": "tooth",
    "feet": "foot",
    "leaves": "leaf",
    "vertices": "vertex",
    "edges": "edge",
}

_ALIAS_GROUPS: dict[str, str] = {
    "emblem": "ornament",
    "gem": "ornament",
    "gemstone": "ornament",
    "badge": "ornament",
    "ornament": "ornament",
    "bos": "ornament",
    "boss": "ornament",
    "medallion": "ornament",
    "diamond": "ornament",
    "groove": "seam",
    "seam": "seam",
    "plank": "seam",
    "slat": "seam",
    "division": "seam",
    "gap": "seam",
    "line": "seam",
    "prong": "bar",
    "bar": "bar",
    "tine": "bar",
    "rib": "bar",
    "fin": "bar",
    "finger": "digit",
    "digit": "digit",
    "claw": "digit",
    "toe": "digit",
    "turret": "top_part",
    "roof": "top_part",
    "cap": "top_part",
    "crown": "top_part",
    "dome": "top_part",
    "crenellation": "top_part",
    "lock": "lock",
    "keyhole": "lock",
    "latch": "lock",
    "clasp": "lock",
    "pipe": "protrusion",
    "tube": "protrusion",
    "exhaust": "protrusion",
    "nozzle": "protrusion",
    "antenna": "protrusion",
    "bracket": "protrusion",
}

_MANDATORY_DIFF_KINDS = {
    "missing_component",
    "extra_or_duplicated_component",
    "unintentional_symmetry",
    "lost_intentional_asymmetry",
    "fused_geometry",
    "count_mismatch",
    "lost_surface_detail",
    "anatomical_deficiency",
}


# ---------------------------------------------------------------------------
# Stage 1, Stage 2, and Stage 3 Pydantic schemas
# ---------------------------------------------------------------------------

class CanonicalSlotObservation(BaseModel):
    """Compact observation for a predefined universal or category-specific geometric slot."""

    slot_key: str = Field(min_length=1, max_length=64)
    status: FeatureStatus
    visual_desc: str = Field(default="", max_length=80)
    count: int | None = Field(default=None, ge=0, le=999)
    relative_position: str = Field(default="", max_length=40)
    shape: str = Field(default="", max_length=80)
    surface_relief: SurfaceDetailQuality = "unclear"
    separation: ComponentSeparation = "not_applicable"
    visibility: Literal["clear", "partial", "occluded", "outside_frame"] = "clear"
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    bbox_2d_norm: list[float] | None = None
    note: str = Field(default="", max_length=100)


class ExtraObservedComponent(BaseModel):
    """Extensible observation entry for ANY unexpected or unfamiliar component outside standard slots."""

    name: str = Field(min_length=1, max_length=80)
    status: FeatureStatus
    visual_desc: str = Field(default="", max_length=80)
    count: int | None = Field(default=None, ge=0, le=999)
    relative_position: str = Field(default="", max_length=40)
    shape: str = Field(default="", max_length=80)
    surface_relief: SurfaceDetailQuality = "unclear"
    separation: ComponentSeparation = "not_applicable"
    visibility: Literal["clear", "partial", "occluded", "outside_frame"] = "clear"
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    bbox_2d_norm: list[float] | None = None
    note: str = Field(default="", max_length=100)


class SingleImageObservation(BaseModel):
    """Compact structured inventory produced from ONE isolated image (zero cross-image context)."""

    summary: str = Field(min_length=3, max_length=200)
    detail_definition_level: Literal["high", "moderate", "low", "unclear"] = "moderate"
    slots: list[CanonicalSlotObservation] = Field(min_length=1, max_length=8)
    extra_components: list[ExtraObservedComponent] = Field(default_factory=list, max_length=5)
    floating_or_stray_artifacts_visible: bool = False


class AssetComponentItem(BaseModel):
    """Asset-specific component inventory derived strictly from reference Stage 1 observations."""

    component_id: str
    label: str
    visual_desc: str = ""
    slot_key: str = ""
    source_views: list[str] = Field(default_factory=list)
    expected_side: str = ""
    is_asymmetric_in_ref: bool = False
    bbox_by_view: dict[str, list[float]] = Field(default_factory=dict)


class StoredObservation(BaseModel):
    """Observation paired with image/view/region provenance and cache metadata."""

    obs_key: str
    image_path: str
    image_sha256: str
    image_role: Literal["reference", "clay", "regional_ref_crop", "regional_clay_crop"]
    view_name: str
    region_context: str = "full_view"
    crop_bbox_norm_render: list[float] | None = None
    model_id: str
    prompt_version: str = OBS_PROMPT_VERSION
    cache_hit: bool = False
    inference_seconds: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    observation: SingleImageObservation


class DeterministicDiffItem(BaseModel):
    """Rule-based observation discrepancy, unmatched extra, or preserved-asymmetry note (Stage 2A)."""

    diff_id: str = ""
    kind: Literal[
        "missing_component",
        "extra_or_duplicated_component",
        "unintentional_symmetry",
        "lost_intentional_asymmetry",
        "intentional_asymmetry_preserved",
        "count_mismatch",
        "fused_geometry",
        "lost_surface_detail",
        "anatomical_deficiency",
        "shape_mismatch",
        "floating_artifact_signal",
        "unmatched_ref_component",
        "unmatched_clay_component",
    ]
    slot_or_name: str
    view_name: str
    region_context: str = "full_view"
    severity: Literal["critical", "high", "medium", "low", "informational"] = "medium"
    description: str
    evidence: list[str] = Field(default_factory=list)
    bbox_2d_norm_local: list[float] | None = None
    crop_bbox_norm_render: list[float] | None = None
    expected_surface_missing: bool = False
    observed_visual_desc: str = ""


class SuspectedFinding(BaseModel):
    """Candidate geometric finding emitted by Stage 2 before Stage 3 verification."""

    category: str = Field(min_length=1, max_length=64)
    region_label: str = Field(min_length=1, max_length=120)
    view_name: str = Field(min_length=1, max_length=40)
    region_context: str = Field(default="full_view", max_length=120)
    description: str = Field(min_length=3, max_length=1200)
    severity: Literal["critical", "high", "medium", "low", "informational"] = "medium"
    confidence: float = Field(default=0.6, ge=0.0, le=1.0)
    insufficient_evidence: bool = False
    bbox_2d_norm: list[float] | None = None
    crop_bbox_norm_render: list[float] | None = None
    expected_surface_missing: bool = False
    observed_visual_desc: str = Field(default="", max_length=160)
    supporting_evidence: list[str] = Field(default_factory=list)
    evidence_sources: list[str] = Field(default_factory=list)
    recommended_correction: str = Field(default="", max_length=600)
    suggested_blender_tool: str = Field(default="", max_length=64)
    source_diff_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_fields(self) -> "SuspectedFinding":
        self.view_name = self.view_name.strip().lower()
        self.region_label = self.region_label.strip()
        if self.bbox_2d_norm is not None and self.region_label.lower() in _GENERIC_REGION_LABELS:
            raise ValueError(f"Finding with bbox_2d_norm cannot use generic region_label '{self.region_label}'.")
        if self.bbox_2d_norm is not None and self.view_name == "multi_view":
            raise ValueError("Finding with bbox_2d_norm must specify a single rendered view, not 'multi_view'.")
        return self


class Stage2Region(BaseModel):
    label: str = Field(min_length=1, max_length=120)
    view_name: str = Field(min_length=1, max_length=40)
    bbox_2d_norm: list[float] = Field(min_length=4, max_length=4)
    suitable_for_regional_reconstruction: bool = False
    rationale: str = ""

    @model_validator(mode="after")
    def _validate_region(self) -> "Stage2Region":
        self.view_name = self.view_name.strip().lower()
        self.label = self.label.strip()
        if self.label.lower() in _GENERIC_REGION_LABELS:
            raise ValueError(f"Region label must be specific, not '{self.label}'.")
        return self


class Stage2ComparisonResponse(BaseModel):
    summary: str = Field(default="", max_length=1000)
    facial_or_primary_completeness: Literal[
        "well_defined", "partial", "poor", "not_applicable", "uncertain"
    ] = "uncertain"
    suspected_findings: list[SuspectedFinding] = Field(default_factory=list)
    regions_of_interest: list[Stage2Region] = Field(default_factory=list)


class TargetedProbeResponse(BaseModel):
    """Neutral single-image verification probe response (zero knowledge of other image)."""

    feature_state: Literal[
        "present",
        "absent",
        "fused",
        "partially_fused",
        "distinct",
        "sharp",
        "smoothed",
        "occluded",
        "unclear",
        "not_applicable",
    ]
    visible_count: int | None = Field(default=None, ge=0, le=999)
    shape_summary: str = Field(default="", max_length=160)
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    bbox_2d_norm: list[float] | None = None
    evidence_note: str = Field(default="", max_length=220)


class VerificationRecord(BaseModel):
    """Audit record preserving every Stage 3 verdict, evidence class, and rejection rationale."""

    finding_region: str
    finding_category: str
    view_name: str
    initial_severity: str
    initial_description: str
    verdict: VerificationStatus
    evidence_class: EvidenceClass
    rationale: str
    verification_method: str
    ref_probe_state: str = ""
    clay_probe_state: str = ""
    clay_crop_path: str = ""
    ref_crop_path: str = ""
    promoted_to_report: bool = True
    evidence_provenance: list[str] = Field(default_factory=list)


@dataclass
class ObserveCompareOutcome:
    model_id: str
    backend_id: str
    summary: str = ""
    completeness_label: str = "uncertain"
    findings: list[InspectionFinding] = field(default_factory=list)
    regions: list[AssetRegion] = field(default_factory=list)
    observations: list[StoredObservation] = field(default_factory=list)
    deterministic_diffs: list[DeterministicDiffItem] = field(default_factory=list)
    verification_records: list[VerificationRecord] = field(default_factory=list)
    load_seconds: float = 0.0
    stage1_seconds: float = 0.0
    stage2_seconds: float = 0.0
    stage3_seconds: float = 0.0
    inference_seconds: float = 0.0
    cache_hits: int = 0
    cache_misses: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    retries_used: int = 0
    grammar_fallback_used: bool = False
    peak_vram_mb: float | None = None
    peak_ram_mb: float | None = None
    stage1_obs_count: int = 0
    stage2a_diff_count: int = 0
    stage2b_suspected_count: int = 0
    stage3_verdict_counts: dict[str, int] = field(default_factory=dict)
    localized_bbox_count: int = 0
    localized_3d_count: int = 0
    reference_inventory: list[AssetComponentItem] = field(default_factory=list)
    raw_stage2_response: str = ""


# ---------------------------------------------------------------------------
# Token Normalization & Aliasing
# ---------------------------------------------------------------------------

def _stem_token(word: str) -> str:
    w = word.lower().strip()
    if w in _IRREGULAR_STEMS:
        return _IRREGULAR_STEMS[w]
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith("es") and w[-3] in "sxzh":
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _canonical_alias_tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    out: set[str] = set()
    for raw_w in words:
        if len(raw_w) < 3 or raw_w in _STOP_WORDS:
            continue
        st = _stem_token(raw_w)
        if st in _STOP_WORDS:
            continue
        out.add(_ALIAS_GROUPS.get(st, st))
    return out


def _names_match(a: str, b: str) -> bool:
    ta = _canonical_alias_tokens(a)
    tb = _canonical_alias_tokens(b)
    if not ta or not tb:
        return a.strip().lower() == b.strip().lower()
    if ta == tb:
        return True
    inter = len(ta & tb)
    return inter >= 1 and (inter / max(1, min(len(ta), len(tb)))) >= 0.5


def _slots_for_category(category: AssetCategory) -> list[str]:
    return list(CATEGORY_CANONICAL_SLOTS.get(category, CATEGORY_CANONICAL_SLOTS[AssetCategory.PROP])) + list(UNIVERSAL_SLOTS)


# ---------------------------------------------------------------------------
# Content-Addressed Observation & Probe Cache
# ---------------------------------------------------------------------------

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class ObservationCache:
    """Content-addressed disk cache for isolated Stage 1 observations & Stage 3 probes."""

    def __init__(self, cache_dir: Path | None) -> None:
        self.cache_dir = (cache_dir / "observations") if cache_dir is not None else None
        self.hits = 0
        self.misses = 0

    def make_key(
        self,
        *,
        image_sha256: str,
        model_id: str,
        prompt_version: str,
        category: str,
        image_role: str,
        view_name: str,
        region_context: str,
        config: dict[str, Any] | None = None,
    ) -> str:
        payload = {
            "image_sha256": image_sha256,
            "model_id": model_id,
            "prompt_version": prompt_version,
            "category": category,
            "image_role": image_role,
            "view_name": view_name,
            "region_context": region_context,
            "config": config or {},
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:24]

    def get(self, key: str) -> SingleImageObservation | None:
        if self.cache_dir is None:
            return None
        p = self.cache_dir / f"{key}.json"
        if not p.exists():
            self.misses += 1
            return None
        try:
            obs = SingleImageObservation.model_validate(json.loads(p.read_text(encoding="utf-8")))
            self.hits += 1
            return obs
        except Exception:
            self.misses += 1
            return None

    def put(self, key: str, obs: SingleImageObservation) -> None:
        if self.cache_dir is None:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_text(self.cache_dir / f"{key}.json", obs.model_dump_json(indent=2), keep_backup=False)

    def get_probe(self, key: str) -> TargetedProbeResponse | None:
        if self.cache_dir is None:
            return None
        p = self.cache_dir / f"probe_{key}.json"
        if not p.exists():
            self.misses += 1
            return None
        try:
            pr = TargetedProbeResponse.model_validate(json.loads(p.read_text(encoding="utf-8")))
            self.hits += 1
            return pr
        except Exception:
            self.misses += 1
            return None

    def put_probe(self, key: str, probe: TargetedProbeResponse) -> None:
        if self.cache_dir is None:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_text(self.cache_dir / f"probe_{key}.json", probe.model_dump_json(indent=2), keep_backup=False)


# ---------------------------------------------------------------------------
# JSON Extraction & Schema Builders
# ---------------------------------------------------------------------------

def _extract_json_dict(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    if not cleaned:
        raise VisionMalformedOutputError("Model returned an empty response.")
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", cleaned, flags=re.IGNORECASE).strip()
    if not cleaned:
        raise VisionMalformedOutputError("Model returned only reasoning text without JSON.")
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    if not cleaned.startswith("{"):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start >= 0 and end > start:
            cleaned = cleaned[start : end + 1]
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise VisionMalformedOutputError(f"Invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise VisionMalformedOutputError("Expected a JSON object.")
    return data


def _build_stage1_schema(category: AssetCategory) -> dict[str, Any]:
    allowed_slots = _slots_for_category(category)
    schema = SingleImageObservation.model_json_schema()
    defs = schema.get("$defs") or {}
    sp = defs.get("CanonicalSlotObservation", {}).get("properties", {})
    if "slot_key" in sp:
        sp["slot_key"] = {"type": "string", "enum": allowed_slots}
    return schema


def _build_stage2_schema(valid_views: list[str]) -> dict[str, Any]:
    schema = Stage2ComparisonResponse.model_json_schema()
    defs = schema.get("$defs") or {}
    fp = defs.get("SuspectedFinding", {}).get("properties", {})
    if "view_name" in fp:
        fp["view_name"] = {"type": "string", "enum": list(valid_views) + ["multi_view"]}
    rp = defs.get("Stage2Region", {}).get("properties", {})
    if "view_name" in rp:
        rp["view_name"] = {"type": "string", "enum": list(valid_views)}
    return schema


# ---------------------------------------------------------------------------
# Stage 1 — Canonical + Extensible Observation Prompts & Execution
# ---------------------------------------------------------------------------

_STAGE1_SYSTEM = (
    "You are an objective, strictly factual 3D visual observer inspecting ONE SINGLE image in isolation. "
    "Describe ONLY what is genuinely visible in this image. Do NOT guess hidden sides, do NOT reference any other image, "
    "and keep JSON fields concise. Respond ONLY with valid JSON matching the schema."
)


def build_stage1_prompt(
    category: AssetCategory,
    image_role: str,
    view_name: str,
    region_context: str = "full_view",
) -> str:
    slots = _slots_for_category(category)
    slot_list = "\n".join(f"- {s}" for s in slots)
    is_clay = "clay" in image_role
    medium = (
        "UNTEXTURED neutral gray clay 3D render. Record 3D geometry, sculpted relief, grooves, separation, "
        "shape, counts, and silhouettes ONLY. Ignore color, paint, albedo, or lighting darkness."
        if is_clay
        else "Colored/textured REFERENCE image. Record 3D structural components, seams, grooves, raised decorative "
        "emblems, counts, separation, and shapes (ignore flat paint patterns that have no 3D relief)."
    )
    side = (
        "Anatomical LEFT (+X) side." if view_name == "left"
        else ("Anatomical RIGHT (-X) side." if view_name == "right" else f"View: {view_name.upper()}.")
    )
    return (
        f"Profile: {category.value.upper()} | {side} | Region: {region_context}\n"
        f"{medium}\n\n"
        "Fill 'slots' concisely using these exact canonical slot_key values:\n"
        f"{slot_list}\n\n"
        "COMPACT RULES (keep output short and strictly factual):\n"
        "- OMIT slots that are 'not_applicable' or 'outside_visible_area'. Emit at most 8 slots.\n"
        "- Use 'present' (clearly visible), 'absent' (area clearly visible and empty/flat), 'unclear', or 'occluded'.\n"
        "- Set 'visual_desc' to a short factual geometric phrase (3-8 words, NO color names), e.g., 'four square corner teeth', 'horizontal cylindrical pipe', 'raised diamond ornament'.\n"
        "- Record integer 'count' (>= 1) ONLY when clearly countable. Omit 'count' for uncountable/continuous surfaces.\n"
        "- Set 'separation' ('distinct' | 'partially_fused' | 'fused') for multi-part features (fingers, claws, teeth, prongs, slats).\n"
        "- Set 'surface_relief' ('sharp' | 'moderate' | 'smoothed' | 'fused' | 'absent' | 'unclear') for grooves, seams, openings, scales, or facial relief.\n"
        "- Provide normalized [x0, y0, x1, y1] 'bbox_2d_norm' (0..1) for key visible features or empty expected regions.\n"
        "- Use 'extra_components' (up to 5 short entries, NO color names) for any distinctive/unfamiliar part not covered above.\n"
        "- Keep 'summary' <= 140 chars. Set 'floating_or_stray_artifacts_visible' true ONLY for tiny detached dots/islands outside the silhouette."
    )


def observe_single_image(
    *,
    backend: VisionBackendAdapter,
    cache: ObservationCache,
    model_id: str,
    image_path: Path,
    category: AssetCategory,
    image_role: Literal["reference", "clay", "regional_ref_crop", "regional_clay_crop"],
    view_name: str,
    region_context: str = "full_view",
    crop_bbox_norm_render: list[float] | None = None,
    max_retries: int = 1,
    cancel_event: threading.Event | None = None,
    prompt_override: str | None = None,
    prompt_version: str = OBS_PROMPT_VERSION,
) -> tuple[StoredObservation, int, bool]:
    """Run one fresh, isolated single-image observation call (cached by content + config)."""
    img_hash = _sha256_file(image_path)
    obs_cfg = {"max_tokens": 900, "temperature": 0.1, "presence_penalty": 0.0}
    key = cache.make_key(
        image_sha256=img_hash,
        model_id=model_id,
        prompt_version=prompt_version,
        category=category.value,
        image_role=image_role,
        view_name=view_name,
        region_context=region_context,
        config=obs_cfg,
    )
    cached = cache.get(key)
    if cached is not None:
        return (
            StoredObservation(
                obs_key=key,
                image_path=str(image_path),
                image_sha256=img_hash,
                image_role=image_role,
                view_name=view_name,
                region_context=region_context,
                crop_bbox_norm_render=crop_bbox_norm_render,
                model_id=model_id,
                prompt_version=prompt_version,
                cache_hit=True,
                observation=cached,
            ),
            0,
            False,
        )

    user_prompt = prompt_override or build_stage1_prompt(category, image_role, view_name, region_context)
    schema = _build_stage1_schema(category)
    label = f"{image_role} - {view_name.upper()} ({region_context})"

    last_err: Exception | None = None
    retries = 0
    gfb = False
    t0 = time.monotonic()
    for attempt in range(max_retries + 1):
        if cancel_event and cancel_event.is_set():
            raise VisionCancelledError("Stage 1 observation cancelled.")
        p_try = user_prompt
        if attempt > 0:
            retries = attempt
            p_try += f"\n\nPrevious output failed validation ({last_err}). Output concise valid JSON matching the schema."
        try:
            raw = backend.analyze_images(
                [(label, image_path)],
                _STAGE1_SYSTEM,
                p_try,
                json_schema=schema,
                max_tokens=900,
                temperature=0.1 if attempt == 0 else 0.0,
                cancel_event=cancel_event,
            )
            obs = SingleImageObservation.model_validate(_extract_json_dict(raw))
            usage = getattr(backend, "last_usage", None) or {}
            gfb = bool(usage.get("grammar_fallback_used", False))
            cache.put(key, obs)
            return (
                StoredObservation(
                    obs_key=key,
                    image_path=str(image_path),
                    image_sha256=img_hash,
                    image_role=image_role,
                    view_name=view_name,
                    region_context=region_context,
                    crop_bbox_norm_render=crop_bbox_norm_render,
                    model_id=model_id,
                    prompt_version=prompt_version,
                    cache_hit=False,
                    inference_seconds=round(time.monotonic() - t0, 3),
                    prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
                    completion_tokens=int(usage.get("completion_tokens", 0) or 0),
                    observation=obs,
                ),
                retries,
                gfb,
            )
        except (VisionOOMError, VisionCancelledError):
            raise
        except (VisionMalformedOutputError, ValidationError) as exc:
            last_err = exc
            logger.warning("Stage 1 malformed observation (%s/%s, attempt %d): %s", view_name, region_context, attempt + 1, exc)

    raise VisionMalformedOutputError(f"Stage 1 observation failed for {view_name}/{region_context}: {last_err}")


# ---------------------------------------------------------------------------
# Stage 2A — Mandatory Deterministic Comparison (Slots + Extras + L/R Asymmetry)
# ---------------------------------------------------------------------------

def _slot_map(obs: SingleImageObservation) -> dict[str, CanonicalSlotObservation]:
    out: dict[str, CanonicalSlotObservation] = {}
    for s in obs.slots:
        k = s.slot_key.strip().lower()
        if k not in out:
            out[k] = s
    return out


def _best_match_extra(target: ExtraObservedComponent, pool: list[ExtraObservedComponent]) -> ExtraObservedComponent | None:
    low = target.name.strip().lower()
    for c in pool:
        if c.name.strip().lower() == low:
            return c
    for c in pool:
        if _names_match(target.name, c.name):
            return c
    return None


def build_reference_component_inventory(observations: list[StoredObservation]) -> list[AssetComponentItem]:
    """Derive an asset-specific component inventory strictly from Stage 1 reference observations.

    Runs AFTER all independent Stage 1 observations complete (zero confirmation bias on clay views).
    """
    items: dict[str, AssetComponentItem] = {}
    ref_left_present: set[str] = set()
    ref_right_present: set[str] = set()
    ref_left_absent: set[str] = set()
    ref_right_absent: set[str] = set()

    for st in observations:
        if "ref" not in st.image_role:
            continue
        v = st.view_name.lower()
        for s in st.observation.slots:
            if s.slot_key in _META_SUMMARY_SLOTS:
                continue
            if v == "left" and st.region_context == "full_view":
                (ref_left_present if s.status == "present" else (ref_left_absent if s.status == "absent" else set())).add(s.slot_key)
            elif v == "right" and st.region_context == "full_view":
                (ref_right_present if s.status == "present" else (ref_right_absent if s.status == "absent" else set())).add(s.slot_key)
            if s.status != "present":
                continue
            cid = f"slot:{s.slot_key}"
            desc = (s.visual_desc or s.shape or s.note or "").strip()
            existing = items.get(cid)
            if existing is None:
                items[cid] = AssetComponentItem(
                    component_id=cid,
                    label=s.slot_key.replace("_", " ").title(),
                    visual_desc=desc,
                    slot_key=s.slot_key,
                    source_views=[v],
                    bbox_by_view={v: list(s.bbox_2d_norm)} if s.bbox_2d_norm else {},
                )
            else:
                if v not in existing.source_views:
                    existing.source_views.append(v)
                if not existing.visual_desc and desc:
                    existing.visual_desc = desc
                if s.bbox_2d_norm and v not in existing.bbox_by_view:
                    existing.bbox_by_view[v] = list(s.bbox_2d_norm)

        for x in st.observation.extra_components:
            if x.status != "present":
                continue
            norm_toks = tuple(sorted(_canonical_alias_tokens(x.name))[:2]) or (x.name.strip().lower(),)
            cid = f"extra:{'_'.join(norm_toks)}"
            desc = (x.visual_desc or x.shape or x.name).strip()
            existing = items.get(cid)
            if existing is None:
                items[cid] = AssetComponentItem(
                    component_id=cid,
                    label=x.name.strip(),
                    visual_desc=desc,
                    source_views=[v],
                    bbox_by_view={v: list(x.bbox_2d_norm)} if x.bbox_2d_norm else {},
                )
            else:
                if v not in existing.source_views:
                    existing.source_views.append(v)
                if not existing.visual_desc and desc:
                    existing.visual_desc = desc
                if x.bbox_2d_norm and v not in existing.bbox_by_view:
                    existing.bbox_by_view[v] = list(x.bbox_2d_norm)

    for cid, it in items.items():
        if it.slot_key:
            if it.slot_key in ref_left_present and it.slot_key in ref_right_absent:
                it.is_asymmetric_in_ref = True
                it.expected_side = "left"
            elif it.slot_key in ref_right_present and it.slot_key in ref_left_absent:
                it.is_asymmetric_in_ref = True
                it.expected_side = "right"
        elif "left" in it.source_views and "right" not in it.source_views:
            it.expected_side = "left"
        elif "right" in it.source_views and "left" not in it.source_views:
            it.expected_side = "right"
    return list(items.values())


def _entry_visual_desc(entry: CanonicalSlotObservation | ExtraObservedComponent) -> str:
    txt = (getattr(entry, "visual_desc", "") or entry.shape or entry.note or "").strip()
    return txt[:120]


def _compare_pair_entry(
    *,
    label: str,
    is_facial: bool,
    ref_e: CanonicalSlotObservation | ExtraObservedComponent,
    clay_e: CanonicalSlotObservation | ExtraObservedComponent,
    view_name: str,
    region_context: str,
    crop_bbox: list[float] | None,
    diffs: list[DeterministicDiffItem],
) -> None:
    ref_desc = _entry_visual_desc(ref_e)
    clay_desc = _entry_visual_desc(clay_e)
    best_desc = ref_desc or clay_desc

    def _add(
        kind: str,
        sev: str,
        desc: str,
        ev: list[str],
        bbox: list[float] | None,
        missing_surf: bool = False,
        obs_desc: str = "",
    ) -> None:
        diffs.append(
            DeterministicDiffItem(
                diff_id=f"d{len(diffs) + 1}",
                kind=kind,  # type: ignore[arg-type]
                slot_or_name=label,
                view_name=view_name,
                region_context=region_context,
                severity=sev,  # type: ignore[arg-type]
                description=desc,
                evidence=ev,
                bbox_2d_norm_local=bbox,
                crop_bbox_norm_render=crop_bbox,
                expected_surface_missing=missing_surf,
                observed_visual_desc=obs_desc or best_desc,
            )
        )

    if (
        label not in _META_SUMMARY_SLOTS
        and ref_e.status == "present"
        and clay_e.status == "absent"
        and clay_e.visibility == "clear"
    ):
        _add(
            "missing_component",
            "high",
            f"'{label}' is clearly present in reference ({view_name}/{region_context}) but observed absent in clay render.",
            [f"ref:{ref_e.status}(vis={ref_e.visibility})", f"clay:{clay_e.status}(vis={clay_e.visibility})"],
            ref_e.bbox_2d_norm or clay_e.bbox_2d_norm,
            missing_surf=True,
        )
        return
    if (
        label not in _META_SUMMARY_SLOTS
        and ref_e.status == "absent"
        and clay_e.status == "present"
        and ref_e.visibility == "clear"
        and clay_e.visibility == "clear"
    ):
        _add(
            "extra_or_duplicated_component",
            "high",
            f"'{label}' is observed present in clay render ({view_name}/{region_context}) where reference shows it absent.",
            [f"ref:{ref_e.status}(vis={ref_e.visibility})", f"clay:{clay_e.status}(vis={clay_e.visibility})"],
            clay_e.bbox_2d_norm or ref_e.bbox_2d_norm,
        )
        return

    if (
        label not in _NON_COUNTABLE_SLOTS
        and ref_e.status == "present"
        and clay_e.status == "present"
        and ref_e.count is not None
        and clay_e.count is not None
        and ref_e.count >= 1
        and clay_e.count >= 1
        and ref_e.count != clay_e.count
        and ref_e.visibility == "clear"
        and clay_e.visibility == "clear"
    ):
        _add(
            "count_mismatch",
            "medium",
            f"Count mismatch for '{label}' ({view_name}/{region_context}): reference={ref_e.count}, clay={clay_e.count}.",
            [f"ref_count={ref_e.count}", f"clay_count={clay_e.count}"],
            clay_e.bbox_2d_norm or ref_e.bbox_2d_norm,
        )

    if (
        ref_e.separation == "distinct"
        and clay_e.separation in ("fused", "partially_fused")
        and clay_e.visibility == "clear"
    ):
        _add(
            "fused_geometry",
            "high" if clay_e.separation == "fused" else "medium",
            f"'{label}' shows distinct separation in reference but appears {clay_e.separation} in clay ({view_name}/{region_context}).",
            [f"ref_sep={ref_e.separation}", f"clay_sep={clay_e.separation}"],
            clay_e.bbox_2d_norm or ref_e.bbox_2d_norm,
        )

    if (
        ref_e.surface_relief == "sharp"
        and clay_e.surface_relief in ("smoothed", "absent", "fused")
        and clay_e.visibility == "clear"
    ):
        kind = "anatomical_deficiency" if is_facial else "lost_surface_detail"
        _add(
            kind,
            "medium",
            f"'{label}' shows sharp definition in reference but appears {clay_e.surface_relief} in clay ({view_name}/{region_context}).",
            [f"ref_relief={ref_e.surface_relief}", f"clay_relief={clay_e.surface_relief}"],
            clay_e.bbox_2d_norm or ref_e.bbox_2d_norm,
        )

    # Flag notable shape contrast for Stage 2B semantic review (e.g., crenellated crown vs dome cap)
    if (
        ref_e.status == "present"
        and clay_e.status == "present"
        and ref_e.shape.strip()
        and clay_e.shape.strip()
        and clay_e.visibility == "clear"
    ):
        rt = _canonical_alias_tokens(ref_e.shape)
        ct = _canonical_alias_tokens(clay_e.shape)
        if rt and ct and len(rt & ct) == 0:
            _add(
                "shape_mismatch",
                "medium",
                f"Potential shape difference on '{label}' ({view_name}/{region_context}): ref='{ref_e.shape}' vs clay='{clay_e.shape}'.",
                [f"ref_shape={ref_e.shape}", f"clay_shape={clay_e.shape}"],
                clay_e.bbox_2d_norm or ref_e.bbox_2d_norm,
            )


def deterministic_compare_observations(
    observations: list[StoredObservation],
    geometry: GeometryInspectionResult | None = None,
) -> list[DeterministicDiffItem]:
    """Mandatory deterministic diff across canonical slots, extra_components, and L/R asymmetry."""
    diffs: list[DeterministicDiffItem] = []

    by_slot: dict[tuple[str, str], dict[str, StoredObservation]] = {}
    for st in observations:
        side = "ref" if "ref" in st.image_role else "clay"
        by_slot.setdefault((st.view_name, st.region_context), {})[side] = st

    # 1. Matched (view_name, region_context) slot + extra comparisons
    for (vname, reg_ctx), pair in by_slot.items():
        r_st = pair.get("ref")
        c_st = pair.get("clay")
        if r_st is None or c_st is None:
            continue
        r_slots = _slot_map(r_st.observation)
        c_slots = _slot_map(c_st.observation)
        for sk in sorted(set(r_slots.keys()) & set(c_slots.keys())):
            _compare_pair_entry(
                label=sk,
                is_facial=(sk in _FACIAL_SLOTS),
                ref_e=r_slots[sk],
                clay_e=c_slots[sk],
                view_name=vname,
                region_context=reg_ctx,
                crop_bbox=c_st.crop_bbox_norm_render,
                diffs=diffs,
            )

        # Match extensible extra_components; explicitly preserve unmatched ones for Stage 2B
        matched_clay_ids: set[int] = set()
        for rx in r_st.observation.extra_components:
            if rx.status != "present" or rx.visibility != "clear":
                continue
            cx = _best_match_extra(rx, c_st.observation.extra_components)
            if cx is not None:
                matched_clay_ids.add(id(cx))
                _compare_pair_entry(
                    label=rx.name,
                    is_facial=False,
                    ref_e=rx,
                    clay_e=cx,
                    view_name=vname,
                    region_context=reg_ctx,
                    crop_bbox=c_st.crop_bbox_norm_render,
                    diffs=diffs,
                )
            else:
                diffs.append(
                    DeterministicDiffItem(
                        diff_id=f"d{len(diffs) + 1}",
                        kind="unmatched_ref_component",
                        slot_or_name=rx.name,
                        view_name=vname,
                        region_context=reg_ctx,
                        severity="low",
                        description=f"Unmatched reference extra component '{rx.name}' ({vname}/{reg_ctx}) was not listed in clay observation — investigate semantically (do not assume defect automatically).",
                        evidence=[f"ref_extra:{rx.name}(status={rx.status}, shape={rx.shape})"],
                        bbox_2d_norm_local=rx.bbox_2d_norm,
                        crop_bbox_norm_render=c_st.crop_bbox_norm_render,
                        expected_surface_missing=True,
                    )
                )

        for cx in c_st.observation.extra_components:
            if id(cx) in matched_clay_ids or cx.status != "present" or cx.visibility != "clear":
                continue
            diffs.append(
                DeterministicDiffItem(
                    diff_id=f"d{len(diffs) + 1}",
                    kind="unmatched_clay_component",
                    slot_or_name=cx.name,
                    view_name=vname,
                    region_context=reg_ctx,
                    severity="low",
                    description=f"Unmatched clay extra component '{cx.name}' ({vname}/{reg_ctx}) was not listed in reference observation — investigate semantically.",
                    evidence=[f"clay_extra:{cx.name}(status={cx.status}, shape={cx.shape})"],
                    bbox_2d_norm_local=cx.bbox_2d_norm,
                    crop_bbox_norm_render=c_st.crop_bbox_norm_render,
                )
            )

        if c_st.observation.floating_or_stray_artifacts_visible:
            ev = ["clay_observation:floating_or_stray_artifacts_visible=True"]
            if geometry and geometry.small_floater_count > 0:
                ev.append(f"geometry.small_floater_count={geometry.small_floater_count}")
            diffs.append(
                DeterministicDiffItem(
                    diff_id=f"d{len(diffs) + 1}",
                    kind="floating_artifact_signal",
                    slot_or_name="floating_stray_artifacts",
                    view_name=vname,
                    region_context=reg_ctx,
                    severity="low" if (geometry and geometry.small_floater_count > 0) else "informational",
                    description=f"Potential small detached floating artifacts observed around silhouette ({vname}/{reg_ctx}).",
                    evidence=ev,
                    crop_bbox_norm_render=c_st.crop_bbox_norm_render,
                )
            )

    # 2. Cross-view anatomical LEFT (+X) vs RIGHT (-X) asymmetry check (canonical slots + extras)
    ref_l = by_slot.get(("left", "full_view"), {}).get("ref")
    ref_r = by_slot.get(("right", "full_view"), {}).get("ref")
    clay_l = by_slot.get(("left", "full_view"), {}).get("clay")
    clay_r = by_slot.get(("right", "full_view"), {}).get("clay")

    if ref_l and ref_r and clay_l and clay_r:
        rl_s, rr_s = _slot_map(ref_l.observation), _slot_map(ref_r.observation)
        cl_s, cr_s = _slot_map(clay_l.observation), _slot_map(clay_r.observation)

        for side_p, side_a, rp_s, ra_s, cp_s, ca_s in (
            ("left", "right", rl_s, rr_s, cl_s, cr_s),
            ("right", "left", rr_s, rl_s, cr_s, cl_s),
        ):
            for sk in _ASYMMETRY_CHECK_SLOTS:
                re_p = rp_s.get(sk)
                re_a = ra_s.get(sk)
                if not re_p or not re_a:
                    continue
                if re_p.status == "present" and re_p.visibility == "clear" and re_a.status == "absent" and re_a.visibility == "clear":
                    ce_p = cp_s.get(sk)
                    ce_a = ca_s.get(sk)
                    same_pres = bool(ce_p and ce_p.status == "present")
                    opp_pres = bool(ce_a and ce_a.status == "present" and ce_a.visibility == "clear")
                    opp_abs = bool(ce_a and ce_a.status == "absent")
                    if same_pres and opp_pres:
                        diffs.append(
                            DeterministicDiffItem(
                                diff_id=f"d{len(diffs) + 1}",
                                kind="unintentional_symmetry",
                                slot_or_name=sk,
                                view_name=side_a,
                                region_context="full_view",
                                severity="high",
                                description=(
                                    f"Intentional one-sided feature '{sk}' (present ONLY on reference {side_p}, "
                                    f"absent on reference {side_a}) appears DUPLICATED on clay {side_a}."
                                ),
                                evidence=[f"ref_{side_p}:present", f"ref_{side_a}:absent", f"clay_{side_p}:present", f"clay_{side_a}:present"],
                                bbox_2d_norm_local=ce_a.bbox_2d_norm if ce_a else None,
                                observed_visual_desc=_entry_visual_desc(re_p) or _entry_visual_desc(ce_a),
                            )
                        )
                    elif not same_pres and ce_p and ce_p.status == "absent" and ce_p.visibility == "clear":
                        diffs.append(
                            DeterministicDiffItem(
                                diff_id=f"d{len(diffs) + 1}",
                                kind="lost_intentional_asymmetry",
                                slot_or_name=sk,
                                view_name=side_p,
                                region_context="full_view",
                                severity="high",
                                description=(
                                    f"Intentional one-sided feature '{sk}' (present ONLY on reference {side_p}) "
                                    f"is observed ABSENT on clay {side_p}."
                                ),
                                evidence=[f"ref_{side_p}:present", f"ref_{side_a}:absent", f"clay_{side_p}:absent"],
                                bbox_2d_norm_local=re_p.bbox_2d_norm,
                                expected_surface_missing=True,
                                observed_visual_desc=_entry_visual_desc(re_p),
                            )
                        )
                    elif same_pres and opp_abs:
                        diffs.append(
                            DeterministicDiffItem(
                                diff_id=f"d{len(diffs) + 1}",
                                kind="intentional_asymmetry_preserved",
                                slot_or_name=sk,
                                view_name=side_p,
                                region_context="full_view",
                                severity="informational",
                                description=(
                                    f"Intentional asymmetry preserved: '{sk}' appears ONLY on {side_p} "
                                    f"in both reference and clay renders (NOT a defect)."
                                ),
                                evidence=[f"ref_{side_p}:present", f"ref_{side_a}:absent", f"clay_{side_p}:present", f"clay_{side_a}:absent"],
                            )
                        )

        # Also check extra_components for cross-view asymmetry duplication
        for side_p, side_a, rp_o, ra_o, cp_o, ca_o in (
            ("left", "right", ref_l.observation, ref_r.observation, clay_l.observation, clay_r.observation),
            ("right", "left", ref_r.observation, ref_l.observation, clay_r.observation, clay_l.observation),
        ):
            for ex in rp_o.extra_components:
                if ex.status != "present" or ex.visibility != "clear":
                    continue
                opp_ref = _best_match_extra(ex, ra_o.extra_components)
                if opp_ref is not None and opp_ref.status == "present":
                    continue
                clay_same = _best_match_extra(ex, cp_o.extra_components)
                clay_opp = _best_match_extra(ex, ca_o.extra_components)
                if clay_same and clay_same.status == "present" and clay_opp and clay_opp.status == "present" and clay_opp.visibility == "clear":
                    diffs.append(
                        DeterministicDiffItem(
                            diff_id=f"d{len(diffs) + 1}",
                            kind="unintentional_symmetry",
                            slot_or_name=ex.name,
                            view_name=side_a,
                            region_context="full_view",
                            severity="high",
                            description=(
                                f"One-sided extra feature '{ex.name}' (present on reference {side_p}, not on reference {side_a}) "
                                f"appears duplicated on clay {side_a}."
                            ),
                            evidence=[f"ref_{side_p}:present", f"ref_{side_a}:not_present", f"clay_{side_p}:present", f"clay_{side_a}:present"],
                            bbox_2d_norm_local=clay_opp.bbox_2d_norm,
                            observed_visual_desc=_entry_visual_desc(ex) or ex.name,
                        )
                    )

    # Deduplicate repeated (kind, slot_or_name, view_name) across full_view + regional crops
    deduped: dict[tuple[str, str, str], DeterministicDiffItem] = {}
    for d in diffs:
        dk = (d.kind, d.slot_or_name, d.view_name)
        existing = deduped.get(dk)
        if existing is None:
            deduped[dk] = d
            continue
        d_score = (d.crop_bbox_norm_render is not None, d.bbox_2d_norm_local is not None)
        e_score = (existing.crop_bbox_norm_render is not None, existing.bbox_2d_norm_local is not None)
        winner, loser = (d, existing) if d_score > e_score else (existing, d)
        merged_ev = list(dict.fromkeys(list(winner.evidence) + list(loser.evidence)))
        deduped[dk] = winner.model_copy(update={"evidence": merged_ev})

    renumbered: list[DeterministicDiffItem] = []
    for idx, d in enumerate(deduped.values(), start=1):
        renumbered.append(d.model_copy(update={"diff_id": f"d{idx}"}))
    return renumbered


# ---------------------------------------------------------------------------
# Stage 2B — Non-Suppressive Text-Only Semantic Enrichment
# ---------------------------------------------------------------------------

_STAGE2_SYSTEM = (
    "You are an objective 3D asset QA analyst enriching structured comparisons of INDEPENDENT visual observations "
    "(reference images vs untextured neutral gray clay renders). You are NOT viewing images directly. "
    "STRICT RULES:\n"
    "1. Preserve intentional asymmetry confirmed in references (never flag it as a defect).\n"
    "2. Ignore color, paint, albedo, texture, and lighting differences.\n"
    "3. Review ALL stage2a_deterministic_diffs (including unmatched_ref_component / unmatched_clay_component and shape_mismatch). "
    "Include source_diff_ids referencing any Stage 2A diff your finding addresses.\n"
    "4. Do NOT silently drop genuine geometric disagreements. If there are genuinely zero discrepancies, return [].\n"
    "5. Output ONLY valid JSON matching the schema."
)


def _compact_obs_for_diff(observations: list[StoredObservation]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for st in observations:
        slots = [
            {
                "k": s.slot_key,
                "st": s.status,
                **({"n": s.count} if (s.count is not None and not (s.status == "present" and s.count <= 0)) else {}),
                **({"sh": s.shape} if s.shape else {}),
                **({"rel": s.surface_relief} if s.surface_relief not in ("unclear", "not_applicable") else {}),
                **({"sep": s.separation} if s.separation not in ("not_applicable", "unclear") else {}),
                **({"vis": s.visibility} if s.visibility != "clear" else {}),
            }
            for s in st.observation.slots
            if s.status not in ("not_applicable", "outside_visible_area")
        ]
        extras = [
            {
                "name": x.name,
                "st": x.status,
                **({"n": x.count} if (x.count is not None and not (x.status == "present" and x.count <= 0)) else {}),
                **({"sh": x.shape} if x.shape else {}),
                **({"sep": x.separation} if x.separation not in ("not_applicable", "unclear") else {}),
            }
            for x in st.observation.extra_components
        ]
        out.append(
            {
                "role": st.image_role,
                "view": st.view_name,
                "region": st.region_context,
                "sum": st.observation.summary[:140],
                "slots": slots,
                **({"extras": extras} if extras else {}),
            }
        )
    return out


def _compact_diffs_for_stage2(diffs: list[DeterministicDiffItem]) -> list[dict[str, Any]]:
    return [
        {
            "id": d.diff_id,
            "kind": d.kind,
            "name": d.slot_or_name,
            "view": d.view_name,
            "reg": d.region_context,
            "sev": d.severity,
            "ev": d.evidence,
        }
        for d in diffs
    ]


def semantic_compare_observations(
    *,
    backend: VisionBackendAdapter,
    category: AssetCategory,
    observations: list[StoredObservation],
    deterministic_diffs: list[DeterministicDiffItem],
    valid_views: list[str],
    geometry: GeometryInspectionResult | None = None,
    comparison: ReferenceComparisonSummary | None = None,
    max_retries: int = 2,
    cancel_event: threading.Event | None = None,
) -> tuple[Stage2ComparisonResponse, list[SuspectedFinding], str, int, float, int, int, bool]:
    """Enrich Stage 2A diffs with text-only reasoning; hard-preserve all mandatory Stage 2A diffs."""
    geo_summary = {
        "verts": geometry.vertex_count,
        "tris": geometry.triangle_count,
        "components": geometry.disconnected_components,
        "floaters": geometry.small_floater_count,
        "non_manifold": geometry.non_manifold_edge_count,
        "watertight": geometry.watertight,
    } if geometry is not None else {}

    comp_summary = {
        "mean_iou": comparison.mean_silhouette_iou,
        "mean_prop": comparison.mean_proportion_agreement,
        "asymmetry": comparison.asymmetry.model_dump(),
        "per_view_iou": {v.view: round(v.silhouette_iou, 3) for v in comparison.views},
    } if comparison is not None else {}

    payload_txt = json.dumps(
        {
            "category": category.value,
            "valid_views": valid_views,
            "geometry": geo_summary,
            "silhouette": comp_summary,
            "stage2a_deterministic_diffs": _compact_diffs_for_stage2(deterministic_diffs),
            "stage1_observations": _compact_obs_for_diff(observations),
        },
        separators=(",", ":"),
    )
    user_prompt = (
        f"Enrich and synthesize the comparison for this {category.value.upper()} asset.\n"
        f"Every finding with bbox_2d_norm MUST have a concrete region_label (never 'Global') and view_name in {valid_views}.\n"
        "Include 'source_diff_ids' when addressing any Stage 2A diff.\n\n"
        f"{payload_txt}"
    )
    schema = _build_stage2_schema(valid_views)

    last_err: Exception | None = None
    retries = 0
    gfb = False
    raw = ""
    t0 = time.monotonic()
    parsed: Stage2ComparisonResponse | None = None
    for attempt in range(max_retries + 1):
        if cancel_event and cancel_event.is_set():
            raise VisionCancelledError("Stage 2 comparison cancelled.")
        p_try = user_prompt
        if attempt > 0:
            retries = attempt
            p_try += f"\n\nPrevious output failed validation ({last_err}). Output ONLY valid JSON."
        try:
            raw = backend.analyze_text(
                _STAGE2_SYSTEM,
                p_try,
                json_schema=schema,
                max_tokens=2048,
                temperature=0.1 if attempt == 0 else 0.0,
                cancel_event=cancel_event,
            )
            parsed = Stage2ComparisonResponse.model_validate(_extract_json_dict(raw))
            allowed = {v.lower() for v in valid_views}
            for idx, sf in enumerate(parsed.suspected_findings):
                if sf.bbox_2d_norm is not None and sf.view_name not in allowed:
                    raise VisionMalformedOutputError(f"Finding #{idx + 1} invalid view_name '{sf.view_name}' for bbox.")
                if sf.view_name not in allowed and sf.view_name != "multi_view":
                    raise VisionMalformedOutputError(f"Finding #{idx + 1} invalid view_name '{sf.view_name}'.")
            for idx, rr in enumerate(parsed.regions_of_interest):
                if rr.view_name not in allowed:
                    raise VisionMalformedOutputError(f"Region #{idx + 1} invalid view_name '{rr.view_name}'.")
            usage = getattr(backend, "last_usage", None) or {}
            gfb = bool(usage.get("grammar_fallback_used", False))
            break
        except (VisionOOMError, VisionCancelledError):
            raise
        except (VisionMalformedOutputError, ValidationError) as exc:
            last_err = exc
            logger.warning("Stage 2 malformed output (attempt %d/%d): %s", attempt + 1, max_retries + 1, exc)

    if parsed is None:
        raise VisionMalformedOutputError(f"Stage 2 structured comparison failed: {last_err}")

    usage = getattr(backend, "last_usage", None) or {}
    # HARD NON-SUPPRESSION: hydrate localization/provenance onto Stage 2B findings
    # and ensure every mandatory Stage 2A structural diff survives into suspected_findings!
    combined: list[SuspectedFinding] = list(parsed.suspected_findings)
    diff_by_id: dict[str, DeterministicDiffItem] = {d.diff_id: d for d in deterministic_diffs if d.diff_id}
    covered_diff_ids: set[str] = set()
    for sf in combined:
        matched_dd: DeterministicDiffItem | None = None
        for did in sf.source_diff_ids:
            if did in diff_by_id:
                matched_dd = diff_by_id[did]
                break
        if matched_dd is None and sf.view_name in valid_views:
            sf_toks = _canonical_alias_tokens(sf.region_label)
            if sf_toks:
                for dd in deterministic_diffs:
                    if dd.view_name == sf.view_name and (sf_toks & _canonical_alias_tokens(dd.slot_or_name)):
                        matched_dd = dd
                        break
        if matched_dd is not None:
            if sf.bbox_2d_norm is None and matched_dd.bbox_2d_norm_local is not None:
                sf.bbox_2d_norm = list(matched_dd.bbox_2d_norm_local)
            if sf.crop_bbox_norm_render is None and matched_dd.crop_bbox_norm_render is not None:
                sf.crop_bbox_norm_render = list(matched_dd.crop_bbox_norm_render)
            if matched_dd.expected_surface_missing:
                sf.expected_surface_missing = True
            if sf.region_context == "full_view" and matched_dd.region_context != "full_view":
                sf.region_context = matched_dd.region_context
            if not sf.observed_visual_desc and matched_dd.observed_visual_desc:
                sf.observed_visual_desc = matched_dd.observed_visual_desc
            if matched_dd.diff_id and matched_dd.diff_id not in sf.source_diff_ids:
                sf.source_diff_ids = list(sf.source_diff_ids) + [matched_dd.diff_id]
        covered_diff_ids.update(sf.source_diff_ids)
        if not sf.evidence_sources:
            sf.evidence_sources = ["stage2b_semantic"]
    sem_toks_list = [(_canonical_alias_tokens(sf.region_label) | _canonical_alias_tokens(sf.description)) for sf in combined]

    for dd in deterministic_diffs:
        if dd.kind not in _MANDATORY_DIFF_KINDS:
            continue
        if dd.diff_id and dd.diff_id in covered_diff_ids:
            continue
        dtoks = _canonical_alias_tokens(dd.slot_or_name)
        already = any(bool(dtoks) and len(dtoks & st) >= 1 and sf.view_name == dd.view_name for sf, st in zip(combined, sem_toks_list))
        if already:
            continue
        reg_lbl = dd.slot_or_name.replace("_", " ").title()
        if dd.view_name in valid_views:
            reg_lbl = f"{reg_lbl} ({dd.view_name.upper()})"
        combined.append(
            SuspectedFinding(
                category=dd.kind,
                region_label=reg_lbl,
                view_name=dd.view_name if dd.view_name in valid_views else valid_views[0],
                region_context=dd.region_context,
                description=dd.description,
                severity=dd.severity,
                confidence=0.72,
                bbox_2d_norm=dd.bbox_2d_norm_local,
                crop_bbox_norm_render=dd.crop_bbox_norm_render,
                expected_surface_missing=dd.expected_surface_missing,
                observed_visual_desc=dd.observed_visual_desc,
                supporting_evidence=list(dd.evidence),
                evidence_sources=["stage2a_mandatory_preserved", dd.diff_id] if dd.diff_id else ["stage2a_mandatory_preserved"],
                source_diff_ids=[dd.diff_id] if dd.diff_id else [],
            )
        )

    return (
        parsed,
        combined,
        raw,
        retries,
        round(time.monotonic() - t0, 3),
        int(usage.get("prompt_tokens", 0) or 0),
        int(usage.get("completion_tokens", 0) or 0),
        gfb,
    )


# ---------------------------------------------------------------------------
# Stage 3 — Targeted Non-Leading Verification (Never Reject on Omission!)
# ---------------------------------------------------------------------------

_PROBE_SYSTEM = (
    "You are an impartial visual verifier examining ONE single close-up image with ZERO knowledge of any other image. "
    "Answer strictly what you actually see inside this image. Never assume a feature is present or absent. "
    "If shadow, angle, or resolution prevents certainty, return 'unclear'. Respond ONLY with valid JSON matching the schema."
)


def _build_neutral_probe_prompt(category: AssetCategory, sf: SuspectedFinding, image_role: str) -> str:
    # Prefer actual observed visual description/shape over raw internal slot labels
    fallback_lbl = re.sub(r"\([^)]*\)", "", sf.region_label).replace("_", " ").strip()
    obs_target = (sf.observed_visual_desc or "").strip() or fallback_lbl
    is_clay = "clay" in image_role
    medium = "untextured neutral gray clay 3D render" if is_clay else "reference image"
    cat = sf.category.lower()
    if cat in ("fused_geometry", "hands_fingers"):
        q = (
            f"Examine '{obs_target}' in this {medium}. "
            "Are the individual sub-parts, digits, prongs, claws, or ridges clearly separated with gaps ('distinct'), "
            "partially merged ('partially_fused'), fully merged into a solid mass ('fused'), or 'unclear'?"
        )
    elif cat in ("lost_surface_detail", "surface_definition", "anatomical_deficiency"):
        q = (
            f"Examine the surface relief/definition of '{obs_target}' in this {medium}. "
            "Are grooves, seams, ridges, openings, scales, or carved features crisp ('sharp'), "
            "soft/flattened ('smoothed'), completely absent ('absent'), or 'unclear'? Ignore missing color or paint."
        )
    elif cat == "count_mismatch":
        q = (
            f"Count distinct geometric structures matching '{obs_target}' visible inside this {medium}. "
            "Set 'feature_state' to 'present' (with integer 'visible_count' >= 1), 'absent', 'occluded', or 'unclear'."
        )
    else:
        q = (
            f"Look strictly at this single {medium} and inspect for a 3D structural feature matching: '{obs_target}'. "
            "Is it 'present' as raised/protruding/distinct geometry, 'absent' (area clearly empty/flat), "
            "'occluded', or 'unclear'? Ignore flat painted color without 3D relief."
        )
    return (
        f"Profile: {category.value.upper()}\n{q}\n"
        "Set 'shape_summary' briefly (<= 10 words). Provide 'bbox_2d_norm' [x0, y0, x1, y1] (0..1) if localized, else null."
    )


def _classify_probe_pair(
    sf: SuspectedFinding,
    ref_p: TargetedProbeResponse | None,
    clay_p: TargetedProbeResponse | None,
) -> tuple[VerificationStatus, EvidenceClass, str]:
    """Deterministic 6-way evidence classification — NEVER rejects on omission or uncertainty."""
    if ref_p is None and clay_p is None:
        return ("uncertain", "omitted_observation", "No close-up verification probe observations were produced; retained without rejection.")
    if ref_p is None or clay_p is None:
        return ("probable", "omitted_observation", "Only one side of the probe pair was available; omission is never treated as contradiction.")

    if ref_p.feature_state == "occluded" or clay_p.feature_state == "occluded":
        return ("uncertain", "occlusion", f"Occlusion prevented definitive verification (ref={ref_p.feature_state}, clay={clay_p.feature_state}).")
    if ref_p.feature_state in ("unclear", "not_applicable") or clay_p.feature_state in ("unclear", "not_applicable"):
        return ("uncertain", "insufficient_evidence", f"Probe visibility/state unclear (ref={ref_p.feature_state}, clay={clay_p.feature_state}).")
    if min(ref_p.confidence, clay_p.confidence) < 0.45:
        return ("uncertain", "uncertain_interpretation", f"Low probe confidence (ref={ref_p.confidence:.2f}, clay={clay_p.confidence:.2f}); retained as uncertain.")

    cat = sf.category.lower()
    if cat in ("missing_component", "missing_feature", "lost_intentional_asymmetry"):
        if ref_p.feature_state == "present" and clay_p.feature_state == "absent":
            return ("confirmed", "explicit_supporting", f"Independent probes confirm feature present in ref ({ref_p.confidence:.2f}) and absent in clay ({clay_p.confidence:.2f}).")
        if ref_p.feature_state == clay_p.feature_state and min(ref_p.confidence, clay_p.confidence) >= 0.55:
            return ("rejected", "explicit_contradictory", f"Both independent probes clearly report '{ref_p.feature_state}' (ref={ref_p.confidence:.2f}, clay={clay_p.confidence:.2f}).")
        return ("uncertain", "uncertain_interpretation", f"Mixed probe states for missing-component check (ref={ref_p.feature_state}, clay={clay_p.feature_state}).")

    if cat in ("extra_or_duplicated_component", "asymmetry_duplication", "unintentional_symmetry"):
        if ref_p.feature_state == "absent" and clay_p.feature_state == "present":
            return ("confirmed", "explicit_supporting", f"Independent probes confirm feature absent in ref ({ref_p.confidence:.2f}) and present in clay ({clay_p.confidence:.2f}).")
        if ref_p.feature_state == clay_p.feature_state and min(ref_p.confidence, clay_p.confidence) >= 0.55:
            return ("rejected", "explicit_contradictory", f"Both independent probes clearly report '{ref_p.feature_state}' (ref={ref_p.confidence:.2f}, clay={clay_p.confidence:.2f}).")
        return ("uncertain", "uncertain_interpretation", f"Mixed probe states for duplication check (ref={ref_p.feature_state}, clay={clay_p.feature_state}).")

    if cat in ("fused_geometry", "hands_fingers"):
        if ref_p.feature_state == "distinct" and clay_p.feature_state in ("fused", "partially_fused"):
            return ("confirmed", "explicit_supporting", f"Independent probes confirm distinct separation in ref vs {clay_p.feature_state} in clay.")
        if ref_p.feature_state == clay_p.feature_state == "distinct" and min(ref_p.confidence, clay_p.confidence) >= 0.55:
            return ("rejected", "explicit_contradictory", "Both independent probes clearly observe distinct separation.")
        return ("uncertain", "uncertain_interpretation", f"Mixed separation probes (ref={ref_p.feature_state}, clay={clay_p.feature_state}).")

    if cat in ("lost_surface_detail", "surface_definition", "anatomical_deficiency"):
        if ref_p.feature_state == "sharp" and clay_p.feature_state in ("smoothed", "absent", "fused"):
            return ("confirmed", "explicit_supporting", f"Independent probes confirm sharp relief in ref vs {clay_p.feature_state} in clay.")
        if ref_p.feature_state == clay_p.feature_state == "sharp" and min(ref_p.confidence, clay_p.confidence) >= 0.55:
            return ("rejected", "explicit_contradictory", "Both independent probes clearly observe sharp relief.")
        return ("uncertain", "uncertain_interpretation", f"Mixed relief probes (ref={ref_p.feature_state}, clay={clay_p.feature_state}).")

    if cat == "count_mismatch":
        if (
            ref_p.visible_count is not None
            and clay_p.visible_count is not None
            and ref_p.visible_count >= 1
            and clay_p.visible_count >= 1
        ):
            if ref_p.visible_count != clay_p.visible_count:
                return ("confirmed", "explicit_supporting", f"Independent probes confirm count mismatch: ref={ref_p.visible_count}, clay={clay_p.visible_count}.")
            return ("rejected", "explicit_contradictory", f"Independent probes report matching count ({ref_p.visible_count}).")
        return ("uncertain", "insufficient_evidence", "Count could not be verified on both close-ups.")

    # Shape / general discrepancy
    if ref_p.shape_summary and clay_p.shape_summary:
        rt = _canonical_alias_tokens(ref_p.shape_summary)
        ct = _canonical_alias_tokens(clay_p.shape_summary)
        if rt and ct and len(rt & ct) == 0:
            return ("confirmed", "explicit_supporting", f"Independent shape probes differ: ref='{ref_p.shape_summary}' vs clay='{clay_p.shape_summary}'.")
        if rt and ct and len(rt & ct) / max(1, len(rt | ct)) >= 0.7:
            return ("rejected", "explicit_contradictory", f"Independent shape probes substantially agree: '{ref_p.shape_summary}'.")
    return ("probable", "uncertain_interpretation", f"General probe completed (ref={ref_p.feature_state}, clay={clay_p.feature_state}).")


def _run_targeted_probe(
    *,
    backend: VisionBackendAdapter,
    cache: ObservationCache,
    model_id: str,
    image_path: Path,
    category: AssetCategory,
    image_role: Literal["regional_ref_crop", "regional_clay_crop"],
    view_name: str,
    sf: SuspectedFinding,
    cancel_event: threading.Event | None = None,
) -> tuple[TargetedProbeResponse | None, int, int, int]:
    img_hash = _sha256_file(image_path)
    key = cache.make_key(
        image_sha256=img_hash,
        model_id=model_id,
        prompt_version=VERIFY_PROMPT_VERSION,
        category=category.value,
        image_role=image_role,
        view_name=view_name,
        region_context=f"probe:{sf.category}:{sf.region_label}",
        config={"max_tokens": 256, "temperature": 0.0},
    )
    cached = cache.get_probe(key)
    if cached is not None:
        return cached, 0, 0, 0
    prompt = _build_neutral_probe_prompt(category, sf, image_role)
    schema = TargetedProbeResponse.model_json_schema()
    retries = 0
    for attempt in range(2):
        if cancel_event and cancel_event.is_set():
            raise VisionCancelledError("Stage 3 verification cancelled.")
        try:
            raw = backend.analyze_images(
                [(f"{image_role} probe ({view_name})", image_path)],
                _PROBE_SYSTEM,
                prompt if attempt == 0 else prompt + "\nOutput ONLY valid JSON.",
                json_schema=schema,
                max_tokens=256,
                temperature=0.0,
                cancel_event=cancel_event,
            )
            pr = TargetedProbeResponse.model_validate(_extract_json_dict(raw))
            cache.put_probe(key, pr)
            u = getattr(backend, "last_usage", None) or {}
            return pr, retries, int(u.get("prompt_tokens", 0) or 0), int(u.get("completion_tokens", 0) or 0)
        except (VisionOOMError, VisionCancelledError):
            raise
        except Exception as exc:
            retries = attempt + 1
            logger.warning("Stage 3 probe parse error (%s/%s): %s", view_name, image_role, exc)
    return None, retries, 0, 0


def _crop_to_full_bbox(crop_box: list[float], local_bbox: list[float]) -> list[float]:
    cx0, cy0, cx1, cy1 = crop_box
    cw = max(cx1 - cx0, 1e-4)
    ch = max(cy1 - cy0, 1e-4)
    return [
        round(max(0.0, min(1.0, cx0 + local_bbox[0] * cw)), 4),
        round(max(0.0, min(1.0, cy0 + local_bbox[1] * ch)), 4),
        round(max(0.0, min(1.0, cx0 + local_bbox[2] * cw)), 4),
        round(max(0.0, min(1.0, cy0 + local_bbox[3] * ch)), 4),
    ]


def _canonical_dedup_key(f: InspectionFinding) -> tuple[str, str]:
    cat_norm = f.category.lower()
    if cat_norm in ("extra_or_duplicated_component", "asymmetry_duplication", "unintentional_symmetry"):
        cat_norm = "asymmetry_duplication"
    elif cat_norm in ("missing_component", "missing_feature", "lost_intentional_asymmetry"):
        cat_norm = "missing_feature"
    elif cat_norm in ("fused_geometry", "hands_fingers"):
        cat_norm = "fused_geometry"
    elif cat_norm in ("lost_surface_detail", "surface_definition", "detail_loss"):
        cat_norm = "surface_definition"
    reg_toks = tuple(sorted(_canonical_alias_tokens(f.region_label))[:3]) or (f.region_label.lower().strip(),)
    return (cat_norm, "_".join(reg_toks))


def _deduplicate_findings(findings: list[InspectionFinding]) -> list[InspectionFinding]:
    rank = {"confirmed": 4, "probable": 3, "uncertain": 2, "unverified": 1, "rejected": 0}
    sev_rank = {"critical": 4, "high": 3, "medium": 2, "low": 1, "informational": 0}
    grouped: dict[tuple[str, str], InspectionFinding] = {}
    for f in findings:
        k = _canonical_dedup_key(f)
        existing = grouped.get(k)
        if existing is None:
            grouped[k] = f
            continue
        f_score = (rank.get(f.verification_status, 0), sev_rank.get(f.severity.value, 0), len(f.affected_face_indices), f.bbox_2d_norm is not None, f.confidence)
        e_score = (rank.get(existing.verification_status, 0), sev_rank.get(existing.severity.value, 0), len(existing.affected_face_indices), existing.bbox_2d_norm is not None, existing.confidence)
        winner, loser = (f, existing) if f_score > e_score else (existing, f)
        winner.supporting_evidence = list(dict.fromkeys(winner.supporting_evidence + loser.supporting_evidence))[:8]
        winner.evidence_provenance = list(dict.fromkeys(winner.evidence_provenance + loser.evidence_provenance))[:10]
        grouped[k] = winner
    return list(grouped.values())


# ---------------------------------------------------------------------------
# Main 3-Stage Entry Point
# ---------------------------------------------------------------------------

def run_observe_then_compare(
    *,
    backend: VisionBackendAdapter,
    entry: LocalModelEntry,
    models_dir: Path,
    category: AssetCategory,
    reference_paths: dict[str, Path],
    render_result: InspectionRenderResult,
    mesh_path: Path | None = None,
    geometry_summary: GeometryInspectionResult | None = None,
    comparison: ReferenceComparisonSummary | None = None,
    blender_executable: str = "",
    cache_dir: Path | None = None,
    gpu_manager: GpuResourceManager | None = None,
    enable_closeup_renders: bool = False,
    custom_crop_specs: list[RegionalCropSpec] | None = None,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> ObserveCompareOutcome:
    """Execute Observe-Then-Compare v4 (domain-neutral + reference inventory + compact Stage 1)."""
    if render_result is None:
        raise ValueError("Standardized Blender renders are required before Observe-Then-Compare inspection.")

    if gpu_manager is not None:
        ok, msg, _unloaded = gpu_manager.ensure_capacity_for(
            "vision",
            required_vram_mb=entry.estimated_vram_gb * 1024.0,
            prefer_sequential=True,
        )
        if not ok:
            raise VisionOOMError(msg)

    load_s = 0.0
    try:
        if not backend.is_model_loaded(entry.model_id):
            if progress_cb:
                progress_cb(f"Loading local vision model ({entry.model_id})…")
            load_res = backend.load_model(entry, models_dir)
            load_s = float(load_res.get("load_seconds", 0.0))
        if gpu_manager is not None:
            vs = gpu_manager.query_vram()
            gpu_manager.mark_loaded(
                "vision",
                entry.model_id,
                backend_id=backend.backend_id,
                estimated_vram_mb=entry.estimated_vram_gb * 1024.0,
                measured_vram_mb=vs.used_mb if vs.available else 0.0,
            )
    except VisionOOMError:
        if gpu_manager is not None:
            gpu_manager.handle_oom("vision")
        raise

    obs_cache = ObservationCache(cache_dir)
    total_prompt_tok = 0
    total_comp_tok = 0
    total_retries = 0
    any_gfb = False

    # Preload mesh once for all depth-aware 3D projections (avoids reloading 1M+ tri GLBs repeatedly)
    preloaded_mesh = None
    if mesh_path is not None and mesh_path.exists():
        try:
            vg, fc, _oc, _mats = load_combined_raw_mesh(Path(mesh_path))
            preloaded_mesh = (vg, fc)
        except Exception as exc:
            logger.warning("Could not preload mesh for 3D projection (%s).", exc)

    render_views_used = [v for v in ("front", "back", "left", "right") if render_result.get_pass(v, "clay") is not None]
    if not render_views_used:
        render_views_used = list(render_result.views)

    # ---------------- STAGE 1 ----------------
    t1_0 = time.monotonic()
    observations: list[StoredObservation] = []
    obs_tasks: list[tuple[str, str, Literal["reference", "clay", "regional_ref_crop", "regional_clay_crop"], Path, list[float] | None]] = []
    for v in render_views_used:
        rp = reference_paths.get(v)
        cp = render_result.get_pass(v, "clay")
        if rp and rp.exists():
            obs_tasks.append((v, "full_view", "reference", rp, None))
        if cp and cp.exists():
            obs_tasks.append((v, "full_view", "clay", cp, None))

    crops_dir = (cache_dir / "regional_crops") if cache_dir else (render_result.output_dir / "_regional_crops")
    crop_specs: list[RegionalCropSpec] = (
        list(custom_crop_specs)
        if custom_crop_specs is not None
        else propose_regional_inspection_crops(
            category=category,
            reference_paths=reference_paths,
            render_result=render_result,
            output_dir=crops_dir,
            comparison=comparison,
        )
    )
    for cs in crop_specs:
        if cs.ref_crop_path and cs.ref_crop_path.exists():
            obs_tasks.append((cs.view_name, cs.region_label, "regional_ref_crop", cs.ref_crop_path, cs.crop_bbox_norm_render))
        if cs.clay_crop_path.exists():
            obs_tasks.append((cs.view_name, cs.region_label, "regional_clay_crop", cs.clay_crop_path, cs.crop_bbox_norm_render))

    for idx, (vname, reg_ctx, role, img_p, crop_box) in enumerate(obs_tasks, start=1):
        if cancel_event and cancel_event.is_set():
            raise VisionCancelledError("Observe-Then-Compare cancelled during Stage 1.")
        if progress_cb:
            progress_cb(f"Stage 1/3 Observing ({idx}/{len(obs_tasks)}): {vname} {role} [{reg_ctx}]…")
        st_obs, r_used, gfb = observe_single_image(
            backend=backend,
            cache=obs_cache,
            model_id=entry.model_id,
            image_path=img_p,
            category=category,
            image_role=role,
            view_name=vname,
            region_context=reg_ctx,
            crop_bbox_norm_render=crop_box,
            max_retries=1,
            cancel_event=cancel_event,
        )
        observations.append(st_obs)
        total_prompt_tok += st_obs.prompt_tokens
        total_comp_tok += st_obs.completion_tokens
        total_retries += r_used
        any_gfb = any_gfb or gfb

    stage1_s = round(time.monotonic() - t1_0, 3)

    # ---------------- STAGE 2 ----------------
    t2_0 = time.monotonic()
    if progress_cb:
        progress_cb("Stage 2/3 Running mandatory deterministic diff & semantic enrichment…")

    # Derive asset-specific component inventory strictly AFTER independent Stage 1 observations complete
    ref_inventory = build_reference_component_inventory(observations)
    det_diffs = deterministic_compare_observations(observations, geometry=geometry_summary)
    sem_res, suspected, raw_stage2, s2_retries, _s2_inf, s2_pt, s2_ct, s2_gfb = semantic_compare_observations(
        backend=backend,
        category=category,
        observations=observations,
        deterministic_diffs=det_diffs,
        valid_views=render_views_used,
        geometry=geometry_summary,
        comparison=comparison,
        max_retries=2,
        cancel_event=cancel_event,
    )
    total_prompt_tok += s2_pt
    total_comp_tok += s2_ct
    total_retries += s2_retries
    any_gfb = any_gfb or s2_gfb
    stage2_s = round(time.monotonic() - t2_0, 3)

    # ---------------- STAGE 3 ----------------
    t3_0 = time.monotonic()
    verified_findings: list[InspectionFinding] = []
    ver_records: list[VerificationRecord] = []
    ver_counts: dict[str, int] = {}
    mesh_ver = geometry_summary.mesh_sha256[:12] if geometry_summary else ""
    verify_dir = (cache_dir / "verify_crops") if cache_dir else (render_result.output_dir / "_verify_crops")

    def _find_crop_box_for(vname: str, region_ctx: str) -> list[float] | None:
        if region_ctx == "full_view":
            return None
        for cs in crop_specs:
            if cs.view_name == vname and (cs.region_label.lower() == region_ctx.lower() or region_ctx.lower() in cs.region_label.lower()):
                return cs.crop_bbox_norm_render
        return None

    for s_idx, sf in enumerate(suspected, start=1):
        if cancel_event and cancel_event.is_set():
            raise VisionCancelledError("Observe-Then-Compare cancelled during Stage 3.")
        vname = sf.view_name
        is_single_view = vname in render_views_used
        base_crop_box = sf.crop_bbox_norm_render or (_find_crop_box_for(vname, sf.region_context) if is_single_view else None)
        local_bbox = _normalize_bbox(sf.bbox_2d_norm) if is_single_view else None
        full_bbox: list[float] | None = (
            _crop_to_full_bbox(base_crop_box, local_bbox) if (local_bbox is not None and base_crop_box is not None) else local_bbox
        )
        # If no bbox arrived from Stage 1/2 but finding came from a regional crop, inherit the crop bbox honestly
        if is_single_view and full_bbox is None and base_crop_box is not None:
            full_bbox = list(base_crop_box)

        provenance = list(dict.fromkeys(["stage1_canonical_observation"] + list(sf.evidence_sources or ["stage2b_semantic"])))
        clay_v_path = ""
        ref_v_path = ""
        ver_status: VerificationStatus = "probable"
        ev_class: EvidenceClass = "omitted_observation"
        ver_rationale = "Low-severity finding retained without extra probe."
        ver_method = "deterministic_cross_check"
        ref_state = ""
        clay_state = ""

        # Run neutral targeted probes independently on ref and clay crops
        if is_single_view:
            if progress_cb:
                progress_cb(f"Stage 3/3 Verifying ({s_idx}/{len(suspected)}): {sf.region_label} ({vname})…")
            clay_src = render_result.get_pass(vname, "clay")
            ref_src = reference_paths.get(vname)
            pad_box = (
                [
                    max(0.0, full_bbox[0] - 0.10),
                    max(0.0, full_bbox[1] - 0.10),
                    min(1.0, full_bbox[2] + 0.10),
                    min(1.0, full_bbox[3] + 0.10),
                ]
                if full_bbox is not None
                else [0.0, 0.0, 1.0, 1.0]
            )
            v_clay_img: Path | None = None
            v_ref_img: Path | None = None
            if clay_src is not None and clay_src.exists():
                v_clay_img = _save_crop(clay_src, pad_box, verify_dir / f"v{s_idx}_{vname}_clay.png")
                clay_v_path = str(v_clay_img)
            if ref_src is not None and ref_src.exists():
                v_ref_img = _save_crop(ref_src, pad_box, verify_dir / f"v{s_idx}_{vname}_ref.png")
                ref_v_path = str(v_ref_img)

            ver_method = "targeted_neutral_probe"
            provenance.append("stage3_targeted_neutral_probe")

            r_pr, r_ret, r_pt, r_ct = (
                _run_targeted_probe(
                    backend=backend,
                    cache=obs_cache,
                    model_id=entry.model_id,
                    image_path=v_ref_img,
                    category=category,
                    image_role="regional_ref_crop",
                    view_name=vname,
                    sf=sf,
                    cancel_event=cancel_event,
                )
                if v_ref_img is not None
                else (None, 0, 0, 0)
            )
            c_pr, c_ret, c_pt, c_ct = (
                _run_targeted_probe(
                    backend=backend,
                    cache=obs_cache,
                    model_id=entry.model_id,
                    image_path=v_clay_img,
                    category=category,
                    image_role="regional_clay_crop",
                    view_name=vname,
                    sf=sf,
                    cancel_event=cancel_event,
                )
                if v_clay_img is not None
                else (None, 0, 0, 0)
            )
            total_retries += r_ret + c_ret
            total_prompt_tok += r_pt + c_pt
            total_comp_tok += r_ct + c_ct
            ref_state = r_pr.feature_state if r_pr else ""
            clay_state = c_pr.feature_state if c_pr else ""

            # Refine bbox using probe bbox mapped back from pad_box -> full view if previously missing
            if full_bbox is None and (c_pr and c_pr.bbox_2d_norm or r_pr and r_pr.bbox_2d_norm):
                p_bb = _normalize_bbox((c_pr.bbox_2d_norm if (c_pr and c_pr.bbox_2d_norm) else (r_pr.bbox_2d_norm if r_pr else None)))
                if p_bb is not None:
                    full_bbox = _crop_to_full_bbox(pad_box, p_bb)

            ver_status, ev_class, ver_rationale = _classify_probe_pair(sf, r_pr, c_pr)

        ver_counts[ver_status] = ver_counts.get(ver_status, 0) + 1
        ver_records.append(
            VerificationRecord(
                finding_region=sf.region_label,
                finding_category=sf.category,
                view_name=vname,
                initial_severity=sf.severity,
                initial_description=sf.description,
                verdict=ver_status,
                evidence_class=ev_class,
                rationale=ver_rationale,
                verification_method=ver_method,
                ref_probe_state=ref_state,
                clay_probe_state=clay_state,
                clay_crop_path=clay_v_path,
                ref_crop_path=ref_v_path,
                promoted_to_report=(ver_status != "rejected"),
                evidence_provenance=provenance,
            )
        )
        if ver_status == "rejected":
            continue

        # Depth-aware 2D→3D projection with honest missing-geometry handling
        fidx: list[int] = []
        vidx: list[int] = []
        g_bounds = None
        if is_single_view and full_bbox is not None and preloaded_mesh is not None and mesh_path is not None:
            dp = render_result.get_pass(vname, "depth")
            fidx, vidx, g_bounds, _bb, _pc = project_bbox_to_3d_surface(
                mesh_path,
                render_result.cameras_json_path,
                vname,
                full_bbox,
                depth_png_path=dp,
                preloaded_mesh=preloaded_mesh,
            )
            if fidx:
                provenance.append(f"localization:depth_projected_faces={len(fidx)}")
            elif sf.expected_surface_missing or sf.category.lower() in ("missing_component", "missing_feature", "lost_intentional_asymmetry"):
                provenance.append("localization:no_generated_surface_at_expected_bbox")
            else:
                provenance.append("localization:2d_bbox_retained_no_depth_hit")

        ren_p = render_result.get_pass(vname, "clay") if is_single_view else None
        ref_p = reference_paths.get(vname) if is_single_view else None
        tool = sf.suggested_blender_tool if sf.suggested_blender_tool in _ALLOWED_SUGGESTED_TOOLS else ""
        verified_findings.append(
            InspectionFinding(
                category=sf.category,
                region_label=sf.region_label,
                description=sf.description,
                severity=FindingSeverity(sf.severity),
                confidence=round(float(sf.confidence), 3),
                source_type=FindingSourceType.AI_VISUAL_INFERENCE,
                detection_method=f"observe_compare_v3:{entry.model_id}",
                confirmed_defect=(ver_status == "confirmed"),
                insufficient_evidence=(ver_status == "uncertain" or sf.insufficient_evidence),
                supporting_evidence=list(sf.supporting_evidence) + [f"Stage 3 [{ver_status}/{ev_class}]: {ver_rationale}"],
                relevant_reference_image=ref_v_path or (str(ref_p) if ref_p else ""),
                relevant_rendered_view=clay_v_path or (str(ren_p) if ren_p else ""),
                view_name=vname,
                bbox_2d_norm=full_bbox,
                affected_face_indices=fidx[:500],
                affected_vertex_indices=vidx[:500],
                focus_bounds_gltf=g_bounds,
                recommended_correction=sf.recommended_correction,
                suggested_blender_tool=tool,
                verification_status=ver_status,
                evidence_provenance=provenance,
            )
        )

    final_findings = _deduplicate_findings(verified_findings)

    regions: list[AssetRegion] = []
    for rr in sem_res.regions_of_interest:
        if rr.view_name not in render_views_used:
            continue
        bbox = _normalize_bbox(rr.bbox_2d_norm)
        if bbox is None:
            continue
        fidx, vidx, g_bounds, b_bounds, conf = [], [], None, None, 0.6
        if preloaded_mesh is not None and mesh_path is not None:
            dp = render_result.get_pass(rr.view_name, "depth")
            fidx, vidx, g_bounds, b_bounds, conf = project_bbox_to_3d_surface(
                mesh_path,
                render_result.cameras_json_path,
                rr.view_name,
                bbox,
                depth_png_path=dp,
                preloaded_mesh=preloaded_mesh,
            )
        regions.append(
            AssetRegion(
                label=rr.label,
                detection_method="observe_compare_region",
                source_views=[rr.view_name],
                bboxes_2d={rr.view_name: bbox},
                associated_face_indices=fidx[:2000],
                associated_vertex_indices=vidx[:2000],
                bounds_3d_gltf=g_bounds,
                bounds_3d_blender=b_bounds,
                localization_confidence=conf,
                mesh_version_id=mesh_ver,
                suitable_for_regional_reconstruction=rr.suitable_for_regional_reconstruction,
                reconstruction_rationale=rr.rationale,
            )
        )

    stage3_s = round(time.monotonic() - t3_0, 3)
    del preloaded_mesh
    gc.collect()

    peak_vram = None
    if gpu_manager is not None:
        vs = gpu_manager.query_vram()
        if vs.available:
            peak_vram = vs.used_mb
    mem_fn = getattr(backend, "process_memory_mb", None)
    peak_ram = mem_fn() if callable(mem_fn) else None

    # Zero-difference summary & completeness synthesis (never leave summary blank when Stage 1 succeeded)
    out_summary = (sem_res.summary or "").strip()
    out_completeness = sem_res.facial_or_primary_completeness
    if not det_diffs and not final_findings:
        clay_levels = [st.observation.detail_definition_level for st in observations if "clay" in st.image_role]
        lvl_map = {"high": "well_defined", "moderate": "partial", "low": "poor"}
        if clay_levels:
            from collections import Counter as _Counter
            top_lvl, _ = _Counter(clay_levels).most_common(1)[0]
            out_completeness = lvl_map.get(top_lvl, "uncertain")
        iou_str = (
            f"{comparison.mean_silhouette_iou:.3f}"
            if (comparison is not None and comparison.mean_silhouette_iou is not None)
            else "N/A"
        )
        if not out_summary:
            out_summary = (
                f"No structural or visual discrepancies detected across {len(render_views_used)} canonical view(s) "
                f"(mean silhouette IoU={iou_str}; clay definition={out_completeness})."
            )
    elif not out_summary:
        out_summary = f"Detected {len(final_findings)} visual discrepancy finding(s) across {len(render_views_used)} view(s)."

    return ObserveCompareOutcome(
        model_id=entry.model_id,
        backend_id=backend.backend_id,
        summary=out_summary,
        completeness_label=out_completeness,
        findings=final_findings,
        regions=regions,
        observations=observations,
        deterministic_diffs=det_diffs,
        verification_records=ver_records,
        load_seconds=load_s,
        stage1_seconds=stage1_s,
        stage2_seconds=stage2_s,
        stage3_seconds=stage3_s,
        inference_seconds=round(stage1_s + stage2_s + stage3_s, 3),
        cache_hits=obs_cache.hits,
        cache_misses=obs_cache.misses,
        prompt_tokens=total_prompt_tok,
        completion_tokens=total_comp_tok,
        retries_used=total_retries,
        grammar_fallback_used=any_gfb,
        peak_vram_mb=peak_vram,
        peak_ram_mb=peak_ram,
        stage1_obs_count=len(observations),
        stage2a_diff_count=len(det_diffs),
        stage2b_suspected_count=len(suspected),
        stage3_verdict_counts=ver_counts,
        localized_bbox_count=sum(1 for f in final_findings if f.bbox_2d_norm is not None),
        localized_3d_count=sum(1 for f in final_findings if f.affected_face_indices),
        reference_inventory=ref_inventory,
        raw_stage2_response=raw_stage2,
    )
