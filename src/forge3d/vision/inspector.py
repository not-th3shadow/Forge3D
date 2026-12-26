"""Structured local VLM inspection engine with strict Pydantic validation & bounded retries."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, model_validator

from forge3d.core.models import AssetCategory
from forge3d.hardware.gpu_manager import GpuResourceManager
from forge3d.inspection.regional import RegionalCropSpec
from forge3d.inspection.regions import project_bbox_to_3d_surface
from forge3d.inspection.renderer import InspectionRenderResult
from forge3d.inspection.schemas import (
    AssetRegion,
    FindingSeverity,
    FindingSourceType,
    GeometryInspectionResult,
    InspectionFinding,
)
from forge3d.models.catalog import LocalModelEntry
from forge3d.vision.backends.base import (
    VisionBackendAdapter,
    VisionCancelledError,
    VisionMalformedOutputError,
    VisionOOMError,
)
from forge3d.vision.prompts import (
    SYSTEM_PROMPT,
    build_inspection_user_prompt,
    build_regional_inspection_user_prompt,
)

logger = logging.getLogger(__name__)

_ALLOWED_SUGGESTED_TOOLS = {
    "",
    "sculpt_draw",
    "sculpt_grab",
    "voxel_remesh",
    "bevel_object",
    "subdivide_object",
    "decimate_object",
    "recalculate_normals",
    "separate_components",
    "mirror_modifier",
    "boolean_operation",
}


_GENERIC_REGION_LABELS = {
    "global",
    "overall",
    "entire model",
    "entire asset",
    "whole asset",
    "whole model",
    "all",
    "none",
    "general",
}


class RawVisionFinding(BaseModel):
    category: str = Field(min_length=1, max_length=64)
    region_label: str = Field(min_length=1, max_length=120)
    view_name: str = Field(min_length=1, max_length=40)
    description: str = Field(min_length=3, max_length=1500)
    severity: Literal["critical", "high", "medium", "low", "informational"] = "medium"
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    insufficient_evidence: bool = False
    bbox_2d_norm: list[float] | None = None
    supporting_evidence: list[str] = Field(default_factory=list)
    recommended_correction: str = Field(default="", max_length=800)
    suggested_blender_tool: str = Field(default="", max_length=64)

    @model_validator(mode="after")
    def _validate_view_and_region(self) -> "RawVisionFinding":
        self.view_name = self.view_name.strip().lower()
        self.region_label = self.region_label.strip()
        if not self.view_name:
            raise ValueError("Finding 'view_name' must not be empty.")
        if self.bbox_2d_norm is not None and self.region_label.lower() in _GENERIC_REGION_LABELS:
            raise ValueError(
                f"Finding with bbox_2d_norm must specify a concrete anatomical/structural region_label, not '{self.region_label}'."
            )
        if self.bbox_2d_norm is not None and self.view_name == "multi_view":
            raise ValueError("Finding with bbox_2d_norm must name a single rendered view, not 'multi_view'.")
        return self


class RawVisionRegion(BaseModel):
    label: str = Field(min_length=1, max_length=120)
    view_name: str = Field(min_length=1, max_length=40)
    bbox_2d_norm: list[float] = Field(min_length=4, max_length=4)
    suitable_for_regional_reconstruction: bool = False
    rationale: str = ""

    @model_validator(mode="after")
    def _validate_view_and_label(self) -> "RawVisionRegion":
        self.view_name = self.view_name.strip().lower()
        self.label = self.label.strip()
        if not self.view_name:
            raise ValueError("Region 'view_name' must not be empty.")
        if self.label.lower() in _GENERIC_REGION_LABELS:
            raise ValueError(f"Region label must be specific, not '{self.label}'.")
        return self


class VisionInspectionResponse(BaseModel):
    summary: str = ""
    facial_or_primary_completeness: Literal[
        "well_defined", "partial", "poor", "not_applicable", "uncertain"
    ] = "uncertain"
    findings: list[RawVisionFinding] = Field(default_factory=list)
    regions_of_interest: list[RawVisionRegion] = Field(default_factory=list)


@dataclass
class VisionInspectionOutcome:
    model_id: str
    backend_id: str
    summary: str = ""
    completeness_label: str = "uncertain"
    findings: list[InspectionFinding] = field(default_factory=list)
    regions: list[AssetRegion] = field(default_factory=list)
    load_seconds: float = 0.0
    inference_seconds: float = 0.0
    peak_vram_mb: float | None = None
    peak_ram_mb: float | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    grammar_fallback_used: bool = False
    retries_used: int = 0
    raw_response: str = ""


def _build_constrained_schema(valid_views: list[str]) -> dict[str, Any]:
    """Return a JSON schema strictly constraining view_name enums to the actual rendered views."""
    schema = VisionInspectionResponse.model_json_schema()
    defs = schema.get("$defs") or {}
    finding_props = defs.get("RawVisionFinding", {}).get("properties", {})
    if "view_name" in finding_props:
        finding_props["view_name"] = {"type": "string", "enum": list(valid_views) + ["multi_view"]}
    region_props = defs.get("RawVisionRegion", {}).get("properties", {})
    if "view_name" in region_props:
        region_props["view_name"] = {"type": "string", "enum": list(valid_views)}
    return schema


def parse_vision_json_response(
    raw_text: str,
    valid_views: list[str] | None = None,
) -> VisionInspectionResponse:
    """Strictly parse and Pydantic-validate VLM output; reject malformed responses cleanly."""
    cleaned = raw_text.strip()
    if not cleaned:
        raise VisionMalformedOutputError("Vision model returned an empty response.")

    # Strip any accidental reasoning/thinking blocks before JSON extraction
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", cleaned, flags=re.IGNORECASE).strip()
    if not cleaned:
        raise VisionMalformedOutputError("Vision model returned only reasoning text without JSON output.")

    # Strip optional markdown code fences (```json ... ```)
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()

    # Extract outermost JSON object if extra prose surrounded it
    if not cleaned.startswith("{"):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start >= 0 and end > start:
            cleaned = cleaned[start : end + 1]

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise VisionMalformedOutputError(f"Invalid JSON from vision model: {exc}") from exc

    if not isinstance(data, dict):
        raise VisionMalformedOutputError("Vision model response must be a JSON object.")

    try:
        parsed = VisionInspectionResponse.model_validate(data)
    except ValidationError as exc:
        raise VisionMalformedOutputError(f"Vision model JSON failed schema validation: {exc}") from exc

    if valid_views is not None:
        allowed = {v.lower() for v in valid_views}
        for idx, rf in enumerate(parsed.findings):
            if rf.bbox_2d_norm is not None and rf.view_name not in allowed:
                raise VisionMalformedOutputError(
                    f"Finding #{idx + 1} ('{rf.region_label}') has invalid view_name '{rf.view_name}' for bbox; "
                    f"expected one of {sorted(allowed)}."
                )
            if rf.view_name not in allowed and rf.view_name != "multi_view":
                raise VisionMalformedOutputError(
                    f"Finding #{idx + 1} ('{rf.region_label}') has invalid view_name '{rf.view_name}'; "
                    f"expected one of {sorted(allowed)} or 'multi_view'."
                )
        for idx, rr in enumerate(parsed.regions_of_interest):
            if rr.view_name not in allowed:
                raise VisionMalformedOutputError(
                    f"Region #{idx + 1} ('{rr.label}') has invalid view_name '{rr.view_name}'; "
                    f"expected one of {sorted(allowed)}."
                )

    return parsed


def _normalize_bbox(bbox: list[float] | None) -> list[float] | None:
    if bbox is None or len(bbox) != 4:
        return None
    vals = [max(0.0, min(1.0, float(x))) for x in bbox]
    # Handle [x1, y1, x0, y0] ordering gracefully
    x0, y0, x1, y1 = vals
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    if (x1 - x0) < 0.02 or (y1 - y0) < 0.02:
        return None
    return [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)]


class VisionInspector:
    """Orchestrates safe, validated, retry-bounded local VLM visual inspection."""

    def __init__(self, backend: VisionBackendAdapter, max_retries: int = 2) -> None:
        self.backend = backend
        self.max_retries = max(0, int(max_retries))

    def request_cancel(self) -> None:
        self.backend.request_cancel()

    def inspect_asset(
        self,
        *,
        entry: LocalModelEntry,
        models_dir: Path,
        category: AssetCategory,
        reference_paths: dict[str, Path],
        render_result: InspectionRenderResult | None,
        mesh_path: Path | None = None,
        geometry_summary: GeometryInspectionResult | None = None,
        gpu_manager: GpuResourceManager | None = None,
        cancel_event: threading.Event | None = None,
        extra_images: list[tuple[str, Path]] | None = None,
    ) -> VisionInspectionOutcome:
        if render_result is None:
            raise ValueError("Standardized Blender renders are required before running AI vision inspection.")

        # Assemble labeled images: references first, then standardized clay renders (neutral, NO filenames leaked!)
        labeled_images: list[tuple[str, Path]] = []
        for view_key in ("front", "back", "left", "right", "three_quarter_front", "detail"):
            p = reference_paths.get(view_key)
            if p and p.exists():
                side_note = (
                    " (subject anatomical LEFT, +X)" if view_key == "left"
                    else (" (subject anatomical RIGHT, -X)" if view_key == "right" else "")
                )
                labeled_images.append((f"Reference image - {view_key.upper()}{side_note}", p))

        render_views_used: list[str] = []
        for view_key in ("front", "back", "left", "right", "front_left_3q", "front_right_3q"):
            cp = render_result.get_pass(view_key, "clay")
            if cp and cp.exists():
                side_note = (
                    " (subject anatomical LEFT, +X)" if view_key == "left"
                    else (" (subject anatomical RIGHT, -X)" if view_key == "right" else "")
                )
                labeled_images.append((f"3D clay render - {view_key.upper()}{side_note}", cp))
                render_views_used.append(view_key)

        if extra_images:
            labeled_images.extend(extra_images)

        if not labeled_images:
            raise ValueError("No reference or rendered images available for vision inspection.")

        # Coordinate GPU VRAM residency sequentially before loading VLM
        if gpu_manager is not None:
            ok, msg, _unloaded = gpu_manager.ensure_capacity_for(
                "vision",
                required_vram_mb=entry.estimated_vram_gb * 1024.0,
                prefer_sequential=True,
            )
            if not ok:
                raise VisionOOMError(msg)

        try:
            load_res = self.backend.load_model(entry, models_dir)
            load_s = float(load_res.get("load_seconds", 0.0))
            if gpu_manager is not None:
                v_snap = gpu_manager.query_vram()
                gpu_manager.mark_loaded(
                    "vision",
                    entry.model_id,
                    backend_id=self.backend.backend_id,
                    estimated_vram_mb=entry.estimated_vram_gb * 1024.0,
                    measured_vram_mb=v_snap.used_mb if v_snap.available else 0.0,
                )
        except VisionOOMError:
            if gpu_manager is not None:
                gpu_manager.handle_oom("vision")
            raise

        image_labels = [lbl for lbl, _p in labeled_images]
        user_prompt = build_inspection_user_prompt(category, image_labels, render_views_used)
        schema = _build_constrained_schema(render_views_used)

        last_err: Exception | None = None
        raw_text = ""
        parsed: VisionInspectionResponse | None = None
        retries = 0
        t_inf0 = time.monotonic()

        for attempt in range(self.max_retries + 1):
            if cancel_event and cancel_event.is_set():
                raise VisionCancelledError("Vision inspection cancelled.")
            prompt_try = user_prompt
            if attempt > 0:
                retries = attempt
                prompt_try += (
                    f"\n\nIMPORTANT: Your previous response failed strict validation ({last_err}). "
                    f"Return ONLY raw JSON where every finding/region includes an explicit view_name from {render_views_used} "
                    "and a specific region_label (never 'Global' when providing bbox_2d_norm)."
                )
            try:
                raw_text = self.backend.analyze_images(
                    labeled_images,
                    SYSTEM_PROMPT,
                    prompt_try,
                    json_schema=schema,
                    max_tokens=2048,
                    temperature=0.1 if attempt == 0 else 0.0,
                    cancel_event=cancel_event,
                )
                parsed = parse_vision_json_response(raw_text, valid_views=render_views_used)
                break
            except VisionOOMError:
                if gpu_manager is not None:
                    gpu_manager.handle_oom("vision")
                raise
            except VisionCancelledError:
                raise
            except VisionMalformedOutputError as exc:
                last_err = exc
                logger.warning("VLM malformed output (attempt %d/%d): %s", attempt + 1, self.max_retries + 1, exc)

        infer_s = round(time.monotonic() - t_inf0, 3)
        if parsed is None:
            raise VisionMalformedOutputError(
                f"Vision model failed to produce valid structured output after {self.max_retries + 1} attempts: {last_err}"
            )

        peak_vram: float | None = None
        if gpu_manager is not None:
            vs = gpu_manager.query_vram()
            if vs.available:
                peak_vram = vs.used_mb

        peak_ram: float | None = None
        mem_fn = getattr(self.backend, "process_memory_mb", None)
        if callable(mem_fn):
            peak_ram = mem_fn()

        usage = getattr(self.backend, "last_usage", None) or {}
        prompt_toks = int(usage.get("prompt_tokens", 0) or 0)
        comp_toks = int(usage.get("completion_tokens", 0) or 0)
        grammar_fb = bool(usage.get("grammar_fallback_used", False))

        # Convert validated raw findings -> InspectionFinding + depth-aware 3D localization
        mesh_ver = geometry_summary.mesh_sha256[:12] if geometry_summary else ""
        findings: list[InspectionFinding] = []
        for rf in parsed.findings:
            # Never silently substitute 'front' when a finding refers to multi_view or an unrendered view
            vname = rf.view_name if rf.view_name in render_views_used else rf.view_name
            is_single_view = vname in render_views_used
            ren_p = render_result.get_pass(vname, "clay") if is_single_view else None
            ref_p = (reference_paths.get(vname) or reference_paths.get("front")) if is_single_view else None
            bbox = _normalize_bbox(rf.bbox_2d_norm) if is_single_view else None
            tool = rf.suggested_blender_tool if rf.suggested_blender_tool in _ALLOWED_SUGGESTED_TOOLS else ""

            fidx: list[int] = []
            vidx: list[int] = []
            g_bounds = None
            if is_single_view and bbox is not None and mesh_path is not None and mesh_path.exists():
                dp = render_result.get_pass(vname, "depth")
                fidx, vidx, g_bounds, _b_bounds, _pc = project_bbox_to_3d_surface(
                    mesh_path,
                    render_result.cameras_json_path,
                    vname,
                    bbox,
                    depth_png_path=dp,
                )

            findings.append(
                InspectionFinding(
                    category=rf.category,
                    region_label=rf.region_label,
                    description=rf.description,
                    severity=FindingSeverity(rf.severity),
                    confidence=rf.confidence,
                    source_type=FindingSourceType.AI_VISUAL_INFERENCE,
                    detection_method=f"vlm:{entry.model_id}",
                    confirmed_defect=False,
                    insufficient_evidence=rf.insufficient_evidence,
                    supporting_evidence=list(rf.supporting_evidence),
                    relevant_reference_image=str(ref_p) if ref_p else "",
                    relevant_rendered_view=str(ren_p) if ren_p else "",
                    view_name=vname,
                    bbox_2d_norm=bbox,
                    affected_face_indices=fidx[:500],
                    affected_vertex_indices=vidx[:500],
                    focus_bounds_gltf=g_bounds,
                    recommended_correction=rf.recommended_correction,
                    suggested_blender_tool=tool,
                )
            )

        regions: list[AssetRegion] = []
        for rr in parsed.regions_of_interest:
            if rr.view_name not in render_views_used:
                continue
            bbox = _normalize_bbox(rr.bbox_2d_norm)
            if bbox is None:
                continue
            vname = rr.view_name
            fidx = []
            vidx = []
            g_bounds = None
            b_bounds = None
            conf = 0.6
            if mesh_path is not None and mesh_path.exists():
                dp = render_result.get_pass(vname, "depth")
                fidx, vidx, g_bounds, b_bounds, conf = project_bbox_to_3d_surface(
                    mesh_path,
                    render_result.cameras_json_path,
                    vname,
                    bbox,
                    depth_png_path=dp,
                )
            regions.append(
                AssetRegion(
                    label=rr.label,
                    detection_method="vlm_bbox",
                    source_views=[vname],
                    bboxes_2d={vname: bbox},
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

        return VisionInspectionOutcome(
            model_id=entry.model_id,
            backend_id=self.backend.backend_id,
            summary=parsed.summary,
            completeness_label=parsed.facial_or_primary_completeness,
            findings=findings,
            regions=regions,
            load_seconds=load_s,
            inference_seconds=infer_s,
            peak_vram_mb=peak_vram,
            peak_ram_mb=peak_ram,
            prompt_tokens=prompt_toks,
            completion_tokens=comp_toks,
            grammar_fallback_used=grammar_fb,
            retries_used=retries,
            raw_response=raw_text,
        )

    def inspect_regional_crops(
        self,
        *,
        entry: LocalModelEntry,
        models_dir: Path,
        category: AssetCategory,
        crops: list[RegionalCropSpec],
        render_result: InspectionRenderResult,
        mesh_path: Path | None = None,
        geometry_summary: GeometryInspectionResult | None = None,
        cancel_event: threading.Event | None = None,
    ) -> VisionInspectionOutcome:
        """Run a focused blind regional close-up VLM inspection over paired ref/clay crop specs."""
        if not crops:
            raise ValueError("No regional crop specs supplied.")

        labeled_images: list[tuple[str, Path]] = []
        valid_views: list[str] = []
        view_to_crop_box: dict[str, list[float]] = {}
        region_descs: list[str] = []

        for c in crops:
            if c.view_name not in valid_views:
                valid_views.append(c.view_name)
                view_to_crop_box[c.view_name] = c.crop_bbox_norm_render
            side_note = (
                " (subject anatomical LEFT, +X)" if c.view_name == "left"
                else (" (subject anatomical RIGHT, -X)" if c.view_name == "right" else "")
            )
            if c.ref_crop_path and c.ref_crop_path.exists():
                labeled_images.append((f"Reference crop - {c.region_label} ({c.view_name.upper()}{side_note})", c.ref_crop_path))
            labeled_images.append((f"3D clay crop - {c.region_label} ({c.view_name.upper()}{side_note})", c.clay_crop_path))
            region_descs.append(f"{c.region_label} [view={c.view_name}]: {c.rationale}")

        if not self.backend.is_model_loaded(entry.model_id):
            load_res = self.backend.load_model(entry, models_dir)
            load_s = float(load_res.get("load_seconds", 0.0))
        else:
            load_s = 0.0

        image_labels = [lbl for lbl, _p in labeled_images]
        user_prompt = build_regional_inspection_user_prompt(category, image_labels, valid_views, region_descs)
        schema = _build_constrained_schema(valid_views)

        last_err: Exception | None = None
        raw_text = ""
        parsed: VisionInspectionResponse | None = None
        retries = 0
        t_inf0 = time.monotonic()

        for attempt in range(self.max_retries + 1):
            if cancel_event and cancel_event.is_set():
                raise VisionCancelledError("Regional vision inspection cancelled.")
            prompt_try = user_prompt
            if attempt > 0:
                retries = attempt
                prompt_try += (
                    f"\n\nIMPORTANT: Your previous response failed strict validation ({last_err}). "
                    f"Return ONLY raw JSON where every finding/region includes an explicit view_name from {valid_views} "
                    "and a specific region_label (never 'Global' when providing bbox_2d_norm)."
                )
            try:
                raw_text = self.backend.analyze_images(
                    labeled_images,
                    SYSTEM_PROMPT,
                    prompt_try,
                    json_schema=schema,
                    max_tokens=2048,
                    temperature=0.1 if attempt == 0 else 0.0,
                    cancel_event=cancel_event,
                )
                parsed = parse_vision_json_response(raw_text, valid_views=valid_views)
                break
            except VisionOOMError:
                raise
            except VisionCancelledError:
                raise
            except VisionMalformedOutputError as exc:
                last_err = exc
                logger.warning("Regional VLM malformed output (attempt %d/%d): %s", attempt + 1, self.max_retries + 1, exc)

        infer_s = round(time.monotonic() - t_inf0, 3)
        if parsed is None:
            raise VisionMalformedOutputError(
                f"Vision model failed regional structured output after {self.max_retries + 1} attempts: {last_err}"
            )

        peak_ram = None
        mem_fn = getattr(self.backend, "process_memory_mb", None)
        if callable(mem_fn):
            peak_ram = mem_fn()
        usage = getattr(self.backend, "last_usage", None) or {}

        def _map_crop_bbox_to_full(vname: str, local_bbox: list[float]) -> list[float]:
            cx0, cy0, cx1, cy1 = view_to_crop_box[vname]
            cw = cx1 - cx0
            ch = cy1 - cy0
            return [
                round(max(0.0, min(1.0, cx0 + local_bbox[0] * cw)), 4),
                round(max(0.0, min(1.0, cy0 + local_bbox[1] * ch)), 4),
                round(max(0.0, min(1.0, cx0 + local_bbox[2] * cw)), 4),
                round(max(0.0, min(1.0, cy0 + local_bbox[3] * ch)), 4),
            ]

        # Match finding region label to exact crop spec when multiple crops share a view
        def _find_crop_for(vname: str, label: str) -> RegionalCropSpec | None:
            low = label.lower()
            candidates = [c for c in crops if c.view_name == vname]
            for c in candidates:
                if c.region_label.lower() in low or low in c.region_label.lower():
                    return c
            return candidates[0] if len(candidates) == 1 else None

        mesh_ver = geometry_summary.mesh_sha256[:12] if geometry_summary else ""
        findings: list[InspectionFinding] = []
        for rf in parsed.findings:
            vname = rf.view_name
            is_single_view = vname in valid_views
            local_bbox = _normalize_bbox(rf.bbox_2d_norm) if is_single_view else None
            crop_match = _find_crop_for(vname, rf.region_label) if is_single_view else None
            full_bbox: list[float] | None = None
            if local_bbox is not None and crop_match is not None:
                cx0, cy0, cx1, cy1 = crop_match.crop_bbox_norm_render
                cw = cx1 - cx0
                ch = cy1 - cy0
                full_bbox = [
                    round(max(0.0, min(1.0, cx0 + local_bbox[0] * cw)), 4),
                    round(max(0.0, min(1.0, cy0 + local_bbox[1] * ch)), 4),
                    round(max(0.0, min(1.0, cx0 + local_bbox[2] * cw)), 4),
                    round(max(0.0, min(1.0, cy0 + local_bbox[3] * ch)), 4),
                ]
            elif local_bbox is not None and vname in view_to_crop_box:
                full_bbox = _map_crop_bbox_to_full(vname, local_bbox)

            fidx: list[int] = []
            vidx: list[int] = []
            g_bounds = None
            if is_single_view and full_bbox is not None and mesh_path is not None and mesh_path.exists():
                dp = render_result.get_pass(vname, "depth")
                fidx, vidx, g_bounds, _bb, _pc = project_bbox_to_3d_surface(
                    mesh_path,
                    render_result.cameras_json_path,
                    vname,
                    full_bbox,
                    depth_png_path=dp,
                )

            tool = rf.suggested_blender_tool if rf.suggested_blender_tool in _ALLOWED_SUGGESTED_TOOLS else ""
            findings.append(
                InspectionFinding(
                    category=rf.category,
                    region_label=rf.region_label,
                    description=rf.description,
                    severity=FindingSeverity(rf.severity),
                    confidence=rf.confidence,
                    source_type=FindingSourceType.AI_VISUAL_INFERENCE,
                    detection_method=f"vlm:{entry.model_id}:regional",
                    confirmed_defect=False,
                    insufficient_evidence=rf.insufficient_evidence,
                    supporting_evidence=list(rf.supporting_evidence),
                    relevant_reference_image=str(crop_match.ref_crop_path) if (crop_match and crop_match.ref_crop_path) else "",
                    relevant_rendered_view=str(crop_match.clay_crop_path) if crop_match else "",
                    view_name=vname,
                    bbox_2d_norm=full_bbox,
                    affected_face_indices=fidx[:500],
                    affected_vertex_indices=vidx[:500],
                    focus_bounds_gltf=g_bounds,
                    recommended_correction=rf.recommended_correction,
                    suggested_blender_tool=tool,
                )
            )

        regions: list[AssetRegion] = []
        for rr in parsed.regions_of_interest:
            if rr.view_name not in valid_views:
                continue
            local_bbox = _normalize_bbox(rr.bbox_2d_norm)
            if local_bbox is None:
                continue
            full_bbox = _map_crop_bbox_to_full(rr.view_name, local_bbox)
            fidx = []
            vidx = []
            g_bounds = None
            b_bounds = None
            conf = 0.6
            if mesh_path is not None and mesh_path.exists():
                dp = render_result.get_pass(rr.view_name, "depth")
                fidx, vidx, g_bounds, b_bounds, conf = project_bbox_to_3d_surface(
                    mesh_path,
                    render_result.cameras_json_path,
                    rr.view_name,
                    full_bbox,
                    depth_png_path=dp,
                )
            regions.append(
                AssetRegion(
                    label=rr.label,
                    detection_method="vlm_regional_bbox",
                    source_views=[rr.view_name],
                    bboxes_2d={rr.view_name: full_bbox},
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

        return VisionInspectionOutcome(
            model_id=entry.model_id,
            backend_id=self.backend.backend_id,
            summary=parsed.summary,
            completeness_label=parsed.facial_or_primary_completeness,
            findings=findings,
            regions=regions,
            load_seconds=load_s,
            inference_seconds=infer_s,
            peak_ram_mb=peak_ram,
            prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
            completion_tokens=int(usage.get("completion_tokens", 0) or 0),
            grammar_fallback_used=bool(usage.get("grammar_fallback_used", False)),
            retries_used=retries,
            raw_response=raw_text,
        )

    def inspect_asset_observe_compare(
        self,
        *,
        entry: LocalModelEntry,
        models_dir: Path,
        category: AssetCategory,
        reference_paths: dict[str, Path],
        render_result: InspectionRenderResult,
        mesh_path: Path | None = None,
        geometry_summary: GeometryInspectionResult | None = None,
        comparison: Any = None,
        blender_executable: str = "",
        cache_dir: Path | None = None,
        gpu_manager: GpuResourceManager | None = None,
        enable_closeup_renders: bool = False,
        custom_crop_specs: Any = None,
        cancel_event: threading.Event | None = None,
        progress_cb: Any = None,
    ):
        """Run the 3-stage Observe-Then-Compare inspection pipeline (single-image isolation)."""
        from forge3d.vision.observe_compare import run_observe_then_compare

        return run_observe_then_compare(
            backend=self.backend,
            entry=entry,
            models_dir=models_dir,
            category=category,
            reference_paths=reference_paths,
            render_result=render_result,
            mesh_path=mesh_path,
            geometry_summary=geometry_summary,
            comparison=comparison,
            blender_executable=blender_executable,
            cache_dir=cache_dir,
            gpu_manager=gpu_manager,
            enable_closeup_renders=enable_closeup_renders,
            custom_crop_specs=custom_crop_specs,
            cancel_event=cancel_event,
            progress_cb=progress_cb,
        )
