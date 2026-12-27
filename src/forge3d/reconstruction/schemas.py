"""Pydantic schemas for Phase 4.5 regional reconstruction runs."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from forge3d.core.models import new_id


class ReconstructionCandidate(BaseModel):
    """One localized region routed for independent high-res reconstruction."""

    candidate_id: str = Field(default_factory=lambda: new_id("rcand"))
    region_id: str
    label: str
    detection_method: str = ""
    rationale: str = ""
    bounds_3d_gltf: list[list[float]] | None = None  # [min_xyz, max_xyz] in GLTF (Y-up) coords
    crop_paths: dict[str, str] = Field(default_factory=dict)  # backend view key -> regional reference image
    closeup_render_paths: dict[str, str] = Field(default_factory=dict)

    @property
    def has_references(self) -> bool:
        return len(self.crop_paths) > 0

    @property
    def center_size_gltf(self) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
        if self.bounds_3d_gltf is None or len(self.bounds_3d_gltf) != 2:
            return None
        lo, hi = self.bounds_3d_gltf
        center = tuple((lo[i] + hi[i]) / 2.0 for i in range(3))
        size = tuple(abs(hi[i] - lo[i]) for i in range(3))
        return center, size


class ComponentReconstructionResult(BaseModel):
    """Outcome of reconstructing and stitching one regional component."""

    candidate_id: str
    region_id: str
    label: str
    status: Literal["stitched", "generated_unattached", "failed", "skipped", "rolled_back"] = "skipped"
    generated_glb_path: str = ""
    component_object_name: str = ""
    scale_applied: list[float] = Field(default_factory=list)
    offset_applied: list[float] = Field(default_factory=list)
    checkpoint_before: str = ""
    metrics_before: dict[str, Any] = Field(default_factory=dict)
    metrics_after: dict[str, Any] = Field(default_factory=dict)
    wall_seconds: float = 0.0
    notes: list[str] = Field(default_factory=list)


class RegionalReconstructionSummary(BaseModel):
    """Complete summary of one Phase 4.5 reconstruction run."""

    run_id: str = Field(default_factory=lambda: new_id("rrun"))
    project_name: str = ""
    mesh_path: str = ""
    original_sha256: str = ""
    stitched_mesh_path: str = ""  # exported union result (versioned per run; empty when nothing stitched/exported)
    status: str = "running"  # running, completed, partial, failed, cancelled
    total_components: int = 0
    stitched_components: int = 0
    unattached_components: int = 0
    failed_components: int = 0
    wall_seconds: float = 0.0
    candidates: list[ReconstructionCandidate] = Field(default_factory=list)
    results: list[ComponentReconstructionResult] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""

    def model_dump_safe(self) -> dict[str, Any]:
        from forge3d.core.models import utc_now_iso

        if not self.created_at:
            self.created_at = utc_now_iso()
        self.updated_at = utc_now_iso()
        return self.model_dump(mode="json")