"""RegionalReconstructionEngine — Phase 4.5 independent regional generation + component stitching.

Pipeline per reconstruction candidate (one :class:`AssetRegion` flagged by inspection):

1. **Crop** dedicated regional references from the canonical views (or artist-supplied regional refs);
2. **Generate** an isolated high-res component mesh with the local Hunyuan3D backend (multiview when
   ≥3 views cropped, single otherwise) — model loads once per run and unloads at the end;
3. **Align & Stitch**: compute a uniform-per-axis scale + offset mapping the component's GLTF bounds
   onto the region's 3D bounds (slightly oversized so the union fuses), checkpoint the scene, then
   ``stitch_component`` imports → renames to ``Forge3D_Component_<label>`` → applies the transform →
   boolean-unions into the primary mesh → cleans seam residuals;
4. **Rollback**: a failed stitch restores the pre-stitch checkpoint so each component is reversible.

The engine is a plain library class (no Qt): the UI wraps it in a worker, headless drivers call it
directly. Cancellation happens between candidates — never mid-generation.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any

from forge3d.blender.bridge import BlenderBridge
from forge3d.core.models import BlenderMode, CheckpointRecord, utc_now_iso
from forge3d.generation.backends.base import GenerationBackendAdapter
from forge3d.generation.schemas import (
    GenerationParams,
    PreparedReferenceBundle,
    PreparedViewImage,
)
from forge3d.inspection.agent_interface import identify_reconstruction_candidates
from forge3d.inspection.schemas import InspectionReport
from forge3d.models.catalog import LocalModelEntry
from forge3d.project.manager import ProjectManager
from forge3d.reconstruction.regional_refs import crop_regional_references
from forge3d.reconstruction.schemas import (
    ComponentReconstructionResult,
    ReconstructionCandidate,
    RegionalReconstructionSummary,
)

logger = logging.getLogger(__name__)


def compute_file_sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def compute_alignment(
    component_glb: Path,
    region_center: tuple[float, float, float],
    region_size: tuple[float, float, float],
    overlap_scale: float = 1.08,
) -> tuple[list[float], list[float]]:
    """Map a generated component onto its region: returns (scale_xyz, offset_xyz).

    ``final_pos = scale * R(v) + offset`` where ``R`` is the glTF Y-up → Blender Z-up rotation
    ``(x, y, z) → (x, -z, y)`` — generated GLBs are written by trimesh in the glTF convention while
    region bounds live in the Blender scene frame. Per-axis scale = (region_size × overlap_scale) /
    component extent along that Blender axis; offset lands the rotated component's center on the
    region center. Degenerate axes (zero-size component or region) fall back to scale 1.0.
    """
    import trimesh

    comp = trimesh.load(str(component_glb), process=False)
    lo, hi = comp.bounds
    # glTF Y-up → Blender Z-up: blender_x = x, blender_y = -z, blender_z = y
    bl_lo = [float(lo[0]), float(-hi[2]), float(lo[1])]
    bl_hi = [float(hi[0]), float(-lo[2]), float(hi[1])]
    comp_size = [bl_hi[i] - bl_lo[i] for i in range(3)]
    comp_center = [(bl_lo[i] + bl_hi[i]) / 2.0 for i in range(3)]

    scale: list[float] = []
    offset: list[float] = []
    for axis in range(3):
        if comp_size[axis] > 1e-9 and region_size[axis] > 1e-9:
            s = (region_size[axis] * overlap_scale) / comp_size[axis]
        else:
            s = 1.0
        scale.append(s)
        offset.append(region_center[axis] - s * comp_center[axis])
    return scale, offset


def plan_reconstruction_candidates(
    project: ProjectManager, report: InspectionReport
) -> list[ReconstructionCandidate]:
    """Route inspection-flagged regions through regional reference cropping (no engine instance needed)."""
    crop_dir = project.root_dir / "references" / "regional"
    candidates: list[ReconstructionCandidate] = []
    for region in identify_reconstruction_candidates(report):
        crops = crop_regional_references(project, region, crop_dir)
        candidates.append(
            ReconstructionCandidate(
                region_id=region.region_id,
                label=region.label,
                detection_method=region.detection_method,
                rationale=region.reconstruction_rationale or "",
                bounds_3d_gltf=region.bounds_3d_gltf,
                crop_paths=crops,
                closeup_render_paths=dict(region.closeup_render_paths),
            )
        )
    return candidates


class RegionalReconstructionEngine:
    """Generates and stitches independent regional components onto a primary asset."""

    def __init__(
        self,
        backend: GenerationBackendAdapter,
        model_entry: LocalModelEntry,
        models_dir: Path,
        project: ProjectManager,
        blender_executable: str = "",
        params: GenerationParams | None = None,
    ) -> None:
        self.backend = backend
        self.model_entry = model_entry
        self.models_dir = models_dir
        self.project = project
        self.blender_executable = blender_executable
        self.params = params or GenerationParams(model_id=model_entry.model_id)
        self._mesh_import_into: Any | None = None

    # --- planning -------------------------------------------------------------

    def plan_from_report(self, report: InspectionReport) -> list[ReconstructionCandidate]:
        """Route inspection-flagged regions through regional reference cropping."""
        return plan_reconstruction_candidates(self.project, report)

    # --- execution ----------------------------------------------------------------

    def run(
        self,
        mesh_path: Path,
        *,
        candidates: list[ReconstructionCandidate] | None = None,
        report: InspectionReport | None = None,
        cancel_event: threading.Event | None = None,
        max_components: int = 8,
        stitch: bool = True,
        overlap_scale: float = 1.08,
        seed: int = 42,
    ) -> RegionalReconstructionSummary:
        t0 = time.monotonic()
        if candidates is None:
            if report is None:
                raise ValueError("Provide either candidates or an InspectionReport to plan from.")
            candidates = self.plan_from_report(report)
        candidates = candidates[: max(1, max_components)]

        original_sha = compute_file_sha256(Path(mesh_path)) if Path(mesh_path).exists() else ""
        summary = RegionalReconstructionSummary(
            project_name=self.project.metadata.name,
            mesh_path=str(mesh_path),
            original_sha256=original_sha,
            total_components=len(candidates),
            candidates=candidates,
        )

        model_loaded = False
        bridge: Any | None = None
        try:
            if candidates:
                summary.notes.append(f"Loading {self.model_entry.display_name} for regional generation…")
                self.backend.load_model(entry=self.model_entry, models_dir=self.models_dir)
                model_loaded = True

            bridge = self._ensure_bridge()
            if self._mesh_import_into is not bridge:
                # The engine owns a private factory-startup Blender scene — the primary asset must be
                # imported there or stitch_component has no target to union onto.
                summary.notes.append(f"Importing primary mesh into the reconstruction scene: {Path(mesh_path).name}")
                bridge.execute_tool("import_model", {"path": str(mesh_path)})
                self._mesh_import_into = bridge
            for idx, cand in enumerate(candidates):
                if cancel_event is not None and cancel_event.is_set():
                    summary.status = "cancelled"
                    summary.notes.append("Cancelled between candidates.")
                    break
                t_cand = time.monotonic()
                result = self._run_candidate(
                    cand, bridge=bridge, stitch=stitch, overlap_scale=overlap_scale, seed=seed + idx
                )
                result.wall_seconds = round(time.monotonic() - t_cand, 2)
                summary.results.append(result)
                if result.status == "stitched":
                    summary.stitched_components += 1
                elif result.status == "generated_unattached":
                    summary.unattached_components += 1
                else:
                    summary.failed_components += 1
                self._persist(summary)

            # Export the stitched scene back to disk — the unions live only in the engine's private
            # Blender scene until now; the versioned-per-run GLB is what the UI/viewport loads.
            if summary.stitched_components > 0:
                out_dir = self.project.root_dir / "meshes" / "reconstructed"
                out_dir.mkdir(parents=True, exist_ok=True)
                stitched_path = out_dir / f"{summary.run_id}_stitched.glb"
                try:
                    bridge.execute_tool("export_glb", {"path": str(stitched_path), "apply_modifiers": True})
                    if stitched_path.exists():
                        summary.stitched_mesh_path = str(stitched_path)
                        summary.notes.append(f"Stitched mesh exported to {stitched_path.relative_to(self.project.root_dir)}")
                    else:
                        summary.notes.append("Stitched scene export produced no file.")
                except Exception:
                    logger.warning("Stitched scene export failed", exc_info=True)

            if not any(r.status in ("stitched", "generated_unattached") for r in summary.results):
                summary.status = "failed" if summary.total_components else "completed"
            elif summary.stitched_components + summary.unattached_components == summary.total_components:
                summary.status = "completed"
            else:
                summary.status = "partial"
        except Exception as exc:
            logger.exception("Regional reconstruction run failed")
            summary.status = "failed"
            summary.notes.append(f"Run error: {exc}")
        finally:
            if model_loaded:
                try:
                    self.backend.unload_model()
                except Exception:
                    logger.warning("Model unload after reconstruction run failed", exc_info=True)

        summary.wall_seconds = time.monotonic() - t0
        self._persist(summary)
        return summary

    # --- per-candidate ------------------------------------------------------------

    def _run_candidate(
        self,
        cand: ReconstructionCandidate,
        *,
        bridge: Any,
        stitch: bool,
        overlap_scale: float,
        seed: int,
    ) -> ComponentReconstructionResult:
        result = ComponentReconstructionResult(
            candidate_id=cand.candidate_id, region_id=cand.region_id, label=cand.label
        )

        if not cand.has_references:
            result.status = "skipped"
            result.notes.append("No croppable regional references for this region.")
            return result

        # 1. Build the generation bundle from regional crops
        views: dict[str, PreparedViewImage] = {}
        for view_key, path in sorted(cand.crop_paths.items()):
            p = Path(path)
            if not p.exists():
                continue
            from PIL import Image

            with Image.open(p) as im:
                w, h = im.size
            views[view_key] = PreparedViewImage(
                backend_view_key=view_key,
                source_slot=f"regional_{view_key}",
                source_filename=p.name,
                input_rgba_path=str(p),
                preview_rgb_path=str(p),
                original_size=(w, h),
                output_size=(w, h),
            )
        bundle = PreparedReferenceBundle(
            model_id=self.model_entry.model_id,
            input_mode="multiview" if len(views) >= 3 else "single",
            used_views=views,
        )

        # 2. Generate the isolated component mesh
        out_dir = self.project.root_dir / "reconstruction" / summary_run_tag()
        out_dir.mkdir(parents=True, exist_ok=True)
        raw_glb = out_dir / f"{cand.candidate_id}_{_slug(cand.label)}.glb"
        try:
            self.backend.generate_candidate(
                entry=self.model_entry,
                references=bundle,
                params=self.params,
                seed=seed,
                output_glb_path=raw_glb,
            )
        except Exception as exc:
            result.status = "failed"
            result.notes.append(f"Generation error: {exc}")
            return result
        if not raw_glb.exists() or raw_glb.stat().st_size == 0:
            result.status = "failed"
            result.notes.append("Backend produced no output GLB.")
            return result
        result.generated_glb_path = str(raw_glb)

        # 3. Align & stitch onto the primary asset (checkpointed, reversible)
        if not stitch or cand.center_size_gltf is None:
            result.status = "generated_unattached"
            result.notes.append("No region bounds_3d_gltf — component kept unattached for manual placement.")
            return result

        center, size = cand.center_size_gltf
        scale, offset = compute_alignment(raw_glb, center, size, overlap_scale=overlap_scale)
        result.scale_applied = scale
        result.offset_applied = offset

        chk = bridge.save_checkpoint(self.project, f"pre_stitch_{cand.candidate_id}", step_name="reconstruction")
        result.checkpoint_before = str(chk.blend_path) if chk is not None else ""
        try:
            stitch_res = bridge.execute_tool(
                "stitch_component",
                {
                    "component_glb_path": str(raw_glb),
                    "scale": scale,
                    "offset": offset,
                    "object_label": cand.candidate_id,
                    "blend_seams": True,
                },
                timeout=600.0,
            )
        except Exception as exc:
            result.status = "failed"
            result.notes.append(f"Stitch error: {exc}")
            if result.checkpoint_before and Path(result.checkpoint_before).exists():
                try:
                    bridge.restore_checkpoint(
                        CheckpointRecord(label="pre_stitch_restore", step_name="", blend_path=result.checkpoint_before),
                        self.project,
                    )
                    result.notes.append("Rolled back to the pre-stitch checkpoint.")
                except Exception:
                    logger.warning("Pre-stitch checkpoint restore failed", exc_info=True)
            return result

        result.status = "stitched"
        result.component_object_name = str(stitch_res.get("object_name", f"Forge3D_Component_{cand.candidate_id}"))
        result.metrics_after = dict(stitch_res.get("stats", {}) or {})
        result.notes.append("Stitched via boolean union + seam cleanup.")
        return result

    # --- helpers --------------------------------------------------------------------

    def _ensure_bridge(self) -> Any:
        bridge = getattr(self, "_bridge", None)
        if bridge is not None and bridge.is_connected:
            return bridge
        from forge3d.blender.bridge import BlenderBridge

        b = BlenderBridge()
        exe = self.blender_executable or "/usr/bin/blender"
        b.launch_and_connect(exe, mode=BlenderMode.BACKGROUND, startup_timeout=60.0)
        self._bridge = b
        return b

    def _persist(self, summary: RegionalReconstructionSummary) -> None:
        try:
            payload = summary.model_dump(mode="json")
            payload["id"] = summary.run_id
            payload["created_at"] = payload.get("created_at") or utc_now_iso()
            payload["updated_at"] = utc_now_iso()
            self.project.db.upsert_reconstruction_run(payload)
        except Exception:
            logger.warning("Reconstruction run persistence failed", exc_info=True)


def summary_run_tag() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def _slug(text: str, max_len: int = 40) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in text.lower())
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned.strip("_")[:max_len] or "component"