"""Cancellation-aware asynchronous QThread worker for Phase 3 inspection workflows."""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import QThread, Signal

from forge3d.core.models import AssetCategory
from forge3d.diagnostics.watchdog import log_stage
from forge3d.inspection.comparison import compare_references_to_renders, comparison_to_findings
from forge3d.inspection.geometry import GeometryCheckConfig, geometry_result_to_findings, inspect_mesh_geometry
from forge3d.inspection.hybrid import (
    build_evidence_driven_crops,
    extract_deterministic_visual_candidates,
    fuse_hybrid_evidence,
)
from forge3d.inspection.regions import build_default_geometric_regions, project_bbox_to_3d_surface
from forge3d.inspection.renderer import (
    CORE_ORTHO_VIEWS,
    InspectionRenderConfig,
    STANDARD_VIEWS,
    render_inspection_for_mesh,
)
from forge3d.inspection.schemas import (
    AssetRegion,
    InspectionFinding,
    InspectionReport,
)
from forge3d.inspection.scoring import compute_quality_scorecard
from forge3d.inspection.storage import save_inspection_report
from forge3d.project.manager import ProjectManager

logger = logging.getLogger(__name__)


def _collect_reference_paths(project: ProjectManager | None) -> dict[str, Path]:
    if project is None:
        return {}
    out: dict[str, Path] = {}
    for ref in project.metadata.references:
        slot_key = ref.slot.value
        p = project.root_dir / ref.processed_rel_path
        if not p.exists():
            p = project.root_dir / ref.original_rel_path
        if p.exists():
            out[slot_key] = p
    return out


class InspectionJobWorker(QThread):
    """Runs geometry, Blender rendering, reference comparison, and optional local VLM inspection off the GUI thread."""

    stage_changed = Signal(str, int, int)  # message, done, total
    report_ready = Signal(object)           # InspectionReport
    job_failed = Signal(str)
    job_cancelled = Signal(str)

    def __init__(
        self,
        *,
        mesh_path: Path,
        mode: str = "full",  # quick_geometry, reference_comparison, full
        category: AssetCategory = AssetCategory.PROP,
        render_resolution: int = 512,
        project: ProjectManager | None = None,
        blender_executable: str = "",
        cache_root: Path | None = None,
        geometry_config: GeometryCheckConfig | None = None,
        vision_inspector: Any = None,
        vision_model_entry: Any = None,
        models_dir: Path | None = None,
        gpu_manager: Any = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.mesh_path = Path(mesh_path).resolve()
        self.mode = mode
        self.category = category
        self.render_resolution = render_resolution
        self.project = project
        self.blender_executable = blender_executable
        self.cache_root = cache_root
        self.geometry_config = geometry_config or GeometryCheckConfig()
        self.vision_inspector = vision_inspector
        self.vision_model_entry = vision_model_entry
        self.models_dir = models_dir
        self.gpu_manager = gpu_manager
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()
        if self.vision_inspector is not None:
            try:
                self.vision_inspector.request_cancel()
            except Exception:
                pass

    def _check_cancel(self) -> None:
        if self._cancel_event.is_set():
            raise InterruptedError("Inspection cancelled by user.")

    def _find_generation_meta(self) -> tuple[str, dict[str, Any], float | None, float | None]:
        if self.project is None:
            return "", {}, None, None
        for rec in self.project.db.list_generations(limit=50):
            if rec.raw_mesh_path and Path(rec.raw_mesh_path).resolve() == self.mesh_path:
                try:
                    params = json.loads(rec.params_json or "{}")
                except Exception:
                    params = {}
                return rec.id, params, rec.peak_vram_mb, rec.duration_seconds
            if rec.working_mesh_path and Path(rec.working_mesh_path).resolve() == self.mesh_path:
                try:
                    params = json.loads(rec.params_json or "{}")
                except Exception:
                    params = {}
                return rec.id, params, rec.peak_vram_mb, rec.duration_seconds
        return "", {}, None, None

    def run(self) -> None:
        threading.current_thread().name = f"InspectWorker-{self.mode}"
        t0 = time.monotonic()
        total_steps = 1 if self.mode == "quick_geometry" else (3 if self.mode == "reference_comparison" else 4)
        try:
            self._check_cancel()
            self.stage_changed.emit("Running deterministic geometry inspection…", 0, total_steps)
            with log_stage(logger, "inspect_geometry", self.mesh_path.name):
                geo = inspect_mesh_geometry(
                    self.mesh_path,
                    config=self.geometry_config,
                    cancel_event=self._cancel_event,
                )
            findings: list[InspectionFinding] = geometry_result_to_findings(geo)
            gen_id, gen_params, gen_vram, gen_dur = self._find_generation_meta()
            regions: list[AssetRegion] = build_default_geometric_regions(
                self.mesh_path,
                category=self.category,
                mesh_version_id=geo.mesh_sha256[:12],
            )

            render_res = None
            comp = None
            vision_status = "not_run"
            vision_error = ""
            vision_model_id = ""
            vision_backend_id = ""
            vision_load_s: float | None = None
            vision_infer_s: float | None = None
            vision_peak_vram: float | None = None
            notes: list[str] = []

            ref_paths = _collect_reference_paths(self.project)
            eff_cache = (
                self.cache_root
                or (
                    self.project.root_dir / "renders" / "inspection_cache"
                    if self.project is not None
                    else Path(self.mesh_path.parent) / "_inspection_cache"
                )
            )

            if self.mode in ("reference_comparison", "quick_deterministic", "standard_hybrid", "deep_comprehensive", "full"):
                self._check_cancel()
                if self.blender_executable and Path(self.blender_executable).exists():
                    views = list(STANDARD_VIEWS) if self.mode in ("full", "deep_comprehensive") else list(CORE_ORTHO_VIEWS)
                    rcfg = InspectionRenderConfig(
                        views=views,
                        passes=["clay", "silhouette", "depth", "normal"],
                        resolution=self.render_resolution,
                        camera_type="ORTHO",
                        transparent_bg=True,
                    )
                    self.stage_changed.emit(
                        f"Rendering {len(views)} standardized Blender views ({self.render_resolution}px)…",
                        1,
                        total_steps,
                    )
                    with log_stage(logger, "inspect_blender_renders", self.mesh_path.name):
                        render_res = render_inspection_for_mesh(
                            mesh_path=self.mesh_path,
                            blender_executable=self.blender_executable,
                            cache_root=eff_cache,
                            config=rcfg,
                            cancel_event=self._cancel_event,
                            status_cb=lambda m: self.stage_changed.emit(m, 1, total_steps),
                        )
                else:
                    notes.append("Blender executable not configured; skipped standardized inspection renders.")

                if render_res is not None and ref_paths:
                    self._check_cancel()
                    self.stage_changed.emit("Comparing silhouettes, openings & asymmetry against references…", 2, total_steps)
                    overlay_dir = eff_cache / render_res.cache_key / "overlays"
                    with log_stage(logger, "inspect_ref_comparison", self.mesh_path.name):
                        comp = compare_references_to_renders(
                            reference_paths=ref_paths,
                            rendered_files=render_res.files,
                            overlay_dir=overlay_dir,
                        )
                    comp_findings = comparison_to_findings(comp)
                    # Project 2D discrepancy bboxes onto visible 3D surfaces using depth-aware projector
                    for f in comp_findings:
                        if f.bbox_2d_norm and f.view_name:
                            dp = render_res.get_pass(f.view_name, "depth")
                            fidx, vidx, g_bounds, _b_bounds, proj_conf = project_bbox_to_3d_surface(
                                self.mesh_path,
                                render_res.cameras_json_path,
                                f.view_name,
                                f.bbox_2d_norm,
                                depth_png_path=dp,
                            )
                            if fidx:
                                f.affected_face_indices = fidx[:500]
                                f.affected_vertex_indices = vidx[:500]
                                f.focus_bounds_gltf = g_bounds
                                f.confidence = round(min(f.confidence, max(0.35, proj_conf)), 3)
                    findings.extend(comp_findings)
                elif not ref_paths:
                    notes.append("No reference images found in project; silhouette comparison skipped.")

            if self.mode in ("standard_hybrid", "deep_comprehensive", "full"):
                self._check_cancel()
                tier = "deep_comprehensive" if self.mode == "deep_comprehensive" else "standard_hybrid"
                if self.vision_inspector is not None and self.vision_model_entry is not None and self.models_dir is not None:
                    self.stage_changed.emit(f"Running local AI hybrid inspection ({tier})…", 3, total_steps)
                    try:
                        oc_fn = getattr(self.vision_inspector, "inspect_asset_observe_compare", None)
                        if callable(oc_fn) and render_res is not None:
                            cv_cands = extract_deterministic_visual_candidates(comp, render_res)
                            hyb_cache = eff_cache / render_res.cache_key / "observe_compare"
                            ev_crops = build_evidence_driven_crops(
                                category=self.category,
                                reference_paths=ref_paths,
                                render_result=render_res,
                                output_dir=hyb_cache / "regional_crops",
                                comparison=comp,
                                candidates=cv_cands,
                                tier=tier,  # type: ignore[arg-type]
                            )
                            v_out = oc_fn(
                                entry=self.vision_model_entry,
                                models_dir=self.models_dir,
                                category=self.category,
                                reference_paths=ref_paths,
                                render_result=render_res,
                                mesh_path=self.mesh_path,
                                geometry_summary=geo,
                                comparison=comp,
                                blender_executable=self.blender_executable,
                                cache_dir=hyb_cache,
                                gpu_manager=self.gpu_manager,
                                enable_closeup_renders=bool(self.blender_executable) and tier == "deep_comprehensive",
                                custom_crop_specs=ev_crops,
                                cancel_event=self._cancel_event,
                                progress_cb=lambda m: self.stage_changed.emit(m, 3, total_steps),
                            )
                            geo_only = [f for f in findings if f.detection_method and f.source_type.value == "measured_geometry"]
                            hyb = fuse_hybrid_evidence(
                                tier=tier,  # type: ignore[arg-type]
                                geometry_findings=geo_only,
                                comparison=comp,
                                render_result=render_res,
                                reference_paths=ref_paths,
                                mesh_path=self.mesh_path,
                                vlm_findings=v_out.findings,
                                vision_backend=getattr(self.vision_inspector, "backend", None),
                                probe_dir=hyb_cache / "cv_probes",
                                cancel_event=self._cancel_event,
                            )
                            findings = hyb.findings
                            notes.append(hyb.summary)
                        else:
                            v_out = self.vision_inspector.inspect_asset(
                                entry=self.vision_model_entry,
                                models_dir=self.models_dir,
                                category=self.category,
                                reference_paths=ref_paths,
                                render_result=render_res,
                                mesh_path=self.mesh_path,
                                geometry_summary=geo,
                                gpu_manager=self.gpu_manager,
                                cancel_event=self._cancel_event,
                            )
                            findings.extend(v_out.findings)
                        vision_status = "completed"
                        vision_model_id = v_out.model_id
                        vision_backend_id = v_out.backend_id
                        vision_load_s = v_out.load_seconds
                        vision_infer_s = v_out.inference_seconds
                        vision_peak_vram = v_out.peak_vram_mb
                        if v_out.regions:
                            regions.extend(v_out.regions)
                    except InterruptedError:
                        raise
                    except Exception as v_exc:
                        vision_status = "failed"
                        vision_error = str(v_exc)
                        notes.append(f"Local VLM inspection failed: {v_exc}")
                else:
                    vision_status = "skipped_no_model"
                    notes.append("Local vision-language model not installed/configured; completed deterministic & silhouette analysis only.")

            scorecard = compute_quality_scorecard(
                geo=geo,
                comparison=comp,
                findings=findings,
                vision_ran=(vision_status == "completed"),
            )
            dur = round(time.monotonic() - t0, 3)

            report = InspectionReport(
                project_name=self.project.metadata.name if self.project else "",
                mesh_path=str(self.mesh_path),
                mesh_sha256=geo.mesh_sha256,
                mesh_version_id=geo.mesh_sha256[:12],
                asset_category=self.category,
                inspection_mode=self.mode,
                active_candidate_id=gen_id,
                generation_settings=gen_params,
                generation_peak_vram_mb=gen_vram,
                generation_duration_seconds=gen_dur,
                render_cache_dir=str(render_res.output_dir) if render_res else "",
                render_resolution=render_res.resolution if render_res else None,
                rendered_views=render_res.files if render_res else {},
                geometry=geo,
                comparison=comp,
                regions=regions,
                findings=findings,
                scorecard=scorecard,
                vision_model_id=vision_model_id,
                vision_backend_id=vision_backend_id,
                vision_load_seconds=vision_load_s,
                vision_inference_seconds=vision_infer_s,
                vision_peak_vram_mb=vision_peak_vram,
                vision_status=vision_status,
                vision_error=vision_error,
                total_duration_seconds=dur,
                notes=notes,
            )

            if self.project is not None:
                save_inspection_report(report, project=self.project)

            self.stage_changed.emit(f"Inspection complete ({len(findings)} finding(s), {dur:.1f}s).", total_steps, total_steps)
            self.report_ready.emit(report)
        except InterruptedError as exc:
            self.job_cancelled.emit(str(exc))
        except Exception as exc:
            logger.exception("Inspection job failed")
            self.job_failed.emit(str(exc))
