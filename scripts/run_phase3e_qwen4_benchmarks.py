"""Step 4: Blind Milestone 3E visual inspection benchmark across all 4 read-only Forge3D projects.

Uses Forge3D's dedicated LlamaCppVisionBackend (127.0.0.1 ephemeral port + random API key,
16K context, reasoning off, temperature 0.1, presence_penalty 0.0) reusing the user's
local Qwen4-35B-A3B-Uncensored AD-IQ2_XS weights + Forge3D-stored F16 mmproj.

STRICTLY READ-ONLY against H:\\Forge3D\\Projects\\* and all user configs.
Writes all outputs to artifact scratch\\milestone3e_qwen4\\.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import psutil
from PIL import Image

from forge3d.config.settings import AppSettings
from forge3d.core.models import AssetCategory
from forge3d.hardware.gpu_manager import GpuResourceManager
from forge3d.inspection.exporter import export_report_html, export_report_json
from forge3d.inspection.renderer import InspectionRenderResult
from forge3d.inspection.schemas import InspectionReport
from forge3d.inspection.scoring import compute_quality_scorecard
from forge3d.models.catalog import get_model_entry
from forge3d.vision.backends.llamacpp_backend import LlamaCppVisionBackend
from forge3d.vision.inspector import VisionInspector

BASELINE_ROOT = Path(r"C:\Users\Dylan\.gemini\antigravity\brain\aef7a2ff-d318-4e6a-b6fe-bfb2813b5fb9\scratch\readonly_audit")
OUT_ROOT = Path(r"C:\Users\Dylan\.gemini\antigravity\brain\aef7a2ff-d318-4e6a-b6fe-bfb2813b5fb9\scratch\milestone3e_qwen4")

PROJECT_SPECS = [
    ("Treasure Chest Test", AssetCategory.PROP),
    ("Drake Creature Test", AssetCategory.ORGANIC),
    ("Scout Human Test", AssetCategory.CHARACTER),
    ("Scout Head Test", AssetCategory.CHARACTER),
]


class _PeakMonitor:
    def __init__(self) -> None:
        self._stop = threading.Event()
        self.peak_vram_used_mb = 0.0
        self.min_vram_free_mb = 999999.0
        self.peak_sys_ram_used_mb = 0.0
        self._thread = threading.Thread(target=self._run, daemon=True)

    def reset_window(self) -> None:
        self.peak_vram_used_mb = 0.0
        self.min_vram_free_mb = 999999.0
        self.peak_sys_ram_used_mb = 0.0

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def _run(self) -> None:
        while not self._stop.is_set():
            snap = GpuResourceManager._probe_nvidia_smi()
            if snap.available:
                self.peak_vram_used_mb = max(self.peak_vram_used_mb, snap.used_mb)
                self.min_vram_free_mb = min(self.min_vram_free_mb, snap.free_mb)
            vm = psutil.virtual_memory()
            self.peak_sys_ram_used_mb = max(self.peak_sys_ram_used_mb, vm.used / (1024**2))
            self._stop.wait(0.5)


def _load_render_result_from_report(base_report: InspectionReport) -> InspectionRenderResult:
    cache_dir = Path(base_report.render_cache_dir)
    cam_json = cache_dir / "cameras.json"
    cam_data = json.loads(cam_json.read_text(encoding="utf-8")) if cam_json.exists() else {}
    views = list(base_report.rendered_views.keys())
    passes = list(next(iter(base_report.rendered_views.values())).keys()) if base_report.rendered_views else []
    return InspectionRenderResult(
        cache_key=cache_dir.name,
        output_dir=cache_dir,
        cameras_json_path=cam_json,
        resolution=base_report.render_resolution,
        views=views,
        passes=passes,
        files=base_report.rendered_views,
        cameras=cam_data.get("cameras", {}),
        normalization=cam_data.get("normalization", {}),
    )


def main() -> int:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    settings = AppSettings.load()
    projects_root = Path(settings.default_projects_dir)
    if not projects_root.exists() or not any((projects_root / n).exists() for n, _ in PROJECT_SPECS):
        fallback_root = Path(r"H:\Forge3D\Projects")
        if fallback_root.exists():
            print(f"[INFO] Configured projects dir '{projects_root}' missing; using '{fallback_root}' (read-only).", flush=True)
            projects_root = fallback_root
    models_dir = Path(settings.models_dir)
    if not models_dir.exists():
        models_dir = Path(r"H:\Forge3D\Models")
    entry = get_model_entry("qwen4-35b-a3b-local-mmproj", models_dir=models_dir)
    assert entry is not None and entry.installed, "qwen4-35b-a3b-local-mmproj not ready"

    gpu_mgr = GpuResourceManager(reserve_mb=float(settings.gpu_vram_reserve_mb))
    base_vram = gpu_mgr.query_vram()
    print(
        f"Baseline VRAM: used={base_vram.used_mb:.0f} MiB, free={base_vram.free_mb:.0f} MiB, total={base_vram.total_mb:.0f} MiB",
        flush=True,
    )

    backend = LlamaCppVisionBackend(server_executable=settings.llama_server_path, context_size=16384)
    inspector = VisionInspector(backend, max_retries=2)
    mon = _PeakMonitor()
    summary: dict[str, Any] = {
        "model_id": entry.model_id,
        "backend_id": backend.backend_id,
        "baseline_vram_mb": {
            "used": base_vram.used_mb,
            "free": base_vram.free_mb,
            "total": base_vram.total_mb,
        },
        "projects": [],
    }

    try:
        mon.start()
        print("Loading Qwen4-35B-A3B once for all 4 blind benchmark projects...", flush=True)
        load_info = backend.load_model(entry, models_dir, context_size=16384, startup_timeout=180.0)
        summary["load_info"] = load_info
        print("Loaded:", json.dumps(load_info, indent=2), flush=True)

        for name, cat in PROJECT_SPECS:
            safe_tag = name.lower().replace(" ", "_")
            base_json = BASELINE_ROOT / safe_tag / "report.json"
            pdir = projects_root / name
            if not base_json.exists() or not pdir.exists():
                print(f"[SKIP] Missing baseline/project for {name}", flush=True)
                continue

            base_report = InspectionReport.model_validate_json(base_json.read_text(encoding="utf-8"))
            render_res = _load_render_result_from_report(base_report)
            meta = json.loads((pdir / "project.json").read_text(encoding="utf-8"))
            mesh_p = pdir / meta["active_model_rel_path"]

            refs: dict[str, Path] = {}
            ref_dims: dict[str, list[int]] = {}
            for r in meta.get("references", []):
                rp = pdir / r["processed_rel_path"]
                if not rp.exists():
                    rp = pdir / r["original_rel_path"]
                if rp.exists():
                    refs[r["slot"]] = rp
                    try:
                        with Image.open(rp) as im:
                            ref_dims[r["slot"]] = [im.width, im.height]
                    except Exception:
                        pass

            print(f"\n=== BLIND 3E: {name} ({cat.value}) | refs={ref_dims} ===", flush=True)
            t_proj0 = time.monotonic()
            proj_err = ""
            outcome_data: dict[str, Any] = {}
            try:
                outcome = inspector.inspect_asset(
                    entry=entry,
                    models_dir=models_dir,
                    category=cat,
                    reference_paths=refs,
                    render_result=render_res,
                    mesh_path=mesh_p,
                    geometry_summary=base_report.geometry,
                    gpu_manager=None,  # Already loaded & coordinated once for this batch
                )
                merged_findings = list(base_report.findings) + list(outcome.findings)
                merged_regions = list(base_report.regions) + list(outcome.regions)
                sc = compute_quality_scorecard(
                    base_report.geometry, base_report.comparison, merged_findings, vision_ran=True
                )
                full_rep = base_report.model_copy(
                    update={
                        "inspection_mode": "milestone3e_qwen4_blind",
                        "findings": merged_findings,
                        "regions": merged_regions,
                        "scorecard": sc,
                        "vision_status": "completed",
                        "vision_model_id": entry.model_id,
                        "vision_backend_id": backend.backend_id,
                        "vision_summary": outcome.summary,
                        "vision_completeness_label": outcome.completeness_label,
                        "vision_load_seconds": float(load_info.get("load_seconds", 0.0)),
                        "vision_inference_seconds": outcome.inference_seconds,
                    }
                )
                proj_out = OUT_ROOT / safe_tag
                proj_out.mkdir(parents=True, exist_ok=True)
                export_report_json(full_rep, proj_out / "report.json")
                export_report_html(full_rep, proj_out / "report.html")
                (proj_out / "vision_raw.txt").write_text(outcome.raw_response, encoding="utf-8")

                localized_3d = sum(1 for f in outcome.findings if f.affected_face_indices)
                bbox_count = sum(1 for f in outcome.findings if f.bbox_2d_norm is not None)
                outcome_data = {
                    "project": name,
                    "category": cat.value,
                    "status": "completed",
                    "ref_slots": list(refs.keys()),
                    "ref_dims": ref_dims,
                    "inference_seconds": outcome.inference_seconds,
                    "total_project_seconds": round(time.monotonic() - t_proj0, 3),
                    "retries_used": outcome.retries_used,
                    "grammar_fallback_used": outcome.grammar_fallback_used,
                    "prompt_tokens": outcome.prompt_tokens,
                    "completion_tokens": outcome.completion_tokens,
                    "server_rss_mb": outcome.peak_ram_mb,
                    "completeness_label": outcome.completeness_label,
                    "summary": outcome.summary,
                    "ai_findings_count": len(outcome.findings),
                    "ai_regions_count": len(outcome.regions),
                    "bbox_findings_count": bbox_count,
                    "localized_3d_findings": localized_3d,
                    "findings": [
                        {
                            "category": f.category,
                            "region_label": f.region_label,
                            "view_name": f.view_name,
                            "severity": f.severity.value,
                            "confidence": f.confidence,
                            "insufficient_evidence": f.insufficient_evidence,
                            "bbox_2d_norm": f.bbox_2d_norm,
                            "localized_face_count": len(f.affected_face_indices),
                            "description": f.description,
                            "supporting_evidence": f.supporting_evidence,
                            "recommended_correction": f.recommended_correction,
                            "suggested_blender_tool": f.suggested_blender_tool,
                        }
                        for f in outcome.findings
                    ],
                    "regions_of_interest": [
                        {
                            "label": r.label,
                            "source_views": r.source_views,
                            "bboxes_2d": r.bboxes_2d,
                            "localized_face_count": len(r.associated_face_indices),
                            "localization_confidence": r.localization_confidence,
                            "suitable_for_regional_reconstruction": r.suitable_for_regional_reconstruction,
                            "rationale": r.reconstruction_rationale,
                        }
                        for r in outcome.regions
                    ],
                    "scorecard": {
                        d.get("label", d.get("key")): d.get("display_text")
                        for d in sc.model_dump().get("indicators", [])
                    },
                    "report_json": str(proj_out / "report.json"),
                    "report_html": str(proj_out / "report.html"),
                }
                print(
                    f"  DONE in {outcome.inference_seconds:.2f}s | tok={outcome.prompt_tokens}/{outcome.completion_tokens} | "
                    f"retries={outcome.retries_used} | grammar_fb={outcome.grammar_fallback_used} | "
                    f"completeness={outcome.completeness_label} | findings={len(outcome.findings)} | 3d_loc={localized_3d}/{bbox_count}",
                    flush=True,
                )
            except Exception as exc:
                proj_err = f"{type(exc).__name__}: {exc}"
                print(f"  ERROR: {proj_err}", flush=True)
                outcome_data = {
                    "project": name,
                    "category": cat.value,
                    "status": "error",
                    "error": proj_err,
                    "total_project_seconds": round(time.monotonic() - t_proj0, 3),
                }
            summary["projects"].append(outcome_data)

        mon.stop()
        summary["peak_vram_used_mb"] = round(mon.peak_vram_used_mb, 1)
        summary["min_vram_free_mb"] = round(mon.min_vram_free_mb, 1)
        summary["peak_sys_ram_used_mb"] = round(mon.peak_sys_ram_used_mb, 1)
        print(
            f"\nGLOBAL PEAKS: VRAM used={mon.peak_vram_used_mb:.0f} MiB (min free={mon.min_vram_free_mb:.0f} MiB) | "
            f"System RAM used={mon.peak_sys_ram_used_mb:.0f} MiB",
            flush=True,
        )
    finally:
        mon.stop()
        backend.shutdown()
        time.sleep(1.5)
        post_vram = gpu_mgr.query_vram()
        summary["post_shutdown_vram_mb"] = {
            "used": post_vram.used_mb,
            "free": post_vram.free_mb,
            "total": post_vram.total_mb,
        }
        print(
            f"Post-shutdown VRAM: used={post_vram.used_mb:.0f} MiB, free={post_vram.free_mb:.0f} MiB",
            flush=True,
        )
        out_sum = OUT_ROOT / "benchmark_summary.json"
        out_sum.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved aggregate summary: {out_sum}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
