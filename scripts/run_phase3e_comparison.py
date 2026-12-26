"""Controlled Milestone 3E comparison: Qwen4 (AD-IQ2_XS) vs Qwen3-VL-8B (Q8_0).

Evaluates BOTH models under identical blind conditions on the 4 read-only Forge3D
benchmark projects using:
  1. Corrected Blender 5.2 sculptural AgX+AO clay renders (pipeline_version=2, 1024px)
  2. Neutral mid-gray RGBA alpha compositing (no black alpha fringe in llama.cpp)
  3. Strict Pydantic/enum view_name and concrete region_label schema validation
  4. Strategy A: Global full-asset blind inspection
  5. Strategy B: Targeted generalizable high-resolution regional crop inspection

STRICTLY READ-ONLY against H:\\Forge3D\\Projects\\* and all user configs.
Writes all outputs under artifact scratch\\milestone3e_v2\\.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path
from typing import Any

import psutil
from PIL import Image, ImageDraw

from forge3d.config.settings import AppSettings
from forge3d.core.models import AssetCategory
from forge3d.hardware.gpu_manager import GpuResourceManager
from forge3d.inspection.comparison import compare_references_to_renders, comparison_to_findings
from forge3d.inspection.exporter import export_report_html, export_report_json
from forge3d.inspection.geometry import GeometryCheckConfig, geometry_result_to_findings, inspect_mesh_geometry
from forge3d.inspection.regional import RegionalCropSpec, propose_regional_inspection_crops
from forge3d.inspection.regions import build_default_geometric_regions, project_bbox_to_3d_surface
from forge3d.inspection.renderer import CORE_ORTHO_VIEWS, InspectionRenderConfig, InspectionRenderResult, render_inspection_for_mesh
from forge3d.inspection.schemas import InspectionReport
from forge3d.inspection.scoring import compute_quality_scorecard
from forge3d.models.catalog import get_model_entry
from forge3d.vision.backends.llamacpp_backend import LlamaCppVisionBackend
from forge3d.vision.inspector import VisionInspector

OLD_AUDIT_ROOT = Path(r"C:\Users\Dylan\.gemini\antigravity\brain\aef7a2ff-d318-4e6a-b6fe-bfb2813b5fb9\scratch\readonly_audit")
OUT_ROOT = Path(r"C:\Users\Dylan\.gemini\antigravity\brain\aef7a2ff-d318-4e6a-b6fe-bfb2813b5fb9\scratch\milestone3e_v2")
PROJECTS_ROOT = Path(r"H:\Forge3D\Projects")
MODELS_DIR = Path(r"H:\Forge3D\Models")
from forge3d.blender.detector import resolve_blender_executable

BLENDER_EXE = resolve_blender_executable()

PROJECT_SPECS: list[tuple[str, AssetCategory]] = [
    ("Treasure Chest Test", AssetCategory.PROP),
    ("Drake Creature Test", AssetCategory.ORGANIC),
    ("Scout Human Test", AssetCategory.CHARACTER),
    ("Scout Head Test", AssetCategory.CHARACTER),
]

MODEL_TAGS = {
    "qwen4": "qwen4-35b-a3b-local-mmproj",
    "qwen3": "qwen3-vl-8b-gguf-q8",
}


class _PeakMonitor:
    def __init__(self) -> None:
        self._stop = threading.Event()
        self.peak_vram_used_mb = 0.0
        self.min_vram_free_mb = 999999.0
        self.peak_sys_ram_used_mb = 0.0
        self._thread = threading.Thread(target=self._run, daemon=True)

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


def _composite_mid_gray(path: Path, size: int = 360) -> Image.Image:
    with Image.open(path) as im:
        rgba = im.convert("RGBA")
        canvas = Image.new("RGBA", rgba.size, (128, 128, 128, 255))
        rgb = Image.alpha_composite(canvas, rgba).convert("RGB")
        return rgb.resize((size, size), Image.Resampling.LANCZOS)


def _load_project_refs_and_mesh(name: str) -> tuple[Path, dict[str, Path]]:
    pdir = PROJECTS_ROOT / name
    meta = json.loads((pdir / "project.json").read_text(encoding="utf-8"))
    mesh_p = pdir / meta["active_model_rel_path"]
    refs: dict[str, Path] = {}
    for r in meta.get("references", []):
        rp = pdir / r["processed_rel_path"]
        if not rp.exists():
            rp = pdir / r["original_rel_path"]
        if rp.exists():
            refs[r["slot"]] = rp
    return mesh_p, refs


def _load_render_result_from_report(base_report: InspectionReport) -> InspectionRenderResult:
    cache_dir = Path(base_report.render_cache_dir)
    cam_json = cache_dir / "cameras.json"
    cam_data = json.loads(cam_json.read_text(encoding="utf-8"))
    return InspectionRenderResult(
        cache_key=cache_dir.name,
        output_dir=cache_dir,
        cameras_json_path=cam_json,
        resolution=base_report.render_resolution,
        views=list(base_report.rendered_views.keys()),
        passes=list(next(iter(base_report.rendered_views.values())).keys()) if base_report.rendered_views else [],
        files=base_report.rendered_views,
        cameras=cam_data.get("cameras", {}),
        normalization=cam_data.get("normalization", {}),
    )


def stage_render(resolution: int = 1024) -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    comparison_pairs: list[tuple[str, Path, Path]] = []

    for name, cat in PROJECT_SPECS:
        safe_tag = name.lower().replace(" ", "_")
        mesh_p, refs = _load_project_refs_and_mesh(name)
        print(f"=== RENDER v2 ({resolution}px): {name} ({cat.value}) -> {mesh_p.name} ===", flush=True)

        geo = inspect_mesh_geometry(mesh_p, config=GeometryCheckConfig(check_self_intersections=True))
        ren = render_inspection_for_mesh(
            mesh_p,
            BLENDER_EXE,
            OUT_ROOT / "renders" / safe_tag,
            config=InspectionRenderConfig(
                views=list(CORE_ORTHO_VIEWS) + ["front_left_3q", "front_right_3q"],
                passes=["clay", "silhouette", "depth", "normal"],
                resolution=resolution,
                camera_type="ORTHO",
            ),
        )
        base_dir = OUT_ROOT / "baseline" / safe_tag
        base_dir.mkdir(parents=True, exist_ok=True)
        comp = compare_references_to_renders(refs, ren.files, base_dir / "overlays")
        findings = geometry_result_to_findings(geo) + comparison_to_findings(comp)
        for f in findings:
            if f.bbox_2d_norm and f.view_name:
                fidx, _vidx, gb, _bb, _pc = project_bbox_to_3d_surface(
                    mesh_p, ren.cameras_json_path, f.view_name, f.bbox_2d_norm, depth_png_path=ren.get_pass(f.view_name, "depth")
                )
                if fidx:
                    f.affected_face_indices = fidx[:200]
                    f.focus_bounds_gltf = gb
        sc = compute_quality_scorecard(geo, comp, findings, vision_ran=False)
        rep = InspectionReport(
            project_name=name,
            mesh_path=str(mesh_p),
            mesh_sha256=geo.mesh_sha256,
            mesh_version_id=geo.mesh_sha256[:12],
            asset_category=cat,
            inspection_mode="baseline_v2_deterministic",
            render_cache_dir=str(ren.output_dir),
            render_resolution=resolution,
            rendered_views=ren.files,
            geometry=geo,
            comparison=comp,
            regions=build_default_geometric_regions(mesh_p, cat, geo.mesh_sha256[:12]),
            findings=findings,
            scorecard=sc,
            vision_status="pending",
        )
        export_report_json(rep, base_dir / "report.json")

        # Generate generalizable mid-gray regional crops
        crops = propose_regional_inspection_crops(
            category=cat,
            reference_paths=refs,
            render_result=ren,
            output_dir=OUT_ROOT / "crops" / safe_tag,
            comparison=comp,
        )
        crops_meta = [
            {
                "region_label": c.region_label,
                "view_name": c.view_name,
                "crop_bbox_norm_render": c.crop_bbox_norm_render,
                "crop_bbox_norm_ref": c.crop_bbox_norm_ref,
                "clay_crop_path": str(c.clay_crop_path),
                "ref_crop_path": str(c.ref_crop_path) if c.ref_crop_path else "",
                "paired_group": c.paired_group,
                "rationale": c.rationale,
            }
            for c in crops
        ]
        (base_dir / "crops_meta.json").write_text(json.dumps(crops_meta, indent=2), encoding="utf-8")
        print(
            f"  rendered in {ren.duration_seconds:.2f}s (cache_hit={ren.cache_hit}) | "
            f"mean_iou={comp.mean_silhouette_iou} | crops={len(crops)} "
            f"({[(c.region_label, c.view_name) for c in crops]})",
            flush=True,
        )

        # Pair old v1 render vs new v2 render for visual verification grid
        old_rep_p = OLD_AUDIT_ROOT / safe_tag / "report.json"
        if old_rep_p.exists():
            old_rep = InspectionReport.model_validate_json(old_rep_p.read_text(encoding="utf-8"))
            old_f = old_rep.rendered_views.get("front", {}).get("clay")
            new_f = ren.files.get("front", {}).get("clay")
            if old_f and new_f and Path(old_f).exists() and Path(new_f).exists():
                comparison_pairs.append((f"{name} (FRONT)", Path(old_f), Path(new_f)))
            if name == "Treasure Chest Test":
                for side in ("left", "right"):
                    os_p = old_rep.rendered_views.get(side, {}).get("clay")
                    ns_p = ren.files.get(side, {}).get("clay")
                    if os_p and ns_p and Path(os_p).exists() and Path(ns_p).exists():
                        comparison_pairs.append((f"Chest ({side.upper()})", Path(os_p), Path(ns_p)))

    if comparison_pairs:
        tile = 340
        pad = 12
        hdr = 28
        cols = 2
        rows = len(comparison_pairs)
        sheet = Image.new("RGB", (cols * tile + (cols + 1) * pad, rows * (tile + hdr) + (rows + 1) * pad), (32, 34, 38))
        draw = ImageDraw.Draw(sheet)
        for r_idx, (label, old_p, new_p) in enumerate(comparison_pairs):
            y = pad + r_idx * (tile + hdr + pad)
            draw.text((pad, y + 6), f"BEFORE v1 Overexposed — {label}", fill=(240, 180, 150))
            draw.text((pad * 2 + tile, y + 6), f"AFTER v2 AgX+AO Sculptural — {label}", fill=(140, 230, 190))
            sheet.paste(_composite_mid_gray(old_p, tile), (pad, y + hdr))
            sheet.paste(_composite_mid_gray(new_p, tile), (pad * 2 + tile, y + hdr))
        out_sheet = OUT_ROOT / "clay_before_after.png"
        sheet.save(out_sheet)
        print(f"Saved side-by-side clay comparison: {out_sheet}", flush=True)


def stage_smoke_qwen3() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    smoke_dir = Path(r"C:\Users\Dylan\.gemini\antigravity\brain\aef7a2ff-d318-4e6a-b6fe-bfb2813b5fb9\scratch\qwen4_smoke")
    single_p = smoke_dir / "single_shapes.png"
    ref_p = smoke_dir / "compare_ref.png"
    ren_p = smoke_dir / "compare_render.png"
    assert single_p.exists() and ref_p.exists() and ren_p.exists(), "Run test_qwen4_vision_smoke.py first to generate synthetic images."

    entry = get_model_entry("qwen3-vl-8b-gguf-q8", models_dir=MODELS_DIR)
    assert entry is not None and entry.installed, "qwen3-vl-8b-gguf-q8 not installed!"

    gpu_mgr = GpuResourceManager(reserve_mb=2048.0)
    base_vram = gpu_mgr.query_vram()
    base_vm = psutil.virtual_memory()
    backend = LlamaCppVisionBackend(context_size=16384)
    mon = _PeakMonitor()
    results: dict[str, Any] = {
        "model_id": entry.model_id,
        "baseline_vram_mb": {"used": base_vram.used_mb, "free": base_vram.free_mb, "total": base_vram.total_mb},
        "baseline_ram_used_mb": round(base_vm.used / (1024**2), 1),
    }

    try:
        mon.start()
        load_info = backend.load_model(entry, MODELS_DIR, context_size=16384, startup_timeout=180.0)
        results["load_info"] = load_info
        print("Qwen3-VL Loaded:", json.dumps(load_info, indent=2), flush=True)

        schema_1 = {
            "type": "object",
            "properties": {
                "shape_count": {"type": "integer"},
                "background_color": {"type": "string"},
                "shapes": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "shape": {"type": "string"},
                            "color": {"type": "string"},
                            "position": {"type": "string"},
                        },
                        "required": ["shape", "color", "position"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["shape_count", "background_color", "shapes"],
            "additionalProperties": False,
        }
        t0 = time.monotonic()
        raw_1 = backend.analyze_images(
            [("Test image", single_p)],
            "You are an objective image analyzer. Respond ONLY with valid JSON matching the schema.",
            "List every geometric shape visible in the image, including its color, shape type, and position (e.g., top-left, center, bottom-right), plus total count and background color.",
            json_schema=schema_1,
            max_tokens=512,
            temperature=0.1,
            presence_penalty=0.0,
        )
        t1_s = round(time.monotonic() - t0, 3)
        results["test1_single_image"] = {
            "inference_seconds": t1_s,
            "usage": dict(backend.last_usage),
            "server_rss_mb": backend.process_memory_mb(),
            "raw": raw_1,
        }
        print(f"\n[QWEN3 SMOKE 1: {t1_s}s] {raw_1}\nusage={backend.last_usage}", flush=True)

        schema_2 = {
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "differences": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string"},
                            "location": {"type": "string"},
                            "description": {"type": "string"},
                        },
                        "required": ["type", "location", "description"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["summary", "differences"],
            "additionalProperties": False,
        }
        t0 = time.monotonic()
        raw_2 = backend.analyze_images(
            [("Image A - Reference", ref_p), ("Image B - Candidate render", ren_p)],
            "You are an objective visual comparison assistant. Respond ONLY with valid JSON matching the schema.",
            "Compare Image A (Reference) and Image B (Candidate render). Report every geometric difference between Image B and Image A without guessing or inventing differences.",
            json_schema=schema_2,
            max_tokens=768,
            temperature=0.1,
            presence_penalty=0.0,
        )
        t2_s = round(time.monotonic() - t0, 3)
        results["test2_two_image_compare"] = {
            "inference_seconds": t2_s,
            "usage": dict(backend.last_usage),
            "server_rss_mb": backend.process_memory_mb(),
            "raw": raw_2,
        }
        print(f"\n[QWEN3 SMOKE 2: {t2_s}s] {raw_2}\nusage={backend.last_usage}", flush=True)

        mon.stop()
        results["peak_vram_used_mb"] = round(mon.peak_vram_used_mb, 1)
        results["min_vram_free_mb"] = round(mon.min_vram_free_mb, 1)
        results["peak_sys_ram_used_mb"] = round(mon.peak_sys_ram_used_mb, 1)
    finally:
        mon.stop()
        backend.shutdown()
        time.sleep(1.5)
        post = gpu_mgr.query_vram()
        results["post_shutdown_vram_mb"] = {"used": post.used_mb, "free": post.free_mb, "total": post.total_mb}
        out_p = OUT_ROOT / "qwen3_smoke_results.json"
        out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved Qwen3 smoke results: {out_p} | post VRAM used={post.used_mb:.0f} MiB", flush=True)


def _summarize_outcome(out) -> dict[str, Any]:
    loc_3d = sum(1 for f in out.findings if f.affected_face_indices)
    bbox_cnt = sum(1 for f in out.findings if f.bbox_2d_norm is not None)
    return {
        "status": "completed",
        "inference_seconds": out.inference_seconds,
        "prompt_tokens": out.prompt_tokens,
        "completion_tokens": out.completion_tokens,
        "retries_used": out.retries_used,
        "grammar_fallback_used": out.grammar_fallback_used,
        "server_rss_mb": out.peak_ram_mb,
        "completeness_label": out.completeness_label,
        "summary": out.summary,
        "findings_count": len(out.findings),
        "regions_count": len(out.regions),
        "bbox_findings_count": bbox_cnt,
        "localized_3d_findings": loc_3d,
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
            for f in out.findings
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
            for r in out.regions
        ],
    }


def stage_benchmark(model_key: str) -> None:
    model_id = MODEL_TAGS[model_key]
    entry = get_model_entry(model_id, models_dir=MODELS_DIR)
    assert entry is not None and entry.installed, f"Model '{model_id}' not installed!"

    gpu_mgr = GpuResourceManager(reserve_mb=2048.0)
    base_vram = gpu_mgr.query_vram()
    model_out = OUT_ROOT / model_key
    model_out.mkdir(parents=True, exist_ok=True)
    print(f"\n========== BENCHMARK MODEL: {model_key} ({model_id}) ==========", flush=True)
    print(f"Baseline VRAM: used={base_vram.used_mb:.0f} MiB, free={base_vram.free_mb:.0f} MiB", flush=True)

    backend = LlamaCppVisionBackend(context_size=16384)
    inspector = VisionInspector(backend, max_retries=2)
    mon = _PeakMonitor()
    summary: dict[str, Any] = {
        "model_key": model_key,
        "model_id": model_id,
        "baseline_vram_mb": {"used": base_vram.used_mb, "free": base_vram.free_mb, "total": base_vram.total_mb},
        "projects": [],
    }

    try:
        mon.start()
        load_info = backend.load_model(entry, MODELS_DIR, context_size=16384, startup_timeout=180.0)
        summary["load_info"] = load_info
        print("Loaded:", json.dumps(load_info, indent=2), flush=True)

        for name, cat in PROJECT_SPECS:
            safe_tag = name.lower().replace(" ", "_")
            base_dir = OUT_ROOT / "baseline" / safe_tag
            base_report = InspectionReport.model_validate_json((base_dir / "report.json").read_text(encoding="utf-8"))
            render_res = _load_render_result_from_report(base_report)
            mesh_p, refs = _load_project_refs_and_mesh(name)
            crops_meta = json.loads((base_dir / "crops_meta.json").read_text(encoding="utf-8"))
            crops = [
                RegionalCropSpec(
                    region_label=m["region_label"],
                    view_name=m["view_name"],
                    crop_bbox_norm_render=m["crop_bbox_norm_render"],
                    crop_bbox_norm_ref=m["crop_bbox_norm_ref"],
                    clay_crop_path=Path(m["clay_crop_path"]),
                    ref_crop_path=Path(m["ref_crop_path"]) if m["ref_crop_path"] else None,
                    paired_group=m.get("paired_group", ""),
                    rationale=m.get("rationale", ""),
                )
                for m in crops_meta
            ]

            proj_out = model_out / safe_tag
            proj_out.mkdir(parents=True, exist_ok=True)
            print(f"\n--- [{model_key}] {name} ({cat.value}) ---", flush=True)
            proj_rec: dict[str, Any] = {"project": name, "category": cat.value}

            all_ai_findings = []
            all_ai_regions = []
            global_out = None
            regional_out = None

            # Strategy A: Global blind inspection
            try:
                global_out = inspector.inspect_asset(
                    entry=entry,
                    models_dir=MODELS_DIR,
                    category=cat,
                    reference_paths=refs,
                    render_result=render_res,
                    mesh_path=mesh_p,
                    geometry_summary=base_report.geometry,
                    gpu_manager=None,
                )
                (proj_out / "global_raw.txt").write_text(global_out.raw_response, encoding="utf-8")
                proj_rec["global"] = _summarize_outcome(global_out)
                all_ai_findings.extend(global_out.findings)
                all_ai_regions.extend(global_out.regions)
                print(
                    f"  GLOBAL  : {global_out.inference_seconds:.2f}s | tok={global_out.prompt_tokens}/{global_out.completion_tokens} | "
                    f"retries={global_out.retries_used} | gfb={global_out.grammar_fallback_used} | "
                    f"comp={global_out.completeness_label} | findings={len(global_out.findings)}",
                    flush=True,
                )
            except Exception as exc:
                proj_rec["global"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
                print(f"  GLOBAL  ERROR: {type(exc).__name__}: {exc}", flush=True)

            # Strategy B: Targeted generalizable regional crop inspection
            try:
                regional_out = inspector.inspect_regional_crops(
                    entry=entry,
                    models_dir=MODELS_DIR,
                    category=cat,
                    crops=crops,
                    render_result=render_res,
                    mesh_path=mesh_p,
                    geometry_summary=base_report.geometry,
                )
                (proj_out / "regional_raw.txt").write_text(regional_out.raw_response, encoding="utf-8")
                proj_rec["regional"] = _summarize_outcome(regional_out)
                all_ai_findings.extend(regional_out.findings)
                all_ai_regions.extend(regional_out.regions)
                print(
                    f"  REGIONAL: {regional_out.inference_seconds:.2f}s | tok={regional_out.prompt_tokens}/{regional_out.completion_tokens} | "
                    f"retries={regional_out.retries_used} | gfb={regional_out.grammar_fallback_used} | "
                    f"comp={regional_out.completeness_label} | findings={len(regional_out.findings)}",
                    flush=True,
                )
            except Exception as exc:
                proj_rec["regional"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
                print(f"  REGIONAL ERROR: {type(exc).__name__}: {exc}", flush=True)

            merged_findings = list(base_report.findings) + all_ai_findings
            merged_regions = list(base_report.regions) + all_ai_regions
            sc = compute_quality_scorecard(
                base_report.geometry,
                base_report.comparison,
                merged_findings,
                vision_ran=bool(global_out or regional_out),
            )
            full_rep = base_report.model_copy(
                update={
                    "inspection_mode": f"milestone3e_v2_{model_key}",
                    "findings": merged_findings,
                    "regions": merged_regions,
                    "scorecard": sc,
                    "vision_status": "completed" if (global_out and regional_out) else "partial",
                    "vision_model_id": model_id,
                    "vision_backend_id": backend.backend_id,
                    "vision_summary": (global_out.summary if global_out else "") or (regional_out.summary if regional_out else ""),
                    "vision_load_seconds": float(load_info.get("load_seconds", 0.0)),
                    "vision_inference_seconds": round(
                        (global_out.inference_seconds if global_out else 0.0)
                        + (regional_out.inference_seconds if regional_out else 0.0),
                        3,
                    ),
                }
            )
            export_report_json(full_rep, proj_out / "report.json")
            export_report_html(full_rep, proj_out / "report.html")
            proj_rec["scorecard"] = {
                d.get("label", d.get("key")): d.get("display_text")
                for d in sc.model_dump().get("indicators", [])
            }
            proj_rec["report_html"] = str(proj_out / "report.html")
            summary["projects"].append(proj_rec)

        mon.stop()
        summary["peak_vram_used_mb"] = round(mon.peak_vram_used_mb, 1)
        summary["min_vram_free_mb"] = round(mon.min_vram_free_mb, 1)
        summary["peak_sys_ram_used_mb"] = round(mon.peak_sys_ram_used_mb, 1)
        print(
            f"\n[{model_key}] GLOBAL PEAKS: VRAM used={mon.peak_vram_used_mb:.0f} MiB "
            f"(min free={mon.min_vram_free_mb:.0f} MiB) | RAM used={mon.peak_sys_ram_used_mb:.0f} MiB",
            flush=True,
        )
    finally:
        mon.stop()
        backend.shutdown()
        time.sleep(1.5)
        post = gpu_mgr.query_vram()
        summary["post_shutdown_vram_mb"] = {"used": post.used_mb, "free": post.free_mb, "total": post.total_mb}
        out_sum = model_out / "summary.json"
        out_sum.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Post-shutdown VRAM used={post.used_mb:.0f} MiB | Saved: {out_sum}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["render", "smoke", "qwen4", "qwen3", "all"], default="all")
    parser.add_argument("--resolution", type=int, choices=[512, 1024], default=1024)
    args = parser.parse_args()

    if args.stage in ("render", "all"):
        stage_render(resolution=args.resolution)
    if args.stage in ("smoke", "all"):
        stage_smoke_qwen3()
    if args.stage in ("qwen4", "all"):
        stage_benchmark("qwen4")
    if args.stage in ("qwen3", "all"):
        stage_benchmark("qwen3")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
