"""Comprehensive Milestone 3E validation for 3-Stage Observe-Then-Compare on Qwen3-VL-8B Q8_0.

Batteries:
  --stage render    : Re-render 4 read-only projects with v3 symmetric side-fill clay lighting
                      (pipeline_version=3, 1024px) & build clay_v2_vs_v3.png
  --stage synthetic : Procedurally generate 4 unseen synthetic 3D Blender assets
                      (clean negative control + intentional asymmetry, missing component,
                      duplicated asymmetric component, fused geometry)
  --stage validate  : Run all 4 batteries using Qwen3-VL-8B Q8_0 (1 reused server session):
                        A. Blind 4-project benchmarks + warm ObservationCache rerun on Chest
                        B. Clean negative controls (synthetic unchanged + Scout Head self-check)
                        C. Unseen synthetic generalization variations (blind)
                        D. Controlled ablation diagnostics (Chest L/R: 10-img, 4-img, 1-img text, 1-img JSON)

STRICTLY READ-ONLY against H:\\Forge3D\\Projects\\* and all user configs/models.
Writes all outputs under artifact scratch\\milestone3e_v3\\.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import psutil
from PIL import Image, ImageDraw

from forge3d.core.models import AssetCategory
from forge3d.hardware.gpu_manager import GpuResourceManager
from forge3d.inspection.comparison import compare_references_to_renders, comparison_to_findings
from forge3d.inspection.exporter import export_report_html, export_report_json
from forge3d.inspection.geometry import GeometryCheckConfig, geometry_result_to_findings, inspect_mesh_geometry
from forge3d.inspection.regions import build_default_geometric_regions, project_bbox_to_3d_surface
from forge3d.inspection.renderer import (
    CORE_ORTHO_VIEWS,
    InspectionRenderConfig,
    InspectionRenderResult,
    render_inspection_for_mesh,
)
from forge3d.inspection.schemas import InspectionReport
from forge3d.inspection.scoring import compute_quality_scorecard
from forge3d.models.catalog import get_model_entry
from forge3d.vision.backends.llamacpp_backend import LlamaCppVisionBackend
from forge3d.vision.inspector import VisionInspector
from forge3d.vision.observe_compare import (
    ObservationCache,
    SingleImageObservation,
    observe_single_image,
)

V2_ROOT = Path(r"C:\Users\Dylan\.gemini\antigravity\brain\aef7a2ff-d318-4e6a-b6fe-bfb2813b5fb9\scratch\milestone3e_v2")
OUT_ROOT = Path(r"C:\Users\Dylan\.gemini\antigravity\brain\aef7a2ff-d318-4e6a-b6fe-bfb2813b5fb9\scratch\milestone3e_v3")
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


def _composite_mid_gray(path: Path, size: int = 340) -> Image.Image:
    with Image.open(path) as im:
        rgba = im.convert("RGBA")
        canvas = Image.new("RGBA", rgba.size, (128, 128, 128, 255))
        return Image.alpha_composite(canvas, rgba).convert("RGB").resize((size, size), Image.Resampling.LANCZOS)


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


def _load_render_result(base_report: InspectionReport) -> InspectionRenderResult:
    cache_dir = Path(base_report.render_cache_dir)
    cam_json = cache_dir / "cameras.json"
    cam_data = json.loads(cam_json.read_text(encoding="utf-8"))
    return InspectionRenderResult(
        cache_key=cache_dir.name,
        output_dir=cache_dir,
        cameras_json_path=cam_json,
        resolution=base_report.render_resolution or 1024,
        views=list(base_report.rendered_views.keys()),
        passes=list(next(iter(base_report.rendered_views.values())).keys()) if base_report.rendered_views else [],
        files=base_report.rendered_views,
        cameras=cam_data.get("cameras", {}),
        normalization=cam_data.get("normalization", {}),
    )


def stage_render(resolution: int = 1024) -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    pairs: list[tuple[str, Path, Path]] = []

    for name, cat in PROJECT_SPECS:
        safe = name.lower().replace(" ", "_")
        mesh_p, refs = _load_project_refs_and_mesh(name)
        print(f"=== RENDER v3 ({resolution}px): {name} ===", flush=True)
        geo = inspect_mesh_geometry(mesh_p, config=GeometryCheckConfig(check_self_intersections=True))
        ren = render_inspection_for_mesh(
            mesh_p,
            BLENDER_EXE,
            OUT_ROOT / "renders" / safe,
            config=InspectionRenderConfig(
                views=list(CORE_ORTHO_VIEWS) + ["front_left_3q", "front_right_3q"],
                passes=["clay", "silhouette", "depth", "normal"],
                resolution=resolution,
                camera_type="ORTHO",
            ),
        )
        base_dir = OUT_ROOT / "baseline" / safe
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
            inspection_mode="baseline_v3_deterministic",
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
        print(f"  done in {ren.duration_seconds:.2f}s (cache_hit={ren.cache_hit}) | mean_iou={comp.mean_silhouette_iou}", flush=True)

        v2_json = V2_ROOT / "baseline" / safe / "report.json"
        if v2_json.exists():
            v2_rep = InspectionReport.model_validate_json(v2_json.read_text(encoding="utf-8"))
            views_cmp = ("front", "left", "right") if name == "Treasure Chest Test" else ("front",)
            for vw in views_cmp:
                o_p = v2_rep.rendered_views.get(vw, {}).get("clay")
                n_p = ren.files.get(vw, {}).get("clay")
                if o_p and n_p and Path(o_p).exists() and Path(n_p).exists():
                    pairs.append((f"{name} ({vw.upper()})", Path(o_p), Path(n_p)))

    if pairs:
        tile, pad, hdr = 340, 12, 28
        sheet = Image.new("RGB", (2 * tile + 3 * pad, len(pairs) * (tile + hdr) + (len(pairs) + 1) * pad), (32, 34, 38))
        draw = ImageDraw.Draw(sheet)
        for idx, (lbl, op, np_p) in enumerate(pairs):
            y = pad + idx * (tile + hdr + pad)
            draw.text((pad, y + 6), f"v2 Clay (Single Fill) — {lbl}", fill=(240, 200, 150))
            draw.text((pad * 2 + tile, y + 6), f"v3 Clay (Symmetric Side-Fill) — {lbl}", fill=(140, 235, 195))
            sheet.paste(_composite_mid_gray(op, tile), (pad, y + hdr))
            sheet.paste(_composite_mid_gray(np_p, tile), (pad * 2 + tile, y + hdr))
        out_p = OUT_ROOT / "clay_v2_vs_v3.png"
        sheet.save(out_p)
        print(f"Saved clay comparison: {out_p}", flush=True)


_BLENDER_SYNTH_SCRIPT = r"""
import json, sys
from pathlib import Path
addon_parent = sys.argv[-2]
out_root = Path(sys.argv[-1]).resolve()
if addon_parent not in sys.path:
    sys.path.insert(0, addon_parent)
import bpy
from forge3d_bridge import inspection_render

def make_mat(name, rgba, rough=0.45):
    m = bpy.data.materials.new(name)
    nt = getattr(m, "node_tree", None)
    if nt is None:
        m.use_nodes = True
        nt = m.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = rough
    return m

def add_box(name, loc, scale, mat):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    o = bpy.context.active_object
    o.name = name
    o.scale = scale
    o.data.materials.append(mat)
    return o

def add_cyl(name, loc, radius, depth, rot_euler, mat):
    bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=radius, depth=depth, location=loc, rotation=rot_euler)
    o = bpy.context.active_object
    o.name = name
    o.data.materials.append(mat)
    return o

def build_scene(kind, is_ref):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    m_body = make_mat("Body", (0.25, 0.35, 0.48, 1.0))
    m_accent = make_mat("Accent", (0.85, 0.55, 0.20, 1.0))
    m_green = make_mat("Green", (0.20, 0.72, 0.42, 1.0))
    m_red = make_mat("Red", (0.80, 0.24, 0.22, 1.0))

    # Base housing shared by all variants
    add_box("Body", (0.0, 0.0, 0.45), (0.85, 0.65, 0.75), m_body)
    add_box("TrimBand", (0.0, 0.0, 0.45), (0.88, 0.68, 0.10), m_accent)

    if kind == "clean_asym_control":
        # Intentional left-only (+X) side antenna — IDENTICAL in ref and clay
        add_cyl("LeftAntenna", (0.52, 0.0, 0.62), 0.12, 0.26, (0.0, 1.5708, 0.0), m_red)
        add_cyl("FrontKnob", (0.0, -0.38, 0.45), 0.11, 0.12, (1.5708, 0.0, 0.0), m_accent)
    elif kind == "missing_component":
        # Top turret present ONLY in reference, missing in candidate clay
        if is_ref:
            add_box("TopTurret", (0.0, 0.0, 1.02), (0.34, 0.34, 0.38), m_red)
        add_cyl("FrontKnob", (0.0, -0.38, 0.45), 0.11, 0.12, (1.5708, 0.0, 0.0), m_accent)
    elif kind == "duplicated_asymmetry":
        # Side boss ONLY on anatomical left (+X) in ref, duplicated on BOTH sides in candidate clay
        add_cyl("LeftBoss", (0.50, 0.0, 0.62), 0.15, 0.16, (0.0, 1.5708, 0.0), m_green)
        if not is_ref:
            add_cyl("RightBossDup", (-0.50, 0.0, 0.62), 0.15, 0.16, (0.0, 1.5708, 0.0), m_green)
        add_cyl("FrontKnob", (0.0, -0.38, 0.45), 0.10, 0.10, (1.5708, 0.0, 0.0), m_accent)
    elif kind == "fused_geometry":
        # 3 clearly separated vertical prongs on front in ref; fused solid wide block in candidate clay
        if is_ref:
            for x in (-0.24, 0.0, 0.24):
                add_box(f"Prong_{x}", (x, -0.44, 0.56), (0.10, 0.24, 0.38), m_accent)
        else:
            add_box("FusedProngs", (0.0, -0.44, 0.56), (0.58, 0.24, 0.38), m_accent)

variants = ["clean_asym_control", "missing_component", "duplicated_asymmetry", "fused_geometry"]
for kind in variants:
    kdir = out_root / kind
    kdir.mkdir(parents=True, exist_ok=True)
    # 1. Reference (colored original_material)
    build_scene(kind, is_ref=True)
    bpy.context.view_layer.update()
    inspection_render.render_inspection_suite(
        output_dir=str(kdir / "ref_renders"),
        views=["front", "back", "left", "right"],
        passes=["original_material"],
        resolution=512,
        camera_type="ORTHO",
        transparent_bg=True,
    )
    # 2. Candidate mesh + neutral clay renders
    build_scene(kind, is_ref=False)
    bpy.context.view_layer.update()
    bpy.ops.export_scene.gltf(filepath=str(kdir / "candidate.glb"), export_format="GLB")
    inspection_render.render_inspection_suite(
        output_dir=str(kdir / "clay_renders"),
        views=["front", "back", "left", "right"],
        passes=["clay", "silhouette", "depth", "normal"],
        resolution=512,
        camera_type="ORTHO",
        transparent_bg=True,
    )
print("SYNTH_OK", flush=True)
"""


def stage_synthetic() -> None:
    sdir = OUT_ROOT / "synthetic"
    sdir.mkdir(parents=True, exist_ok=True)
    addon_parent = str(Path(__file__).resolve().parents[1] / "blender_addon")
    with tempfile.TemporaryDirectory(prefix="forge3d_synth_") as td:
        sp = Path(td) / "build_synth.py"
        sp.write_text(_BLENDER_SYNTH_SCRIPT, encoding="utf-8")
        proc = subprocess.run(
            [BLENDER_EXE, "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(sp), "--", addon_parent, str(sdir)],
            capture_output=True,
            text=True,
            timeout=240,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Synthetic generation failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
    print(f"Generated 4 unseen synthetic 3D variations under {sdir}", flush=True)


def _summarize_oc(out) -> dict[str, Any]:
    v_counts: dict[str, int] = {}
    for vr in out.verification_records:
        v_counts[vr.verdict] = v_counts.get(vr.verdict, 0) + 1
    return {
        "summary": out.summary,
        "completeness_label": out.completeness_label,
        "load_seconds": out.load_seconds,
        "stage1_seconds": out.stage1_seconds,
        "stage2_seconds": out.stage2_seconds,
        "stage3_seconds": out.stage3_seconds,
        "total_inference_seconds": out.inference_seconds,
        "cache_hits": out.cache_hits,
        "cache_misses": out.cache_misses,
        "prompt_tokens": out.prompt_tokens,
        "completion_tokens": out.completion_tokens,
        "retries_used": out.retries_used,
        "grammar_fallback_used": out.grammar_fallback_used,
        "observation_count": len(out.observations),
        "deterministic_diff_count": len(out.deterministic_diffs),
        "deterministic_diffs": [d.model_dump() for d in out.deterministic_diffs],
        "verification_verdict_counts": v_counts,
        "verification_records": [r.model_dump() for r in out.verification_records],
        "final_findings_count": len(out.findings),
        "localized_3d_findings": sum(1 for f in out.findings if f.affected_face_indices),
        "bbox_findings": sum(1 for f in out.findings if f.bbox_2d_norm is not None),
        "findings": [
            {
                "category": f.category,
                "region_label": f.region_label,
                "view_name": f.view_name,
                "severity": f.severity.value,
                "confidence": f.confidence,
                "verification_status": f.verification_status,
                "insufficient_evidence": f.insufficient_evidence,
                "bbox_2d_norm": f.bbox_2d_norm,
                "localized_face_count": len(f.affected_face_indices),
                "description": f.description,
                "evidence_provenance": f.evidence_provenance,
            }
            for f in out.findings
        ],
    }


def stage_validate() -> None:
    entry = get_model_entry("qwen3-vl-8b-gguf-q8", models_dir=MODELS_DIR)
    assert entry is not None and entry.installed, "qwen3-vl-8b-gguf-q8 not installed!"

    gpu_mgr = GpuResourceManager(reserve_mb=2048.0)
    base_vram = gpu_mgr.query_vram()
    backend = LlamaCppVisionBackend(context_size=16384)
    inspector = VisionInspector(backend, max_retries=2)
    mon = _PeakMonitor()
    report_all: dict[str, Any] = {
        "model_id": entry.model_id,
        "baseline_vram_mb": {"used": base_vram.used_mb, "free": base_vram.free_mb, "total": base_vram.total_mb},
        "battery_a_blind_benchmarks": [],
        "battery_a_warm_cache_rerun": {},
        "battery_b_negative_controls": [],
        "battery_c_unseen_synthetic": [],
        "battery_d_ablation_diagnostics": {},
    }

    try:
        mon.start()
        load_info = backend.load_model(entry, MODELS_DIR, context_size=16384, startup_timeout=180.0)
        report_all["load_info"] = load_info
        print("Loaded Qwen3-VL-8B Q8_0:", json.dumps(load_info, indent=2), flush=True)

        # ---- BATTERY A: Blind 4-project benchmark suite ----
        print("\n=== BATTERY A: BLIND 4-PROJECT BENCHMARKS (Observe-Then-Compare) ===", flush=True)
        for name, cat in PROJECT_SPECS:
            safe = name.lower().replace(" ", "_")
            base_rep = InspectionReport.model_validate_json((OUT_ROOT / "baseline" / safe / "report.json").read_text(encoding="utf-8"))
            ren = _load_render_result(base_rep)
            mesh_p, refs = _load_project_refs_and_mesh(name)
            p_cache = OUT_ROOT / "oc_cache" / safe
            p_out = OUT_ROOT / "benchmarks" / safe
            p_out.mkdir(parents=True, exist_ok=True)
            print(f"  Running {name} ({cat.value})...", flush=True)
            out = inspector.inspect_asset_observe_compare(
                entry=entry,
                models_dir=MODELS_DIR,
                category=cat,
                reference_paths=refs,
                render_result=ren,
                mesh_path=mesh_p,
                geometry_summary=base_rep.geometry,
                comparison=base_rep.comparison,
                blender_executable=BLENDER_EXE,
                cache_dir=p_cache,
                enable_closeup_renders=False,  # Keep native 1024px crops for fair speed comparison
            )
            merged_f = list(base_rep.findings) + list(out.findings)
            merged_r = list(base_rep.regions) + list(out.regions)
            sc = compute_quality_scorecard(base_rep.geometry, base_rep.comparison, merged_f, vision_ran=True)
            full_rep = base_rep.model_copy(
                update={
                    "inspection_mode": "observe_then_compare_v3",
                    "findings": merged_f,
                    "regions": merged_r,
                    "scorecard": sc,
                    "vision_status": "completed",
                    "vision_model_id": entry.model_id,
                    "vision_backend_id": backend.backend_id,
                    "vision_load_seconds": float(load_info.get("load_seconds", 0.0)),
                    "vision_inference_seconds": out.inference_seconds,
                }
            )
            export_report_json(full_rep, p_out / "report.json")
            export_report_html(full_rep, p_out / "report.html")
            rec = {"project": name, "category": cat.value, **_summarize_oc(out), "report_html": str(p_out / "report.html")}
            report_all["battery_a_blind_benchmarks"].append(rec)
            print(
                f"    DONE: s1={out.stage1_seconds:.1f}s s2={out.stage2_seconds:.1f}s s3={out.stage3_seconds:.1f}s "
                f"| findings={len(out.findings)} | verdicts={rec['verification_verdict_counts']} "
                f"| cache={out.cache_hits}h/{out.cache_misses}m | comp={out.completeness_label}",
                flush=True,
            )

            # Warm cache effectiveness rerun on Treasure Chest Test
            if name == "Treasure Chest Test":
                out_warm = inspector.inspect_asset_observe_compare(
                    entry=entry,
                    models_dir=MODELS_DIR,
                    category=cat,
                    reference_paths=refs,
                    render_result=ren,
                    mesh_path=mesh_p,
                    geometry_summary=base_rep.geometry,
                    comparison=base_rep.comparison,
                    cache_dir=p_cache,
                    enable_closeup_renders=False,
                )
                report_all["battery_a_warm_cache_rerun"] = {
                    "project": name,
                    "cold_total_s": out.inference_seconds,
                    "warm_total_s": out_warm.inference_seconds,
                    "warm_stage1_s": out_warm.stage1_seconds,
                    "warm_cache_hits": out_warm.cache_hits,
                    "warm_cache_misses": out_warm.cache_misses,
                }
                print(
                    f"    WARM CACHE RERUN: {out.inference_seconds:.1f}s -> {out_warm.inference_seconds:.1f}s "
                    f"(hits={out_warm.cache_hits}, misses={out_warm.cache_misses})",
                    flush=True,
                )

        # ---- BATTERY B: Clean Negative Control (Scout Head identical clay self-check) ----
        print("\n=== BATTERY B: NEGATIVE CONTROL (Scout Head Self-Check) ===", flush=True)
        sh_base = InspectionReport.model_validate_json((OUT_ROOT / "baseline" / "scout_head_test" / "report.json").read_text(encoding="utf-8"))
        sh_ren = _load_render_result(sh_base)
        sh_self_refs = {v: Path(sh_ren.files[v]["clay"]) for v in ("front", "back", "left", "right") if v in sh_ren.files}
        out_neg = inspector.inspect_asset_observe_compare(
            entry=entry,
            models_dir=MODELS_DIR,
            category=AssetCategory.CHARACTER,
            reference_paths=sh_self_refs,
            render_result=sh_ren,
            mesh_path=Path(sh_base.mesh_path),
            geometry_summary=sh_base.geometry,
            cache_dir=OUT_ROOT / "oc_cache" / "neg_scout_head_self",
            enable_closeup_renders=False,
        )
        report_all["battery_b_negative_controls"].append({"name": "scout_head_identical_clay_self", **_summarize_oc(out_neg)})
        print(f"  Scout Head Self-Check: findings={len(out_neg.findings)} | verdicts={report_all['battery_b_negative_controls'][-1]['verification_verdict_counts']}", flush=True)

        # ---- BATTERY C: Unseen Synthetic 3D Generalization Variations ----
        print("\n=== BATTERY C: UNSEEN SYNTHETIC 3D VARIATIONS ===", flush=True)
        for kind in ("clean_asym_control", "missing_component", "duplicated_asymmetry", "fused_geometry"):
            kdir = OUT_ROOT / "synthetic" / kind
            clay_cam = json.loads((kdir / "clay_renders" / "cameras.json").read_text(encoding="utf-8"))
            s_ren = InspectionRenderResult(
                cache_key=kind,
                output_dir=kdir / "clay_renders",
                cameras_json_path=kdir / "clay_renders" / "cameras.json",
                resolution=512,
                views=list(clay_cam["views"]),
                passes=list(clay_cam["passes"]),
                files=clay_cam["files"],
                cameras=clay_cam["cameras"],
                normalization=clay_cam["normalization"],
            )
            s_refs = {v: kdir / "ref_renders" / f"{v}_original_material.png" for v in ("front", "back", "left", "right")}
            s_geo = inspect_mesh_geometry(kdir / "candidate.glb")
            s_comp = compare_references_to_renders(s_refs, s_ren.files, kdir / "overlays")
            out_s = inspector.inspect_asset_observe_compare(
                entry=entry,
                models_dir=MODELS_DIR,
                category=AssetCategory.PROP,
                reference_paths=s_refs,
                render_result=s_ren,
                mesh_path=kdir / "candidate.glb",
                geometry_summary=s_geo,
                comparison=s_comp,
                cache_dir=OUT_ROOT / "oc_cache" / f"synth_{kind}",
                enable_closeup_renders=False,
            )
            rec_s = {"variant": kind, **_summarize_oc(out_s)}
            report_all["battery_c_unseen_synthetic"].append(rec_s)
            print(
                f"  [{kind}] findings={len(out_s.findings)} | verdicts={rec_s['verification_verdict_counts']} "
                f"| diffs={[d.kind for d in out_s.deterministic_diffs]}",
                flush=True,
            )

        # ---- BATTERY D: Controlled Diagnostic Ablation (Chest L/R only) ----
        print("\n=== BATTERY D: DIAGNOSTIC ABLATION (Treasure Chest L/R) ===", flush=True)
        _, c_refs = _load_project_refs_and_mesh("Treasure Chest Test")
        c_base = InspectionReport.model_validate_json((OUT_ROOT / "baseline" / "treasure_chest_test" / "report.json").read_text(encoding="utf-8"))
        c_ren = _load_render_result(c_base)
        cl_p = c_ren.get_pass("left", "clay")
        cr_p = c_ren.get_pass("right", "clay")
        rl_p = c_refs["left"]
        rr_p = c_refs["right"]

        q_direct = "For each image, state whether there is a diamond-shaped emblem/gemstone in the upper arch above the circular ring handle, and whether horizontal plank grooves are clearly visible."
        ans_4img = backend.analyze_images(
            [("Image 1 - Ref Left", rl_p), ("Image 2 - Ref Right", rr_p), ("Image 3 - Clay Left", cl_p), ("Image 4 - Clay Right", cr_p)],
            "You are a precise visual observer.",
            q_direct,
            json_schema=None,
            max_tokens=300,
            temperature=0.1,
            presence_penalty=0.0,
        )
        ans_1img_text = {}
        for lbl, p in [("ref_left", rl_p), ("ref_right", rr_p), ("clay_left", cl_p), ("clay_right", cr_p)]:
            ans_1img_text[lbl] = backend.analyze_images(
                [(lbl, p)],
                "You are a precise visual observer.",
                "Look strictly at this single image. Is there a diamond-shaped emblem/gemstone in the upper arch above the circular ring handle? Are horizontal plank grooves clearly visible?",
                json_schema=None,
                max_tokens=200,
                temperature=0.1,
                presence_penalty=0.0,
            )
        # Also pull Stage 1 JSON answers directly from Chest Battery A observations
        chest_a = next((x for x in report_all["battery_a_blind_benchmarks"] if x["project"] == "Treasure Chest Test"), {})
        report_all["battery_d_ablation_diagnostics"] = {
            "4_image_paired_plain_text": ans_4img,
            "1_image_isolated_plain_text": ans_1img_text,
            "1_image_stage1_json_summary_note": "See battery_a_blind_benchmarks[Treasure Chest Test].deterministic_diffs & observations.",
            "chest_v3_det_diffs": chest_a.get("deterministic_diffs", []),
        }

        mon.stop()
        report_all["peak_vram_used_mb"] = round(mon.peak_vram_used_mb, 1)
        report_all["min_vram_free_mb"] = round(mon.min_vram_free_mb, 1)
        report_all["peak_sys_ram_used_mb"] = round(mon.peak_sys_ram_used_mb, 1)
        print(
            f"\nGLOBAL PEAKS: VRAM used={mon.peak_vram_used_mb:.0f} MiB (min free={mon.min_vram_free_mb:.0f} MiB) "
            f"| RAM used={mon.peak_sys_ram_used_mb:.0f} MiB",
            flush=True,
        )
    finally:
        mon.stop()
        backend.shutdown()
        time.sleep(1.5)
        post = gpu_mgr.query_vram()
        report_all["post_shutdown_vram_mb"] = {"used": post.used_mb, "free": post.free_mb, "total": post.total_mb}
        out_p = OUT_ROOT / "validation_summary.json"
        out_p.write_text(json.dumps(report_all, indent=2), encoding="utf-8")
        print(f"Post-shutdown VRAM used={post.used_mb:.0f} MiB | Saved: {out_p}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["render", "synthetic", "validate", "all"], default="all")
    parser.add_argument("--resolution", type=int, choices=[512, 1024], default=1024)
    args = parser.parse_args()
    if args.stage in ("render", "all"):
        stage_render(args.resolution)
    if args.stage in ("synthetic", "all"):
        stage_synthetic()
    if args.stage in ("validate", "all"):
        stage_validate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
