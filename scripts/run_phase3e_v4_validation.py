"""Milestone 3E v4 Validation: Observe-Then-Compare v3 (frozen production code).

Evaluates 5 clearly separated suites using Qwen3-VL-8B-Instruct Q8_0
(--load-mode none, -c 8192, mmproj_offload=True) with full RAM/VRAM/Swap telemetry:
  Suite 1 — Original 4 Real-World Benchmarks + Warm Cache Rerun (Treasure Chest)
  Suite 2 — Existing 4 Synthetic Benchmarks (from milestone3e_v3/synthetic)
  Suite 3 — Fresh Unseen Holdout Set (4 brand-new procedural Blender 5.2 assets)
  Suite 4 — Negative Controls (scout_head_self, clean_asym_control, holdout_clean_lighting_control)
  Suite 5 — Memory & Diagnostic Funnel Telemetry

STRICTLY READ-ONLY against H:\\Forge3D\\Projects\\* and all user configs/models.
Writes ONLY under artifact scratch\\milestone3e_v4\\.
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

from forge3d.core.models import AssetCategory
from forge3d.hardware.gpu_manager import GpuResourceManager
from forge3d.inspection.comparison import compare_references_to_renders
from forge3d.inspection.exporter import export_report_html, export_report_json
from forge3d.inspection.geometry import inspect_mesh_geometry
from forge3d.inspection.renderer import InspectionRenderResult
from forge3d.inspection.schemas import InspectionReport
from forge3d.inspection.scoring import compute_quality_scorecard
from forge3d.models.catalog import get_model_entry
from forge3d.vision.backends.llamacpp_backend import LlamaCppVisionBackend
from forge3d.vision.inspector import VisionInspector

V3_ROOT = Path(r"C:\Users\Dylan\.gemini\antigravity\brain\aef7a2ff-d318-4e6a-b6fe-bfb2813b5fb9\scratch\milestone3e_v3")
OUT_ROOT = Path(r"C:\Users\Dylan\.gemini\antigravity\brain\aef7a2ff-d318-4e6a-b6fe-bfb2813b5fb9\scratch\milestone3e_v4")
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


class _TelemetryMonitor:
    def __init__(self, backend: LlamaCppVisionBackend) -> None:
        self._stop = threading.Event()
        self._backend = backend
        self.peak_vram_used_mb = 0.0
        self.min_vram_free_mb = 999999.0
        self.peak_ram_used_mb = 0.0
        self.min_ram_avail_mb = 999999.0
        self.peak_ram_pct = 0.0
        self.peak_swap_used_mb = 0.0
        self.peak_server_rss_mb = 0.0
        self.peak_self_rss_mb = 0.0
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
            ms = self._backend.system_memory_snapshot()
            self.peak_ram_used_mb = max(self.peak_ram_used_mb, ms["used_ram_mb"])
            self.min_ram_avail_mb = min(self.min_ram_avail_mb, ms["available_ram_mb"])
            self.peak_ram_pct = max(self.peak_ram_pct, ms["ram_percent"])
            self.peak_swap_used_mb = max(self.peak_swap_used_mb, ms["swap_used_mb"])
            self.peak_server_rss_mb = max(self.peak_server_rss_mb, ms["server_rss_mb"])
            self.peak_self_rss_mb = max(self.peak_self_rss_mb, ms["self_rss_mb"])
            self._stop.wait(0.5)

    def summary(self) -> dict[str, float]:
        return {
            "peak_vram_used_mb": round(self.peak_vram_used_mb, 1),
            "min_vram_free_mb": round(self.min_vram_free_mb, 1),
            "peak_ram_used_mb": round(self.peak_ram_used_mb, 1),
            "min_ram_avail_mb": round(self.min_ram_avail_mb, 1),
            "peak_ram_percent": round(self.peak_ram_pct, 1),
            "peak_swap_used_mb": round(self.peak_swap_used_mb, 1),
            "peak_server_rss_mb": round(self.peak_server_rss_mb, 1),
            "peak_self_rss_mb": round(self.peak_self_rss_mb, 1),
        }


_BLENDER_HOLDOUT_SCRIPT = r"""
import math, sys
from pathlib import Path
addon_parent = sys.argv[-2]
out_root = Path(sys.argv[-1]).resolve()
if addon_parent not in sys.path:
    sys.path.insert(0, addon_parent)
import bpy
from forge3d_bridge import inspection_render

def make_mat(name, rgba, rough=0.42, metal=0.0):
    m = bpy.data.materials.new(name)
    nt = getattr(m, "node_tree", None)
    if nt is None:
        m.use_nodes = True
        nt = m.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    return m

def add_box(name, loc, scale, mat):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    o = bpy.context.active_object
    o.name = name
    o.scale = scale
    o.data.materials.append(mat)
    return o

def add_cyl(name, verts, radius, depth, loc, rot, mat):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=radius, depth=depth, location=loc, rotation=rot)
    o = bpy.context.active_object
    o.name = name
    o.data.materials.append(mat)
    return o

def add_uvsphere(name, radius, loc, mat):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=28, ring_count=16, radius=radius, location=loc)
    o = bpy.context.active_object
    o.name = name
    o.data.materials.append(mat)
    return o

def build_holdout(kind, is_ref):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    m_slate = make_mat("Slate", (0.28, 0.34, 0.42, 1.0))
    m_copper = make_mat("Copper", (0.78, 0.44, 0.24, 1.0), rough=0.35, metal=0.5)
    m_teal = make_mat("Teal", (0.18, 0.68, 0.66, 1.0))
    m_amber = make_mat("Amber", (0.90, 0.66, 0.20, 1.0))

    if kind == "holdout_clean_lighting_control":
        # Octagonal beacon with intentional right-only (-X) bracket — IDENTICAL geometry in ref & clay
        add_cyl("BeaconBase", 8, 0.42, 0.22, (0.0, 0.0, 0.11), (0, 0, 0), m_slate)
        add_cyl("BeaconTower", 8, 0.28, 0.68, (0.0, 0.0, 0.56), (0, 0, 0), m_copper)
        add_cyl("BeaconCap", 8, 0.34, 0.14, (0.0, 0.0, 0.96), (0, 0, 0), m_teal)
        add_box("RightBracket", (-0.38, 0.0, 0.58), (0.24, 0.18, 0.28), m_amber)
    elif kind == "holdout_missing_side_pipe":
        # Cylindrical boiler with left gauge (+X) and right exhaust pipe (-X); candidate omits right pipe
        add_cyl("BoilerBody", 24, 0.36, 0.80, (0.0, 0.0, 0.45), (0, 0, 0), m_slate)
        add_cyl("TopRim", 24, 0.40, 0.10, (0.0, 0.0, 0.85), (0, 0, 0), m_copper)
        add_cyl("LeftGauge", 20, 0.14, 0.14, (0.38, 0.0, 0.55), (0, math.pi / 2, 0), m_amber)
        if is_ref:
            add_cyl("RightPipe", 16, 0.10, 0.44, (-0.48, 0.0, 0.58), (0, math.pi / 2, 0), m_teal)
    elif kind == "holdout_visually_similar_shape_swap":
        # Pedestal with 4-tooth rectangular crenellated crown in ref vs smooth rounded dome cap in clay
        add_box("PedestalBase", (0.0, 0.0, 0.10), (0.76, 0.76, 0.20), m_slate)
        add_box("PedestalColumn", (0.0, 0.0, 0.48), (0.52, 0.52, 0.58), m_slate)
        if is_ref:
            for sx in (-0.20, 0.20):
                for sy in (-0.20, 0.20):
                    add_box(f"Tooth_{sx}_{sy}", (sx, sy, 0.88), (0.14, 0.14, 0.26), m_amber)
        else:
            add_uvsphere("SmoothDomeCap", 0.29, (0.0, 0.0, 0.78), m_amber)
    elif kind == "holdout_duplicated_top_fin":
        # Asymmetric housing with single offset vertical fin on anatomical right (-X) in ref;
        # duplicated symmetric fins on BOTH +X and -X in candidate clay
        add_box("Housing", (0.0, 0.0, 0.36), (0.86, 0.58, 0.56), m_slate)
        add_box("FrontPlate", (0.0, -0.32, 0.36), (0.36, 0.08, 0.30), m_copper)
        add_box("RightFin", (-0.30, 0.0, 0.84), (0.12, 0.36, 0.44), m_teal)
        if not is_ref:
            add_box("LeftFinDup", (0.30, 0.0, 0.84), (0.12, 0.36, 0.44), m_teal)

variants = [
    "holdout_clean_lighting_control",
    "holdout_missing_side_pipe",
    "holdout_visually_similar_shape_swap",
    "holdout_duplicated_top_fin",
]
for kind in variants:
    kdir = out_root / kind
    kdir.mkdir(parents=True, exist_ok=True)
    build_holdout(kind, is_ref=True)
    bpy.context.view_layer.update()
    inspection_render.render_inspection_suite(
        output_dir=str(kdir / "ref_renders"),
        views=["front", "back", "left", "right"],
        passes=["original_material"],
        resolution=512,
        camera_type="ORTHO",
        transparent_bg=True,
    )
    build_holdout(kind, is_ref=False)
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
print("HOLDOUT_OK", flush=True)
"""


def stage_holdout() -> None:
    hdir = OUT_ROOT / "holdout"
    hdir.mkdir(parents=True, exist_ok=True)
    addon_parent = str(Path(__file__).resolve().parents[1] / "blender_addon")
    with tempfile.TemporaryDirectory(prefix="forge3d_holdout_") as td:
        sp = Path(td) / "build_holdout.py"
        sp.write_text(_BLENDER_HOLDOUT_SCRIPT, encoding="utf-8")
        proc = subprocess.run(
            [BLENDER_EXE, "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(sp), "--", addon_parent, str(hdir)],
            capture_output=True,
            text=True,
            timeout=240,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Holdout generation failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
    print(f"Generated 4 fresh unseen holdout assets under {hdir}", flush=True)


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


def _summarize(out) -> dict[str, Any]:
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
        "funnel": {
            "stage1_observations": out.stage1_obs_count,
            "stage2a_deterministic_diffs": out.stage2a_diff_count,
            "stage2b_suspected_findings": out.stage2b_suspected_count,
            "stage3_verdict_counts": out.stage3_verdict_counts,
            "final_findings": len(out.findings),
            "localized_bbox_count": out.localized_bbox_count,
            "localized_3d_count": out.localized_3d_count,
        },
        "deterministic_diffs": [d.model_dump() for d in out.deterministic_diffs],
        "verification_records": [r.model_dump() for r in out.verification_records],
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


def _run_synthetic_dir(inspector: VisionInspector, entry, base_dir: Path, kind: str, category: AssetCategory) -> dict[str, Any]:
    kdir = base_dir / kind
    cam = json.loads((kdir / "clay_renders" / "cameras.json").read_text(encoding="utf-8"))
    s_ren = InspectionRenderResult(
        cache_key=kind,
        output_dir=kdir / "clay_renders",
        cameras_json_path=kdir / "clay_renders" / "cameras.json",
        resolution=512,
        views=list(cam["views"]),
        passes=list(cam["passes"]),
        files=cam["files"],
        cameras=cam["cameras"],
        normalization=cam["normalization"],
    )
    s_refs = {v: kdir / "ref_renders" / f"{v}_original_material.png" for v in ("front", "back", "left", "right")}
    s_geo = inspect_mesh_geometry(kdir / "candidate.glb")
    s_comp = compare_references_to_renders(s_refs, s_ren.files, kdir / "overlays_v4")
    out = inspector.inspect_asset_observe_compare(
        entry=entry,
        models_dir=MODELS_DIR,
        category=category,
        reference_paths=s_refs,
        render_result=s_ren,
        mesh_path=kdir / "candidate.glb",
        geometry_summary=s_geo,
        comparison=s_comp,
        cache_dir=OUT_ROOT / "oc_cache" / kind,
        enable_closeup_renders=False,
    )
    rec = {"variant": kind, **_summarize(out)}
    print(
        f"  [{kind}] s1={out.stage1_seconds:.1f}s s2={out.stage2_seconds:.1f}s s3={out.stage3_seconds:.1f}s | "
        f"funnel={rec['funnel']}",
        flush=True,
    )
    return rec


def stage_validate() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    entry = get_model_entry("qwen3-vl-8b-gguf-q8", models_dir=MODELS_DIR)
    assert entry is not None and entry.installed

    gpu_mgr = GpuResourceManager(reserve_mb=2048.0)
    backend = LlamaCppVisionBackend(context_size=16384)
    inspector = VisionInspector(backend, max_retries=2)
    mon = _TelemetryMonitor(backend)

    base_vram = gpu_mgr.query_vram()
    base_mem = backend.system_memory_snapshot()
    summary: dict[str, Any] = {
        "model_id": entry.model_id,
        "context_size": 16384,
        "baseline_vram_mb": {"used": base_vram.used_mb, "free": base_vram.free_mb, "total": base_vram.total_mb},
        "baseline_memory": base_mem,
        "suite1_real_world_benchmarks": [],
        "suite1_warm_cache_rerun": {},
        "suite2_existing_synthetic": [],
        "suite3_fresh_holdout": [],
        "suite4_negative_controls": [],
        "suite5_memory_snapshots": {},
    }

    try:
        mon.start()
        load_info = backend.load_model(entry, MODELS_DIR, context_size=16384, startup_timeout=180.0)
        summary["load_info"] = load_info
        summary["suite5_memory_snapshots"]["after_load"] = backend.system_memory_snapshot()
        print("Loaded Qwen3-VL-8B Q8_0 (-c 16384, --load-mode none):", json.dumps(load_info, indent=2), flush=True)

        # ---- SUITE 1: Original 4 Real-World Benchmarks ----
        print("\n=== SUITE 1: ORIGINAL 4 REAL-WORLD BENCHMARKS (Observe-Then-Compare v3) ===", flush=True)
        for name, cat in PROJECT_SPECS:
            safe = name.lower().replace(" ", "_")
            base_rep = InspectionReport.model_validate_json((V3_ROOT / "baseline" / safe / "report.json").read_text(encoding="utf-8"))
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
                cache_dir=p_cache,
                enable_closeup_renders=False,
            )
            merged_f = list(base_rep.findings) + list(out.findings)
            merged_r = list(base_rep.regions) + list(out.regions)
            sc = compute_quality_scorecard(base_rep.geometry, base_rep.comparison, merged_f, vision_ran=True)
            full_rep = base_rep.model_copy(
                update={
                    "inspection_mode": "observe_compare_v3",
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
            rec = {"project": name, "category": cat.value, **_summarize(out), "report_html": str(p_out / "report.html")}
            summary["suite1_real_world_benchmarks"].append(rec)
            print(
                f"    DONE: s1={out.stage1_seconds:.1f}s s2={out.stage2_seconds:.1f}s s3={out.stage3_seconds:.1f}s | "
                f"funnel={rec['funnel']} | cache={out.cache_hits}h/{out.cache_misses}m",
                flush=True,
            )

            if name == "Treasure Chest Test":
                out_w = inspector.inspect_asset_observe_compare(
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
                summary["suite1_warm_cache_rerun"] = {
                    "cold_total_s": out.inference_seconds,
                    "warm_total_s": out_w.inference_seconds,
                    "warm_stage1_s": out_w.stage1_seconds,
                    "warm_stage3_s": out_w.stage3_seconds,
                    "warm_cache_hits": out_w.cache_hits,
                    "warm_cache_misses": out_w.cache_misses,
                }
                print(
                    f"    WARM CACHE RERUN: {out.inference_seconds:.1f}s -> {out_w.inference_seconds:.1f}s "
                    f"(hits={out_w.cache_hits}, misses={out_w.cache_misses})",
                    flush=True,
                )

        summary["suite5_memory_snapshots"]["after_suite1"] = backend.system_memory_snapshot()

        # ---- SUITE 2: Existing 4 Synthetic Benchmarks ----
        print("\n=== SUITE 2: EXISTING 4 SYNTHETIC BENCHMARKS ===", flush=True)
        for kind in ("clean_asym_control", "missing_component", "duplicated_asymmetry", "fused_geometry"):
            rec = _run_synthetic_dir(inspector, entry, V3_ROOT / "synthetic", kind, AssetCategory.PROP)
            summary["suite2_existing_synthetic"].append(rec)
            if kind == "clean_asym_control":
                summary["suite4_negative_controls"].append({"name": kind, **rec})

        summary["suite5_memory_snapshots"]["after_suite2"] = backend.system_memory_snapshot()

        # ---- SUITE 3: Fresh Unseen Holdout Set (Frozen Implementation!) ----
        print("\n=== SUITE 3: FRESH UNSEEN HOLDOUT SET (4 Brand-New Assets) ===", flush=True)
        for kind, cat in (
            ("holdout_clean_lighting_control", AssetCategory.PRECISION),
            ("holdout_missing_side_pipe", AssetCategory.PRECISION),
            ("holdout_visually_similar_shape_swap", AssetCategory.PROP),
            ("holdout_duplicated_top_fin", AssetCategory.PRECISION),
        ):
            rec = _run_synthetic_dir(inspector, entry, OUT_ROOT / "holdout", kind, cat)
            summary["suite3_fresh_holdout"].append(rec)
            if kind == "holdout_clean_lighting_control":
                summary["suite4_negative_controls"].append({"name": kind, **rec})

        summary["suite5_memory_snapshots"]["after_suite3"] = backend.system_memory_snapshot()

        # ---- SUITE 4: Additional Negative Control (Scout Head identical clay self-check) ----
        print("\n=== SUITE 4: SCOUT HEAD IDENTICAL CLAY SELF-CHECK ===", flush=True)
        sh_base = InspectionReport.model_validate_json((V3_ROOT / "baseline" / "scout_head_test" / "report.json").read_text(encoding="utf-8"))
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
        neg_rec = {"name": "scout_head_identical_clay_self", **_summarize(out_neg)}
        summary["suite4_negative_controls"].append(neg_rec)
        print(f"  [scout_head_identical_clay_self] funnel={neg_rec['funnel']}", flush=True)

        mon.stop()
        summary["peak_telemetry"] = mon.summary()
        print("\nPEAK TELEMETRY:", json.dumps(summary["peak_telemetry"], indent=2), flush=True)
    finally:
        mon.stop()
        backend.shutdown()
        time.sleep(1.5)
        post_vram = gpu_mgr.query_vram()
        post_mem = backend.system_memory_snapshot()
        summary["post_shutdown_vram_mb"] = {"used": post_vram.used_mb, "free": post_vram.free_mb, "total": post_vram.total_mb}
        summary["post_shutdown_memory"] = post_mem
        out_p = OUT_ROOT / "validation_summary.json"
        out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Post-shutdown VRAM used={post_vram.used_mb:.0f} MiB | RAM used={post_mem['used_ram_mb']:.0f} MiB | Saved: {out_p}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["holdout", "validate", "all"], default="all")
    args = parser.parse_args()
    if args.stage in ("holdout", "all"):
        stage_holdout()
    if args.stage in ("validate", "all"):
        stage_validate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
