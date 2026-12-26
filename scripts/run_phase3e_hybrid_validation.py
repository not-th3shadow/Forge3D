"""Milestone 3E v5 Hybrid Inspection Validation (3-Tier Strategy).

Modes:
  --tier 1       : Fast deterministic-only (Phase 3B+ CV) evaluation across all 12 existing assets (< 20s).
  --tier 2       : Focused live Qwen3-VL-8B Q8_0 hybrid validation on the 5 key cases (~4-7 min).
  --tier 3-gen   : Generate 4 brand-new unseen procedural Blender 5.2 holdout assets + GT masks/AABBs.
  --tier 3-eval  : Single frozen comprehensive validation across ALL suites (Real-World, Existing Synth,
                   v4 Regression [NOT unseen], Fresh Tier-3 Holdout, Negative Controls, Telemetry).

STRICTLY READ-ONLY against H:\\Forge3D\\Projects\\* and all user configs/models.
Writes ONLY under artifact scratch\\milestone3e_v5\\.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from forge3d.core.models import AssetCategory
from forge3d.hardware.gpu_manager import GpuResourceManager
from forge3d.inspection.comparison import compare_references_to_renders, comparison_to_findings
from forge3d.inspection.eval_metrics import evaluate_finding_localization, load_gt_metadata, summarize_visual_findings
from forge3d.inspection.geometry import inspect_mesh_geometry, load_combined_raw_mesh
from forge3d.inspection.hybrid import (
    build_evidence_driven_crops,
    extract_deterministic_visual_candidates,
    fuse_hybrid_evidence,
)
from forge3d.inspection.renderer import InspectionRenderResult
from forge3d.inspection.schemas import FindingSourceType, InspectionFinding, InspectionReport
from forge3d.models.catalog import get_model_entry
from forge3d.vision.backends.llamacpp_backend import LlamaCppVisionBackend
from forge3d.vision.inspector import VisionInspector

V3_ROOT = Path(r"C:\Users\Dylan\.gemini\antigravity\brain\aef7a2ff-d318-4e6a-b6fe-bfb2813b5fb9\scratch\milestone3e_v3")
V4_ROOT = Path(r"C:\Users\Dylan\.gemini\antigravity\brain\aef7a2ff-d318-4e6a-b6fe-bfb2813b5fb9\scratch\milestone3e_v4")
OUT_ROOT = Path(r"C:\Users\Dylan\.gemini\antigravity\brain\aef7a2ff-d318-4e6a-b6fe-bfb2813b5fb9\scratch\milestone3e_v5")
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

SYNTH_NAMES = ["clean_asym_control", "missing_component", "duplicated_asymmetry", "fused_geometry"]
V4_REG_NAMES = [
    "holdout_clean_lighting_control",
    "holdout_missing_side_pipe",
    "holdout_visually_similar_shape_swap",
    "holdout_duplicated_top_fin",
]
T3_FRESH_NAMES = [
    "t3_clean_multi_part_control",
    "t3_missing_arch_opening",
    "t3_missing_lower_stabilizer",
    "t3_duplicated_rear_exhaust",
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


def _load_real_project(name: str) -> tuple[InspectionReport, InspectionRenderResult, Path, dict[str, Path]]:
    safe = name.lower().replace(" ", "_")
    base_rep = InspectionReport.model_validate_json((V3_ROOT / "baseline" / safe / "report.json").read_text(encoding="utf-8"))
    rdir = Path(base_rep.render_cache_dir)
    ren = InspectionRenderResult(
        cache_key=rdir.name,
        output_dir=rdir,
        cameras_json_path=rdir / "cameras.json",
        resolution=base_rep.render_resolution or 1024,
        views=list(base_rep.rendered_views.keys()),
        passes=["clay", "silhouette", "depth", "normal"],
        files=base_rep.rendered_views,
        cameras=json.loads((rdir / "cameras.json").read_text(encoding="utf-8"))["cameras"],
        normalization={},
    )
    proj_dir = PROJECTS_ROOT / name
    meta = json.loads((proj_dir / "project.json").read_text(encoding="utf-8"))
    mesh_p = proj_dir / meta["active_model_rel_path"]
    refs: dict[str, Path] = {}
    for ref in meta.get("references", []):
        p = proj_dir / ref["processed_rel_path"]
        if not p.exists():
            p = proj_dir / ref["original_rel_path"]
        if p.exists():
            refs[ref["slot"]] = p
    return base_rep, ren, mesh_p, refs


def _load_procedural_asset(asset_dir: Path) -> tuple[InspectionRenderResult, Path, dict[str, Path]]:
    rdir = asset_dir / "clay_renders"
    cam_json = rdir / "cameras.json"
    cam_data = json.loads(cam_json.read_text(encoding="utf-8"))
    views = ["front", "back", "left", "right"]
    files = {
        v: {
            p: str(rdir / f"{v}_{p}.png")
            for p in ("clay", "silhouette", "depth", "normal")
            if (rdir / f"{v}_{p}.png").exists()
        }
        for v in views
    }
    ren = InspectionRenderResult(
        cache_key=asset_dir.name,
        output_dir=rdir,
        cameras_json_path=cam_json,
        resolution=int(cam_data.get("resolution", 512)),
        views=views,
        passes=["clay", "silhouette", "depth", "normal"],
        files=files,
        cameras=cam_data.get("cameras", {}),
        normalization=cam_data.get("normalization", {}),
    )
    refs = {v: asset_dir / "ref_renders" / f"{v}_original_material.png" for v in views}
    mesh_p = asset_dir / "candidate.glb"
    return ren, mesh_p, refs


def _brief_finding(f: InspectionFinding) -> dict[str, Any]:
    return {
        "category": f.category,
        "region_label": f.region_label,
        "view_name": f.view_name,
        "source_type": f.source_type.value,
        "severity": f.severity.value,
        "confidence": f.confidence,
        "verification_status": f.verification_status,
        "bbox_2d_norm": f.bbox_2d_norm,
        "localized_face_count": len(f.affected_face_indices),
        "description": f.description[:240],
        "evidence_provenance": f.evidence_provenance,
    }


def _eval_findings_with_gt(findings: list[InspectionFinding], asset_dir: Path, mesh_path: Path | None) -> list[dict[str, Any]]:
    gt = load_gt_metadata(asset_dir)
    if not gt:
        return []
    centroids = None
    if mesh_path and mesh_path.exists():
        try:
            vg, fc, _, _ = load_combined_raw_mesh(mesh_path)
            if len(fc) > 0:
                centroids = vg[fc].mean(axis=1)
        except Exception:
            pass
    out = []
    gt_aabb = gt.get("changed_aabb_gltf")
    exp_side = gt.get("expected_side", "")
    is_miss = gt.get("defect_kind") in ("missing_component", "missing_opening", "filled_opening")
    for f in findings:
        if f.source_type == FindingSourceType.MEASURED_GEOMETRY:
            continue
        gm = asset_dir / "gt_masks" / f"{f.view_name}.png"
        ev = evaluate_finding_localization(
            f,
            gt_mask_path=gm if gm.exists() else None,
            gt_expected_side=exp_side,
            gt_aabb_3d_gltf=gt_aabb,
            mesh_face_centroids_gltf=centroids,
            is_missing_defect=is_miss,
        )
        out.append(ev.model_dump())
    return out


# ---------------- TIER 1 ----------------
def run_tier1() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    res: dict[str, Any] = {"real_world": [], "existing_synthetic": [], "v4_regression": []}

    print("=== TIER 1: DETERMINISTIC PHASE 3B+ CV EVALUATION (12 EXISTING ASSETS) ===", flush=True)
    for name, _cat in PROJECT_SPECS:
        safe = name.lower().replace(" ", "_")
        _br, ren, _mp, refs = _load_real_project(name)
        comp = compare_references_to_renders(refs, ren.files, OUT_ROOT / "t1_overlays" / safe)
        det_f = comparison_to_findings(comp)
        cands = extract_deterministic_visual_candidates(comp, ren)
        print(
            f"  [REAL:{name:20s}] iou={comp.mean_silhouette_iou:.3f} asym={comp.asymmetry.potential_mirrored_duplication}({comp.asymmetry.asymmetry_axis}) "
            f"openings={sum(len(v.opening_regions) for v in comp.views)} cands={len(cands)} det_f={len(det_f)}",
            flush=True,
        )
        res["real_world"].append({
            "name": name,
            "mean_iou": comp.mean_silhouette_iou,
            "asymmetry": comp.asymmetry.model_dump(),
            "candidates": [c.model_dump() for c in cands],
            "findings": [_brief_finding(f) for f in det_f],
        })

    for key, root, names in (
        ("existing_synthetic", V3_ROOT / "synthetic", SYNTH_NAMES),
        ("v4_regression", V4_ROOT / "holdout", V4_REG_NAMES),
    ):
        for nm in names:
            ad = root / nm
            ren, _mp, refs = _load_procedural_asset(ad)
            comp = compare_references_to_renders(refs, ren.files, OUT_ROOT / "t1_overlays" / nm)
            det_f = comparison_to_findings(comp)
            cands = extract_deterministic_visual_candidates(comp, ren)
            print(
                f"  [{key[:5].upper()}:{nm:34s}] iou={comp.mean_silhouette_iou:.3f} asym={comp.asymmetry.potential_mirrored_duplication}({comp.asymmetry.asymmetry_axis}) "
                f"openings={sum(len(v.opening_regions) for v in comp.views)} cands={len(cands)} det_f={len(det_f)}",
                flush=True,
            )
            for c in cands:
                print(f"      cand {c.candidate_id}: {c.kind:18s} views={c.corroborating_views} side={c.anatomical_side:22s} area={c.area_ratio:.3f} thick={c.thickness_norm:.3f} bbox={c.bbox_2d_norm}", flush=True)
            res[key].append({
                "name": nm,
                "mean_iou": comp.mean_silhouette_iou,
                "asymmetry": comp.asymmetry.model_dump(),
                "candidates": [c.model_dump() for c in cands],
                "findings": [_brief_finding(f) for f in det_f],
            })

    out_p = OUT_ROOT / "tier1_deterministic_summary.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved Tier 1 summary: {out_p}", flush=True)


# ---------------- SHARED HYBRID RUNNER ----------------
def _run_hybrid_asset(
    *,
    label: str,
    category: AssetCategory,
    entry: Any,
    backend: LlamaCppVisionBackend,
    inspector: VisionInspector,
    ren: InspectionRenderResult,
    mesh_p: Path,
    refs: dict[str, Path],
    geo_summary: Any,
    cache_dir: Path,
    asset_dir_for_gt: Path | None = None,
    use_deep_crops: bool = False,
) -> dict[str, Any]:
    ov_dir = cache_dir / "overlays"
    comp = compare_references_to_renders(refs, ren.files, ov_dir)
    det_only_f = comparison_to_findings(comp)
    cv_cands = extract_deterministic_visual_candidates(comp, ren)
    tier = "deep_comprehensive" if use_deep_crops else "standard_hybrid"
    crops = build_evidence_driven_crops(
        category=category,
        reference_paths=refs,
        render_result=ren,
        output_dir=cache_dir / "regional_crops",
        comparison=comp,
        candidates=cv_cands,
        tier=tier,  # type: ignore[arg-type]
    )
    t0 = time.monotonic()
    v_out = inspector.inspect_asset_observe_compare(
        entry=entry,
        models_dir=MODELS_DIR,
        category=category,
        reference_paths=refs,
        render_result=ren,
        mesh_path=mesh_p,
        geometry_summary=geo_summary,
        comparison=comp,
        cache_dir=cache_dir / "oc_v4",
        enable_closeup_renders=False,
        custom_crop_specs=crops,
    )
    t_hyb0 = time.monotonic()
    hyb = fuse_hybrid_evidence(
        tier=tier,  # type: ignore[arg-type]
        geometry_findings=[],
        comparison=comp,
        render_result=ren,
        reference_paths=refs,
        mesh_path=mesh_p,
        vlm_findings=v_out.findings,
        vision_backend=backend,
        probe_dir=cache_dir / "cv_probes",
    )
    hyb_s = round(time.monotonic() - t_hyb0, 3)
    tot_s = round(time.monotonic() - t0, 3)

    gt_eval = _eval_findings_with_gt(hyb.findings, asset_dir_for_gt, mesh_p) if asset_dir_for_gt else []
    s1_per_img = round(v_out.stage1_seconds / max(1, v_out.stage1_obs_count), 2)
    print(
        f"  [{label}] s1={v_out.stage1_seconds:.1f}s ({v_out.stage1_obs_count} img, {s1_per_img:.2f}s/img) "
        f"s2={v_out.stage2_seconds:.1f}s s3={v_out.stage3_seconds:.1f}s hyb={hyb_s:.1f}s tot={tot_s:.1f}s | "
        f"det={len(det_only_f)} vlm={len(v_out.findings)} hyb={len(hyb.findings)} (merged={hyb.deduplicated_merge_count}, filt={hyb.vlm_only_filtered_count}) | "
        f"ret={v_out.retries_used} gfb={v_out.grammar_fallback_used}",
        flush=True,
    )
    for fn in hyb.findings:
        print(f"      * [{fn.verification_status:9s}|{fn.source_type.value[:5]}] {fn.category:26s} | {fn.view_name:5s} | {fn.region_label[:34]:34s} | bb={fn.bbox_2d_norm} | f={len(fn.affected_face_indices)}", flush=True)

    return {
        "name": label,
        "category": category.value,
        "tier": tier,
        "mean_iou": comp.mean_silhouette_iou,
        "asymmetry": comp.asymmetry.model_dump(),
        "stage1_seconds": v_out.stage1_seconds,
        "stage1_obs_count": v_out.stage1_obs_count,
        "stage1_sec_per_img": s1_per_img,
        "stage2_seconds": v_out.stage2_seconds,
        "stage3_seconds": v_out.stage3_seconds,
        "hybrid_probe_seconds": hyb_s,
        "total_seconds": tot_s,
        "cache_hits": v_out.cache_hits,
        "cache_misses": v_out.cache_misses,
        "prompt_tokens": v_out.prompt_tokens,
        "completion_tokens": v_out.completion_tokens,
        "retries_used": v_out.retries_used,
        "grammar_fallback_used": v_out.grammar_fallback_used,
        "summary": v_out.summary,
        "completeness_label": v_out.completeness_label,
        "reference_inventory_count": len(v_out.reference_inventory),
        "stage2a_diff_count": v_out.stage2a_diff_count,
        "stage2b_suspected_count": v_out.stage2b_suspected_count,
        "stage3_verdict_counts": v_out.stage3_verdict_counts,
        "deterministic_only_findings": [_brief_finding(f) for f in det_only_f],
        "vlm_only_findings": [_brief_finding(f) for f in v_out.findings],
        "hybrid_findings": [_brief_finding(f) for f in hyb.findings],
        "hybrid_stats": summarize_visual_findings(hyb.findings),
        "cv_records": [r.model_dump() for r in hyb.cv_records],
        "deduplicated_merge_count": hyb.deduplicated_merge_count,
        "vlm_only_filtered_count": hyb.vlm_only_filtered_count,
        "gt_localization_eval": gt_eval,
    }


# ---------------- TIER 2 ----------------
def run_tier2() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    entry = get_model_entry("qwen3-vl-8b-gguf-q8", models_dir=MODELS_DIR)
    assert entry is not None and entry.installed
    backend = LlamaCppVisionBackend(context_size=16384)
    inspector = VisionInspector(backend, max_retries=2)
    mon = _TelemetryMonitor(backend)
    out: dict[str, Any] = {"model_id": entry.model_id, "cases": []}
    try:
        mon.start()
        load_info = backend.load_model(entry, MODELS_DIR, context_size=16384, startup_timeout=180.0)
        out["load_info"] = load_info
        print(f"Loaded Qwen3-VL-8B Q8_0 in {load_info['load_seconds']:.2f}s (rss={load_info['server_rss_mb']:.1f} MiB)", flush=True)
        print("=== TIER 2: FOCUSED LIVE HYBRID VALIDATION (5 KEY CASES) ===", flush=True)

        for nm in ("clean_asym_control", "missing_component", "duplicated_asymmetry", "fused_geometry"):
            ad = V3_ROOT / "synthetic" / nm
            ren, mp, refs = _load_procedural_asset(ad)
            geo = inspect_mesh_geometry(mp) if mp.exists() else None
            rec = _run_hybrid_asset(
                label=nm,
                category=AssetCategory.PROP,
                entry=entry,
                backend=backend,
                inspector=inspector,
                ren=ren,
                mesh_p=mp,
                refs=refs,
                geo_summary=geo,
                cache_dir=OUT_ROOT / "tier2_cache" / nm,
            )
            out["cases"].append(rec)

        br, ren, mp, refs = _load_real_project("Treasure Chest Test")
        rec = _run_hybrid_asset(
            label="Treasure Chest Test",
            category=AssetCategory.PROP,
            entry=entry,
            backend=backend,
            inspector=inspector,
            ren=ren,
            mesh_p=mp,
            refs=refs,
            geo_summary=br.geometry,
            cache_dir=OUT_ROOT / "tier2_cache" / "treasure_chest_test",
        )
        out["cases"].append(rec)
    finally:
        mon.stop()
        out["peak_telemetry"] = mon.summary()
        backend.shutdown()
        p = OUT_ROOT / "tier2_focused_summary.json"
        p.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"Tier 2 saved: {p} | peak={out['peak_telemetry']}", flush=True)


# ---------------- TIER 3-GEN ----------------
_BLENDER_T3_SCRIPT = r"""
import json, math, sys
from pathlib import Path
addon_parent = sys.argv[-2]
out_root = Path(sys.argv[-1]).resolve()
if addon_parent not in sys.path:
    sys.path.insert(0, addon_parent)
import bpy
from mathutils import Vector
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

def blender_aabb_to_gltf(objs):
    mins = [1e9, 1e9, 1e9]
    maxs = [-1e9, -1e9, -1e9]
    for o in objs:
        for c in o.bound_box:
            wc = o.matrix_world @ Vector(c)
            # Blender (x, y, z) Z-up -> glTF (x, z, -y) Y-up
            gx, gy, gz = wc.x, wc.z, -wc.y
            mins = [min(mins[0], gx), min(mins[1], gy), min(mins[2], gz)]
            maxs = [max(maxs[0], gx), max(maxs[1], gy), max(maxs[2], gz)]
    return [[round(v, 4) for v in mins], [round(v, 4) for v in maxs]]

def build(kind, is_ref):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    m_steel = make_mat("Steel", (0.34, 0.39, 0.45, 1.0), rough=0.38, metal=0.4)
    m_rust = make_mat("Rust", (0.72, 0.36, 0.22, 1.0))
    m_mint = make_mat("Mint", (0.22, 0.72, 0.56, 1.0))
    m_gold = make_mat("Gold", (0.86, 0.70, 0.24, 1.0))
    changed = []
    meta = {"defect_kind": "none", "expected_side": "", "description": ""}

    if kind == "t3_clean_multi_part_control":
        # Clean asymmetric flanged block with left-only (+X) sensor arm & central through-hole
        add_box("LeftPillar", (-0.30, 0.0, 0.42), (0.22, 0.36, 0.72), m_steel)
        add_box("RightPillar", (0.30, 0.0, 0.42), (0.22, 0.36, 0.72), m_steel)
        add_box("TopBeam", (0.0, 0.0, 0.80), (0.82, 0.38, 0.16), m_rust)
        add_box("BasePlate", (0.0, 0.0, 0.06), (0.88, 0.44, 0.12), m_steel)
        add_cyl("LeftSensorArm", 16, 0.07, 0.34, (0.56, 0.0, 0.58), (0, math.pi/2, 0), m_gold)
        meta["description"] = "Clean asymmetric gantry with through-opening and left-only sensor arm."
    elif kind == "t3_missing_arch_opening":
        # Gantry frame with clear through-opening in ref; filled solid in candidate clay
        add_box("LeftPillar", (-0.32, 0.0, 0.44), (0.22, 0.36, 0.74), m_steel)
        add_box("RightPillar", (0.32, 0.0, 0.44), (0.22, 0.36, 0.74), m_steel)
        add_box("TopBeam", (0.0, 0.0, 0.84), (0.86, 0.38, 0.16), m_rust)
        add_box("BasePlate", (0.0, 0.0, 0.06), (0.90, 0.44, 0.12), m_steel)
        if not is_ref:
            c = add_box("FilledCore", (0.0, 0.0, 0.44), (0.44, 0.34, 0.64), m_steel)
            changed.append(c)
        meta.update({"defect_kind": "filled_opening", "expected_side": "center", "description": "Through-opening filled solid in clay."})
    elif kind == "t3_missing_lower_stabilizer":
        # Pod chassis with both lower stabilizer legs; candidate omits right-lower (-X) stabilizer
        add_cyl("Chassis", 12, 0.34, 0.70, (0.0, 0.0, 0.54), (0, 0, 0), m_steel)
        add_cyl("TopDome", 12, 0.24, 0.20, (0.0, 0.0, 0.96), (0, 0, 0), m_mint)
        add_box("LeftStabilizer", (0.44, 0.0, 0.20), (0.36, 0.22, 0.26), m_gold)
        if is_ref:
            c = add_box("RightStabilizer", (-0.44, 0.0, 0.20), (0.36, 0.22, 0.26), m_gold)
            changed.append(c)
        meta.update({"defect_kind": "missing_component", "expected_side": "right", "description": "Missing right-lower stabilizer leg."})
    elif kind == "t3_duplicated_rear_exhaust":
        # Engine pod with single left-side (+X) angled exhaust stack in ref; duplicated symmetrically on right (-X) in clay
        add_box("EngineBody", (0.0, 0.0, 0.36), (0.72, 0.64, 0.52), m_steel)
        add_box("FrontGrille", (0.0, -0.34, 0.36), (0.42, 0.06, 0.28), m_rust)
        add_cyl("LeftExhaust", 14, 0.08, 0.52, (0.42, 0.14, 0.74), (0, 0, 0), m_mint)
        if not is_ref:
            c = add_cyl("RightExhaustDup", 14, 0.08, 0.52, (-0.42, 0.14, 0.74), (0, 0, 0), m_mint)
            changed.append(c)
        meta.update({"defect_kind": "duplicated_asymmetry", "expected_side": "right", "description": "Duplicated right-side exhaust stack."})
    bpy.context.view_layer.update()
    return changed, meta

kinds = [
    "t3_clean_multi_part_control",
    "t3_missing_arch_opening",
    "t3_missing_lower_stabilizer",
    "t3_duplicated_rear_exhaust",
]
for k in kinds:
    kdir = out_root / k
    kdir.mkdir(parents=True, exist_ok=True)
    ch_ref, meta = build(k, is_ref=True)
    if ch_ref:
        meta["changed_aabb_gltf"] = blender_aabb_to_gltf(ch_ref)
    inspection_render.render_inspection_suite(
        output_dir=str(kdir / "ref_renders"),
        views=["front", "back", "left", "right"],
        passes=["original_material"],
        resolution=512,
        camera_type="ORTHO",
        transparent_bg=True,
    )
    ch_clay, meta_c = build(k, is_ref=False)
    if ch_clay and "changed_aabb_gltf" not in meta:
        meta["changed_aabb_gltf"] = blender_aabb_to_gltf(ch_clay)
    bpy.ops.export_scene.gltf(filepath=str(kdir / "candidate.glb"), export_format="GLB", use_selection=False)
    inspection_render.render_inspection_suite(
        output_dir=str(kdir / "clay_renders"),
        views=["front", "back", "left", "right"],
        passes=["clay", "silhouette", "depth", "normal"],
        resolution=512,
        camera_type="ORTHO",
        transparent_bg=True,
    )
    (kdir / "gt_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
"""


def run_tier3_gen() -> None:
    fh = OUT_ROOT / "fresh_holdout"
    fh.mkdir(parents=True, exist_ok=True)
    sp = OUT_ROOT / "_gen_t3_holdout.py"
    sp.write_text(_BLENDER_T3_SCRIPT, encoding="utf-8")
    addon_parent = str(Path(__file__).resolve().parents[1] / "blender_addon")
    subprocess.run([BLENDER_EXE, "--background", "--python", str(sp), "--", addon_parent, str(fh)], check=True)

    # Create pixel-accurate GT change masks from aligned ref vs clay silhouettes (evaluation ONLY!)
    from forge3d.inspection.comparison import _align_render_to_reference, extract_foreground_mask
    for nm in T3_FRESH_NAMES:
        ad = fh / nm
        meta = json.loads((ad / "gt_metadata.json").read_text(encoding="utf-8"))
        if meta["defect_kind"] == "none":
            continue
        gmd = ad / "gt_masks"
        gmd.mkdir(exist_ok=True)
        for v in ("front", "back", "left", "right"):
            rm = extract_foreground_mask(ad / "ref_renders" / f"{v}_original_material.png")
            cm = extract_foreground_mask(ad / "clay_renders" / f"{v}_silhouette.png")
            al, _reg = _align_render_to_reference(rm, cm)
            if meta["defect_kind"] in ("missing_component", "filled_opening"):
                diff = rm & (~al)
            else:
                diff = al & (~rm)
            cv2.imwrite(str(gmd / f"{v}.png"), diff.astype(np.uint8) * 255)
    print(f"Generated 4 fresh Tier-3 holdout assets + GT masks under {fh}", flush=True)


# ---------------- TIER 3-EVAL ----------------
def run_tier3_eval() -> None:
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
        "suite1_real_world": [],
        "suite1_warm_cache_rerun": {},
        "suite2a_existing_synthetic": [],
        "suite2b_v4_regression": [],
        "suite3_fresh_tier3_holdout": [],
        "suite4_negative_controls": [],
        "suite5_memory_snapshots": {},
    }

    try:
        mon.start()
        load_info = backend.load_model(entry, MODELS_DIR, context_size=16384, startup_timeout=180.0)
        summary["load_info"] = load_info
        summary["suite5_memory_snapshots"]["after_load"] = backend.system_memory_snapshot()
        print(f"Loaded Qwen3-VL-8B Q8_0 in {load_info['load_seconds']:.2f}s (rss={load_info['server_rss_mb']:.1f} MiB)", flush=True)

        print("\n=== SUITE 1: REAL-WORLD BENCHMARKS (4 PROJECTS) ===", flush=True)
        for name, cat in PROJECT_SPECS:
            safe = name.lower().replace(" ", "_")
            br, ren, mp, refs = _load_real_project(name)
            rec = _run_hybrid_asset(
                label=name,
                category=cat,
                entry=entry,
                backend=backend,
                inspector=inspector,
                ren=ren,
                mesh_p=mp,
                refs=refs,
                geo_summary=br.geometry,
                cache_dir=OUT_ROOT / "t3_cache" / safe,
            )
            summary["suite1_real_world"].append(rec)
            if name == "Treasure Chest Test":
                warm = _run_hybrid_asset(
                    label="Treasure Chest Test (WARM)",
                    category=cat,
                    entry=entry,
                    backend=backend,
                    inspector=inspector,
                    ren=ren,
                    mesh_p=mp,
                    refs=refs,
                    geo_summary=br.geometry,
                    cache_dir=OUT_ROOT / "t3_cache" / safe,
                )
                summary["suite1_warm_cache_rerun"] = {
                    "cold_total_s": rec["total_seconds"],
                    "warm_total_s": warm["total_seconds"],
                    "warm_stage1_s": warm["stage1_seconds"],
                    "warm_cache_hits": warm["cache_hits"],
                    "warm_cache_misses": warm["cache_misses"],
                }
        summary["suite5_memory_snapshots"]["after_suite1"] = backend.system_memory_snapshot()

        print("\n=== SUITE 2A: EXISTING SYNTHETIC BENCHMARKS ===", flush=True)
        for nm in SYNTH_NAMES:
            ad = V3_ROOT / "synthetic" / nm
            ren, mp, refs = _load_procedural_asset(ad)
            geo = inspect_mesh_geometry(mp) if mp.exists() else None
            rec = _run_hybrid_asset(
                label=nm, category=AssetCategory.PROP, entry=entry, backend=backend,
                inspector=inspector, ren=ren, mesh_p=mp, refs=refs, geo_summary=geo,
                cache_dir=OUT_ROOT / "t3_cache" / nm,
            )
            summary["suite2a_existing_synthetic"].append(rec)
            if nm == "clean_asym_control":
                summary["suite4_negative_controls"].append(rec)

        print("\n=== SUITE 2B: V4 REGRESSION ASSETS (PREVIOUSLY EVALUATED — NOT UNSEEN) ===", flush=True)
        for nm in V4_REG_NAMES:
            ad = V4_ROOT / "holdout" / nm
            ren, mp, refs = _load_procedural_asset(ad)
            geo = inspect_mesh_geometry(mp) if mp.exists() else None
            rec = _run_hybrid_asset(
                label=nm, category=AssetCategory.PROP, entry=entry, backend=backend,
                inspector=inspector, ren=ren, mesh_p=mp, refs=refs, geo_summary=geo,
                cache_dir=OUT_ROOT / "t3_cache" / nm,
            )
            summary["suite2b_v4_regression"].append(rec)
            if nm == "holdout_clean_lighting_control":
                summary["suite4_negative_controls"].append(rec)
        summary["suite5_memory_snapshots"]["after_suite2"] = backend.system_memory_snapshot()

        print("\n=== SUITE 3: FRESH UNSEEN TIER-3 HOLDOUT (FROZEN CODE) ===", flush=True)
        for nm in T3_FRESH_NAMES:
            ad = OUT_ROOT / "fresh_holdout" / nm
            ren, mp, refs = _load_procedural_asset(ad)
            geo = inspect_mesh_geometry(mp) if mp.exists() else None
            rec = _run_hybrid_asset(
                label=nm, category=AssetCategory.PROP, entry=entry, backend=backend,
                inspector=inspector, ren=ren, mesh_p=mp, refs=refs, geo_summary=geo,
                cache_dir=OUT_ROOT / "t3_cache" / nm, asset_dir_for_gt=ad,
            )
            summary["suite3_fresh_tier3_holdout"].append(rec)
            if nm == "t3_clean_multi_part_control":
                summary["suite4_negative_controls"].append(rec)
        summary["suite5_memory_snapshots"]["after_suite3"] = backend.system_memory_snapshot()

        print("\n=== SUITE 4: SCOUT HEAD IDENTICAL CLAY SELF-CHECK ===", flush=True)
        br, ren, mp, _refs = _load_real_project("Scout Head Test")
        self_refs = {v: Path(ren.get_pass(v, "clay")) for v in ("front", "back", "left", "right") if ren.get_pass(v, "clay")}
        rec_self = _run_hybrid_asset(
            label="scout_head_identical_clay_self", category=AssetCategory.CHARACTER,
            entry=entry, backend=backend, inspector=inspector, ren=ren, mesh_p=mp,
            refs=self_refs, geo_summary=br.geometry, cache_dir=OUT_ROOT / "t3_cache" / "scout_head_self",
        )
        summary["suite4_negative_controls"].append(rec_self)
    finally:
        mon.stop()
        summary["peak_telemetry"] = mon.summary()
        backend.shutdown()
        pv = gpu_mgr.query_vram()
        summary["post_shutdown_vram_mb"] = {"used": pv.used_mb, "free": pv.free_mb, "total": pv.total_mb}
        summary["post_shutdown_memory"] = backend.system_memory_snapshot()
        out_p = OUT_ROOT / "tier3_validation_summary.json"
        out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Tier 3 saved: {out_p} | peak={summary['peak_telemetry']}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", choices=("1", "2", "3-gen", "3-eval"), required=True)
    args = ap.parse_args()
    if args.tier == "1":
        run_tier1()
    elif args.tier == "2":
        run_tier2()
    elif args.tier == "3-gen":
        run_tier3_gen()
    elif args.tier == "3-eval":
        run_tier3_eval()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
