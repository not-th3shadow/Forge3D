"""Profile exact Milestone 4C bottlenecks across 9 buckets + full process-tree resources.

Usage:
  .\\.venv\\Scripts\\python.exe .\\scripts\\profile_phase4c_bottlenecks.py --tag baseline
  .\\.venv\\Scripts\\python.exe .\\scripts\\profile_phase4c_bottlenecks.py --tag post_opt --use-render-bridge
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
import zlib
from pathlib import Path
from typing import Any

from forge3d.blender.bridge import BlenderBridge
from forge3d.core.models import BlenderMode
from forge3d.diagnostics.profiler import StageProfiler
from forge3d.inspection import comparison as insp_comp
from forge3d.inspection import geometry as insp_geo
from forge3d.inspection import renderer as insp_ren
from forge3d.project.manager import ProjectManager
from forge3d.refinement import candidates as ref_cands
from forge3d.refinement import evaluator as ref_eval
from forge3d.refinement import iterative as ref_iter
from forge3d.refinement import sandbox as ref_sb
from forge3d.refinement import transaction as ref_tx
from forge3d.refinement.iterative import IterativeDeformationRunner
from forge3d.refinement.sandbox import WorkingCopySandbox
from forge3d.refinement.schemas import IterativeRefinementConfig, ProtectedRegionSpec

BLENDER_EXE = r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"
PROOF_4C_ROOT = Path(r"C:\Users\Dylan\.gemini\antigravity\brain\edc35b44-f8fa-4881-b8c3-8401e6347831\milestone4c_proof")
OUT_ROOT = Path(r"C:\Users\Dylan\.gemini\antigravity\brain\edc35b44-f8fa-4881-b8c3-8401e6347831\milestone4c1_proof")
REAL_PROJECTS_ROOT = Path(r"H:\Forge3D\Projects")


def _load_refs(fdir: Path) -> dict[str, Path]:
    rdir = fdir / "ref_renders"
    return {
        v: rdir / f"{v}_original_material.png"
        for v in insp_ren.CORE_ORTHO_VIEWS
        if (rdir / f"{v}_original_material.png").exists()
    }


def _protected_from_gt(fdir: Path) -> list[ProtectedRegionSpec]:
    gt_p = fdir / "gt_metadata.json"
    if not gt_p.exists():
        return []
    gt = json.loads(gt_p.read_text(encoding="utf-8"))
    return [
        ProtectedRegionSpec(
            label=str(pr["label"]),
            bounds_3d_blender=pr["bounds_3d_blender"],
            reason=str(pr.get("reason", "")),
        )
        for pr in gt.get("protected_regions", [])
    ]


def _install_timing_wrappers(prof: StageProfiler) -> None:
    """Monkey-patch key module entrypoints strictly inside this profiling script."""
    orig_render = insp_ren.render_inspection_for_mesh
    orig_inspect = insp_geo.inspect_mesh_geometry
    orig_si = insp_geo._count_bounded_self_intersections if hasattr(insp_geo, "_count_bounded_self_intersections") else None
    orig_comp = insp_comp.compare_references_to_renders
    orig_gen_cands = ref_cands.generate_deformation_candidates
    orig_eval = ref_eval.evaluate_repair_candidate
    orig_exec_tool = BlenderBridge.execute_tool

    def _wrapped_render(*args: Any, **kwargs: Any) -> Any:
        with prof.measure("rendering"):
            return orig_render(*args, **kwargs)

    def _wrapped_inspect(*args: Any, **kwargs: Any) -> Any:
        with prof.measure("geometric_analysis"):
            return orig_inspect(*args, **kwargs)

    def _wrapped_si(*args: Any, **kwargs: Any) -> Any:
        with prof.measure("self_intersection"):
            return orig_si(*args, **kwargs)

    def _wrapped_comp(*args: Any, **kwargs: Any) -> Any:
        with prof.measure("evaluation"):
            return orig_comp(*args, **kwargs)

    def _wrapped_cands(*args: Any, **kwargs: Any) -> Any:
        with prof.measure("candidate_generation"):
            return orig_gen_cands(*args, **kwargs)

    def _wrapped_eval(*args: Any, **kwargs: Any) -> Any:
        with prof.measure("evaluation"):
            return orig_eval(*args, **kwargs)

    def _wrapped_tool(self: BlenderBridge, tool_name: str, params: dict[str, Any], timeout: float = 120.0) -> Any:
        if tool_name in ("save_checkpoint", "restore_checkpoint"):
            bucket = "checkpoint_persistence"
        elif tool_name in ("import_model", "export_glb", "export_blend", "export_obj", "reset_scene"):
            bucket = "mesh_import_export"
        elif tool_name in ("render_inspection_suite", "render_region_closeup"):
            # Already timed by render_inspection_for_mesh wrapper — skip to avoid double-counting!
            return orig_exec_tool(self, tool_name, params, timeout=timeout)
        else:
            bucket = "geometric_analysis"
        with prof.measure(bucket):
            return orig_exec_tool(self, tool_name, params, timeout=timeout)

    insp_ren.render_inspection_for_mesh = _wrapped_render  # type: ignore[assignment]
    ref_tx.render_inspection_for_mesh = _wrapped_render  # type: ignore[assignment]
    ref_iter.render_inspection_for_mesh = _wrapped_render  # type: ignore[assignment]

    insp_geo.inspect_mesh_geometry = _wrapped_inspect  # type: ignore[assignment]
    ref_tx.inspect_mesh_geometry = _wrapped_inspect  # type: ignore[assignment]
    ref_iter.inspect_mesh_geometry = _wrapped_inspect  # type: ignore[assignment]

    if orig_si is not None:
        insp_geo._count_bounded_self_intersections = _wrapped_si  # type: ignore[assignment]

    insp_comp.compare_references_to_renders = _wrapped_comp  # type: ignore[assignment]
    ref_tx.compare_references_to_renders = _wrapped_comp  # type: ignore[assignment]
    ref_iter.compare_references_to_renders = _wrapped_comp  # type: ignore[assignment]

    ref_cands.generate_deformation_candidates = _wrapped_cands  # type: ignore[assignment]
    ref_iter.generate_deformation_candidates = _wrapped_cands  # type: ignore[assignment]

    ref_eval.evaluate_repair_candidate = _wrapped_eval  # type: ignore[assignment]
    ref_tx.evaluate_repair_candidate = _wrapped_eval  # type: ignore[assignment]

    BlenderBridge.execute_tool = _wrapped_tool  # type: ignore[assignment]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--use-render-bridge", action="store_true")
    args = ap.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    work_root = OUT_ROOT / f"prof_{args.tag}"
    if work_root.exists():
        shutil.rmtree(work_root, ignore_errors=True)
    work_root.mkdir(parents=True, exist_ok=True)

    prof = StageProfiler(label=args.tag)
    _install_timing_wrappers(prof)
    prof.sample_resources(include_gpu=True)

    bridge = BlenderBridge()
    render_bridge: BlenderBridge | None = BlenderBridge() if args.use_render_bridge else None
    with prof.measure("blender_init"):
        bridge.launch_and_connect(BLENDER_EXE, mode=BlenderMode.BACKGROUND)
        if render_bridge is not None:
            render_bridge.launch_and_connect(BLENDER_EXE, mode=BlenderMode.BACKGROUND)
    prof.sample_resources(include_gpu=True)

    proj = ProjectManager.create(work_root / "p", "PR")
    case_results: list[dict[str, Any]] = []
    targets = [
        ("def_incorrect_taper", PROOF_4C_ROOT / "fixtures_4b_dev" / "def_incorrect_taper"),
        ("def_outward_bulge", PROOF_4C_ROOT / "fixtures_4b_dev" / "def_outward_bulge"),
        ("h4c_multi_defect_twin_bulge_dent", PROOF_4C_ROOT / "fixtures_4c_holdout" / "h4c_multi_defect_twin_bulge_dent"),
    ]

    try:
        for nm, fdir in targets:
            if not fdir.exists():
                print(f"[SKIP] missing cached fixture: {fdir}", flush=True)
                continue
            ct0 = time.monotonic()
            rid = f"pr_{zlib.crc32(nm.encode()) % 100000:05d}"
            sb = WorkingCopySandbox(work_root=proj.refinement_work_dir, run_id=rid, original_mesh_path=fdir / "candidate.glb")
            runner_kwargs: dict[str, Any] = {
                "bridge": bridge,
                "blender_executable": BLENDER_EXE,
                "sandbox": sb,
                "run_id": rid,
                "reference_paths": _load_refs(fdir),
                "protected_regions": _protected_from_gt(fdir),
                "db": proj.db,
                "config": IterativeRefinementConfig(max_iterations=3, max_wall_seconds=180.0),
                "known_aligned_camera": True,
                "render_resolution": 512,
                "max_candidates_per_iter": 3,
            }
            if args.use_render_bridge:
                runner_kwargs["render_bridge"] = render_bridge
            runner = IterativeDeformationRunner(**runner_kwargs)
            print(f"[PROFILE:{args.tag}] Running {nm}...", flush=True)
            ires = runner.run(case_name=nm, save_iter_previews=False)
            snap = prof.sample_resources(include_gpu=True)
            dt = round(time.monotonic() - ct0, 2)
            row = {
                "name": nm,
                "wall_seconds": dt,
                "outcome": ires.outcome.value,
                "iou_before": round(ires.initial_iou, 4),
                "iou_after": round(ires.final_iou, 4),
                "iters": len(ires.iterations),
                "tree_rss_mb": snap["tree_rss_mb"],
                "vram_used_mb": snap.get("vram_used_mb"),
            }
            case_results.append(row)
            print(f"  -> {nm}: {dt:.2f}s | {ires.outcome.value} | iou {ires.initial_iou:.3f}->{ires.final_iou:.3f} | it={len(ires.iterations)} | tree_rss={snap['tree_rss_mb']:.1f}MB", flush=True)

        # Treasure Chest disposable copy (suggest_only render + inspect + compare)
        pjson = REAL_PROJECTS_ROOT / "Treasure Chest Test" / "project.json"
        if pjson.exists():
            meta = json.loads(pjson.read_text(encoding="utf-8"))
            src_glb = REAL_PROJECTS_ROOT / "Treasure Chest Test" / meta["active_model_rel_path"]
            refs = {}
            for r in meta.get("references") or []:
                slot = str(r.get("slot", ""))
                rel = r.get("processed_rel_path") or r.get("original_rel_path")
                if slot in insp_ren.CORE_ORTHO_VIEWS and rel and (REAL_PROJECTS_ROOT / "Treasure Chest Test" / rel).exists():
                    refs[slot] = REAL_PROJECTS_ROOT / "Treasure Chest Test" / rel
            disp = work_root / "chest_copy.glb"
            shutil.copy2(src_glb, disp)
            ct0 = time.monotonic()
            print(f"[PROFILE:{args.tag}] Running Treasure Chest Test (disposable copy, suggest_only)...", flush=True)
            rcfg = insp_ren.InspectionRenderConfig(
                views=list(insp_ren.CORE_ORTHO_VIEWS),
                passes=["clay", "silhouette", "depth", "normal"],
                resolution=512,
            )
            rk: dict[str, Any] = {"config": rcfg}
            if args.use_render_bridge:
                rk["render_bridge"] = render_bridge
            ren = insp_ren.render_inspection_for_mesh(disp, BLENDER_EXE, work_root / "rw_ren", **rk)
            insp_comp.compare_references_to_renders(refs, ren.files, work_root / "rw_ov")
            insp_geo.inspect_mesh_geometry(disp)
            snap = prof.sample_resources(include_gpu=True)
            dt = round(time.monotonic() - ct0, 2)
            case_results.append({
                "name": "Treasure Chest Test (copy)",
                "wall_seconds": dt,
                "outcome": "suggest_only",
                "tree_rss_mb": snap["tree_rss_mb"],
                "vram_used_mb": snap.get("vram_used_mb"),
            })
            print(f"  -> Treasure Chest Test: {dt:.2f}s | tree_rss={snap['tree_rss_mb']:.1f}MB", flush=True)
    finally:
        if render_bridge is not None:
            render_bridge.disconnect(graceful=True)
        bridge.disconnect(graceful=True)
        proj.close()

    with prof.measure("reporting"):
        summary = {
            "tag": args.tag,
            "use_render_bridge": bool(args.use_render_bridge),
            "cases": case_results,
            "profile": prof.to_dict(),
        }
        out_p = OUT_ROOT / f"{args.tag}_profile.json"
        out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Reload after writing so reporting bucket is included accurately
    summary["profile"] = prof.to_dict()
    (OUT_ROOT / f"{args.tag}_profile.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n=== PROFILE SUMMARY ({args.tag}) — Wall={summary['profile']['wall_seconds']}s ===", flush=True)
    for bname, bs in summary["profile"]["buckets"].items():
        if bs["calls"] > 0 or bs["total_ms"] > 0:
            print(f"  {bname:24s}: {bs['total_ms']/1000.0:7.2f}s ({bs['pct_of_measured']:5.1f}%)  calls={bs['calls']:3d}  max={bs['max_ms']:7.1f}ms", flush=True)
    res = summary["profile"]["resources"]
    print(f"  Process-tree RSS peak   : parent={res['peak_parent_rss_mb']} MB + children={res['peak_children_rss_mb']} MB = {res['peak_tree_rss_mb']} MB", flush=True)
    print(f"  GPU VRAM/Util peak      : {res['peak_vram_used_mb']} MB / {res['peak_gpu_util_pct']}%", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
