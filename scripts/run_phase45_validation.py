"""Phase 4.5 Regional Reconstruction live validation sweep (Linux / AMD).

Runs the full regional-reconstruction pipeline headlessly against an existing Forge3D project:

  1. **Inspection** — a fresh ``quick_geometry`` inspection over the project's active mesh (no Blender,
     no VRAM) producing a report whose deterministic geometric band regions feed candidate planning;
     or reuse a previously saved report via ``--report-path``.
  2. **Planning** — ``plan_reconstruction_candidates()`` routes flagged/suitable regions through
     regional reference cropping (cv2/PIL only).
  3. **Reconstruction** — ``RegionalReconstructionEngine`` generates isolated high-res components with
     the local Hunyuan3D backend (model loads once per run, unloads at the end) and stitches each onto
     the primary mesh via the ``stitch_component`` bridge op (checkpointed + reversible).
  4. **Summary JSON** — per-component status/scale/notes, stitch stats, wall time, and a post-run mesh
     hash to confirm the union actually mutated the asset.

VRAM note (single-GPU AMD): Hunyuan3D-2mv needs the whole card; if a Qwen4 harness server occupies
:8081, stop it before this sweep and restart it afterwards (see ``llamaqwen -stop`` / the dance script).

Usage::

    .venv/bin/python scripts/run_phase45_validation.py \
        --project ~/Projects/Forge3D/Drake_Test \
        [--mesh PATH] [--report-path report.json] [--fresh-inspection] \
        [--max-region-coverage 0.5] [--max-components 2] [--no-stitch] \
        [--overlap-scale 1.08] [--seed 42] [--report-out /tmp/opencode/phase45_sweep_report.json]

Default report source: the newest saved inspection report that carries regions (hybrid/VLM reports
localize true regional candidates; plain geometry-only runs save band regions without flags).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from pathlib import Path
from typing import Any

from forge3d.config.settings import AppSettings
from forge3d.generation.backends.hy3dgen_backend import Hunyuan3DLocalBackend
from forge3d.inspection.job_runner import InspectionJobWorker
from forge3d.inspection.schemas import InspectionReport
from forge3d.models.manager import ModelManagerService
from forge3d.project.manager import ProjectManager
from forge3d.reconstruction.engine import (
    RegionalReconstructionEngine,
    compute_file_sha256,
    plan_reconstruction_candidates,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _asset_category(project: ProjectManager):
    from forge3d.core.models import AssetCategory

    try:
        return AssetCategory[project.metadata.asset_category.upper()]
    except KeyError:
        return AssetCategory.PROP


def _resolve_mesh(project: ProjectManager, override: Path | None) -> Path:
    if override is not None:
        return override.resolve()
    rel = project.metadata.active_model_rel_path
    if rel:
        p = (project.root_dir / rel).resolve()
        if p.exists():
            return p
    raise SystemExit(f"No active mesh in project '{project.metadata.name}' — pass --mesh explicitly.")


def _latest_report_with_candidates(project: ProjectManager) -> Path | None:
    """Newest saved report whose regions actually yield reconstruction candidates.

    Merely carrying regions is not enough — geometry-only runs save unflagged band regions (PROP/
    PRECISION bands are never suitable), so this walks reports newest-first and keeps the first one
    where ``identify_reconstruction_candidates`` finds at least one region.
    """
    from forge3d.inspection.agent_interface import identify_reconstruction_candidates

    insp = project.root_dir / "inspections"
    paths = sorted(insp.glob("*/report.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for p in paths:
        try:
            d = json.loads(p.read_text())
            report = InspectionReport.model_validate(d)
        except Exception:
            continue
        if identify_reconstruction_candidates(report):
            return p
    return None


def run_quick_inspection(project: ProjectManager, mesh_path: Path) -> Any:
    """Geometry-only inspection — cheap (no Blender/VRAM), still builds the default geometric band regions."""
    worker = InspectionJobWorker(
        mesh_path=mesh_path,
        mode="quick_geometry",
        category=_asset_category(project),
        project=project,
        blender_executable="",
    )
    holder: dict[str, Any] = {}
    worker.report_ready.connect(lambda report: holder.__setitem__("report", report))
    worker.job_failed.connect(lambda msg: holder.__setitem__("failed", msg))
    try:
        worker.run()  # direct call — signals fire inline, no Qt event loop needed
    finally:
        pass
    if "failed" in holder:
        raise SystemExit(f"Inspection failed: {holder['failed']}")
    return holder["report"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--project", type=Path, default=None, help="Forge3D project dir (default: Drake_Test)")
    parser.add_argument("--mesh", type=Path, default=None, help="Mesh override (default: project active mesh)")
    parser.add_argument(
        "--report-path", type=Path, default=None,
        help="Reuse this report.json instead of the newest saved report carrying regions",
    )
    parser.add_argument(
        "--fresh-inspection", action="store_true",
        help="Run a fresh quick_geometry inspection instead of reusing a saved report (geometry bands only — "
        "PROP/PRECISION bands are not flagged suitable, so VLM-localized regions from a hybrid report usually win)",
    )
    parser.add_argument(
        "--max-region-coverage", type=float, default=0.5,
        help="Drop candidates whose region bounds cover more than this fraction of the mesh bbox volume "
        "(whole-view regions are asset-wide regeneration, not regional reconstruction; default 0.5)",
    )
    parser.add_argument("--max-components", type=int, default=2, help="Cap reconstruction candidates (default 2)")
    parser.add_argument(
        "--plan-only", action="store_true", help="Plan candidates and exit without generating/stitching (no VRAM needed)"
    )
    parser.add_argument("--no-stitch", action="store_true", help="Generate components without boolean-union stitching")
    parser.add_argument("--overlap-scale", type=float, default=1.08)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--report-out", type=Path, default=Path("/tmp/opencode/phase45_sweep_report.json"),
        help="Summary JSON output path",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s", stream=sys.stdout)

    project_dir = args.project or Path.home() / "Projects" / "Forge3D" / "Drake_Test"
    project = ProjectManager.open(project_dir)
    mesh_path = _resolve_mesh(project, args.mesh)
    settings = AppSettings.load()
    models_dir = settings.resolve_models_dir()

    svc = ModelManagerService(models_dir)
    entry = svc.get_model("hunyuan3d-2mv")
    if entry is None or not entry.installed:
        raise SystemExit("hunyuan3d-2mv is not installed/verified under the models dir.")

    print(f"[4.5] project={project.metadata.name} mesh={mesh_path.name}", flush=True)
    pre_sha = compute_file_sha256(mesh_path)

    # --- 1. inspection -----------------------------------------------------------
    if args.report_path:
        report = InspectionReport.model_validate(json.loads(args.report_path.read_text()))
        print(f"[4.5] reused report {report.report_id} (regions={len(report.regions)})", flush=True)
    elif args.fresh_inspection:
        t0 = time.monotonic()
        report = run_quick_inspection(project, mesh_path)
        print(
            f"[4.5] quick inspection in {time.monotonic() - t0:.1f}s — regions={len(report.regions)} "
            f"findings={len(report.findings)}",
            flush=True,
        )
    else:
        latest = _latest_report_with_candidates(project)
        if latest is None:
            raise SystemExit(
                "No saved inspection report yields reconstruction candidates — pass --report-path pointing at a "
                "hybrid/VLM report, or run one from the UI first."
            )
        report = InspectionReport.model_validate(json.loads(latest.read_text()))
        print(f"[4.5] reused newest candidate-bearing report {report.report_id} ({latest}) (regions={len(report.regions)})", flush=True)

    # --- 2. planning ---------------------------------------------------------------
    candidates = plan_reconstruction_candidates(project, report)
    if args.max_region_coverage > 0 and candidates:
        from forge3d.inspection.geometry import load_combined_raw_mesh

        verts, _faces, _, _m = load_combined_raw_mesh(mesh_path)
        bmin, bmax = verts.min(axis=0), verts.max(axis=0)
        msize = [max(float(bmax[i] - bmin[i]), 1e-6) for i in range(3)]

        def _coverage(c) -> float:
            if not c.bounds_3d_gltf:
                return 1.0
            gmin, gmax = c.bounds_3d_gltf[0], c.bounds_3d_gltf[1]
            return math.prod((float(gmax[i]) - float(gmin[i])) / msize[i] for i in range(3))

        kept, dropped = [], []
        for c in candidates:
            cov = _coverage(c)
            (kept if cov <= args.max_region_coverage else dropped).append((c, cov))
        print(
            f"[4.5] coverage filter ≤{args.max_region_coverage:.2f}: kept {len(kept)}, "
            f"dropped {len(dropped)} whole-view region(s)",
            flush=True,
        )
        for c, cov in dropped:
            print(f"    - dropped [{cov:.2f}] {c.label!r}", flush=True)
        candidates = [c for c, _ in kept]

    with_refs = [c for c in candidates if c.has_references]
    print(f"[4.5] planned {len(candidates)} candidate(s), {len(with_refs)} with croppable references:", flush=True)
    for c in candidates:
        views = ",".join(sorted(c.crop_paths)) or "—"
        print(f"    - {c.label!r} region={c.region_id} method={c.detection_method} views=[{views}]", flush=True)
    if not candidates:
        raise SystemExit(
            "No reconstruction candidates survived planning — the report needs VLM-localized regions "
            "(suitable_for_regional_reconstruction) or findings mapped onto region ids."
        )

    if args.plan_only:
        print("[4.5] --plan-only: stopping before generation.", flush=True)
        return 0

    # --- 3. reconstruction -----------------------------------------------------------
    backend = Hunyuan3DLocalBackend(settings.resolve_ai_worker_python())
    engine = RegionalReconstructionEngine(
        backend=backend,
        model_entry=entry,
        models_dir=models_dir,
        project=project,
        blender_executable=settings.blender_executable,
    )
    t0 = time.monotonic()
    summary = engine.run(
        mesh_path,
        candidates=candidates[: max(1, args.max_components)] or None,
        cancel_event=None,
        max_components=args.max_components,
        stitch=not args.no_stitch,
        overlap_scale=args.overlap_scale,
        seed=args.seed,
    )
    wall = time.monotonic() - t0

    # --- 4. summary --------------------------------------------------------------------
    # The unions live in the engine's private Blender scene until exported; hash the stitched
    # export when present (that is the result artifact), else fall back to the source mesh.
    result_mesh = Path(summary.stitched_mesh_path) if summary.stitched_mesh_path else mesh_path
    post_sha = compute_file_sha256(result_mesh) if result_mesh.exists() else ""
    payload = summary.model_dump(mode="json")
    payload["sweep"] = {
        "project_dir": str(project.root_dir),
        "mesh_name": mesh_path.name,
        "result_mesh": str(result_mesh),
        "pre_mesh_sha256": pre_sha,
        "post_mesh_sha256": post_sha,
        "mesh_mutated": bool(post_sha) and pre_sha != post_sha,
        "wall_seconds_sweep": round(wall, 1),
        "max_components": args.max_components,
        "stitch": not args.no_stitch,
        "overlap_scale": args.overlap_scale,
        "seed": args.seed,
    }
    args.report_out.write_text(json.dumps(payload, indent=2))

    print(f"\n[4.5] run {summary.run_id} status={summary.status} wall={wall:.1f}s", flush=True)
    print(
        f"[4.5] stitched={summary.stitched_components} unattached={summary.unattached_components} "
        f"failed={summary.failed_components} of {summary.total_components}",
        flush=True,
    )
    for res in summary.results:
        print(f"    - [{res.status}] {res.label} ({res.wall_seconds:.1f}s) {'; '.join(res.notes)}", flush=True)
    print(
        f"[4.5] stitched export: {summary.stitched_mesh_path or '—'} | mesh mutated: "
        f"{payload['sweep']['mesh_mutated']} | report: {args.report_out}",
        flush=True,
    )
    return 0 if summary.status in ("completed", "partial") else 1


if __name__ == "__main__":
    raise SystemExit(main())