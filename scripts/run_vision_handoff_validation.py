"""Phase 3E → Phase 4 handoff live validation sweep (Linux / AMD).

Runs the full pipeline headlessly against an existing Forge3D project:

  1. **Phase 3E inspection** — geometry + reference comparison + local VLM hybrid fusion
     (`InspectionJobWorker`, mode ``standard_hybrid``) over the project's active mesh, producing a
     persisted report whose findings mix measured-geometry and `AI_VISUAL_INFERENCE` sources.
  2. **Phase 4 handoff** — the same report is fed to ``scripts/phase4_sculpt_agent.py`` via
     ``--vision-report`` so its VLM findings are injected into the autonomous sculpt agent's
     target pool alongside geometry findings.
  3. **Summary JSON** — vision status, finding source-type counts, agent stop reason / iterations,
     and whether any Phase 4 iteration actually targeted an injected VLM finding id.

VRAM note (single-GPU AMD): the vision backend supervises its own llama-server on a free port for
the Qwen3-VL GGUF; if a Qwen4 harness server occupies :8081, stop it before this sweep and restart
it afterwards (see ``llamaqwen -stop`` / the dance script).

Usage::

    .venv/bin/python scripts/run_vision_handoff_validation.py \
        --project ~/Projects/Forge3D/Drake_Test \
        [--mode standard_hybrid] [--resolution 512] [--skip-agent] \
        [--report-out /tmp/opencode/handoff_sweep_report.json]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from forge3d.config.settings import AppSettings
from forge3d.core.models import AssetCategory
from forge3d.hardware.gpu_manager import GpuResourceManager
from forge3d.inspection.job_runner import InspectionJobWorker
from forge3d.inspection.schemas import FindingSourceType, InspectionReport
from forge3d.models.manager import ModelManagerService
from forge3d.project.manager import ProjectManager
from forge3d.vision.backends.llamacpp_backend import LlamaCppVisionBackend
from forge3d.vision.inspector import VisionInspector

REPO_ROOT = Path(__file__).resolve().parents[1]


def _resolve_mesh(project: ProjectManager, override: Path | None) -> Path:
    if override is not None:
        return override.resolve()
    rel = project.metadata.active_model_rel_path
    if rel:
        p = (project.root_dir / rel).resolve()
        if p.exists():
            return p
    raise SystemExit(f"No active mesh in project '{project.metadata.name}' — pass --mesh explicitly.")


def _asset_category(project: ProjectManager) -> AssetCategory:
    try:
        return AssetCategory[project.metadata.asset_category.upper()]
    except KeyError:
        return AssetCategory.PROP


def run_inspection(
    project: ProjectManager,
    mesh_path: Path,
    settings: AppSettings,
    mode: str,
    resolution: int,
) -> InspectionReport:
    """Headless equivalent of the main window's start_inspection() with a local VLM backend."""
    svc = ModelManagerService(settings.resolve_models_dir())
    entry = svc.get_model(settings.default_vision_model)
    if entry is None or not entry.installed:
        installed = svc.list_installed_vision_models(backend_id="llamacpp_local")
        entry = installed[0] if installed else None
    if entry is None:
        raise SystemExit(
            f"No local vision model installed (default '{settings.default_vision_model}'); "
            "the sweep would produce geometry findings only."
        )

    backend = LlamaCppVisionBackend(
        server_executable=settings.resolve_llama_server_path(),
        endpoint_url="",  # spawn mode: supervise our own llama-server for the vision GGUF
    )
    inspector = VisionInspector(backend)
    gpu_manager = GpuResourceManager(
        reserve_mb=float(settings.gpu_vram_reserve_mb),
        budget_mb=float(settings.gpu_vram_budget_mb),
    )

    worker = InspectionJobWorker(
        mesh_path=mesh_path,
        mode=mode,
        category=_asset_category(project),
        render_resolution=resolution,
        project=project,
        blender_executable=settings.blender_executable,
        cache_root=project.root_dir / "renders" / "inspection_cache",
        vision_inspector=inspector,
        vision_model_entry=entry,
        models_dir=settings.resolve_models_dir(),
        gpu_manager=gpu_manager,
    )

    holder: dict[str, Any] = {}
    worker.stage_changed.connect(lambda msg, _d, _t: print(f"[sweep] {msg}", flush=True))
    worker.report_ready.connect(lambda report: holder.__setitem__("report", report))
    worker.job_failed.connect(lambda msg: holder.__setitem__("failed", msg))
    worker.job_cancelled.connect(lambda msg: holder.__setitem__("cancelled", msg))

    try:
        worker.run()  # direct call — signals fire inline, no Qt event loop needed
    finally:
        try:
            backend.shutdown()
        except Exception:
            pass

    if "failed" in holder:
        raise SystemExit(f"Inspection failed: {holder['failed']}")
    if "cancelled" in holder:
        raise SystemExit(f"Inspection cancelled: {holder['cancelled']}")
    return holder["report"]


def run_agent(
    project: ProjectManager,
    mesh_path: Path,
    vision_report_path: Path,
    agent_report_out: Path,
) -> dict[str, Any]:
    cmd = [
        str(REPO_ROOT / ".venv" / "bin" / "python"),
        str(REPO_ROOT / "scripts" / "phase4_sculpt_agent.py"),
        "--project", str(project.root_dir),
        "--mesh", str(mesh_path),
        "--vision-report", str(vision_report_path),
        "--report-out", str(agent_report_out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    tail = "\n".join(proc.stdout.splitlines()[-15:])
    if proc.returncode != 0:
        raise SystemExit(f"Phase 4 driver exited {proc.returncode}:\n{tail}\n{proc.stderr[-2000:]}")
    try:
        return json.loads(agent_report_out.read_text())
    except Exception:
        return {"error": "agent report missing", "stdout_tail": tail}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--project", type=Path, default=None, help="Forge3D project dir (default: Drake_Test)")
    parser.add_argument("--mesh", type=Path, default=None, help="Mesh override (default: project active mesh)")
    parser.add_argument("--mode", default="standard_hybrid", choices=["reference_comparison", "standard_hybrid", "deep_comprehensive", "full"])
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--skip-agent", action="store_true", help="Run inspection only (no Phase 4 handoff)")
    parser.add_argument(
        "--report-out", type=Path, default=Path("/tmp/opencode/handoff_sweep_report.json"),
        help="Summary JSON output path",
    )
    args = parser.parse_args()

    project_dir = args.project or Path.home() / "Projects" / "Forge3D" / "Drake_Test"
    project = ProjectManager.open(project_dir)
    mesh_path = _resolve_mesh(project, args.mesh)
    settings = AppSettings.load()

    t0 = time.monotonic()
    print(f"[sweep] project={project.metadata.name} mesh={mesh_path.name} mode={args.mode}")
    report = run_inspection(project, mesh_path, settings, args.mode, args.resolution)
    inspect_s = round(time.monotonic() - t0, 1)

    vision_report_path = args.report_out.with_name("handoff_vision_report.json")
    vision_report_path.write_text(json.dumps(report.model_dump(mode="json"), indent=2))

    src_counts = Counter(f.source_type.value for f in report.findings)
    vlm_ids = [f.id for f in report.findings if f.source_type is FindingSourceType.AI_VISUAL_INFERENCE]
    print(f"[sweep] inspection done ({inspect_s}s): {len(report.findings)} findings, vision_status={report.vision_status}")
    print(f"[sweep] source types: {dict(src_counts)} | VLM finding ids: {vlm_ids}")

    summary: dict[str, Any] = {
        "project": project.metadata.name,
        "mesh": str(mesh_path),
        "mode": args.mode,
        "inspection_seconds": inspect_s,
        "vision_status": report.vision_status,
        "vision_error": report.vision_error,
        "finding_count": len(report.findings),
        "finding_source_counts": dict(src_counts),
        "vlm_finding_ids": vlm_ids,
        "vision_report_path": str(vision_report_path),
    }

    if not args.skip_agent:
        agent = run_agent(project, mesh_path, vision_report_path, args.report_out.with_name("handoff_agent_report.json"))
        targeted = [i.get("finding_id") for i in agent.get("iterations", [])]
        summary["agent"] = {
            "stopped_reason": agent.get("stopped_reason"),
            "iterations": len(agent.get("iterations", [])),
            "targeted_finding_ids": targeted,
            "targeted_vlm_ids": [fid for fid in targeted if fid in vlm_ids],
            "accepted_count": agent.get("accepted_count"),
            "reverted_count": agent.get("reverted_count"),
            "duration_seconds": agent.get("duration_seconds"),
        }
        print(f"[sweep] agent done: {summary['agent']['stopped_reason']}, targeted VLM ids: {summary['agent']['targeted_vlm_ids']}")

    args.report_out.write_text(json.dumps(summary, indent=2))
    print(f"[sweep] summary → {args.report_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())