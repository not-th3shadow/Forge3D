#!/usr/bin/env python3
"""Phase 4 autonomous sculpt agent driver — headless checkpoint-guarded correction loop.

Launches a Forge3D-owned background Blender, imports the target mesh, then runs the
:class:`~forge3d.agent.sculpt_agent.AutonomousSculptAgent` Observe→Plan→Checkpoint→Modify→
Evaluate→Accept/Revert loop against it and exports the corrected mesh + a JSON run summary.

Example:
    .venv/bin/python scripts/phase4_sculpt_agent.py \
        --project ~/Projects/Forge3D/Drake_Test \
        --mesh ~/Projects/Forge3D/Drake_Test/meshes/generated_raw/<mesh>.glb \
        --max-iterations 6

Environment:
    FORGE3D_BLENDER_EXECUTABLE  Optional override for the Blender executable.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]

try:  # editable install or pytest pythonpath
    import forge3d  # noqa: F401
except ImportError:  # plain checkout — fall back to the src layout
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from forge3d.agent.sculpt_agent import AutonomousSculptAgent, SculptAgentConfig
from forge3d.blender.bridge import BlenderBridge
from forge3d.blender.detector import detect_blender_installations
from forge3d.config.settings import AppSettings
from forge3d.core.models import BlenderMode
from forge3d.inspection.schemas import FindingSourceType, InspectionFinding, InspectionReport
from forge3d.project.manager import ProjectManager


def load_vision_findings(path: Path) -> list[InspectionFinding]:
    """Extract AI_VISUAL_INFERENCE findings from a persisted Phase 3E inspection report.

    Accepts either a full report JSON (``findings`` key) or a bare findings list, so both
    ``inspections/<id>/report.json`` dumps and hand-authored finding files work.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        raw_findings = data.get("findings", [])
    elif isinstance(data, list):
        raw_findings = data
    else:
        raise SystemExit(f"{path}: expected a report object or findings array")
    findings = [InspectionFinding.model_validate(item) for item in raw_findings]
    vision = [f for f in findings if f.source_type is FindingSourceType.AI_VISUAL_INFERENCE]
    if not vision:
        raise SystemExit(f"{path}: no AI_VISUAL_INFERENCE findings found ({len(findings)} total)")
    return vision


def resolve_blender_executable(settings: AppSettings, override: str = "") -> str:
    if override:
        return override
    env_override = os.environ.get("FORGE3D_BLENDER_EXECUTABLE", "")
    if env_override:
        return env_override
    if settings.blender_executable:
        return settings.blender_executable
    installs = detect_blender_installations()
    if not installs:
        raise SystemExit("No Blender installation detected — pass --blender or set blender_executable.")
    return installs[0].executable


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 4 autonomous sculpt agent (headless).")
    parser.add_argument("--project", required=True, type=Path, help="Existing Forge3D project directory")
    parser.add_argument("--mesh", type=Path, default=None, help="Mesh to import into the scene (GLB/OBJ/STL)")
    parser.add_argument("--blender", default="", help="Blender executable override")
    parser.add_argument("--max-iterations", type=int, default=6)
    parser.add_argument("--strength", type=float, default=0.35)
    parser.add_argument("--radius-scale", type=float, default=1.0)
    parser.add_argument("--smooth-factor", type=float, default=0.5)
    parser.add_argument("--smooth-iterations", type=int, default=4)
    parser.add_argument("--stall-max-attempts", type=int, default=3)
    parser.add_argument(
        "--vision-report",
        type=Path,
        default=None,
        help="Phase 3E inspection report JSON (or findings array) whose AI_VISUAL_INFERENCE "
        "findings are injected into the agent's target pool (Phase 3E → Phase 4 handoff)",
    )
    parser.add_argument(
        "--export-out",
        type=Path,
        default=None,
        help="Final corrected GLB export path (default: <project>/meshes/sculpt_agent_final.glb)",
    )
    parser.add_argument("--report-out", type=Path, default=Path("/tmp/opencode/phase4_sculpt_report.json"))
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    project_dir = args.project.expanduser().resolve()
    if not project_dir.exists():
        raise SystemExit(f"Project directory not found: {project_dir}")
    project = ProjectManager.open(project_dir)

    exe = resolve_blender_executable(AppSettings.load(), args.blender)
    bridge = BlenderBridge()

    def _status(message: str) -> None:
        print(f"[sculpt-agent] {message}", flush=True)

    vision_findings: list[InspectionFinding] = []
    if args.vision_report is not None:
        vision_findings = load_vision_findings(args.vision_report.expanduser().resolve())
        _status(f"Loaded {len(vision_findings)} VLM finding(s) from {args.vision_report}")

    config = SculptAgentConfig(
        max_iterations=args.max_iterations,
        strength=args.strength,
        radius_scale=args.radius_scale,
        smooth_factor=args.smooth_factor,
        smooth_iterations=args.smooth_iterations,
        stall_max_attempts=args.stall_max_attempts,
        status_cb=_status,
        vision_findings=vision_findings,
    )

    t0 = time.monotonic()
    bridge.launch_and_connect(exe, mode=BlenderMode.BACKGROUND, startup_timeout=30.0)
    try:
        if args.mesh is not None:
            mesh_path = args.mesh.expanduser().resolve()
            bridge.execute_tool("import_model", {"path": str(mesh_path)}, timeout=120.0)
            _status(f"Imported mesh: {mesh_path}")

        agent = AutonomousSculptAgent(bridge, project, config=config)
        result = agent.run()

        export_out = args.export_out or (project.root_dir / "meshes" / "sculpt_agent_final.glb")
        bridge.execute_tool("export_glb", {"path": str(export_out), "apply_modifiers": True}, timeout=120.0)
        _status(f"Final mesh exported to {export_out}")

        summary = {
            "project": str(project.root_dir),
            "mesh": str(args.mesh) if args.mesh else "",
            "blender_executable": exe,
            "config": asdict(config)
            | {
                "status_cb": None,
                "vision_findings": [f.model_dump(mode="json") for f in vision_findings],
            },
            "stopped_reason": result.stopped_reason,
            "accepted_count": result.accepted_count,
            "reverted_count": result.reverted_count,
            "duration_seconds": round(time.monotonic() - t0, 3),
            "iterations": [
                {
                    "index": r.index,
                    "finding_id": r.finding_id,
                    "region_label": r.region_label,
                    "tool_name": r.tool_name,
                    "params": r.params,
                    "checkpoint_label": r.checkpoint_label,
                    "decision": r.decision,
                    "reason": r.reason,
                    "improvements": r.improvements,
                    "regressions": r.regressions,
                }
                for r in result.iterations
            ],
            "export_out": str(export_out),
        }
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        print(f"--- summary ---")
        print(json.dumps({k: v for k, v in summary.items() if k != "iterations"}, indent=2))
        print(f"Report written to {args.report_out}")
    finally:
        bridge.disconnect(graceful=True)
        project.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())