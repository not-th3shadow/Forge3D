"""Phase 4 autonomous sculpting agent — structured Observe→Plan→Checkpoint→Modify→Render→Evaluate→Accept/Revert loop.

The agent drives a connected ``BlenderBridge`` through headless bmesh sculpt brushes, guarding every
modification with a project checkpoint and evaluating each iteration with the deterministic geometry
inspection engine (O(F) checks + quality scorecard). Regressions revert to the pre-modification
checkpoint; repeated failed attempts on the same target are stall-detected via
:class:`~forge3d.inspection.agent_interface.CorrectionAttemptTracker`.

Pure orchestrator: no Qt, no VLM required — usable from headless driver scripts and (later) the UI.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from forge3d.blender.bridge import BlenderBridge
from forge3d.core.models import OperationRecord
from forge3d.inspection.agent_interface import (
    CorrectionAttemptTracker,
    detect_regression,
    evaluate_before_after,
    select_affected_region,
    select_highest_priority_defect,
)
from forge3d.inspection.geometry import GeometryCheckConfig, geometry_result_to_findings, inspect_mesh_geometry
from forge3d.inspection.regions import gltf_to_blender
from forge3d.inspection.schemas import AssetRegion, InspectionFinding, InspectionReport
from forge3d.inspection.scoring import compute_quality_scorecard
from forge3d.inspection.storage import save_inspection_report
from forge3d.project.manager import ProjectManager

logger = logging.getLogger(__name__)

# Tools the autonomous planner may select. sculpt_grab is deliberately excluded: it needs a
# displacement-direction hint the geometry-only evaluator cannot infer, so agents address defects
# with smooth_region (flatten bulges) or sculpt_draw (inflate along normals).
_PLANNER_TOOLS: tuple[str, ...] = ("sculpt_draw", "smooth_region")


@dataclass
class SculptAgentConfig:
    """Tunables for the autonomous sculpt loop."""

    max_iterations: int = 6
    strength: float = 0.35  # sculpt_draw brush strength (0..1)
    radius_scale: float = 1.0  # multiplier on the focus-region-derived brush radius
    smooth_factor: float = 0.5  # smooth_region Laplacian factor (0..1)
    smooth_iterations: int = 4
    stall_max_attempts: int = 3  # failed attempts before a target is skipped for good
    persist_reports: bool = True  # persist every iteration's evaluation report into the project
    geometry_config: GeometryCheckConfig | None = None
    status_cb: Callable[[str], None] | None = None
    cancel_event: threading.Event | None = None
    vision_findings: list[InspectionFinding] = field(default_factory=list)


@dataclass
class SculptIterationRecord:
    """One Observe→…→Accept/Revert cycle, kept in the agent result for auditability."""

    index: int
    finding_id: str
    region_label: str
    tool_name: str
    params: dict[str, Any]
    checkpoint_label: str
    decision: str  # accepted | reverted
    reason: str
    improvements: list[str] = field(default_factory=list)
    regressions: list[str] = field(default_factory=list)


@dataclass
class SculptAgentResult:
    """Aggregate outcome of an autonomous sculpt run."""

    iterations: list[SculptIterationRecord] = field(default_factory=list)
    accepted_count: int = 0
    reverted_count: int = 0
    stopped_reason: str = ""
    duration_seconds: float = 0.0


def plan_sculpt_action(
    finding: InspectionFinding,
    region: AssetRegion | None,
    mesh_bounds_gltf: list[list[float]],
    radius_scale: float = 1.0,
    strength: float = 0.35,
    smooth_factor: float = 0.5,
    smooth_iterations: int = 4,
) -> tuple[str, dict[str, Any]] | None:
    """Map a finding (+ its region) to a headless sculpt tool call in Blender-local coordinates.

    Bounds priority: finding focus bounds → region bounds → whole-mesh bounds (global fallback).
    glTF Y-up bounds are converted to Blender Z-up via :func:`gltf_to_blender`.
    """
    bounds = finding.focus_bounds_gltf or (region.bounds_3d_gltf if region is not None else None)
    if bounds is None or len(bounds) != 2:
        bounds = mesh_bounds_gltf
    lo, hi = bounds[0], bounds[1]
    mid_gltf = np.asarray([(lo[i] + hi[i]) / 2.0 for i in range(3)], dtype=np.float64)
    center_bl = gltf_to_blender(mid_gltf)
    span = max(float(hi[i]) - float(lo[i]) for i in range(3))
    radius = max(span * 0.75, 1e-3) * radius_scale

    tool = finding.suggested_blender_tool if finding.suggested_blender_tool in _PLANNER_TOOLS else "smooth_region"
    params: dict[str, Any] = {
        "center": [round(float(c), 6) for c in center_bl],
        "radius": round(radius, 6),
    }
    if tool == "sculpt_draw":
        params["strength"] = strength
        params["direction"] = "normal"
    else:
        params["factor"] = smooth_factor
        params["iterations"] = smooth_iterations
    return tool, params


class AutonomousSculptAgent:
    """Checkpoint-guarded autonomous sculpt loop over a connected Blender bridge."""

    def __init__(
        self,
        bridge: BlenderBridge,
        project: ProjectManager,
        config: SculptAgentConfig | None = None,
    ) -> None:
        self.bridge = bridge
        self.project = project
        self.config = config or SculptAgentConfig()

    @property
    def working_mesh_path(self) -> Path:
        return self.project.root_dir / "meshes" / "sculpt_agent_working.glb"

    def _status(self, message: str) -> None:
        logger.info(message)
        if self.config.status_cb is not None:
            try:
                self.config.status_cb(message)
            except Exception:
                logger.exception("Sculpt agent status callback failed.")

    def export_working_mesh(self) -> Path:
        """Export the current Blender scene state to the agent's working GLB for evaluation."""
        out = self.working_mesh_path
        out.parent.mkdir(parents=True, exist_ok=True)
        self.bridge.execute_tool("export_glb", {"path": str(out), "apply_modifiers": True}, timeout=120.0)
        return out

    def build_geometry_report(self) -> InspectionReport:
        """Deterministic geometry-only evaluation report of the current scene export."""
        mesh_path = self.export_working_mesh()
        geo = inspect_mesh_geometry(mesh_path, config=self.config.geometry_config)
        findings = geometry_result_to_findings(geo)
        scorecard = compute_quality_scorecard(geo=geo, comparison=None, findings=findings, vision_ran=False)
        report = InspectionReport(
            project_name=self.project.metadata.name,
            mesh_path=str(mesh_path),
            mesh_sha256=geo.mesh_sha256,
            mesh_version_id=geo.mesh_sha256[:12],
            asset_category=self.project.metadata.asset_category,
            inspection_mode="sculpt_agent",
            geometry=geo,
            findings=findings,
            scorecard=scorecard,
            notes=["Geometry-only evaluation report generated by the Phase 4 autonomous sculpt agent."],
        )
        if self.config.persist_reports:
            save_inspection_report(report, project=self.project)
        return report

    def _bounds_gltf(self, report: InspectionReport) -> list[list[float]]:
        geo = report.geometry
        if geo is None:
            return [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]
        return [list(geo.bounds_min), list(geo.bounds_max)]

    def run(self) -> SculptAgentResult:
        """Execute the autonomous loop until convergence, stall, iteration cap, or cancellation."""
        cfg = self.config
        t0 = time.monotonic()
        result = SculptAgentResult()
        tracker = CorrectionAttemptTracker(max_attempts_per_target=cfg.stall_max_attempts)
        excluded: set[str] = set()
        # Injected VLM findings (Phase 3E handoff) carry stable ids; a targeted one that is accepted
        # with improvement is treated as addressed since geometry evaluation cannot confirm
        # aesthetic resolution.
        injected_ids = {f.id for f in cfg.vision_findings}
        # Region-level stall counters: geometry findings rotate fresh ids every re-inspection, so a
        # region whose tool keeps reverting must be excluded even while the finding ids keep changing.
        region_stalls: dict[str, int] = {}
        stalled_regions: set[str] = set()
        stopped_reason = "max_iterations_reached"

        for i in range(1, max(1, cfg.max_iterations) + 1):
            if cfg.cancel_event is not None and cfg.cancel_event.is_set():
                stopped_reason = "cancelled"
                break

            # --- Observe: deterministic evaluation of the current scene state ---
            before_report = self.build_geometry_report()
            if cfg.vision_findings:
                # Phase 3E → Phase 4 handoff: VLM-sourced findings join the geometry pool. Their ids
                # are stable across iterations (unlike re-inspected geometry findings), so the
                # per-id exclusion/stall machinery applies to them unchanged.
                before_report.findings.extend(cfg.vision_findings)
            actionable = [
                f
                for f in before_report.findings
                if f.id not in excluded and f.region_label not in stalled_regions
            ]
            filtered = before_report.model_copy(update={"findings": actionable})
            finding = select_highest_priority_defect(filtered)
            if finding is None:
                stopped_reason = "no_actionable_defects"
                break

            # --- Plan: map the defect to a headless sculpt tool call ---
            region = select_affected_region(before_report, finding)
            plan = plan_sculpt_action(
                finding,
                region,
                mesh_bounds_gltf=self._bounds_gltf(before_report),
                radius_scale=cfg.radius_scale,
                strength=cfg.strength,
                smooth_factor=cfg.smooth_factor,
                smooth_iterations=cfg.smooth_iterations,
            )
            if plan is None:
                excluded.add(finding.id)
                continue
            tool_name, params = plan
            self._status(f"Iteration {i}: target '{finding.region_label}' — {tool_name} with radius {params['radius']:.3f}")

            # --- Checkpoint: guard every modification ---
            checkpoint_label = f"sculpt_iter_{i:02d}"
            chk = self.bridge.save_checkpoint(self.project, label=checkpoint_label, step_name=tool_name)

            # --- Modify: headless bmesh sculpt brush ---
            try:
                modify_res = self.bridge.execute_tool(tool_name, params, timeout=120.0)
            except Exception as exc:
                logger.warning("Sculpt tool '%s' failed at iteration %d: %s", tool_name, i, exc)
                self.project.record_operation(
                    OperationRecord(tool_name=tool_name, status="error", summary=f"Iteration {i} modify failed: {exc}")
                )
                result.iterations.append(
                    SculptIterationRecord(
                        index=i, finding_id=finding.id, region_label=finding.region_label,
                        tool_name=tool_name, params=params, checkpoint_label=chk.label,
                        decision="reverted", reason=f"Modify failed: {exc}",
                    )
                )
                result.reverted_count += 1
                tracker.record_attempt(finding.id, succeeded=False)
                if tracker.is_stalled(finding.id):
                    excluded.add(finding.id)
                continue

            # --- Render + Evaluate: re-export and re-inspect the modified scene ---
            after_report = self.build_geometry_report()
            diff = evaluate_before_after(before_report, after_report, before_label=f"iter{i}_before", after_label=f"iter{i}_after")
            regressed = detect_regression(diff)
            accepted = (not regressed) or len(diff.improvements) > len(diff.regressions)

            # --- Accept / Revert ---
            if accepted:
                reason = "no regressions" if not regressed else f"net improvement ({len(diff.improvements)} vs {len(diff.regressions)})"
            else:
                self.bridge.restore_checkpoint(chk, self.project)
                reason = f"regression protection ({len(diff.regressions)} regression(s))"
            succeeded = accepted and len(diff.improvements) > 0
            tracker.record_attempt(finding.id, succeeded=succeeded)

            if succeeded and finding.id in injected_ids:
                # The geometry evaluator cannot confirm aesthetic resolution of a VLM finding;
                # an accepted attempt that improved the scorecard is the best available signal,
                # so treat the vision target as addressed instead of re-targeting it forever.
                excluded.add(finding.id)
                self._status(
                    f"Iteration {i}: vision target '{finding.region_label}' addressed "
                    f"(accepted with improvement); excluding from future selections."
                )

            decision = "accepted" if accepted else "reverted"
            record = SculptIterationRecord(
                index=i, finding_id=finding.id, region_label=finding.region_label,
                tool_name=tool_name, params=params, checkpoint_label=chk.label,
                decision=decision, reason=reason,
                improvements=list(diff.improvements), regressions=list(diff.regressions),
            )
            result.iterations.append(record)
            if accepted:
                result.accepted_count += 1
            else:
                result.reverted_count += 1

            self.project.record_operation(
                OperationRecord(
                    tool_name=tool_name,
                    status="ok" if accepted else "reverted",
                    summary=(
                        f"Iteration {i} [{decision}] {finding.region_label}: "
                        f"+{len(diff.improvements)} improvement(s), -{len(diff.regressions)} regression(s)"
                    ),
                    details_json=json.dumps({"params": params, "affected_vertices": modify_res.get("affected_vertices", 0)}),
                )
            )
            self._status(f"Iteration {i}: {decision} ({reason})")

            # Stall detection: a target that keeps failing without improvement is skipped for good.
            if not succeeded and tracker.is_stalled(finding.id):
                excluded.add(finding.id)
                self._status(
                    f"Iteration {i}: target '{finding.region_label}' stalled after "
                    f"{tracker.attempts.get(finding.id, 0)} attempts; excluding."
                )

            # Region-level stall: repeated reverts in the same region exclude ALL its findings at
            # selection time, even when every re-inspection hands out a fresh finding id for it.
            if succeeded and len(diff.improvements) > 0:
                region_stalls.pop(finding.region_label, None)
                stalled_regions.discard(finding.region_label)
            else:
                region_stalls[finding.region_label] = region_stalls.get(finding.region_label, 0) + 1
                if region_stalls[finding.region_label] >= cfg.stall_max_attempts:
                    stalled_regions.add(finding.region_label)
                    self._status(
                        f"Iteration {i}: region '{finding.region_label}' stalled after "
                        f"{region_stalls[finding.region_label]} failed attempts; excluding its findings."
                    )

        result.stopped_reason = stopped_reason
        result.duration_seconds = round(time.monotonic() - t0, 3)
        logger.info(
            "Sculpt agent finished: %d iteration(s), %d accepted, %d reverted (%s)",
            len(result.iterations), result.accepted_count, result.reverted_count, stopped_reason,
        )
        return result