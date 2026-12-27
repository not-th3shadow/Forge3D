"""Tests for the Phase 4 autonomous sculpting agent — planner mapping + checkpoint-guarded loop logic."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import forge3d.agent.sculpt_agent as sa
from forge3d.agent.sculpt_agent import (
    AutonomousSculptAgent,
    SculptAgentConfig,
    plan_sculpt_action,
)
from forge3d.core.models import CheckpointRecord
from forge3d.inspection.schemas import (
    AssetRegion,
    FindingSourceType,
    InspectionFinding,
    InspectionReport,
    ReportComparisonDiff,
)
from forge3d.project.manager import ProjectManager


def _finding(fid: str = "fnd-a", **kw) -> InspectionFinding:
    return InspectionFinding(
        id=fid,
        category="surface_definition",
        region_label="Upper torso",
        description="Localized bulge on the upper torso.",
        detection_method="vlm_bbox",
        source_type=FindingSourceType.AI_VISUAL_INFERENCE,
        **kw,
    )


def _report(findings: list[InspectionFinding]) -> InspectionReport:
    return InspectionReport(mesh_path="/tmp/agent_working.glb", findings=findings)


# ---------------------------------------------------------------------------
# Planner mapping (plan_sculpt_action)
# ---------------------------------------------------------------------------


def test_plan_prefers_finding_focus_bounds_and_suggested_tool() -> None:
    f = _finding(
        focus_bounds_gltf=[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]],
        suggested_blender_tool="sculpt_draw",
    )
    tool, params = plan_sculpt_action(
        f, None, mesh_bounds_gltf=[[-9, -9, -9], [9, 9, 9]], radius_scale=2.0
    )
    assert tool == "sculpt_draw"
    # glTF midpoint (0.5, 0.5, 0.5) -> Blender Z-up (x, -z, y) = (0.5, -0.5, 0.5)
    assert params["center"] == [0.5, -0.5, 0.5]
    # span 1.0 * 0.75 base radius, scaled by radius_scale=2.0
    assert params["radius"] == pytest.approx(1.5)
    assert params["strength"] == 0.35
    assert params["direction"] == "normal"


def test_plan_falls_back_to_region_then_mesh_bounds() -> None:
    f = _finding()
    region = AssetRegion(label="Torso", detection_method="geometric_band", bounds_3d_gltf=[[0, 0, 0], [2, 0, 0]])
    tool, params = plan_sculpt_action(f, region, mesh_bounds_gltf=[[-1, -1, -1], [1, 1, 1]], radius_scale=1.0)
    assert tool == "smooth_region"
    # Region midpoint (1, 0, 0) -> Blender (1.0, 0.0, 0.0); span 2.0 * 0.75 = 1.5
    assert params["center"] == [1.0, 0.0, 0.0]
    assert params["radius"] == pytest.approx(1.5)

    tool2, params2 = plan_sculpt_action(_finding(), None, mesh_bounds_gltf=[[0, 0, 0], [1, 1, 1]])
    assert tool2 == "smooth_region"
    assert params2["center"] == [0.5, -0.5, 0.5]
    assert params2["factor"] == 0.5
    assert params2["iterations"] == 4


def test_plan_ignores_non_planner_suggested_tools() -> None:
    f = _finding(suggested_blender_tool="voxel_remesh", focus_bounds_gltf=[[0, 0, 0], [1, 1, 1]])
    tool, _params = plan_sculpt_action(f, None, mesh_bounds_gltf=[[0, 0, 0], [1, 1, 1]])
    assert tool == "smooth_region"


# ---------------------------------------------------------------------------
# Loop logic — scripted reports + fake bridge (no Blender required)
# ---------------------------------------------------------------------------


class _ScriptedAgent(AutonomousSculptAgent):
    """Overrides the geometry evaluation step with a scripted report sequence."""

    def __init__(self, *args, script=None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._script = list(script or [])

    def build_geometry_report(self) -> InspectionReport:
        if self._script:
            return self._script.pop(0)
        return _report([])


class FakeBridge:
    def __init__(self) -> None:
        self.tool_calls: list[tuple[str, dict]] = []
        self.saved: list[CheckpointRecord] = []
        self.restored: list[str] = []

    def execute_tool(self, tool_name: str, params: dict, timeout: float | None = None) -> dict:
        self.tool_calls.append((tool_name, params))
        return {"object_name": "Mesh", "affected_vertices": 12}

    def save_checkpoint(self, project: ProjectManager, label: str, step_name: str = "") -> CheckpointRecord:
        rec = CheckpointRecord(
            label=label,
            step_name=step_name,
            blend_path=str(project.root_dir / f"{label}.blend"),
        )
        self.saved.append(rec)
        return rec

    def restore_checkpoint(self, checkpoint: CheckpointRecord, project: ProjectManager | None = None) -> dict:
        self.restored.append(checkpoint.label)
        return {"restored": True}


@pytest.fixture()
def scripted_diff(monkeypatch: pytest.MonkeyPatch):
    """Iteration 1 improves; iterations 2+ regress (scripted per-call sequence)."""
    calls = {"n": 0}

    def fake_evaluate(before, after, before_label="", after_label=""):
        calls["n"] += 1
        if calls["n"] == 1:
            return ReportComparisonDiff(
                before_report_id=before.report_id,
                after_report_id=after.report_id,
                improvements=["mesh integrity: 90.0 → 95.0"],
            )
        return ReportComparisonDiff(
            before_report_id=before.report_id,
            after_report_id=after.report_id,
            regressions=["watertight: yes → no"],
        )

    monkeypatch.setattr(sa, "evaluate_before_after", fake_evaluate)


def test_loop_accepts_reverts_and_stall_excludes(tmp_path, scripted_diff) -> None:
    project = ProjectManager.create(tmp_path / "SculptAgent", "SculptAgentTest")
    bridge = FakeBridge()
    # 3 iterations x (before + after) reports, plus the final observe that finds nothing left.
    script = [_report([_finding()]) for _ in range(7)]
    agent = _ScriptedAgent(bridge, project, script=script, config=SculptAgentConfig(max_iterations=4, stall_max_attempts=2))

    result = agent.run()

    assert result.stopped_reason == "no_actionable_defects"
    assert len(result.iterations) == 3
    assert [r.decision for r in result.iterations] == ["accepted", "reverted", "reverted"]
    assert result.accepted_count == 1 and result.reverted_count == 2

    # Reverted iterations restore their pre-modification checkpoints.
    assert bridge.restored == ["sculpt_iter_02", "sculpt_iter_03"]
    assert len(bridge.saved) == 3

    # Every iteration planned a smooth_region call at the finding region center.
    assert len(bridge.tool_calls) == 3
    for tool_name, params in bridge.tool_calls:
        assert tool_name == "smooth_region"
        assert "center" in params and "radius" in params


def test_loop_cancels_before_first_iteration(tmp_path, scripted_diff) -> None:
    project = ProjectManager.create(tmp_path / "SculptCancel", "SculptCancelTest")
    bridge = FakeBridge()
    cancel = pytest.importorskip("threading").Event()
    cancel.set()
    agent = _ScriptedAgent(bridge, project, config=SculptAgentConfig(cancel_event=cancel))

    result = agent.run()

    assert result.stopped_reason == "cancelled"
    assert result.iterations == []
    assert bridge.tool_calls == []


def test_region_stall_excludes_rotating_finding_ids(tmp_path, monkeypatch) -> None:
    """Drake_Test pattern: fresh Global finding ids every re-inspection, same region+tool reverting."""
    monkeypatch.setattr(
        sa,
        "evaluate_before_after",
        lambda before, after, before_label="", after_label="": ReportComparisonDiff(
            before_report_id=before.report_id,
            after_report_id=after.report_id,
            regressions=["mesh integrity: 80.0 → 78.8"],
        ),
    )
    project = ProjectManager.create(tmp_path / "SculptRegionStall", "SculptRegionStallTest")
    bridge = FakeBridge()

    class _RotatingAgent(AutonomousSculptAgent):
        """Observes an inexhaustible stream of fresh-id Global findings (never converges on its own)."""

        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self._n = 0

        def build_geometry_report(self) -> InspectionReport:
            self._n += 1
            return _report([_finding(fid=f"fnd-rotating-{self._n}")])

    agent = _RotatingAgent(bridge, project, config=SculptAgentConfig(max_iterations=6, stall_max_attempts=3))

    result = agent.run()

    # Iterations 1-3 revert on 'Upper torso'; the region counter trips and the selector skips the
    # stalled region entirely, so iteration 4 observes nothing left instead of grinding to max_iterations.
    assert result.stopped_reason == "no_actionable_defects"
    assert len(result.iterations) == 3
    assert all(r.decision == "reverted" for r in result.iterations)
    assert bridge.restored == ["sculpt_iter_01", "sculpt_iter_02", "sculpt_iter_03"]


# ---------------------------------------------------------------------------
# Phase 3E → Phase 4 handoff — injected VLM findings
# ---------------------------------------------------------------------------


def test_vision_finding_outprioritizes_geometry_and_is_addressed(tmp_path, monkeypatch) -> None:
    """An injected HIGH-severity VLM finding is targeted before MEDIUM geometry findings; once
    accepted with improvement it counts as addressed and never gets re-targeted."""
    from forge3d.inspection.schemas import FindingSeverity

    calls = {"n": 0}

    def fake_evaluate(before, after, before_label="", after_label=""):
        calls["n"] += 1
        if calls["n"] == 1:
            return ReportComparisonDiff(
                before_report_id=before.report_id,
                after_report_id=after.report_id,
                improvements=["mesh integrity: 76.0 → 82.0"],
            )
        return ReportComparisonDiff(
            before_report_id=before.report_id,
            after_report_id=after.report_id,
            regressions=["mesh integrity: 82.0 → 78.8"],
        )

    monkeypatch.setattr(sa, "evaluate_before_after", fake_evaluate)
    project = ProjectManager.create(tmp_path / "SculptHandoff", "SculptHandoffTest")
    bridge = FakeBridge()

    vlm_finding = InspectionFinding(
        id="fnd-vlm-bulge",
        category="surface_definition",
        region_label="Upper torso",
        description="Visible bulge on the upper torso in front view.",
        detection_method="vlm_bbox",
        source_type=FindingSourceType.AI_VISUAL_INFERENCE,
        severity=FindingSeverity.HIGH,
    )
    # Geometry reports carry only a MEDIUM Global finding; the VLM finding is injected via config.
    script = [_report([_finding(fid="fnd-geo")]) for _ in range(4)]
    agent = _ScriptedAgent(
        bridge,
        project,
        script=script,
        config=SculptAgentConfig(
            max_iterations=3,
            stall_max_attempts=2,
            vision_findings=[vlm_finding],
        ),
    )

    result = agent.run()

    assert [r.finding_id for r in result.iterations] == ["fnd-vlm-bulge", "fnd-geo"]
    assert result.iterations[0].decision == "accepted"  # addressed -> excluded from later picks
    assert result.iterations[1].decision == "reverted"


def test_vision_finding_stalls_on_persistent_reverts(tmp_path, monkeypatch) -> None:
    """A VLM finding whose region keeps reverting converges via stable-id + region stall tracking."""
    monkeypatch.setattr(
        sa,
        "evaluate_before_after",
        lambda before, after, before_label="", after_label="": ReportComparisonDiff(
            before_report_id=before.report_id,
            after_report_id=after.report_id,
            regressions=["mesh integrity: 80.0 → 78.8"],
        ),
    )
    project = ProjectManager.create(tmp_path / "SculptVisionStall", "SculptVisionStallTest")
    bridge = FakeBridge()

    vlm_finding = InspectionFinding(
        id="fnd-vlm-bulge",
        category="surface_definition",
        region_label="Upper torso",
        description="Visible bulge on the upper torso in front view.",
        detection_method="vlm_bbox",
        source_type=FindingSourceType.AI_VISUAL_INFERENCE,
    )
    # Geometry pool is empty; only the injected VLM finding is actionable.
    agent = _ScriptedAgent(
        bridge,
        project,
        script=[],
        config=SculptAgentConfig(max_iterations=5, stall_max_attempts=3, vision_findings=[vlm_finding]),
    )

    result = agent.run()

    assert result.stopped_reason == "no_actionable_defects"
    assert len(result.iterations) == 3
    assert all(r.finding_id == "fnd-vlm-bulge" for r in result.iterations)


def test_load_vision_findings_parses_report_and_list(tmp_path) -> None:
    """Driver loader accepts a full report JSON or a bare findings array, filtering to AI findings."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("phase4_driver", str(Path(__file__).parents[1] / "scripts" / "phase4_sculpt_agent.py"))
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)  # type: ignore[union-attr]

    vision = InspectionFinding(
        id="fnd-vlm", category="surface_definition", region_label="Upper torso",
        description="Bulge.", detection_method="vlm_bbox", source_type=FindingSourceType.AI_VISUAL_INFERENCE,
    )
    geometry = InspectionFinding(
        id="fnd-geo", category="mesh_integrity", region_label="Global",
        description="Open mesh.", detection_method="boundary_edges", source_type=FindingSourceType.MEASURED_GEOMETRY,
    )

    report_path = tmp_path / "report.json"
    report_path.write_text(
        '{"mesh_path": "/tmp/m.glb", "findings": [' + json.dumps(vision.model_dump(mode="json"))
        + ", " + json.dumps(geometry.model_dump(mode="json")) + "]}"
    )
    loaded = driver.load_vision_findings(report_path)
    assert [f.id for f in loaded] == ["fnd-vlm"]

    list_path = tmp_path / "findings.json"
    list_path.write_text(json.dumps([vision.model_dump(mode="json")]))
    assert [f.id for f in driver.load_vision_findings(list_path)] == ["fnd-vlm"]