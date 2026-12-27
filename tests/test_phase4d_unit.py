"""Tier 1 rapid unit & offscreen UI tests for Milestone 4D (target < 30s)."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from forge3d.config.settings import AppSettings
from forge3d.inspection.comparison import detect_paired_contour_shift
from forge3d.inspection.schemas import (
    DiscrepancyRegion,
    FindingSourceType,
    InspectionFinding,
)
from forge3d.project.manager import ProjectManager
from forge3d.refinement.blender_sync import RefinedBlenderSyncManager
from forge3d.refinement.clustering import consolidate_findings_to_clusters
from forge3d.refinement.engine import _propose_repair_for_cluster
from forge3d.refinement.sandbox import compute_file_sha256
from forge3d.refinement.schemas import (
    ApprovalMode,
    EvidenceTier,
    LocalizationAccuracyClass,
    ProtectedRegionSpec,
    RepairOutcome,
)
from forge3d.refinement.session import (
    InteractiveRefinementSession,
    ProposalViewItem,
    RepairPreviewResult,
)
from forge3d.refinement.worker_pool import ManagedRenderWorker
from forge3d.tools.registry import build_default_tool_registry
from forge3d.ui.main_window import MainWindow


import subprocess
import threading
import time
from forge3d.refinement.engine import RefinementEngine, _stop_status
from forge3d.refinement.governance import RefinementGovernor, _default_kill_pid
from forge3d.refinement.schemas import ApprovalMode, RefinementBudget

def _clean_box_glb(path: Path) -> Path:
    m = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    path.parent.mkdir(parents=True, exist_ok=True)
    m.export(str(path), file_type="glb")
    return path


def _engine(**kw) -> RefinementEngine:
    kw.setdefault("approval_mode", ApprovalMode.APPROVE_EACH)
    return RefinementEngine(
        blender_executable="/usr/bin/blender",
        budget=RefinementBudget(max_wall_seconds=60.0),
        **kw,
    )


# ---------------------------------------------------------------------------
# Governor control surface
# ---------------------------------------------------------------------------


def test_governor_flags_and_reset() -> None:
    gov = RefinementGovernor()
    assert not (gov.paused or gov.cancelled or gov.emergency)
    gov.pause()
    assert gov.paused
    gov.resume()
    gov.stop()
    assert gov.cancelled and not gov.paused
    gov.reset()
    assert not (gov.paused or gov.cancelled or gov.emergency)


def test_governor_e_stop_kills_only_registered_pids(tmp_path: Path) -> None:
    victim = subprocess.Popen(["sleep", "30"])
    try:
        gov = RefinementGovernor()

        class FakeBridge:
            owned_pid = victim.pid

        gov.register_owned_pid(999_999_999 - 1)  # unrelated stale pid (kill_pid stub ignores it)
        killed_signalled: list[int] = []

        def fake_kill(pid: int) -> bool:
            killed_signalled.append(pid)
            return True

        gov.register_owned_pid(4242)
        killed = gov.e_stop(bridge=FakeBridge(), kill_pid=fake_kill)
        assert 4242 in killed and victim.pid in killed  # bridge pid auto-registered
        assert gov.emergency and gov.cancelled
    finally:
        victim.kill()
        victim.wait(timeout=5)


def test_governor_e_stop_registers_bridge_pid_and_default_kill_terminates(tmp_path: Path) -> None:
    victim = subprocess.Popen(["sleep", "30"])
    try:

        class FakeBridge:
            owned_pid = victim.pid

        gov = RefinementGovernor()
        killed = gov.e_stop(bridge=FakeBridge(), grace_seconds=1.5)
        assert killed == [victim.pid]
        for _ in range(40):
            if victim.poll() is not None:
                break
            time.sleep(0.1)
        assert victim.poll() is not None, "E-Stop did not terminate the owned Blender PID"
    finally:
        victim.kill()
        victim.wait(timeout=5)


def test_default_kill_pid_dead_process_returns_false() -> None:
    proc = subprocess.Popen(["true"])
    proc.wait(timeout=5)
    assert _default_kill_pid(proc.pid) is False


def test_governor_restore_last_accepted(tmp_path: Path) -> None:
    class FakeBridge:
        calls: list[tuple[str, dict]] = []

        def execute_tool(self, name: str, params: dict, timeout=None) -> dict:
            FakeBridge.calls.append((name, params))
            return {"ok": True}

    gov = RefinementGovernor()
    with pytest.raises(FileNotFoundError):
        gov.restore_last_accepted(FakeBridge())

    mesh = _clean_box_glb(tmp_path / "accepted.glb")
    gov.record_rollback_target(mesh, tmp_path / "accepted.blend")
    assert gov.last_accepted_mesh == mesh
    gov.restore_last_accepted(FakeBridge())
    assert FakeBridge.calls[-1] == ("import_model", {"path": str(mesh)})


def test_stop_status_emergency_outranks_cancel() -> None:
    cancel = threading.Event()
    emergency = threading.Event()
    assert _stop_status(None, None) is None
    cancel.set()
    assert _stop_status(cancel, emergency) == "cancelled"
    emergency.set()
    assert _stop_status(cancel, emergency) == "emergency_stopped"


# ---------------------------------------------------------------------------
# Engine pause / stop semantics between steps
# ---------------------------------------------------------------------------


def test_engine_pre_cancelled_run_reports_cancelled(tmp_path: Path) -> None:
    mesh = _clean_box_glb(tmp_path / "clean.glb")
    cancel = threading.Event()
    cancel.set()
    summary = _engine().run(mesh_path=mesh, work_root=tmp_path / "work", cancel_event=cancel)
    assert summary.status == "cancelled"
    assert any("Cancelled by user." in n for n in summary.notes)


def test_engine_emergency_flag_reports_emergency_stopped(tmp_path: Path) -> None:
    mesh = _clean_box_glb(tmp_path / "clean.glb")
    cancel = threading.Event()
    emergency = threading.Event()
    cancel.set()
    emergency.set()
    summary = _engine().run(
        mesh_path=mesh, work_root=tmp_path / "work", cancel_event=cancel, emergency_event=emergency
    )
    assert summary.status == "emergency_stopped"
    assert any("Emergency stop" in n for n in summary.notes)


def test_engine_pause_waits_and_resumes(tmp_path: Path) -> None:
    mesh = _clean_box_glb(tmp_path / "clean.glb")
    pause = threading.Event()
    pause.set()

    def unpause_later() -> None:
        time.sleep(0.6)
        pause.clear()

    threading.Thread(target=unpause_later, daemon=True).start()
    summary = _engine().run(mesh_path=mesh, work_root=tmp_path / "work", pause_event=pause)
    assert any("Paused by user" in n for n in summary.notes)
    assert any("Resumed after pause." in n for n in summary.notes)


def test_engine_cancel_during_pause_breaks_out(tmp_path: Path) -> None:
    mesh = _clean_box_glb(tmp_path / "clean.glb")
    pause = threading.Event()
    cancel = threading.Event()
    pause.set()

    def cancel_later() -> None:
        time.sleep(0.5)
        cancel.set()

    threading.Thread(target=cancel_later, daemon=True).start()
    summary = _engine().run(
        mesh_path=mesh, work_root=tmp_path / "work", pause_event=pause, cancel_event=cancel
    )
    assert summary.status == "cancelled"
    assert any("Cancelled during pause." in n for n in summary.notes)


def test_engine_suggest_only_smoke_with_governor_events(tmp_path: Path) -> None:
    """Governor events must not disturb a clean suggest-only run (regression guard)."""
    mesh = _clean_box_glb(tmp_path / "clean.glb")
    gov = RefinementGovernor()
    summary = _engine(approval_mode=ApprovalMode.SUGGEST_ONLY).run(
        mesh_path=mesh,
        work_root=tmp_path / "work",
        cancel_event=gov.cancel_event,
        pause_event=gov.pause_event,
        emergency_event=gov.emergency_event,
    )
    assert summary.status == "suggest_only_complete"
def _make_sample_glb(path: Path, radius: float = 0.4) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    m = trimesh.creation.icosphere(subdivisions=2, radius=radius)
    m.export(str(path))
    return path


def test_paired_contour_shift_detects_drake_style_tail_bend() -> None:
    """Paired dorsal Red (missing) + ventral Blue (excess) must classify as contour_deviation, never trim."""
    h, w = 256, 256
    ref = np.zeros((h, w), dtype=bool)
    ren = np.zeros((h, w), dtype=bool)
    # Reference tail sweeps higher; generated tail droops slightly lower
    ref[145:175, 110:230] = True
    ren[160:190, 110:230] = True

    info = detect_paired_contour_shift(ref, ren, [110 / w, 160 / h, 230 / w, 190 / h], primary_kind="excess")
    assert info["is_paired_shift"] is True
    assert info["paired_opposite_ratio"] >= 0.85
    assert info["shift_direction_2d"][1] < -0.5  # missing is ABOVE (negative Y) excess

    # Pure one-sided excess (no paired missing edge) must NOT be classified as a shift
    ref2 = np.zeros((h, w), dtype=bool)
    ren2 = np.zeros((h, w), dtype=bool)
    ref2[145:175, 110:230] = True
    ren2[145:195, 110:230] = True
    info2 = detect_paired_contour_shift(ref2, ren2, [110 / w, 175 / h, 230 / w, 195 / h], primary_kind="excess")
    assert info2["is_paired_shift"] is False


def test_contour_deviation_never_proposes_boolean_carve(tmp_path: Path) -> None:
    glb = _make_sample_glb(tmp_path / "drake_stub.glb")
    finding = InspectionFinding(
        category="contour_deviation",
        region_label="Left View (lower anatomical left)",
        description="Paired contour shift / curvature offset on tail",
        source_type=FindingSourceType.QUANTITATIVE_REFERENCE,
        detection_method="paired_contour_shift_cv",
        supporting_evidence=["area_ratio=0.045", "paired_contour_shift=true", "alignment_conf=0.90", "side=lower_left"],
        view_name="left",
        bbox_2d_norm=[0.45, 0.70, 0.95, 0.92],
    )
    clusters = consolidate_findings_to_clusters([finding])
    assert len(clusters) == 1
    assert clusters[0].defect_class == "contour_deviation"
    from forge3d.inspection.geometry import inspect_mesh_geometry

    geo = inspect_mesh_geometry(glb)
    prop = _propose_repair_for_cluster(clusters[0], glb, None, None, [], geo)
    assert prop is not None
    assert prop.operation_name == "deform_localized_region"
    assert prop.operation_name != "boolean_carve_region"
    assert prop.params.get("paired_contour_shift") is True


def test_approval_modes_and_ai_only_blocks_and_stale_guard(tmp_path: Path) -> None:
    proj = ProjectManager.create(tmp_path / "Projects", "ApprovalTest")
    try:
        mesh = _make_sample_glb(proj.source_meshes_dir / "asset.glb")
        sess = InteractiveRefinementSession(blender_executable="", approval_mode=ApprovalMode.SUGGEST_ONLY)
        sess.initialize_for_mesh(proj, mesh)

        # Tier 3 AI-only proposal can NEVER be previewed even with explicit_human_approval=True
        sess.proposals = [
            ProposalViewItem(
                proposal_id="ai_1",
                cluster_key="ai:front:",
                cluster_id="cls_ai",
                title="AI Note",
                description="Uncorroborated VLM claim",
                defect_class="missing_feature",
                region_label="Front",
                is_ai_only=True,
                evidence_tier=EvidenceTier.TIER_3_AI_OBSERVATION.value,
                evidence_quality="ai_semantic_only",
                localization_class=LocalizationAccuracyClass.COARSE_BBOX_ONLY.value,
                base_mesh_sha256=sess.active_mesh_sha256,
            )
        ]
        prev = sess.generate_preview("ai_1", explicit_human_approval=True)
        assert prev.can_accept is False
        assert "ai_only_never_authorized" in prev.rejection_reasons

        # Real-world CONTROLLED_VALIDATION_T2 is hard-blocked outside isolated fixtures
        with pytest.raises(PermissionError):
            sess.set_approval_mode(ApprovalMode.CONTROLLED_VALIDATION_T2)

        # Accept -> safety gate failure CANNOT be bypassed
        sess.active_preview = RepairPreviewResult(
            proposal_id="p_bad",
            cluster_id="c1",
            defect_class="degenerate_triangles",
            operation_name="clean_degenerate_geometry",
            risk_tier="T0",
            base_mesh_path=str(mesh),
            base_mesh_sha256=sess.active_mesh_sha256,
            preview_glb_path=str(mesh),
            outcome=RepairOutcome.REJECTED,
            can_accept=False,
            rejection_reasons=["protected_region_intact"],
        )
        with pytest.raises(PermissionError):
            sess.accept_preview()

        # Stale preview guard blocks double/out-of-date acceptance
        sess.active_preview = RepairPreviewResult(
            proposal_id="p_stale",
            cluster_id="c1",
            defect_class="degenerate_triangles",
            operation_name="clean_degenerate_geometry",
            risk_tier="T0",
            base_mesh_path=str(mesh),
            base_mesh_sha256="deadbeef" * 8,
            preview_glb_path=str(mesh),
            outcome=RepairOutcome.FULLY_REPAIRED,
            can_accept=True,
        )
        with pytest.raises(RuntimeError, match="stale"):
            sess.accept_preview()
    finally:
        proj.close()


def test_branching_checkpoint_timeline_persists_across_restart(tmp_path: Path) -> None:
    proj_dir = tmp_path / "Projects" / "BranchTest"
    proj = ProjectManager.create(tmp_path / "Projects", "BranchTest")
    m0 = _make_sample_glb(proj.source_meshes_dir / "base.glb", radius=0.40)
    m1 = _make_sample_glb(tmp_path / "m1.glb", radius=0.42)
    m2 = _make_sample_glb(tmp_path / "m2.glb", radius=0.44)
    m3 = _make_sample_glb(tmp_path / "m3.glb", radius=0.38)
    orig_sha = compute_file_sha256(m0)

    sess = InteractiveRefinementSession(blender_executable="")
    sess.initialize_for_mesh(proj, m0)
    orig_id = sess.active_checkpoint_id

    # Accept v01
    sess.active_preview = RepairPreviewResult(
        proposal_id="p1",
        cluster_id="c1",
        defect_class="degenerate_triangles",
        operation_name="clean_degenerate_geometry",
        risk_tier="T0",
        base_mesh_path=str(m0),
        base_mesh_sha256=sess.active_mesh_sha256,
        preview_glb_path=str(m1),
        outcome=RepairOutcome.FULLY_REPAIRED,
        can_accept=True,
    )
    e1 = sess.accept_preview()

    # Accept v02
    sess.active_preview = RepairPreviewResult(
        proposal_id="p2",
        cluster_id="c2",
        defect_class="inconsistent_normals",
        operation_name="recalculate_normals",
        risk_tier="T0",
        base_mesh_path=str(sess.active_mesh_path),
        base_mesh_sha256=sess.active_mesh_sha256,
        preview_glb_path=str(m2),
        outcome=RepairOutcome.FULLY_REPAIRED,
        can_accept=True,
    )
    e2 = sess.accept_preview()

    # Restore v01 without deleting v02, then branch v03 from v01
    sess.restore_checkpoint(e1.id)
    sess.active_preview = RepairPreviewResult(
        proposal_id="p3",
        cluster_id="c3",
        defect_class="duplicate_vertices",
        operation_name="remove_doubles_safe",
        risk_tier="T0",
        base_mesh_path=str(sess.active_mesh_path),
        base_mesh_sha256=sess.active_mesh_sha256,
        preview_glb_path=str(m3),
        outcome=RepairOutcome.IMPROVED_BUT_INCOMPLETE,
        can_accept=True,
    )
    e3 = sess.accept_preview()
    assert e3.parent_id == e1.id

    # Save rejection history + protected region
    sess.active_preview = RepairPreviewResult(
        proposal_id="p_rej",
        cluster_id="c_rej",
        defect_class="excess_silhouette",
        operation_name="boolean_carve_region",
        risk_tier="T2",
        base_mesh_path=str(sess.active_mesh_path),
        base_mesh_sha256=sess.active_mesh_sha256,
        preview_glb_path="",
        outcome=RepairOutcome.REJECTED,
        can_accept=False,
    )
    sess.reject_preview(reason="artist_declined_trim")
    sess.add_protected_region(
        ProtectedRegionSpec(label="Tail Base", bounds_3d_blender=[[-0.1, -0.1, -0.1], [0.1, 0.1, 0.1]])
    )
    proj.close()

    # Simulate full app restart: reopen ProjectManager & session
    proj2 = ProjectManager.open(proj_dir)
    try:
        sess2 = InteractiveRefinementSession(blender_executable="")
        sess2.initialize_for_mesh(proj2, m0)
        ids = {e.id for e in sess2.timeline}
        assert {orig_id, e1.id, e2.id, e3.id}.issubset(ids)
        assert sess2.active_checkpoint_id == e3.id
        assert len(sess2.rejections) == 1
        assert sess2.rejections[0].reason == "artist_declined_trim"
        assert len(sess2.protected_regions) == 1
        assert sess2.protected_regions[0].label == "Tail Base"
        # Immutable original untouched
        assert compute_file_sha256(m0) == orig_sha
        # Non-overwriting version export
        out1 = sess2.save_version_copy("refined")
        out2 = sess2.save_version_copy("refined")
        assert out1.exists() and out2.exists() and out1 != out2
    finally:
        proj2.close()


def test_managed_render_worker_recycling_triggers() -> None:
    pool = ManagedRenderWorker(max_rss_mb=500.0, max_jobs=3, idle_timeout_s=60.0)

    class _FakeBridge:
        def __init__(self) -> None:
            self.is_connected = True
            self.owned_pid = 999999
            self.disconnected = 0

        def disconnect(self, graceful: bool = True) -> None:
            self.disconnected += 1
            self.is_connected = False

        def emergency_stop(self) -> int:
            self.is_connected = False
            return 0

    fake = _FakeBridge()
    pool._bridge = fake  # type: ignore[assignment]
    pool.record_job_completed("j1", rss_override_mb=200.0)
    assert pool.should_recycle()[0] is False
    pool.record_job_completed("j2", rss_override_mb=620.0)
    need, reason = pool.should_recycle()
    assert need is True and "rss_limit_reached" in reason
    ev = pool.maybe_recycle_at_boundary()
    assert ev is not None
    assert fake.disconnected == 1
    assert pool.telemetry()["recycle_count"] == 1
    assert pool.telemetry()["jobs_completed"] == 0


def test_blender_sync_detects_manual_edit_conflict_and_disconnect(tmp_path: Path) -> None:
    glb = _make_sample_glb(tmp_path / "m.glb")
    sync = RefinedBlenderSyncManager()

    # Disconnected check never raises
    snap_off = sync.check_status(None)
    assert snap_off.state == "disconnected"

    # Fake bridge simulating a manual vertex edit changing fingerprint
    state = {"fp": "aaa111"}

    class _FakeSyncBridge:
        is_connected = True
        mode = SimpleNamespace(value="live")
        owned_pid = 1234

        def execute_tool(self, tool_name: str, params=None, timeout=None):
            if tool_name == "get_collection_fingerprint":
                return {"exists": True, "object_count": 1, "vertex_count": 42, "face_count": 80, "fingerprint": state["fp"]}
            if tool_name == "sync_refined_collection":
                state["fp"] = "bbb222"
                return {"fingerprint": {"fingerprint": state["fp"], "vertex_count": 42, "face_count": 80}, "imported_objects": ["Mesh"]}
            raise AssertionError(f"Unexpected tool: {tool_name}")

    fb = _FakeSyncBridge()
    res1 = sync.push_refined_mesh(fb, glb, checkpoint_id="ckpt_1")  # type: ignore[arg-type]
    assert res1["synced"] is True and res1["conflict"] is False

    # Simulate manual edit inside Blender -> conflict must block silent overwrite!
    state["fp"] = "manual_999"
    res2 = sync.push_refined_mesh(fb, glb, checkpoint_id="ckpt_2")  # type: ignore[arg-type]
    assert res2["synced"] is False and res2["conflict"] is True
    assert res2["reason"] == "manual_edits_detected"
    assert state["fp"] == "manual_999"

    # Explicit force overwrite succeeds after artist resolution
    res3 = sync.push_refined_mesh(fb, glb, checkpoint_id="ckpt_2", force_overwrite_manual=True)  # type: ignore[arg-type]
    assert res3["synced"] is True and res3["conflict"] is False

    # Registry includes new Phase 4D tools
    reg = build_default_tool_registry()
    for tname in ("get_collection_fingerprint", "sync_refined_collection", "export_collection_glb"):
        td = reg.get(tname)
        assert td is not None and td.implemented_in_phase1 is True


@pytest.mark.ui
def test_refine_workspace_ui_interactions_offscreen(qtbot, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("FORGE3D_CONFIG_DIR", str(tmp_path / "cfg"))
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    settings = AppSettings(
        default_projects_dir=str(tmp_path / "Projects"),
        default_export_dir=str(tmp_path / "Exports"),
        models_dir=str(tmp_path / "Models"),
    )
    win = MainWindow(settings=settings, start_monitor=False)
    qtbot.addWidget(win)

    proj = ProjectManager.create(tmp_path / "Projects", "RefineUI")
    mesh = _make_sample_glb(proj.source_meshes_dir / "hero.glb")
    proj.metadata.active_model_rel_path = str(mesh.relative_to(proj.root_dir))
    proj.save()
    win._set_active_project(proj)

    # BottomPanel indices 0-3 preserved + index 4 is Refine History
    assert win.bottom_panel.tabs.tabText(0) == "Jobs && History"
    assert win.bottom_panel.tabs.tabText(3) == "Hardware && VRAM"
    assert win.bottom_panel.tabs.tabText(4) == "Refine History"
    assert win.viewport_panel.ortho_btn.text() == "Persp"

    # Navigate to Refine Studio
    win.navigate_to("refine")
    assert win.right_panel.tabs.currentWidget() is win.right_panel.refine_panel
    assert win.bottom_panel.tabs.currentWidget() is win.bottom_panel.refine_timeline

    # Switch approval modes safely
    rf = win.right_panel.refine_panel
    idx_safe = rf.mode_combo.findData(ApprovalMode.SUPERVISED_AUTO_SAFE)
    if idx_safe < 0:
        idx_safe = rf.mode_combo.findData(ApprovalMode.SUPERVISED_AUTO_SAFE.value)
    assert idx_safe >= 0
    rf.mode_combo.setCurrentIndex(idx_safe)
    assert win.refine_session.approval_mode == ApprovalMode.SUPERVISED_AUTO_SAFE

    # Add protected region programmatically and verify overlay tracking
    win.refine_session.add_protected_region(
        ProtectedRegionSpec(label="Horn", bounds_3d_blender=[[-0.2, -0.2, 0.2], [0.2, 0.2, 0.5]])
    )
    win._refresh_refine_ui()
    assert len(win.viewport_panel.viewport._protected_boxes) == 1

    # Distraction-free Expand Viewport toggle works cleanly (use isHidden since win isn't shown offscreen)
    win.viewport_panel.expand_btn.setChecked(True)
    assert win.left_panel.isHidden()
    assert win.right_panel.isHidden()
    assert win.bottom_panel.isHidden()
    win.viewport_panel.expand_btn.setChecked(False)
    assert not win.left_panel.isHidden()
    assert not win.right_panel.isHidden()
    assert not win.bottom_panel.isHidden()

    # Check Wipe compare combo exists at index 3
    assert win.viewport_panel.compare_mode_combo.itemData(3) == "wipe"
    win.close()
