"""Tier 1 — Fast deterministic & unit tests for Milestone 4D budget governance (Pause/Stop/E-Stop)."""

from __future__ import annotations

import subprocess
import threading
import time
from pathlib import Path

import pytest
import trimesh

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