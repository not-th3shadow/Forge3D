"""Tier 1 — Fast deterministic & unit tests for Milestone 4D Live Blender Sync.

Covers the desktop-side sync bookkeeping (accept / manual-edit detection) and the addon-side
geometry fingerprint determinism via a fake bridge; real-Blender coverage lives in Patch 4's
desktop validation harness.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import trimesh

from forge3d.refinement.sync import RefinementSessionSync


class FakeBridge:
    """Stands in for BlenderBridge; returns canned fingerprints."""

    def __init__(self, fingerprint: str = "") -> None:
        self.fingerprint = fingerprint
        self.sync_calls: list[str] = []

    def fingerprint_mesh(self) -> dict:
        return {"fingerprint": self.fingerprint}

    def sync_after_run(self, accepted_glb: str | Path) -> dict:
        self.sync_calls.append(str(accepted_glb))
        return {"imported": True, "fingerprint": self.fingerprint}


def _sha_of_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_accept_records_file_sha(tmp_path: Path) -> None:
    mesh = tmp_path / "accepted.glb"
    mesh.write_bytes(b"\x01\x02\x03glTFpayload")
    sync = RefinementSessionSync()
    fp = sync.accept(mesh)
    assert fp == _sha_of_bytes(mesh.read_bytes())
    assert sync.last_accepted_sha == fp
    assert sync.last_accepted_path == mesh


def test_manual_edit_detection_against_last_accepted(tmp_path: Path) -> None:
    mesh = tmp_path / "accepted.glb"
    mesh.write_bytes(b"engine-output")
    sync = RefinementSessionSync()
    sync.accept(mesh)

    clean = FakeBridge(fingerprint=sync.last_accepted_sha)
    sync2 = RefinementSessionSync(bridge=clean)
    sync2.accept(mesh)
    assert not sync2.manual_edits_detected()  # live matches engine output

    edited = FakeBridge(fingerprint="a" * 64)
    sync3 = RefinementSessionSync(bridge=edited)
    sync3.accept(mesh)
    assert sync3.manual_edits_detected()  # artist changed the mesh since acceptance


def test_manual_edit_requires_baseline(tmp_path: Path) -> None:
    bridge = FakeBridge(fingerprint="b" * 64)
    sync = RefinementSessionSync(bridge=bridge)
    assert not sync.manual_edits_detected()  # no accepted baseline yet — nothing to compare


def test_sync_after_run_reimports_and_updates_baseline(tmp_path: Path) -> None:
    mesh = tmp_path / "accepted.glb"
    mesh.write_bytes(b"engine-output-v2")
    bridge = FakeBridge(fingerprint="c" * 64)
    sync = RefinementSessionSync(bridge=bridge)
    result = sync.sync_after_run(mesh)
    assert result["imported"] is True
    assert bridge.sync_calls == [str(mesh)]
    assert sync.last_accepted_sha == "c" * 64  # baseline updated from the live fingerprint


def test_sync_without_bridge_raises() -> None:
    sync = RefinementSessionSync()
    try:
        sync.sync_after_run("whatever.glb")
    except RuntimeError as exc:
        assert "No connected Blender bridge" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("sync_after_run should require a bridge")


def test_status_reports_manual_edit_count(tmp_path: Path) -> None:
    mesh = tmp_path / "accepted.glb"
    mesh.write_bytes(b"x")
    sync = RefinementSessionSync(bridge=FakeBridge(fingerprint="d" * 64))
    sync.accept(mesh)
    sync.note_manual_edit()
    status = sync.status()
    assert status["manual_edit_count"] == 1
    assert status["manual_edits_detected"] is True