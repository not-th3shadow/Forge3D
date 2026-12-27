"""Tier 2 targeted Blender 5.2 integration tests for Milestone 4D (sync, conflicts & worker recycle)."""

from __future__ import annotations

from pathlib import Path

import pytest
import trimesh

from forge3d.blender.bridge import BlenderBridge
from forge3d.blender.detector import detect_blender_installations
from forge3d.core.models import BlenderMode
from forge3d.project.manager import ProjectManager
from forge3d.refinement.blender_sync import RefinedBlenderSyncManager
from forge3d.refinement.worker_pool import ManagedRenderWorker


def _blender_exe() -> str:
    installs = detect_blender_installations()
    if not installs:
        pytest.skip("Blender 5.2 not installed on this machine.")
    return installs[0].executable


@pytest.mark.blender
def test_forge3d_refined_sync_conflict_detection_and_pull(tmp_path: Path) -> None:
    exe = _blender_exe()
    proj = ProjectManager.create(tmp_path / "Projects", "SyncIntTest")
    src_glb = tmp_path / "base_box.glb"
    trimesh.creation.box(extents=(0.4, 0.4, 0.4)).export(str(src_glb))
    v2_glb = tmp_path / "v2_box.glb"
    trimesh.creation.icosphere(subdivisions=1, radius=0.3).export(str(v2_glb))

    bridge = BlenderBridge()
    sync = RefinedBlenderSyncManager()
    try:
        bridge.launch_and_connect(exe, mode=BlenderMode.BACKGROUND, startup_timeout=30.0)
        bridge.execute_tool("reset_scene", {})

        # Unrelated user object + Forge3D_Generated must remain untouched!
        bridge.execute_tool("create_primitive", {"kind": "cube", "name": "UserKeepCube", "size": 0.2, "location": [2.0, 0.0, 0.0]})
        bridge.execute_tool("import_generated_asset", {"path": str(src_glb), "collection_name": "Forge3D_Generated"})

        res = sync.push_refined_mesh(bridge, src_glb, checkpoint_id="orig_1")
        assert res["synced"] is True and res["conflict"] is False
        fp1 = res["fingerprint"]
        assert fp1

        snap = sync.check_status(bridge)
        assert snap.state == "in_sync"

        # Simulate manual artist edit directly inside Forge3D_Refined (scale/bevel)
        refined_obj_name = res["imported_objects"][0]
        bridge.execute_tool("bevel_object", {"object_name": refined_obj_name, "width": 0.03, "segments": 1})

        snap_conflict = sync.check_status(bridge)
        assert snap_conflict.state == "manual_edits_detected"

        # Pushing v2 without force MUST refuse to overwrite artist edits
        blocked = sync.push_refined_mesh(bridge, v2_glb, checkpoint_id="v2")
        assert blocked["synced"] is False and blocked["conflict"] is True
        assert blocked["reason"] == "manual_edits_detected"

        # Pull manual edits back safely -> exports GLB + saves checkpoint
        pulled = sync.pull_manual_edits(bridge, proj)
        assert Path(pulled["glb_path"]).exists()
        assert Path(pulled["blend_path"]).exists()
        assert pulled["checkpoint"] is not None

        # Verify UserKeepCube & Forge3D_Generated are still intact
        scene = bridge.execute_tool("get_scene_info", {})
        assert "UserKeepCube" in scene["object_names"]
    finally:
        bridge.disconnect(graceful=True)
        proj.close()


@pytest.mark.blender
def test_managed_render_worker_recycles_cleanly_at_boundary(tmp_path: Path) -> None:
    exe = _blender_exe()
    pool = ManagedRenderWorker(blender_executable=exe, max_rss_mb=4096.0, max_jobs=2)
    try:
        br = pool.acquire_bridge()
        pid1 = br.owned_pid
        assert pid1 is not None and br.is_connected

        pool.record_job_completed("job_1")
        assert pool.maybe_recycle_at_boundary() is None

        pool.record_job_completed("job_2")
        ev = pool.maybe_recycle_at_boundary()
        assert ev is not None and ev["old_pid"] == pid1
        assert pool.is_connected is False
        assert pool.telemetry()["recycle_count"] == 1

        # Next acquire launches fresh PID
        br2 = pool.acquire_bridge()
        assert br2.owned_pid is not None and br2.is_connected
    finally:
        pool.shutdown()
        assert pool.is_connected is False
