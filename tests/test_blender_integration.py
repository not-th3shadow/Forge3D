"""Real headless Blender 5.2 end-to-end integration test for IPC, auth, Potion Bottle, checkpoints, and exports."""

from __future__ import annotations

from pathlib import Path

import pytest

from forge3d.blender.bridge import BlenderBridge, POTION_STEP_NAMES
from forge3d.blender.detector import detect_blender_installations
from forge3d.blender.protocol import BlenderIPCError
from forge3d.core.models import BlenderMode
from forge3d.project.manager import ProjectManager
from forge3d.viewport.mesh_loader import load_model_file


@pytest.mark.blender
def test_blender_ipc_potion_bottle_checkpoints_and_exports(tmp_path: Path) -> None:
    installs = detect_blender_installations()
    assert installs, "Blender installation is required for integration test."
    exe = installs[0].executable

    proj = ProjectManager.create(tmp_path, "PotionIntegration")
    bridge = BlenderBridge()
    try:
        ping = bridge.launch_and_connect(exe, mode=BlenderMode.BACKGROUND, startup_timeout=30.0)
        assert ping["status"] == "ok"
        assert ping["background"] is True

        # Auth token enforcement: invalid token MUST be rejected
        assert bridge.client is not None
        with pytest.raises(BlenderIPCError):
            bridge.client.call("ping", token_override="invalid_token_123")
        # Reconnect cleanly after rejected auth socket close
        bridge.client.connect()

        # Unknown tool rejected by allowlist before touching Blender
        with pytest.raises(ValueError):
            bridge.execute_tool("run_shell", {"cmd": "dir"})

        # Build Medieval Potion Bottle progressively
        chk_step2 = None
        for step_num, label in POTION_STEP_NAMES:
            res = bridge.execute_tool(
                "potion_step",
                {
                    "step": step_num,
                    "preview_glb_path": str(proj.preview_glb_path),
                    "reset_if_step_1": True,
                },
            )
            assert res["step"] == step_num
            assert proj.preview_glb_path.exists()
            if step_num == 2:
                chk_step2 = bridge.save_checkpoint(proj, "step_02_glass_only", step_name=label)

        chk_step8 = bridge.save_checkpoint(proj, "step_08_complete", step_name="complete")
        assert chk_step2 is not None
        assert chk_step8.vertex_count > chk_step2.vertex_count
        assert chk_step8.vertex_count > 1000

        full_stats = bridge.execute_tool("inspect_mesh")
        assert full_stats["object_count"] >= 7
        assert len(full_stats["material_names"]) == 5
        assert full_stats["vertex_count"] > 1000

        # Restore Step 2 checkpoint and verify rollback
        restored2 = bridge.restore_checkpoint(chk_step2, proj)
        assert restored2["stats"]["object_count"] < full_stats["object_count"]

        # Restore Step 8 checkpoint
        restored8 = bridge.restore_checkpoint(chk_step8, proj)
        assert restored8["stats"]["vertex_count"] == full_stats["vertex_count"]

        # Export GLB & BLEND
        glb_out = tmp_path / "potion_final.glb"
        blend_out = tmp_path / "potion_final.blend"
        r_glb = bridge.execute_tool("export_glb", {"path": str(glb_out)})
        r_blend = bridge.execute_tool("export_blend", {"path": str(blend_out)})
        assert glb_out.exists() and r_glb["size_bytes"] > 10000
        assert blend_out.exists() and r_blend["size_bytes"] > 10000

        # Verify exported GLB in Forge3D's Trimesh MeshLoader
        loaded = load_model_file(glb_out)
        assert not loaded.is_empty
        assert loaded.stats.vertex_count > 1000
        assert len(loaded.stats.material_names) >= 5
        assert loaded.stats.dimensions[1] > 0.30
    finally:
        bridge.disconnect(graceful=True)
        assert bridge.owned_pid is None
        proj.close()


@pytest.mark.blender
def test_blender_sculpt_brushes_falloff_deform(tmp_path: Path) -> None:
    """Phase 4 headless sculpt brushes deform a dense mesh with falloff weights and checkpoint cleanly."""
    import trimesh

    installs = detect_blender_installations()
    assert installs, "Blender installation is required for integration test."
    exe = installs[0].executable

    # Dense UV sphere as the sculpt target (no GUI brush context needed).
    sphere_path = tmp_path / "sphere.glb"
    trimesh.creation.icosphere(subdivisions=3, radius=1.0).export(sphere_path)

    proj = ProjectManager.create(tmp_path, "SculptBrushIntegration")
    bridge = BlenderBridge()
    try:
        bridge.launch_and_connect(exe, mode=BlenderMode.BACKGROUND, startup_timeout=30.0)

        imp = bridge.execute_tool("import_model", {"path": str(sphere_path)})
        assert imp["stats"]["vertex_count"] > 100

        # Draw brush at the top pole: falloff-weighted normal displacement.
        draw = bridge.execute_tool(
            "sculpt_draw", {"center": [0.0, 0.0, 1.0], "radius": 0.5, "strength": 0.5}
        )
        assert draw["affected_vertices"] > 0
        assert draw["max_displacement"] > 0.0

        # Grab brush on the -Y side: weighted region translation.
        grab = bridge.execute_tool(
            "sculpt_grab",
            {"center": [0.0, -1.0, 0.0], "radius": 0.6, "offset": [0.0, -0.05, 0.0]},
        )
        assert grab["affected_vertices"] > 0

        # Laplacian smoothing inside the bulged region keeps the mesh healthy.
        smooth = bridge.execute_tool(
            "smooth_region", {"center": [0.0, 0.0, 1.0], "radius": 0.5}
        )
        assert smooth["affected_vertices"] > 0

        # Checkpoint round-trip: sculpting preserves topology (vertex count invariant).
        chk = bridge.save_checkpoint(proj, "post_sculpt", step_name="sculpt")
        restored = bridge.restore_checkpoint(chk, proj)
        stats = bridge.execute_tool("inspect_mesh")
        assert restored["stats"]["vertex_count"] == stats["vertex_count"]

        # Exported sculpt result still loads in Forge3D's MeshLoader.
        # (glTF export un-splits corners, so vertex counts differ — compare triangles.)
        glb_out = tmp_path / "sculpted.glb"
        bridge.execute_tool("export_glb", {"path": str(glb_out)})
        loaded = load_model_file(glb_out)
        assert not loaded.is_empty
        assert loaded.stats.face_count == stats["face_count"]
    finally:
        bridge.disconnect(graceful=True)
        assert bridge.owned_pid is None
        proj.close()
