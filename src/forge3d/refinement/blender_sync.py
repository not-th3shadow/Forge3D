"""Live Blender Forge3D_Refined synchronization, conflict detection & explicit resolution.

Never silently overwrites manual artist modifications inside Forge3D_Refined, and never
touches Forge3D_Generated or unrelated user Blender collections/sessions.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from forge3d.blender.bridge import BlenderBridge
from forge3d.blender.protocol import BlenderIPCError
from forge3d.core.models import BlenderMode, CheckpointRecord, utc_now_iso
from forge3d.project.manager import ProjectManager
from forge3d.refinement.sandbox import compute_file_sha256

logger = logging.getLogger(__name__)

SyncState = Literal[
    "disconnected",
    "not_synced",
    "in_sync",
    "out_of_sync",
    "manual_edits_detected",
    "stale_proposals",
]

KNOWN_SYNC_LIMITATIONS: list[str] = [
    "Active Blender modifiers are applied/baked during GLB round-trip export.",
    "Custom non-Principled Blender shader node trees do not serialize to GLB.",
    "Vertex groups and custom sculpt masks live in .blend checkpoints (not GLB).",
]


class SyncStatusSnapshot(BaseModel):
    """Current synchronization state between Forge3D and Blender's Forge3D_Refined collection."""

    state: SyncState = "disconnected"
    collection_name: str = "Forge3D_Refined"
    blender_connected: bool = False
    blender_mode: str = ""
    blender_pid: int | None = None
    last_synced_fingerprint: str = ""
    current_blender_fingerprint: str = ""
    last_synced_checkpoint_id: str = ""
    last_synced_mesh_path: str = ""
    last_synced_sha256: str = ""
    last_sync_at: str = ""
    blender_object_count: int = 0
    blender_vertex_count: int = 0
    blender_face_count: int = 0
    message: str = "Blender is disconnected."
    limitations: list[str] = Field(default_factory=lambda: list(KNOWN_SYNC_LIMITATIONS))


class RefinedBlenderSyncManager:
    """Tracks Forge3D_Refined fingerprints to prevent silent overwrites of manual Blender edits."""

    def __init__(self, collection_name: str = "Forge3D_Refined") -> None:
        self.collection_name = collection_name
        self.last_synced_fingerprint: str = ""
        self.last_synced_mesh_path: str = ""
        self.last_synced_sha256: str = ""
        self.last_synced_checkpoint_id: str = ""
        self.last_sync_at: str = ""
        self._state: SyncState = "disconnected"
        self._last_message: str = "Blender is disconnected."

    def reset_tracking(self) -> None:
        self.last_synced_fingerprint = ""
        self.last_synced_mesh_path = ""
        self.last_synced_sha256 = ""
        self.last_synced_checkpoint_id = ""
        self.last_sync_at = ""
        self._state = "not_synced"
        self._last_message = "Not yet synced with Blender."

    def check_status(
        self,
        bridge: BlenderBridge | None,
        *,
        active_mesh_sha256: str = "",
    ) -> SyncStatusSnapshot:
        """Probe Blender's Forge3D_Refined fingerprint without crashing on disconnect."""
        if bridge is None or not bridge.is_connected:
            self._state = "disconnected"
            self._last_message = "Blender is disconnected. Local checkpoints remain safe."
            return SyncStatusSnapshot(
                state="disconnected",
                collection_name=self.collection_name,
                blender_connected=False,
                last_synced_fingerprint=self.last_synced_fingerprint,
                last_synced_checkpoint_id=self.last_synced_checkpoint_id,
                last_synced_mesh_path=self.last_synced_mesh_path,
                last_synced_sha256=self.last_synced_sha256,
                last_sync_at=self.last_sync_at,
                message=self._last_message,
            )

        mode_str = bridge.mode.value if bridge.mode is not None else ""
        try:
            fp_info = bridge.execute_tool(
                "get_collection_fingerprint",
                {"collection_name": self.collection_name},
                timeout=30.0,
            )
        except (BlenderIPCError, OSError, RuntimeError) as exc:
            logger.warning("Blender fingerprint probe failed (disconnected?): %s", exc)
            self._state = "disconnected"
            self._last_message = f"Lost connection to Blender ({exc}). Local checkpoints remain safe."
            return SyncStatusSnapshot(
                state="disconnected",
                collection_name=self.collection_name,
                blender_connected=False,
                last_synced_fingerprint=self.last_synced_fingerprint,
                last_synced_checkpoint_id=self.last_synced_checkpoint_id,
                last_synced_mesh_path=self.last_synced_mesh_path,
                last_synced_sha256=self.last_synced_sha256,
                last_sync_at=self.last_sync_at,
                message=self._last_message,
            )

        cur_fp = str(fp_info.get("fingerprint") or "")
        exists = bool(fp_info.get("exists", False))
        obj_cnt = int(fp_info.get("object_count", 0))
        v_cnt = int(fp_info.get("vertex_count", 0))
        f_cnt = int(fp_info.get("face_count", 0))

        if not self.last_synced_fingerprint:
            if exists and obj_cnt > 0:
                self._state = "out_of_sync"
                self._last_message = f"{self.collection_name} exists in Blender ({v_cnt:,}v). Pull or Sync to link."
            else:
                self._state = "not_synced"
                self._last_message = f"Ready to sync accepted mesh into {self.collection_name}."
        elif not exists or cur_fp != self.last_synced_fingerprint:
            self._state = "manual_edits_detected"
            self._last_message = (
                f"Manual changes detected in {self.collection_name} ({v_cnt:,}v). "
                "Resolve conflict before overwriting."
            )
        elif active_mesh_sha256 and self.last_synced_sha256 and active_mesh_sha256 != self.last_synced_sha256:
            self._state = "out_of_sync"
            self._last_message = "Forge3D has a newer accepted checkpoint ready to sync to Blender."
        else:
            self._state = "in_sync"
            self._last_message = f"In sync with {self.collection_name} ({v_cnt:,}v / {f_cnt:,}f)."

        return SyncStatusSnapshot(
            state=self._state,
            collection_name=self.collection_name,
            blender_connected=True,
            blender_mode=mode_str,
            blender_pid=bridge.owned_pid,
            last_synced_fingerprint=self.last_synced_fingerprint,
            current_blender_fingerprint=cur_fp,
            last_synced_checkpoint_id=self.last_synced_checkpoint_id,
            last_synced_mesh_path=self.last_synced_mesh_path,
            last_synced_sha256=self.last_synced_sha256,
            last_sync_at=self.last_sync_at,
            blender_object_count=obj_cnt,
            blender_vertex_count=v_cnt,
            blender_face_count=f_cnt,
            message=self._last_message,
        )

    def push_refined_mesh(
        self,
        bridge: BlenderBridge,
        mesh_path: str | Path,
        checkpoint_id: str = "",
        *,
        force_overwrite_manual: bool = False,
        preserve_transforms: bool = True,
        hide_generated: bool = False,
        assign_clay_material: bool = False,
    ) -> dict[str, Any]:
        """Synchronize an accepted refined GLB into Forge3D_Refined.

        Returns ``{"synced": False, "conflict": True, ...}`` without modifying Blender if
        manual edits are detected and ``force_overwrite_manual`` is False.
        """
        src = Path(mesh_path).resolve()
        if not src.exists():
            raise FileNotFoundError(f"Refined mesh not found: {src}")
        if not bridge.is_connected:
            raise BlenderIPCError("Blender bridge is not connected.")

        # Always check for manual edits before replacing Forge3D_Refined
        if self.last_synced_fingerprint and not force_overwrite_manual:
            fp_info = bridge.execute_tool(
                "get_collection_fingerprint",
                {"collection_name": self.collection_name},
                timeout=30.0,
            )
            cur_fp = str(fp_info.get("fingerprint") or "")
            if cur_fp and cur_fp != self.last_synced_fingerprint:
                self._state = "manual_edits_detected"
                self._last_message = f"Blocked overwrite: manual edits detected in {self.collection_name}."
                return {
                    "synced": False,
                    "conflict": True,
                    "reason": "manual_edits_detected",
                    "expected_fingerprint": self.last_synced_fingerprint,
                    "blender_fingerprint": cur_fp,
                    "blender_vertex_count": int(fp_info.get("vertex_count", 0)),
                    "blender_face_count": int(fp_info.get("face_count", 0)),
                }

        res = bridge.execute_tool(
            "sync_refined_collection",
            {
                "path": str(src),
                "collection_name": self.collection_name,
                "assign_clay_material": bool(assign_clay_material),
                "preserve_transforms": bool(preserve_transforms),
                "hide_generated": bool(hide_generated),
            },
            timeout=90.0,
        )
        fp_data = res.get("fingerprint") or {}
        new_fp = str(fp_data.get("fingerprint") or "")
        sha = compute_file_sha256(src)
        self.last_synced_fingerprint = new_fp
        self.last_synced_mesh_path = str(src)
        self.last_synced_sha256 = sha
        self.last_synced_checkpoint_id = checkpoint_id
        self.last_sync_at = utc_now_iso()
        self._state = "in_sync"
        self._last_message = (
            f"Synced {src.name} to {self.collection_name} "
            f"({int(fp_data.get('vertex_count', 0)):,}v)."
        )
        return {
            "synced": True,
            "conflict": False,
            "collection": self.collection_name,
            "mesh_path": str(src),
            "sha256": sha,
            "fingerprint": new_fp,
            "fingerprint_info": fp_data,
            "imported_objects": res.get("imported_objects") or [],
            "limitations": list(KNOWN_SYNC_LIMITATIONS),
        }

    def pull_manual_edits(
        self,
        bridge: BlenderBridge,
        project: ProjectManager,
        *,
        export_normals: bool = True,
        save_blend_checkpoint: bool = True,
    ) -> dict[str, Any]:
        """Export Forge3D_Refined manual edits to a new versioned GLB + checkpoint."""
        if not bridge.is_connected:
            raise BlenderIPCError("Blender bridge is not connected.")

        fp_info = bridge.execute_tool(
            "get_collection_fingerprint",
            {"collection_name": self.collection_name},
            timeout=30.0,
        )
        if not fp_info.get("exists") or int(fp_info.get("object_count", 0)) == 0:
            raise RuntimeError(f"Collection '{self.collection_name}' is empty or missing in Blender.")

        sync_dir = project.refinement_work_dir / "manual_sync"
        sync_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        out_glb = sync_dir / f"blender_manual_{ts}.glb"
        idx = 2
        while out_glb.exists():
            out_glb = sync_dir / f"blender_manual_{ts}_v{idx:02d}.glb"
            idx += 1

        exp = bridge.execute_tool(
            "export_collection_glb",
            {
                "path": str(out_glb),
                "collection_name": self.collection_name,
                "apply_modifiers": True,
                "export_normals": bool(export_normals),
            },
            timeout=90.0,
        )
        exported_path = Path(exp.get("path", str(out_glb))).resolve()
        sha = compute_file_sha256(exported_path)

        chk: CheckpointRecord | None = None
        if save_blend_checkpoint:
            chk = bridge.save_checkpoint(project, label="manual_refined_sync", step_name="pull_manual_edits")

        new_fp = str(fp_info.get("fingerprint") or "")
        self.last_synced_fingerprint = new_fp
        self.last_synced_mesh_path = str(exported_path)
        self.last_synced_sha256 = sha
        self.last_synced_checkpoint_id = chk.id if chk is not None else ""
        self.last_sync_at = utc_now_iso()
        self._state = "stale_proposals"
        self._last_message = f"Pulled manual edits ({exported_path.name}). Reinspect before applying old proposals."
        return {
            "glb_path": str(exported_path),
            "blend_path": chk.blend_path if chk is not None else "",
            "sha256": sha,
            "fingerprint": new_fp,
            "fingerprint_info": fp_info,
            "checkpoint": chk,
            "limitations": list(KNOWN_SYNC_LIMITATIONS),
        }

    def open_refined_in_live_blender(
        self,
        bridge: BlenderBridge,
        blender_executable: str,
        project: ProjectManager,
        mesh_path: str | Path,
        checkpoint_id: str = "",
    ) -> dict[str, Any]:
        """Launch or switch Forge3D's owned Blender session to Live GUI and sync Forge3D_Refined."""
        if bridge.is_connected and bridge.mode == BlenderMode.BACKGROUND:
            bridge.switch_mode(BlenderMode.LIVE, project, blender_executable)
        elif not bridge.is_connected:
            bridge.launch_and_connect(blender_executable, mode=BlenderMode.LIVE, startup_timeout=30.0)
        return self.push_refined_mesh(
            bridge,
            mesh_path,
            checkpoint_id=checkpoint_id,
            force_overwrite_manual=False,
            preserve_transforms=True,
        )
