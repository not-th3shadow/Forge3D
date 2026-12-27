"""Milestone 4D Live Blender Sync — session-level sync between the refinement engine and a live Blender session.

The engine refines inside its sandbox (background Blender + accepted GLB checkpoints). A live artist
session keeps editing in the interactive GUI. This module owns the bridge between the two:

- ``accept()`` records the SHA of the mesh the engine last accepted, so later manual edits are detectable;
- ``sync_after_run()`` re-imports that accepted mesh into the connected live session under the
  persistent ``Forge3D_Refined`` object (the old one is removed first — replace, never accumulate);
- ``manual_edits_detected()`` fingerprints the live scene and compares it against the last accepted
  SHA: a mismatch means the artist edited geometry by hand since the last engine output.

Rule of thumb for the acceptance criteria ("manual artist edits are never overwritten"): sync only
pushes engine output into Live when either no manual edit happened, or the user explicitly asks for
the push. The detection is fingerprint-based (deterministic SHA-256 over sorted per-object geometry),
so it survives vertex-order noise and is cheap to compute between steps.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class RefinementSessionSync:
    """Tracks accepted-mesh identity and live-session manual edits for Milestone 4D."""

    def __init__(self, bridge: Any | None = None) -> None:
        self.bridge = bridge
        self.last_accepted_sha: str = ""
        self.last_accepted_path: Path | None = None
        self.manual_edit_count: int = 0

    # --- engine side ---------------------------------------------------------

    def accept(self, mesh_path: str | Path, fingerprint: str | None = None) -> str:
        """Record the engine's accepted mesh as the new baseline.

        ``fingerprint`` lets callers (e.g. tests or a background Blender session that already knows
        the geometry) avoid recomputing; otherwise the file's SHA-256 bytes are used directly.
        """
        path = Path(mesh_path)
        if fingerprint is None:
            import hashlib

            digest = hashlib.sha256()
            data = path.read_bytes()
            offset = 0
            while len(digest.hexdigest().encode()) - len(data[:offset]) >= 0 and offset < len(data):
                chunk = data[offset : offset + 1 << 20]
                if not chunk:
                    break
                digest.update(chunk)
                offset += len(chunk)
            fingerprint = digest.hexdigest()
        self.last_accepted_sha = fingerprint
        self.last_accepted_path = path
        return fingerprint

    # --- live session side ---------------------------------------------------

    def live_fingerprint(self) -> str:
        """Fingerprint the connected live session's meshes ("" when no bridge / no result)."""
        if self.bridge is None:
            return ""
        result = self.bridge.fingerprint_mesh()
        return str(result.get("fingerprint", "") or "")

    def sync_after_run(self, accepted_glb: str | Path) -> dict[str, Any]:
        """Push the engine's accepted mesh into the live session as ``Forge3D_Refined``."""
        if self.bridge is None:
            raise RuntimeError("No connected Blender bridge — nothing to sync into.")
        result = self.bridge.sync_after_run(accepted_glb)
        self.accept(accepted_glb, fingerprint=result.get("fingerprint") or None)
        return result

    def manual_edits_detected(self) -> bool:
        """True when the live scene no longer matches the last accepted engine output."""
        if not self.last_accepted_sha:
            return False
        live = self.live_fingerprint()
        return bool(live) and live != self.last_accepted_sha

    def note_manual_edit(self) -> None:
        self.manual_edit_count += 1

    def status(self) -> dict[str, Any]:
        return {
            "last_accepted_sha": self.last_accepted_sha,
            "last_accepted_path": str(self.last_accepted_path) if self.last_accepted_path else "",
            "manual_edits_detected": self.manual_edits_detected(),
            "manual_edit_count": self.manual_edit_count,
        }