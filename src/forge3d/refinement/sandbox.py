"""Immutable asset protection, WorkingCopySandbox, atomic promotion & crash recovery."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
from pathlib import Path
from typing import Any

from forge3d.config.settings import atomic_write_text
from forge3d.core.models import utc_now_iso
from forge3d.project.manager import ProjectManager

logger = logging.getLogger(__name__)


def compute_file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_copy_file(src: Path, dst: Path) -> str:
    """Copy src -> dst atomically via temp file + flush + fsync + os.replace; returns SHA-256."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    h = hashlib.sha256()
    with src.open("rb") as rf, tmp.open("wb") as wf:
        for chunk in iter(lambda: rf.read(1024 * 1024), b""):
            wf.write(chunk)
            h.update(chunk)
        wf.flush()
        os.fsync(wf.fileno())
    os.replace(tmp, dst)
    return h.hexdigest()


def _dir_size_mb(root: Path) -> float:
    if not root.exists():
        return 0.0
    total = 0
    for p in root.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total / (1024.0 * 1024.0)


class WorkingCopySandbox:
    """Isolated disposable refinement workspace enforcing immutable original asset protection."""

    def __init__(
        self,
        *,
        work_root: Path,
        run_id: str,
        original_mesh_path: Path,
        immutable_dirs: list[Path] | None = None,
    ) -> None:
        self.run_id = run_id
        self.original_mesh_path = Path(original_mesh_path).resolve()
        if not self.original_mesh_path.exists():
            raise FileNotFoundError(f"Original mesh file not found: {self.original_mesh_path}")
        self.original_sha256 = compute_file_sha256(self.original_mesh_path)
        self.immutable_dirs = [Path(d).resolve() for d in (immutable_dirs or [])]

        self.run_dir = (Path(work_root).resolve() / run_id).resolve()
        self.assert_not_immutable_path(self.run_dir)
        self.accepted_dir = self.run_dir / "accepted"
        self.candidates_dir = self.run_dir / "candidates"
        self.checkpoints_dir = self.run_dir / "checkpoints"
        self.renders_dir = self.run_dir / "renders"
        self.state_file = self.run_dir / "state.json"

        for d in (self.accepted_dir, self.candidates_dir, self.checkpoints_dir, self.renders_dir):
            d.mkdir(parents=True, exist_ok=True)

        ext = self.original_mesh_path.suffix.lower() or ".glb"
        self.base_glb_path = self.accepted_dir / f"base_snapshot{ext}"
        self.accepted_glb_path = self.accepted_dir / f"accepted_current{ext}"
        self.base_blend_path = self.accepted_dir / "base_snapshot.blend"
        self.accepted_blend_path = self.accepted_dir / "accepted_current.blend"

        # Copy immutable original into isolated baseline & initial accepted slot
        _atomic_copy_file(self.original_mesh_path, self.base_glb_path)
        self.accepted_sha256 = _atomic_copy_file(self.original_mesh_path, self.accepted_glb_path)
        self._state: dict[str, Any] = {
            "run_id": self.run_id,
            "original_mesh_path": str(self.original_mesh_path),
            "original_sha256": self.original_sha256,
            "base_glb_path": str(self.base_glb_path),
            "base_blend_path": str(self.base_blend_path),
            "accepted_glb_path": str(self.accepted_glb_path),
            "accepted_blend_path": str(self.accepted_blend_path),
            "accepted_sha256": self.accepted_sha256,
            "accepted_step_index": 0,
            "run_status": "running",
            "active_tx_state": "",
            "active_step_id": "",
            "active_candidate_dir": "",
            "recovery_events": [],
            "updated_at": utc_now_iso(),
        }
        self._write_journal()

    def assert_not_immutable_path(self, target_path: str | Path) -> None:
        resolved = Path(target_path).resolve()
        if resolved == self.original_mesh_path:
            raise PermissionError(f"Refusing write to immutable original asset: {resolved}")
        for imm in self.immutable_dirs:
            if resolved == imm or imm in resolved.parents:
                raise PermissionError(f"Refusing write inside immutable directory {imm}: {resolved}")
        if "generated_raw" in [p.lower() for p in resolved.parts]:
            raise PermissionError(f"Refusing write inside meshes/generated_raw/: {resolved}")

    def verify_original_integrity(self) -> tuple[bool, str]:
        if not self.original_mesh_path.exists():
            return False, "missing"
        current_sha = compute_file_sha256(self.original_mesh_path)
        return (current_sha == self.original_sha256), current_sha

    def require_original_intact(self, context_label: str = "") -> str:
        ok, sha = self.verify_original_integrity()
        if not ok:
            raise RuntimeError(
                f"CRITICAL: Immutable original asset SHA-256 mismatch ({context_label}): "
                f"expected {self.original_sha256}, got {sha}."
            )
        return sha

    def create_candidate_dir(self, step_index: int) -> Path:
        cdir = self.candidates_dir / f"step_{step_index:03d}"
        if cdir.exists():
            shutil.rmtree(cdir, ignore_errors=True)
        cdir.mkdir(parents=True, exist_ok=True)
        return cdir

    def set_base_blend(self, blend_path: Path) -> None:
        """Store baseline .blend snapshot once captured from Blender."""
        if blend_path.exists() and not self.base_blend_path.exists():
            _atomic_copy_file(blend_path, self.base_blend_path)
        if blend_path.exists() and not self.accepted_blend_path.exists():
            _atomic_copy_file(blend_path, self.accepted_blend_path)
            self._write_journal()

    def promote_candidate_atomically(
        self,
        candidate_glb: Path,
        candidate_blend: Path | None,
        step_index: int,
    ) -> tuple[Path, str]:
        """Atomically promote a validated candidate into accepted_current."""
        self.assert_not_immutable_path(self.accepted_glb_path)
        if not candidate_glb.exists() or candidate_glb.stat().st_size == 0:
            raise ValueError(f"Cannot promote missing/empty candidate mesh: {candidate_glb}")
        new_sha = _atomic_copy_file(candidate_glb, self.accepted_glb_path)
        if candidate_blend is not None and candidate_blend.exists() and candidate_blend.stat().st_size > 0:
            _atomic_copy_file(candidate_blend, self.accepted_blend_path)
        self.accepted_sha256 = new_sha
        self._state["accepted_sha256"] = new_sha
        self._state["accepted_step_index"] = int(step_index)
        self._write_journal()
        return self.accepted_glb_path, new_sha

    def update_journal(
        self,
        *,
        run_status: str | None = None,
        active_tx_state: str | None = None,
        active_step_id: str | None = None,
        active_candidate_dir: str | None = None,
        recovery_event: dict[str, Any] | None = None,
    ) -> None:
        if run_status is not None:
            self._state["run_status"] = run_status
        if active_tx_state is not None:
            self._state["active_tx_state"] = active_tx_state
        if active_step_id is not None:
            self._state["active_step_id"] = active_step_id
        if active_candidate_dir is not None:
            self._state["active_candidate_dir"] = active_candidate_dir
        if recovery_event is not None:
            self._state.setdefault("recovery_events", []).append(recovery_event)
        self._write_journal()

    def _write_journal(self) -> None:
        self._state["updated_at"] = utc_now_iso()
        atomic_write_text(self.state_file, json.dumps(self._state, indent=2), keep_backup=True)

    def cleanup_candidate_dir(self, candidate_dir: Path) -> None:
        if candidate_dir.exists() and self.candidates_dir in candidate_dir.resolve().parents:
            shutil.rmtree(candidate_dir, ignore_errors=True)

    def prune_work_artifacts(self, max_checkpoints_retained: int = 10) -> int:
        """Trim oldest intermediate checkpoints while NEVER deleting base_snapshot or accepted_current."""
        keep = max(1, int(max_checkpoints_retained))
        removed = 0
        ckpts = sorted(self.checkpoints_dir.glob("*.blend"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in ckpts[keep:]:
            try:
                old.unlink()
                removed += 1
            except OSError:
                pass
        return removed

    def disk_usage_mb(self) -> float:
        return round(_dir_size_mb(self.run_dir), 3)


def recover_incomplete_refinement_runs(project: ProjectManager) -> list[dict[str, Any]]:
    """Detect and safely roll back incomplete Phase 4A refinement transactions after crash/restart."""
    non_terminal = {"running", "prepared", "executing", "reinspecting", "committing", "rolling_back"}
    work_dir = project.refinement_work_dir
    recovered_events: list[dict[str, Any]] = []

    run_dirs: dict[str, Path] = {}
    if work_dir.exists():
        for sf in sorted(work_dir.glob("*/state.json")):
            run_dirs[sf.parent.name] = sf.parent

    db_runs = {str(r["id"]): r for r in project.db.list_refinement_runs(limit=200)}
    candidate_ids = sorted(set(run_dirs.keys()) | set(db_runs.keys()))

    for rid in candidate_ids:
        db_row = db_runs.get(rid)
        rdir = run_dirs.get(rid)
        state: dict[str, Any] = {}
        state_file = (rdir / "state.json") if rdir else None
        if state_file and state_file.exists():
            try:
                state = json.loads(state_file.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Corrupt refinement journal %s: %s", state_file, exc)
                bak = state_file.with_suffix(".json.bak")
                if bak.exists():
                    try:
                        state = json.loads(bak.read_text(encoding="utf-8"))
                    except Exception:
                        pass

        run_status = str((db_row or {}).get("status") or state.get("run_status") or "").lower()
        tx_state = str(state.get("active_tx_state") or "").lower()
        if run_status not in non_terminal and tx_state not in non_terminal:
            continue

        orig_path_str = str(state.get("original_mesh_path") or (db_row or {}).get("original_mesh_path") or "")
        orig_sha_exp = str(state.get("original_sha256") or (db_row or {}).get("original_sha256") or "")
        orig_intact = False
        if orig_path_str and Path(orig_path_str).exists() and orig_sha_exp:
            orig_intact = compute_file_sha256(orig_path_str) == orig_sha_exp

        # Determine last known-good accepted mesh (fallback to base_snapshot)
        restored_path = ""
        restored_sha = ""
        for key in ("accepted_glb_path", "base_glb_path"):
            p_str = str(state.get(key) or "")
            if p_str and Path(p_str).exists() and Path(p_str).stat().st_size > 0:
                restored_path = p_str
                restored_sha = compute_file_sha256(p_str)
                break

        # Clean partial disposable candidate dirs without touching accepted/ or base_snapshot
        cleaned_temps = 0
        if rdir and (rdir / "candidates").exists():
            for child in list((rdir / "candidates").iterdir()):
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                    cleaned_temps += 1

        event = {
            "run_id": rid,
            "previous_status": run_status,
            "previous_tx_state": tx_state,
            "restored_mesh_path": restored_path,
            "restored_sha256": restored_sha,
            "original_integrity_verified": orig_intact,
            "cleaned_candidate_dirs": cleaned_temps,
            "recovered_at": utc_now_iso(),
        }

        # Mark incomplete steps as recovered_rolled_back
        for step in project.db.list_refinement_steps(run_id=rid, limit=500):
            if str(step.get("tx_state", "")).lower() in non_terminal:
                step["tx_state"] = "recovered_rolled_back"
                step["verdict"] = "rolled_back"
                step["rollback_reason"] = "crash_or_restart_recovery"
                step["updated_at"] = utc_now_iso()
                project.db.upsert_refinement_step(step)

        if db_row is not None:
            db_row["status"] = "recovered_rolled_back"
            db_row["recovery_count"] = int(db_row.get("recovery_count", 0)) + 1
            db_row["rollback_count"] = int(db_row.get("rollback_count", 0)) + 1
            if restored_path:
                db_row["final_mesh_path"] = restored_path
                db_row["final_sha256"] = restored_sha
            db_row["updated_at"] = utc_now_iso()
            project.db.upsert_refinement_run(db_row)
        else:
            project.db.upsert_refinement_run(
                {
                    "id": rid,
                    "project_name": project.metadata.name,
                    "original_mesh_path": orig_path_str,
                    "original_sha256": orig_sha_exp,
                    "final_mesh_path": restored_path,
                    "final_sha256": restored_sha,
                    "approval_mode": "unknown",
                    "status": "recovered_rolled_back",
                    "recovery_count": 1,
                    "rollback_count": 1,
                    "summary_json": json.dumps(event),
                }
            )

        if state_file is not None:
            state["run_status"] = "recovered_rolled_back"
            state["active_tx_state"] = "recovered_rolled_back"
            state["active_candidate_dir"] = ""
            state.setdefault("recovery_events", []).append(event)
            state["updated_at"] = utc_now_iso()
            atomic_write_text(state_file, json.dumps(state, indent=2), keep_backup=True)

        recovered_events.append(event)

    return recovered_events
