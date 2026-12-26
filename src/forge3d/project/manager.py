"""Forge3D project scaffold, atomic metadata persistence, and SQLite access."""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

from forge3d.config.settings import atomic_write_text
from forge3d.core.database import ProjectDatabase
from forge3d.core.models import (
    AssetCategory,
    CheckpointRecord,
    ExportRecord,
    GenerationRecord,
    JobRecord,
    OperationRecord,
    ProcessingMode,
    ProjectMetadata,
    utc_now_iso,
)
from forge3d.project.exporter import sanitize_filename

logger = logging.getLogger(__name__)

PROJECT_SUBDIRS = (
    "references/originals",
    "references/processed",
    "blender",
    "checkpoints",
    "meshes/source",
    "meshes/generated_raw",
    "meshes/refinement_work",
    "meshes/optimized",
    "renders",
    "exports",
    "logs",
)


class ProjectManager:
    """Manages an active Forge3D project directory with atomic saves and crash recovery."""

    def __init__(self, root_dir: Path, metadata: ProjectMetadata, db: ProjectDatabase) -> None:
        self.root_dir = root_dir.resolve()
        self.metadata = metadata
        self.db = db

    @property
    def metadata_path(self) -> Path:
        return self.root_dir / "project.json"

    @property
    def references_originals_dir(self) -> Path:
        return self.root_dir / "references" / "originals"

    @property
    def references_processed_dir(self) -> Path:
        return self.root_dir / "references" / "processed"

    @property
    def checkpoints_dir(self) -> Path:
        return self.root_dir / "checkpoints"

    @property
    def blender_dir(self) -> Path:
        return self.root_dir / "blender"

    @property
    def source_meshes_dir(self) -> Path:
        return self.root_dir / "meshes" / "source"

    @property
    def generated_raw_meshes_dir(self) -> Path:
        return self.root_dir / "meshes" / "generated_raw"

    @property
    def refinement_work_dir(self) -> Path:
        return self.root_dir / "meshes" / "refinement_work"

    @property
    def optimized_meshes_dir(self) -> Path:
        return self.root_dir / "meshes" / "optimized"

    @property
    def exports_dir(self) -> Path:
        return self.root_dir / "exports"

    @property
    def preview_glb_path(self) -> Path:
        return self.source_meshes_dir / "live_preview.glb"

    @classmethod
    def ensure_structure(cls, root_dir: Path) -> None:
        root_dir.mkdir(parents=True, exist_ok=True)
        for rel in PROJECT_SUBDIRS:
            (root_dir / rel).mkdir(parents=True, exist_ok=True)

    @classmethod
    def create(
        cls,
        parent_dir: Path,
        name: str,
        asset_category: AssetCategory = AssetCategory.PROP,
        processing_mode: ProcessingMode = ProcessingMode.QUICK,
        description: str = "",
    ) -> "ProjectManager":
        folder_name = sanitize_filename(name)
        root_dir = (parent_dir / folder_name).resolve()
        if (root_dir / "project.json").exists():
            raise FileExistsError(f"A Forge3D project already exists at: {root_dir}")
        cls.ensure_structure(root_dir)
        meta = ProjectMetadata(
            name=name.strip(),
            description=description.strip(),
            asset_category=asset_category,
            processing_mode=processing_mode,
        )
        db = ProjectDatabase(root_dir / "project.db")
        mgr = cls(root_dir, meta, db)
        mgr.save()
        logger.info("Created project '%s' at %s", meta.name, root_dir)
        return mgr

    @classmethod
    def open(cls, project_dir: Path) -> "ProjectManager":
        root_dir = project_dir.resolve()
        meta_path = root_dir / "project.json"
        bak_path = meta_path.with_suffix(".json.bak")
        loaded_meta: ProjectMetadata | None = None
        last_err: Exception | None = None
        for candidate in (meta_path, bak_path):
            if not candidate.exists():
                continue
            try:
                raw = json.loads(candidate.read_text(encoding="utf-8"))
                loaded_meta = ProjectMetadata.model_validate(raw)
                if candidate == bak_path:
                    logger.warning("Recovered project metadata from backup: %s", bak_path)
                break
            except Exception as exc:
                last_err = exc
                logger.warning("Failed reading %s: %s", candidate, exc)

        if loaded_meta is None:
            raise FileNotFoundError(
                f"Could not open valid Forge3D project in {root_dir}: {last_err or 'project.json not found'}"
            )

        cls.ensure_structure(root_dir)
        db = ProjectDatabase(root_dir / "project.db")
        mgr = cls(root_dir, loaded_meta, db)
        logger.info("Opened project '%s' from %s", loaded_meta.name, root_dir)
        return mgr

    def save(self) -> Path:
        self.metadata.updated_at = utc_now_iso()
        payload = json.dumps(self.metadata.model_dump(mode="json"), indent=2)
        atomic_write_text(self.metadata_path, payload, keep_backup=True)
        return self.metadata_path

    def close(self) -> None:
        self.db.close()

    def import_mesh_copy(self, source_path: Path) -> Path:
        """Copy an external mesh file into meshes/source/ without modifying the original."""
        if not source_path.exists():
            raise FileNotFoundError(f"Mesh file not found: {source_path}")
        dest_name = sanitize_filename(source_path.stem) + source_path.suffix.lower()
        dest = self.source_meshes_dir / dest_name
        if dest.exists() and dest.resolve() != source_path.resolve():
            idx = 2
            while True:
                cand = self.source_meshes_dir / f"{sanitize_filename(source_path.stem)}_v{idx:02d}{source_path.suffix.lower()}"
                if not cand.exists():
                    dest = cand
                    break
                idx += 1
        if dest.resolve() != source_path.resolve():
            shutil.copy2(source_path, dest)
        self.metadata.active_model_rel_path = str(dest.relative_to(self.root_dir))
        self.save()
        return dest

    def list_asset_files(self) -> list[Path]:
        """Return project-owned mesh, blend, and export files."""
        exts = {".glb", ".gltf", ".obj", ".stl", ".fbx", ".blend"}
        found: list[Path] = []
        for folder in (
            self.source_meshes_dir,
            self.generated_raw_meshes_dir,
            self.optimized_meshes_dir,
            self.blender_dir,
            self.exports_dir,
        ):
            if not folder.exists():
                continue
            for p in sorted(folder.iterdir()):
                if p.is_file() and p.suffix.lower() in exts:
                    found.append(p)
        return found

    def prune_checkpoints(self, max_keep: int, protected_paths: set[str] | None = None) -> int:
        """Remove oldest checkpoints beyond retention count without ever deleting the only recoverable checkpoint."""
        keep_count = max(1, int(max_keep))
        records = self.db.list_checkpoints(limit=1000)
        if len(records) <= keep_count:
            return 0
        protected_norm = {str(Path(p).resolve()).lower() for p in (protected_paths or set()) if p}
        removed = 0
        remaining_recoverable = sum(1 for r in records if r.blend_path and Path(r.blend_path).exists())
        for rec in records[keep_count:]:
            # Never delete the sole recoverable checkpoint on disk
            if remaining_recoverable <= 1 and rec.blend_path and Path(rec.blend_path).exists():
                break
            paths_to_check = [p for p in (rec.blend_path, rec.preview_glb_path) if p]
            if any(str(Path(p).resolve()).lower() in protected_norm for p in paths_to_check):
                continue
            had_existing_blend = bool(rec.blend_path and Path(rec.blend_path).exists())
            for path_str in paths_to_check:
                p = Path(path_str)
                if p.exists() and self.checkpoints_dir in p.resolve().parents:
                    try:
                        p.unlink()
                    except OSError:
                        pass
            self.db.delete_checkpoint(rec.id)
            if had_existing_blend:
                remaining_recoverable -= 1
            removed += 1
        return removed

    # Convenience DB pass-throughs
    def record_job(self, job: JobRecord) -> None:
        self.db.upsert_job(job)

    def record_operation(self, op: OperationRecord) -> None:
        self.db.add_operation(op)

    def record_checkpoint(self, chk: CheckpointRecord) -> None:
        self.db.add_checkpoint(chk)

    def record_export(self, exp: ExportRecord) -> None:
        self.db.add_export(exp)

    def record_generation(self, gen: GenerationRecord) -> None:
        self.db.add_generation(gen)
