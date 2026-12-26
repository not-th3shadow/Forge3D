"""High-level ModelManagerService coordinating catalog, disk plans, verification, and removal."""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from forge3d.models.catalog import LocalModelEntry, ModelFileSpec, get_model_catalog, get_model_entry
from forge3d.models.downloader import VerificationResult, check_free_disk_space, verify_model_installation

logger = logging.getLogger(__name__)


@dataclass
class DownloadPlan:
    model_id: str
    display_name: str
    target_dir: Path
    files: list[ModelFileSpec] = field(default_factory=list)
    total_bytes: int = 0
    already_downloaded_bytes: int = 0
    bytes_to_download: int = 0
    free_disk_bytes: int = 0
    has_enough_space: bool = True
    license_name: str = ""
    license_url: str = ""
    license_notes: str = ""


class ModelManagerService:
    """Service layer managing local model files without ever duplicating HF caches."""

    def __init__(self, models_dir: Path) -> None:
        self.models_dir = models_dir

    def list_models(self, gpu_vram_gb: float = 16.0) -> list[LocalModelEntry]:
        return get_model_catalog(models_dir=self.models_dir, gpu_vram_gb=gpu_vram_gb)

    def get_model(self, model_id: str, gpu_vram_gb: float = 16.0) -> LocalModelEntry | None:
        return get_model_entry(model_id, models_dir=self.models_dir, gpu_vram_gb=gpu_vram_gb)

    def list_installed_phase2_models(self) -> list[LocalModelEntry]:
        return [m for m in self.list_models() if m.installable_in_phase2 and m.installed]

    def list_vision_models(self, gpu_vram_gb: float = 16.0) -> list[LocalModelEntry]:
        return [m for m in self.list_models(gpu_vram_gb=gpu_vram_gb) if m.model_role == "vision"]

    def list_installed_vision_models(
        self, gpu_vram_gb: float = 16.0, backend_id: str | None = None
    ) -> list[LocalModelEntry]:
        """Installed vision entries, optionally narrowed to a single backend.

        ``backend_id`` matches ``LocalModelEntry.backend_id`` (e.g. ``llamacpp_local`` or
        ``transformers_vision_local``) so each vision backend only receives entries it can load.
        """
        entries = [m for m in self.list_vision_models(gpu_vram_gb=gpu_vram_gb) if m.installed]
        if backend_id:
            entries = [m for m in entries if m.backend_id == backend_id]
        return entries

    def build_download_plan(self, model_id: str) -> DownloadPlan:
        entry = self.get_model(model_id)
        if entry is None:
            raise KeyError(f"Unknown model id: {model_id}")
        target_dir = entry.model_dir(self.models_dir)
        total = 0
        existing = 0
        for spec in entry.files:
            total += spec.size_bytes
            fp = target_dir / spec.rel_path
            pp = fp.with_name(fp.name + ".part")
            if fp.exists():
                existing += min(fp.stat().st_size, spec.size_bytes or fp.stat().st_size)
            elif pp.exists():
                existing += min(pp.stat().st_size, spec.size_bytes or pp.stat().st_size)
        remaining = max(0, total - existing)
        enough, free_b = check_free_disk_space(target_dir, remaining)
        return DownloadPlan(
            model_id=entry.model_id,
            display_name=entry.display_name,
            target_dir=target_dir,
            files=list(entry.files),
            total_bytes=total,
            already_downloaded_bytes=existing,
            bytes_to_download=remaining,
            free_disk_bytes=free_b,
            has_enough_space=enough,
            license_name=entry.license_name,
            license_url=entry.license_url,
            license_notes=entry.license_notes,
        )

    def verify_model(self, model_id: str) -> VerificationResult:
        entry = self.get_model(model_id)
        if entry is None:
            raise KeyError(f"Unknown model id: {model_id}")
        return verify_model_installation(entry, self.models_dir, write_manifest=True)

    def remove_model(self, model_id: str) -> bool:
        entry = self.get_model(model_id)
        if entry is None:
            raise KeyError(f"Unknown model id: {model_id}")
        target_dir = entry.model_dir(self.models_dir).resolve()
        models_root = self.models_dir.resolve()
        # Safety check: never delete anything outside models_dir
        if models_root not in target_dir.parents:
            raise RuntimeError(f"Refusing to remove directory outside models root: {target_dir}")
        if not target_dir.exists():
            return False
        shutil.rmtree(target_dir)
        logger.info("Removed model '%s' directory: %s", model_id, target_dir)
        return True
