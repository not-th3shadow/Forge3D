"""Tests for AppSettings, ProjectManager atomic saves, crash recovery, SQLite DB, and safe exports."""

from __future__ import annotations

from pathlib import Path

from forge3d.config.settings import AppSettings
from forge3d.core.models import (
    AssetCategory,
    CheckpointRecord,
    ExportRecord,
    JobRecord,
    OperationRecord,
    ProcessingMode,
)
from forge3d.project.exporter import resolve_safe_export_path, sanitize_filename
from forge3d.project.manager import ProjectManager


def test_settings_atomic_save_and_recovery(tmp_path: Path) -> None:
    cfg = tmp_path / "settings.json"
    s = AppSettings(
        default_projects_dir=str(tmp_path / "Projects"),
        gpu_vram_budget_mb=13000,
    )
    s.add_recent_project(str(tmp_path / "Alpha"))
    s.save(cfg)
    assert cfg.exists()

    # Second save creates backup
    s.gpu_vram_budget_mb = 12000
    s.save(cfg)
    bak = cfg.with_suffix(".json.bak")
    assert bak.exists()

    # Corrupt main settings.json and ensure recovery from .bak
    cfg.write_text("{corrupt json", encoding="utf-8")
    recovered = AppSettings.load(cfg)
    assert recovered.gpu_vram_budget_mb == 13000


def test_settings_path_normalization(tmp_path: Path, monkeypatch) -> None:
    """Test ~ expansion and relative path resolution in AppSettings."""
    from forge3d.config.settings import _normalize_path

    # Test empty string passthrough
    assert _normalize_path("") == ""
    assert _normalize_path("   ") == "   "

    # Test absolute path passthrough
    abs_path = str(tmp_path / "Models")
    assert _normalize_path(abs_path) == abs_path

    # Test ~ expansion (requires mocking Path.home or testing with real home)
    home = Path.home()
    tilde_path = "~/TestModels"
    expected = str(home / "TestModels")
    result = _normalize_path(tilde_path)
    assert result == expected

    # Test relative path resolution against CWD
    monkeypatch.chdir(tmp_path)
    rel_path = "RelativeDir"
    expected_rel = str(tmp_path / "RelativeDir")
    result = _normalize_path(rel_path)
    assert result == expected_rel

    # Test AppSettings resolve methods
    s = AppSettings(
        default_projects_dir=str(tmp_path / "Projects"),
        default_export_dir="~/Exports",
        models_dir="ModelsRel",
        llama_server_path="/usr/bin/llama-server",
    )
    assert s.resolve_projects_dir() == tmp_path / "Projects"
    assert s.resolve_export_dir() == home / "Exports"
    assert s.resolve_models_dir() == tmp_path / "ModelsRel"  # CWD is tmp_path
    assert s.resolve_llama_server_path() == "/usr/bin/llama-server"


def test_project_create_open_and_sqlite_records(tmp_path: Path) -> None:
    proj = ProjectManager.create(
        parent_dir=tmp_path,
        name="Test Potion",
        asset_category=AssetCategory.PROP,
        processing_mode=ProcessingMode.QUICK,
        description="Unit test project",
    )
    assert (proj.root_dir / "project.json").exists()
    assert (proj.root_dir / "project.db").exists()
    assert proj.references_originals_dir.exists()
    assert proj.checkpoints_dir.exists()

    job = JobRecord(title="Build Flask", status="completed", total_steps=2, completed_steps=2)
    proj.record_job(job)
    proj.record_operation(OperationRecord(job_id=job.id, tool_name="potion_step", status="ok", summary="step 1"))
    proj.record_checkpoint(CheckpointRecord(label="chk1", step_name="flask", blend_path="a.blend", vertex_count=500, face_count=480))
    proj.record_export(ExportRecord(export_format="glb", output_path="out.glb", file_size_bytes=12345))
    proj.save()
    proj.close()

    # Corrupt project.json to verify backup recovery
    proj_json = proj.root_dir / "project.json"
    proj_json.write_text("NOT JSON", encoding="utf-8")
    reopened = ProjectManager.open(proj.root_dir)
    try:
        assert reopened.metadata.name == "Test Potion"
        assert len(reopened.db.list_jobs()) == 1
        assert len(reopened.db.list_operations()) == 1
        assert len(reopened.db.list_checkpoints()) == 1
        assert len(reopened.db.list_exports()) == 1
    finally:
        reopened.close()


def test_safe_export_never_overwrites(tmp_path: Path) -> None:
    assert sanitize_filename('Bad:Name*With/Chars?"') == "Bad_Name_With_Chars_"
    p1 = resolve_safe_export_path(tmp_path, "HeroAsset", ".glb")
    assert p1.name == "HeroAsset.glb"
    p1.write_bytes(b"existing user asset")

    p2 = resolve_safe_export_path(tmp_path, "HeroAsset", ".glb")
    assert p2.name == "HeroAsset_v02.glb"
    assert p1.read_bytes() == b"existing user asset"
