"""Shared pytest fixtures enforcing strict isolation from real user Forge3D config/settings."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolate_forge3d_config_dir(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent any automated test from reading or overwriting %APPDATA%\\Forge3D\\settings.json."""
    cfg_dir: Path = tmp_path_factory.mktemp("forge3d_test_cfg")
    monkeypatch.setenv("FORGE3D_CONFIG_DIR", str(cfg_dir))
