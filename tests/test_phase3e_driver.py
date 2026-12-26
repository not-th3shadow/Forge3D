"""Phase 3E driver tests — headless pipeline wiring with a fake backend (no GPU, no weights)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

from forge3d.core.models import AssetCategory
from forge3d.models.catalog import LocalModelEntry


def _load_driver_module() -> Any:
    path = Path(__file__).resolve().parents[1] / "scripts" / "phase3e_live_vision_test.py"
    spec = importlib.util.spec_from_file_location("phase3e_live_vision_test", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class _FakeBackend:
    backend_id = "llamacpp_local"

    def __init__(self) -> None:
        self.loaded: str = ""
        self.last_kwargs: dict[str, Any] = {}
        self._endpoint_url = ""

    def load_model(self, entry: LocalModelEntry, models_dir: Path, **kwargs: Any) -> dict[str, Any]:
        self.loaded = entry.model_id
        return {"already_loaded": False, "model_id": entry.model_id, "load_seconds": 0.42}

    def analyze_images(self, labeled_images: list, system_prompt: str, user_prompt: str, **kwargs: Any) -> str:
        assert len(labeled_images) >= 2
        self.last_kwargs = kwargs
        content = json.dumps(
            {
                "summary": "Chest asymmetry detected.",
                "facial_or_primary_completeness": "well_defined",
                "findings": [
                    {
                        "region_label": "Chest",
                        "view_name": "front",
                        "category": "asymmetry_duplication",
                        "description": "Left chest plate sits slightly raised compared to the right side.",
                        "severity": "high",
                        "confidence": 0.8,
                        "insufficient_evidence": False,
                    }
                ],
                "regions_of_interest": [],
            }
        )
        return content

    def shutdown(self) -> None:
        pass


def _entry() -> LocalModelEntry:
    return LocalModelEntry(
        model_id="qwen3-vl-8b-gguf-q8",
        display_name="Qwen3-VL 8B (GGUF Q8)",
        provider="Qwen",
        repository="Qwen/Qwen3-VL",
        supported_views=["front", "back", "left", "right"],
        estimated_download_gb=9.0,
        estimated_vram_gb=10.0,
        license_name="MIT",
        license_notes="",
        windows_compatibility="Supported",
        relative_subdir="Qwen/Qwen3-VL-8B-Instruct-GGUF",
        model_role="vision",
        backend_id="llamacpp_local",
        installed=True,
        checkpoint_rel_path="Qwen3VL-8B-Instruct-Q8_0.gguf",
    )


def test_collect_labeled_images_detects_views(tmp_path: Path) -> None:
    mod = _load_driver_module()
    (tmp_path / "front_preview_512.png").write_bytes(b"\x89PNG" + b"0")
    (tmp_path / "back_rgba_512.jpg").write_bytes(b"\xff\xd8\xff")
    (tmp_path / "front_render_512.png").write_bytes(b"\x89PNG" + b"0")
    (tmp_path / "notes.txt").write_text("ignored")

    labeled = mod.collect_labeled_images(tmp_path)
    # Sorted by filename: back_rgba precedes front_preview precedes front_render; render stems get the clay-render kind.
    assert [lbl for lbl, _ in labeled] == [
        "Reference image - BACK",
        "Reference image - FRONT",
        "Clay render - FRONT",
    ]


def test_run_pipeline_writes_report(tmp_path: Path) -> None:
    mod = _load_driver_module()
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    (images_dir / "front_preview_512.png").write_bytes(b"\x89PNG" + b"0")
    (images_dir / "left_rgba_512.png").write_bytes(b"\x89PNG" + b"0")

    backend = _FakeBackend()
    report = mod.run_pipeline(
        backend,  # type: ignore[arg-type]
        _entry(),
        tmp_path / "models",
        images_dir,
        category=AssetCategory.CHARACTER,
        max_tokens=512,
        startup_timeout=30.0,
        report_out=tmp_path / "report.json",
    )

    assert report["model_id"] == "qwen3-vl-8b-gguf-q8"
    assert report["backend_mode"] == "spawn"
    assert backend.loaded == "qwen3-vl-8b-gguf-q8"
    assert report["load_seconds"] >= 0.0
    assert len(report["response"]["findings"]) == 1
    assert backend.last_kwargs["max_tokens"] == 512
    assert (tmp_path / "report.json").exists()