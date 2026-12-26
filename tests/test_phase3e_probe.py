"""Phase 3E probe tests — paired-set collection and report writing with a fake backend."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any


def _load_probe_module() -> Any:
    path = Path(__file__).resolve().parents[1] / "scripts" / "phase3e_vision_probe.py"
    spec = importlib.util.spec_from_file_location("phase3e_vision_probe", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class _FakeBackend:
    def __init__(self) -> None:
        self.loaded = ""
        self._endpoint_url = ""

    def load_model(self, entry: Any, models_dir: Path, **kwargs: Any) -> dict[str, Any]:
        self.loaded = entry.model_id
        return {"already_loaded": False, "model_id": entry.model_id}

    def analyze_images(self, labeled_images: list, system_prompt: str, user_prompt: str, **kwargs: Any) -> str:
        assert len(labeled_images) == 4
        return '{"answer": "Set B contains the defect, visible in the front and left views."}'

    def shutdown(self) -> None:
        pass


def _entry() -> Any:
    from forge3d.models.catalog import LocalModelEntry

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
    )


def test_collect_pairs_interleaves_by_view(tmp_path: Path) -> None:
    mod = _load_probe_module()
    clean, defect = tmp_path / "clean", tmp_path / "defect"
    clean.mkdir()
    defect.mkdir()
    (clean / "front_render_512.png").write_bytes(b"\x89PNG")
    (clean / "left_render_512.png").write_bytes(b"\x89PNG")
    (defect / "front_render_512.png").write_bytes(b"\x89PNG")
    (defect / "left_render_512.png").write_bytes(b"\x89PNG")

    pairs = mod.collect_pairs(clean, defect)
    assert [lbl for lbl, _ in pairs] == ["Set A - FRONT", "Set B - FRONT", "Set A - LEFT", "Set B - LEFT"]


def test_run_probe_writes_report(tmp_path: Path) -> None:
    mod = _load_probe_module()
    backend = _FakeBackend()
    labeled = [("Set A - FRONT", tmp_path / "a.png"), ("Set B - FRONT", tmp_path / "b.png")]
    # analyze asserts 4 images; pad to satisfy the fake.
    labeled += [("Set A - LEFT", tmp_path / "c.png"), ("Set B - LEFT", tmp_path / "d.png")]

    report = mod.run_probe(
        backend,  # type: ignore[arg-type]
        _entry(),
        tmp_path / "models",
        labeled,
        "Which set has the defect?",
        max_tokens=256,
        startup_timeout=30.0,
        report_out=tmp_path / "probe.json",
    )
    assert backend.loaded == "qwen3-vl-8b-gguf-q8"
    assert report["parsed"]["answer"].startswith("Set B")
    assert (tmp_path / "probe.json").exists()