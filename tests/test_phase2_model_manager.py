"""Tests for Phase 2 Model Manager catalog, download plan, cancel/resume, SHA-256 & safetensors verification."""

from __future__ import annotations

import hashlib
import http.server
import json
import struct
import threading
from pathlib import Path

from forge3d.models.catalog import LocalModelEntry, ModelFileSpec, get_model_entry
from forge3d.models.downloader import (
    DownloadCancelledError,
    download_model_files,
    validate_safetensors_header,
    verify_model_installation,
)
from forge3d.models.manager import ModelManagerService


def _make_fake_safetensors(payload_bytes: int = 256 * 1024) -> bytes:
    header = json.dumps({"weight": {"dtype": "F16", "shape": [8], "data_offsets": [0, 16]}}).encode("utf-8")
    body = b"\x00" * max(16, payload_bytes)
    return struct.pack("<Q", len(header)) + header + body


class _RangeServerHandler(http.server.BaseHTTPRequestHandler):
    files: dict[str, bytes] = {}

    def do_GET(self) -> None:
        key = self.path.lstrip("/")
        data = self.files.get(key)
        if data is None:
            self.send_response(404)
            self.end_headers()
            return
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            start = int(rng.replace("bytes=", "").split("-")[0])
            chunk = data[start:]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
            self.send_header("Content-Length", str(len(chunk)))
            self.end_headers()
            self.wfile.write(chunk)
        else:
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    def log_message(self, _format: str, *_args) -> None:
        pass


def test_hunyuan3d_2mv_catalog_metadata_complete() -> None:
    entry = get_model_entry("hunyuan3d-2mv")
    assert entry is not None
    assert entry.installable_in_phase2 is True
    assert entry.supported_views == ["front", "left", "back", "right"]
    assert entry.hf_repo_url.startswith("https://huggingface.co/tencent/Hunyuan3D-2mv")
    assert entry.license_url
    assert entry.required_dependencies
    assert any(f.rel_path.endswith(".safetensors") and len(f.sha256) == 64 for f in entry.files)
    assert entry.total_download_bytes > 4 * 1024**3


def test_download_cancel_resume_verify_and_remove(tmp_path: Path) -> None:
    st_bytes = _make_fake_safetensors(2 * 1024 * 1024)  # 2 MiB so chunk cancel triggers cleanly
    cfg_bytes = b"model:\n  target: test\n"
    st_sha = hashlib.sha256(st_bytes).hexdigest()

    _RangeServerHandler.files = {
        "cfg.yaml": cfg_bytes,
        "model.safetensors": st_bytes,
    }
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RangeServerHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        entry = LocalModelEntry(
            model_id="test-mv",
            display_name="Test MV",
            provider="Test",
            version="0.1",
            repository="https://example.invalid",
            supported_views=["front"],
            estimated_download_gb=0.002,
            estimated_vram_gb=4.0,
            license_name="MIT",
            license_notes="",
            windows_compatibility="Test",
            installable_in_phase2=True,
            checkpoint_rel_path="model.safetensors",
            config_rel_path="cfg.yaml",
            relative_subdir="test/mv",
            files=[
                ModelFileSpec(rel_path="cfg.yaml", url=f"http://127.0.0.1:{port}/cfg.yaml", size_bytes=len(cfg_bytes)),
                ModelFileSpec(
                    rel_path="model.safetensors",
                    url=f"http://127.0.0.1:{port}/model.safetensors",
                    size_bytes=len(st_bytes),
                    sha256=st_sha,
                ),
            ],
        )

        # Cancel mid-download (after first 1 MiB chunk) and confirm .part preserved
        cancel_ev = threading.Event()

        def _prog(_msg: str, done: int, _total: int) -> None:
            if done >= 1024 * 1024:
                cancel_ev.set()

        try:
            download_model_files(entry, tmp_path, progress_cb=_prog, cancel_event=cancel_ev, verify_after=True)
            assert False, "Expected DownloadCancelledError"
        except DownloadCancelledError:
            pass

        part_file = entry.model_dir(tmp_path) / "model.safetensors.part"
        assert part_file.exists() and part_file.stat().st_size > 0

        # Resume download and verify SHA-256 + safetensors header
        res = download_model_files(entry, tmp_path, verify_after=True)
        assert res.ok is True
        assert (entry.model_dir(tmp_path) / "install_manifest.json").exists()
        assert not part_file.exists()

        # Corrupt safetensors file -> verification must fail
        ckpt = entry.model_dir(tmp_path) / "model.safetensors"
        bad_ok, _ = validate_safetensors_header(tmp_path / "missing.safetensors")
        assert bad_ok is False
        ckpt.write_bytes(b"NOT_SAFETENSORS_DATA")
        bad_res = verify_model_installation(entry, tmp_path)
        assert bad_res.ok is False
    finally:
        srv.shutdown()
        srv.server_close()


def test_model_manager_plan_and_safe_remove(tmp_path: Path) -> None:
    svc = ModelManagerService(tmp_path)
    plan = svc.build_download_plan("hunyuan3d-2mv")
    assert plan.total_bytes == 4928151562 + 1608 + 17828 + 32064
    assert plan.free_disk_bytes > 0
    target = plan.target_dir
    target.mkdir(parents=True, exist_ok=True)
    (target / "dummy.txt").write_text("ok", encoding="utf-8")
    assert svc.remove_model("hunyuan3d-2mv") is True
    assert not target.exists()


def test_installed_hunyuan3d_2mv_and_strict_offline() -> None:
    """Verify real installed weights & loopback-only offline guard when weights are present locally."""
    import pytest
    from forge3d.config.settings import AppSettings
    from forge3d.generation.backends.hy3dgen_backend import Hunyuan3DLocalBackend

    settings = AppSettings.load()  # Load from ~/.forge3d/settings.json or FORGE3D_CONFIG_DIR
    models_dir = settings.resolve_models_dir()
    model_dir = models_dir / "tencent" / "Hunyuan3D-2mv"
    if not (model_dir / "install_manifest.json").exists():
        pytest.skip(f"Hunyuan3D-2mv weights not installed at {models_dir} on this machine.")

    entry = ModelManagerService(models_dir).get_model("hunyuan3d-2mv")
    assert entry is not None
    assert entry.installed is True
    assert entry.install_status == "installed_verified"
    assert (model_dir / "hunyuan3d-dit-v2-mv" / "config.yaml").exists()
    assert (model_dir / "hunyuan3d-dit-v2-mv" / "model.fp16.safetensors").exists()

    py = AppSettings().resolve_ai_worker_python()
    if not py.exists():
        pytest.skip(".venv-ai not provisioned on this machine.")

    backend = Hunyuan3DLocalBackend(py)
    try:
        info = backend.env_info()
        assert info.get("strict_offline") is True
        guard = backend.test_offline_guard("huggingface.co", 443)
        assert guard["blocked"] is True
    finally:
        backend.shutdown()


def test_list_installed_vision_models_backend_filter(tmp_path: Path) -> None:
    """Vision entries must be narrowable by backend so each backend only receives loadable entries."""
    svc = ModelManagerService(tmp_path)
    def _vision_entry(model_id: str, backend_id: str) -> LocalModelEntry:
        return LocalModelEntry(
            model_id=model_id,
            display_name=model_id,
            provider="Qwen",
            repository="Qwen/Qwen3-VL",
            supported_views=["front", "back", "left", "right"],
            estimated_download_gb=9.0,
            estimated_vram_gb=10.0,
            license_name="MIT",
            license_notes="",
            windows_compatibility="Supported",
            relative_subdir=f"Qwen/{model_id}",
            model_role="vision",
            backend_id=backend_id,
            installed=True,
        )

    llama_entry = _vision_entry("qwen3-vl-8b-gguf-q8", "llamacpp_local")
    tf_entry = _vision_entry("qwen3-vl-4b-bf16", "transformers_vision_local")
    svc.list_vision_models = lambda gpu_vram_gb=16.0: [llama_entry, tf_entry]  # type: ignore[method-assign]

    all_inst = svc.list_installed_vision_models()
    assert {m.model_id for m in all_inst} == {"qwen3-vl-8b-gguf-q8", "qwen3-vl-4b-bf16"}

    llama_only = svc.list_installed_vision_models(backend_id="llamacpp_local")
    assert [m.model_id for m in llama_only] == ["qwen3-vl-8b-gguf-q8"]

    tf_only = svc.list_installed_vision_models(backend_id="transformers_vision_local")
    assert [m.model_id for m in tf_only] == ["qwen3-vl-4b-bf16"]
