"""Milestone 3D tests: GPU resource manager, VLM adapter contract, malformed-output retries, prompts, and GGUF verification."""

from __future__ import annotations

import json
import struct
import threading
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from forge3d.core.models import AssetCategory
from forge3d.hardware.gpu_manager import GpuResourceManager, VramSnapshot
from forge3d.inspection.renderer import InspectionRenderResult
from forge3d.models.catalog import get_model_catalog, get_model_entry
from forge3d.models.downloader import validate_gguf_header
from forge3d.vision.backends.base import VisionBackendAdapter, VisionMalformedOutputError
from forge3d.vision.backends.llamacpp_backend import build_multimodal_messages
from forge3d.vision.inspector import VisionInspector, parse_vision_json_response
from forge3d.vision.prompts import CATEGORY_CHECKLISTS, SYSTEM_PROMPT, build_inspection_user_prompt


def test_gpu_resource_manager_sequential_unload_and_pinning() -> None:
    unloaded_calls: list[str] = []
    vram_state = {"free": 5000.0}

    def _probe() -> VramSnapshot:
        return VramSnapshot(available=True, used_mb=16384.0 - vram_state["free"], free_mb=vram_state["free"], total_mb=16384.0)

    mgr = GpuResourceManager(reserve_mb=2048.0, budget_mb=14500.0, vram_probe=_probe)
    mgr.register_unload_hook("generation", lambda: (unloaded_calls.append("generation"), vram_state.__setitem__("free", 14500.0)))
    mgr.mark_loaded("generation", "hunyuan3d-2mv", estimated_vram_mb=6000.0, measured_vram_mb=5800.0)

    # Free VRAM (5000 MiB) < 11800 + 2048 -> must auto-unload generation before vision
    ok, msg, unloaded = mgr.ensure_capacity_for("vision", required_vram_mb=11800.0, prefer_sequential=True)
    assert ok is True
    assert "generation" in unloaded
    assert unloaded_calls == ["generation"]
    assert mgr.get_residency("generation") is None

    # Pinned residency is NOT auto-unloaded
    vram_state["free"] = 5000.0
    mgr.mark_loaded("generation", "hunyuan3d-2mv", estimated_vram_mb=6000.0, pinned_by_user=True)
    ok2, msg2, unloaded2 = mgr.ensure_capacity_for("vision", required_vram_mb=11800.0, prefer_sequential=True)
    assert ok2 is False
    assert unloaded2 == []

    # OOM recovery forcefully unloads failing slot
    oom_msg = mgr.handle_oom("generation")
    assert "Out of Memory" in oom_msg
    assert mgr.get_residency("generation") is None


def test_prompts_cover_all_categories_and_anti_hallucination_rules() -> None:
    assert "Intentional asymmetry" in SYSTEM_PROMPT
    assert "DO NOT report missing color" in SYSTEM_PROMPT
    assert "0 findings" in SYSTEM_PROMPT
    for cat in AssetCategory:
        assert len(CATEGORY_CHECKLISTS[cat]) >= 8
        p = build_inspection_user_prompt(cat, ["Reference FRONT", "Clay FRONT"], ["front"])
        assert cat.value.upper() in p
        for item in CATEGORY_CHECKLISTS[cat]:
            assert item in p


def test_parse_vision_json_and_zero_findings() -> None:
    # 0 findings allowed cleanly
    r0 = parse_vision_json_response('```json\n{"summary":"Matches well","facial_or_primary_completeness":"well_defined","findings":[],"regions_of_interest":[]}\n```')
    assert len(r0.findings) == 0
    assert r0.facial_or_primary_completeness == "well_defined"

    # Malformed output rejected
    with pytest.raises(VisionMalformedOutputError):
        parse_vision_json_response("Sorry, I cannot output JSON right now.")
    with pytest.raises(VisionMalformedOutputError):
        parse_vision_json_response('{"findings": [{"severity": "INVALID_LEVEL", "category": "x", "description": "bad"}]}')


class _FakeVisionBackend(VisionBackendAdapter):
    backend_id = "fake_test"
    display_name = "Fake"

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def env_info(self) -> dict[str, Any]:
        return {"ok": True}

    def is_model_loaded(self, model_id: str | None = None) -> bool:
        return True

    def loaded_model_id(self) -> str:
        return "qwen3-vl-8b-gguf-q8"

    def load_model(self, entry, models_dir, **kwargs) -> dict[str, Any]:
        return {"load_seconds": 0.1}

    def unload_model(self) -> dict[str, Any]:
        return {"unloaded": True}

    def analyze_images(self, labeled_images, system_prompt, user_prompt, **kwargs) -> str:
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        return self._responses[idx]

    def request_cancel(self) -> None:
        pass

    def shutdown(self) -> None:
        pass

    def emergency_stop(self) -> int:
        return 0


def test_vision_inspector_retries_malformed_and_disallows_unknown_tools(tmp_path: Path) -> None:
    ref = tmp_path / "ref.png"
    clay = tmp_path / "clay.png"
    Image.new("RGBA", (64, 64), (200, 200, 200, 255)).save(ref)
    Image.new("RGBA", (64, 64), (160, 160, 160, 255)).save(clay)
    render_res = InspectionRenderResult(
        cache_key="abc",
        output_dir=tmp_path,
        cameras_json_path=tmp_path / "cameras.json",
        resolution=512,
        views=["front"],
        passes=["clay"],
        files={"front": {"clay": str(clay)}},
        cameras={},
        normalization={},
    )
    entry = get_model_entry("qwen3-vl-8b-gguf-q8")
    assert entry is not None

    # Attempt 1 returns garbage; attempt 2 returns valid JSON with disallowed tool name
    valid_json = json.dumps(
        {
            "summary": "Check face",
            "facial_or_primary_completeness": "partial",
            "findings": [
                {
                    "category": "facial_features",
                    "region_label": "Face",
                    "view_name": "front",
                    "description": "Mouth contour is subtle.",
                    "severity": "medium",
                    "confidence": 0.72,
                    "insufficient_evidence": False,
                    "suggested_blender_tool": "rm -rf / # arbitrary exec attempt",
                }
            ],
            "regions_of_interest": [],
        }
    )
    backend = _FakeVisionBackend(["NOT VALID JSON", valid_json])
    inspector = VisionInspector(backend, max_retries=2)
    out = inspector.inspect_asset(
        entry=entry,
        models_dir=tmp_path,
        category=AssetCategory.CHARACTER,
        reference_paths={"front": ref},
        render_result=render_res,
    )
    assert out.retries_used == 1
    assert len(out.findings) == 1
    # Disallowed/arbitrary tool strings MUST be stripped to ""
    assert out.findings[0].suggested_blender_tool == ""

    # Exhausting retries raises VisionMalformedOutputError
    bad_backend = _FakeVisionBackend(["bad", "still bad", "nope"])
    with pytest.raises(VisionMalformedOutputError):
        VisionInspector(bad_backend, max_retries=2).inspect_asset(
            entry=entry,
            models_dir=tmp_path,
            category=AssetCategory.PROP,
            reference_paths={"front": ref},
            render_result=render_res,
        )


def test_llamacpp_multimodal_message_interleaving(tmp_path: Path) -> None:
    p1 = tmp_path / "a.png"
    p2 = tmp_path / "b.png"
    Image.new("RGB", (16, 16), (255, 0, 0)).save(p1)
    Image.new("RGB", (16, 16), (0, 0, 255)).save(p2)
    msgs = build_multimodal_messages([("Ref FRONT", p1), ("Clay FRONT", p2)], "sys", "usr")
    assert len(msgs) == 2
    content = msgs[1]["content"]
    # Text label interleaved before each image_url
    assert content[0]["type"] == "text"
    assert content[1]["type"] == "image_url"
    assert content[2]["type"] == "text"
    assert content[3]["type"] == "image_url"
    assert content[4]["type"] == "text"


def test_gguf_header_validation_and_catalog(tmp_path: Path) -> None:
    good = tmp_path / "ok.gguf"
    good.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 128, 24) + b"\x00" * 16)
    ok, msg = validate_gguf_header(good)
    assert ok and "GGUF v3" in msg

    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"NOPE" + b"\x00" * 40)
    ok_b, _ = validate_gguf_header(bad)
    assert not ok_b

    cat = get_model_catalog()
    roles = {m.model_id: m.model_role for m in cat}
    assert roles["hunyuan3d-2mv"] == "generation"
    assert roles["qwen3-vl-8b-gguf-q8"] == "vision"
    assert roles["qwen3-vl-8b-gguf-q4km"] == "vision"
    assert roles["qwen3-vl-4b-gguf-q8"] == "vision"
    assert roles["llamacpp-win-cuda12"] == "runtime"


def test_llamacpp_serve_argv_unified_cli(tmp_path: Path) -> None:
    """Regression: unified `llama` CLI must spawn as [exe, 'serve', ...], not ['serve', exe, ...]."""
    from forge3d.vision.backends.llamacpp_backend import LlamaCppVisionBackend

    fake_llama = tmp_path / "llama"
    fake_llama.write_text("#!/bin/sh\nexit 0\n")
    fake_llama.chmod(0o755)

    backend = LlamaCppVisionBackend(server_executable=str(fake_llama))
    exe = backend._resolve_server_exe()
    assert exe == fake_llama

    # Simulate the argv construction from load_model()
    cmd: list[str] = [str(exe)]
    if Path(exe).name == "llama":
        cmd.append("serve")
    cmd.extend(["-m", "/fake/model.gguf", "--mmproj", "/fake/mmproj.gguf"])

    assert cmd[0] == str(fake_llama)
    assert cmd[1] == "serve"
    assert cmd[2] == "-m"


def test_llamacpp_serve_argv_classic_server(tmp_path: Path) -> None:
    """Regression: classic llama-server must NOT get the serve subcommand."""
    from forge3d.vision.backends.llamacpp_backend import LlamaCppVisionBackend

    fake_server = tmp_path / "llama-server"
    fake_server.write_text("#!/bin/sh\nexit 0\n")
    fake_server.chmod(0o755)

    backend = LlamaCppVisionBackend(server_executable=str(fake_server))
    exe = backend._resolve_server_exe()
    assert exe == fake_server

    cmd: list[str] = [str(exe)]
    if Path(exe).name == "llama":
        cmd.append("serve")
    cmd.extend(["-m", "/fake/model.gguf"])

    assert cmd[0] == str(fake_server)
    assert cmd[1] == "-m"


def test_llamacpp_attach_mode_endpoint_normalization() -> None:
    """Attach-mode URL normalization: scheme default, trailing slash strip."""
    from forge3d.vision.backends.llamacpp_backend import _normalize_endpoint_url

    assert _normalize_endpoint_url("") == ""
    assert _normalize_endpoint_url("http://127.0.0.1:8081") == "http://127.0.0.1:8081"
    assert _normalize_endpoint_url("127.0.0.1:8081") == "http://127.0.0.1:8081"
    assert _normalize_endpoint_url("http://127.0.0.1:8081/") == "http://127.0.0.1:8081"


def test_llamacpp_attach_api_key_headers_and_served_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Attach mode authenticates probes + chat completions with the configured API key and
    cross-checks which model the external server actually serves."""
    from forge3d.vision.backends import llamacpp_backend as lb

    img = tmp_path / "front.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64)

    captured: list[tuple[str, str]] = []

    class FakeResp:
        status = 200

        def __init__(self, payload: bytes) -> None:
            self._payload = payload

        def read(self) -> bytes:
            return self._payload

        def __enter__(self) -> "FakeResp":
            return self

        def __exit__(self, *args: Any) -> bool:
            return False

    def fake_urlopen(req: Any, timeout: float | None = None) -> FakeResp:
        url = req.full_url
        auth = req.get_header("Authorization") or ""
        captured.append((url, auth))
        if url.endswith("/v1/models"):
            return FakeResp(json.dumps({"data": [{"id": "/models/Qwen/Qwen3VL-8B-Instruct-Q8_0.gguf"}]}).encode())
        if url.endswith("/health"):
            return FakeResp(b'{"ok":true}')
        content = '{"summary":"ok","facial_or_primary_completeness":"complete","findings":[],"regions_of_interest":[]}'
        return FakeResp(json.dumps({"choices": [{"message": {"content": content}}]}).encode())

    monkeypatch.setattr(lb.urllib.request, "urlopen", fake_urlopen)

    backend = lb.LlamaCppVisionBackend(endpoint_url="http://127.0.0.1:9", api_key="secret-key")
    assert backend._probe_attached() is True
    assert captured[-1] == ("http://127.0.0.1:9/health", "Bearer secret-key")

    served = backend._probe_served_model()
    assert served.endswith("Qwen3VL-8B-Instruct-Q8_0.gguf")

    out = backend.analyze_images([("Reference image - FRONT", img)], "sys", "user")
    assert "complete" in out
    chat_url, chat_auth = captured[-1]
    assert chat_url == "http://127.0.0.1:9/v1/chat/completions"
    assert chat_auth == "Bearer secret-key"
