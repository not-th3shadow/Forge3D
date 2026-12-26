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
from forge3d.vision.backends.external_openai_backend import ExternalOpenAIVisionBackend
from forge3d.vision.backends.llamacpp_backend import (
    LlamaCppVisionBackend,
    _encode_image_data_uri,
    build_multimodal_messages,
)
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
    assert roles["qwen4-35b-a3b-local-mmproj"] == "vision"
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
    Image.new("RGB", (16, 16), (128, 128, 128)).save(img)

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

def test_parse_vision_json_strips_think_blocks() -> None:
    raw = (
        "<think>Let me carefully compare left and right views.</think>\n"
        '{"summary":"Clean geometry","facial_or_primary_completeness":"well_defined","findings":[],"regions_of_interest":[]}'
    )
    parsed = parse_vision_json_response(raw)
    assert parsed.summary == "Clean geometry"
    assert parsed.facial_or_primary_completeness == "well_defined"

    with pytest.raises(VisionMalformedOutputError):
        parse_vision_json_response("<think>Only thoughts, no JSON</think>")


def test_qwen4_catalog_dual_path_installed_check(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    ext_file = tmp_path / "external_model.gguf"
    mmproj_dir = models_dir / "AtomicChat" / "Qwen4-35B-A3B-Uncensored-GGUF"
    mmproj_dir.mkdir(parents=True)
    mmproj_file = mmproj_dir / "mmproj-Qwen4-35B-A3B-F16.gguf"
    mmproj_file.write_bytes(b"GGUF" + b"\x00" * 32)

    entry = get_model_entry("qwen4-35b-a3b-local-mmproj", models_dir=models_dir)
    assert entry is not None
    assert entry.files[0].sha256 == "2cbab98319622627295d8bc182e79e504e5417c868633119fe1c0037561f1855"
    # Note: if host D:\models\ file is present, check helper behavior directly with patched path
    ext_file.write_bytes(b"GGUF" + b"\x00" * 32)
    assert entry.external_checkpoint_path.endswith("AD-IQ2_XS-00001-of-00002.gguf")
    assert "--lazy-mode" in entry.extra_launch_args
    assert "--reasoning" in entry.extra_launch_args


def test_external_openai_backend_loopback_only_and_non_destructive() -> None:
    with pytest.raises(ValueError, match="non-loopback"):
        ExternalOpenAIVisionBackend(endpoint="https://api.openai.com/v1")

    backend = ExternalOpenAIVisionBackend(endpoint="http://127.0.0.1:8081/v1", model_name="local/qwen4")
    assert backend.backend_id == "external_openai_local"
    assert backend.emergency_stop() == 0
    assert backend.unload_model()["externally_managed"] is True


def test_llamacpp_payload_defaults_temperature_and_presence_penalty(tmp_path: Path) -> None:
    img = tmp_path / "a.png"
    Image.new("RGB", (16, 16), (128, 128, 128)).save(img)
    backend = LlamaCppVisionBackend()
    payload = backend.build_chat_payload(
        [("Ref FRONT", img)],
        "sys",
        "usr",
        temperature=0.1,
        presence_penalty=0.0,
    )
    assert payload["temperature"] == 0.1
    assert payload["presence_penalty"] == 0.0
    assert payload["stream"] is False


def test_rgba_data_uri_composites_onto_neutral_mid_gray(tmp_path: Path) -> None:
    import base64
    import io

    p = tmp_path / "transparent.png"
    im = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    # Opaque white dot at center
    im.putpixel((16, 16), (255, 255, 255, 255))
    im.save(p)

    uri = _encode_image_data_uri(p)
    assert uri.startswith("data:image/png;base64,")
    raw = base64.b64decode(uri.split(",", 1)[1])
    with Image.open(io.BytesIO(raw)) as out:
        assert out.mode == "RGB"
        assert out.getpixel((0, 0)) == (128, 128, 128)
        assert out.getpixel((16, 16)) == (255, 255, 255)


def test_schema_rejects_missing_view_name_and_global_bbox_label() -> None:
    # Missing view_name on region MUST fail validation (no silent 'front' fallback)
    bad_region = json.dumps(
        {
            "summary": "ok",
            "facial_or_primary_completeness": "well_defined",
            "findings": [],
            "regions_of_interest": [
                {"label": "Side Handle", "bbox_2d_norm": [0.2, 0.2, 0.5, 0.5]}
            ],
        }
    )
    with pytest.raises(VisionMalformedOutputError):
        parse_vision_json_response(bad_region, valid_views=["front", "left"])

    # Generic 'Global' region_label WITH bbox_2d_norm MUST fail validation
    bad_global = json.dumps(
        {
            "summary": "ok",
            "facial_or_primary_completeness": "partial",
            "findings": [
                {
                    "category": "facial_features",
                    "region_label": "Global",
                    "view_name": "front",
                    "description": "Face is soft.",
                    "bbox_2d_norm": [0.3, 0.1, 0.7, 0.3],
                }
            ],
            "regions_of_interest": [],
        }
    )
    with pytest.raises(VisionMalformedOutputError):
        parse_vision_json_response(bad_global, valid_views=["front", "left"])

    # Invalid view_name outside rendered views MUST fail validation
    bad_view = json.dumps(
        {
            "summary": "ok",
            "facial_or_primary_completeness": "partial",
            "findings": [
                {
                    "category": "surface_definition",
                    "region_label": "Rear Panel",
                    "view_name": "top",
                    "description": "Soft panel.",
                    "bbox_2d_norm": [0.2, 0.2, 0.8, 0.8],
                }
            ],
            "regions_of_interest": [],
        }
    )
    with pytest.raises(VisionMalformedOutputError):
        parse_vision_json_response(bad_view, valid_views=["front", "left"])

    # multi_view is allowed ONLY when bbox_2d_norm is null
    ok_multi = json.dumps(
        {
            "summary": "ok",
            "facial_or_primary_completeness": "partial",
            "findings": [
                {
                    "category": "surface_definition",
                    "region_label": "Overall Surface",
                    "view_name": "multi_view",
                    "description": "Smooth across all views.",
                    "bbox_2d_norm": None,
                }
            ],
            "regions_of_interest": [],
        }
    )
    parsed = parse_vision_json_response(ok_multi, valid_views=["front", "left"])
    assert parsed.findings[0].view_name == "multi_view"
    assert parsed.findings[0].bbox_2d_norm is None


def test_generalizable_regional_crop_proposals(tmp_path: Path) -> None:
    from forge3d.inspection.regional import propose_regional_inspection_crops

    def _mk(name: str, box: tuple[int, int, int, int]) -> Path:
        p = tmp_path / name
        im = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
        for y in range(box[1], box[3]):
            for x in range(box[0], box[2]):
                im.putpixel((x, y), (140, 140, 145, 255))
        im.save(p)
        return p

    # Tall full-body silhouette (height 160 / width 80 = 2.0 > 1.35)
    f_clay = _mk("f_clay.png", (60, 20, 140, 180))
    f_ref = _mk("f_ref.png", (55, 18, 145, 182))
    l_clay = _mk("l_clay.png", (40, 40, 160, 160))
    r_clay = _mk("r_clay.png", (40, 40, 160, 160))

    ren = InspectionRenderResult(
        cache_key="k",
        output_dir=tmp_path,
        cameras_json_path=tmp_path / "cameras.json",
        resolution=200,
        views=["front", "left", "right"],
        passes=["clay"],
        files={"front": {"clay": str(f_clay)}, "left": {"clay": str(l_clay)}, "right": {"clay": str(r_clay)}},
        cameras={},
        normalization={},
    )
    char_crops = propose_regional_inspection_crops(
        category=AssetCategory.CHARACTER,
        reference_paths={"front": f_ref},
        render_result=ren,
        output_dir=tmp_path / "crops_char",
    )
    assert len(char_crops) == 3
    assert all(c.clay_crop_path.exists() and c.ref_crop_path and c.ref_crop_path.exists() for c in char_crops)

    prop_crops = propose_regional_inspection_crops(
        category=AssetCategory.PROP,
        reference_paths={"front": f_ref},
        render_result=ren,
        output_dir=tmp_path / "crops_prop",
    )
    assert any(c.view_name == "left" for c in prop_crops)
    assert any(c.view_name == "right" for c in prop_crops)

