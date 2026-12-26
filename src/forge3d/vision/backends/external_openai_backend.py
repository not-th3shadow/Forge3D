"""Optional adapter for a user-managed local OpenAI-compatible VLM endpoint (strictly loopback)."""

from __future__ import annotations

import json
import logging
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from forge3d.models.catalog import LocalModelEntry
from forge3d.vision.backends.base import (
    VisionBackendAdapter,
    VisionCancelledError,
    VisionOOMError,
)
from forge3d.vision.backends.llamacpp_backend import build_multimodal_messages

logger = logging.getLogger(__name__)

_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _validate_loopback_endpoint(endpoint: str) -> str:
    cleaned = endpoint.strip().rstrip("/")
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported endpoint scheme in '{endpoint}'. Use http://127.0.0.1:<port>/v1.")
    host = (parsed.hostname or "").lower()
    if host not in _LOOPBACK_HOSTS:
        raise ValueError(
            f"Refusing non-loopback vision endpoint '{endpoint}'. "
            "Forge3D enforces offline loopback-only operation (127.0.0.1 / localhost)."
        )
    return cleaned


class ExternalOpenAIVisionBackend(VisionBackendAdapter):
    """Connects to an already-running local OpenAI-compatible VLM server without managing its lifecycle."""

    backend_id = "external_openai_local"
    display_name = "External Local OpenAI-Compatible Server"

    def __init__(
        self,
        endpoint: str = "http://127.0.0.1:8081/v1",
        model_name: str = "local/qwen4",
        api_key: str = "",
    ) -> None:
        self.endpoint = _validate_loopback_endpoint(endpoint)
        self.model_name = model_name.strip() or "local/qwen4"
        self.api_key = api_key
        self._cancel_flag = threading.Event()
        self._connected_model = ""
        self.last_usage: dict[str, Any] = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "grammar_fallback_used": False,
        }

    def _headers(self) -> dict[str, str]:
        hdrs = {"Content-Type": "application/json"}
        if self.api_key:
            hdrs["Authorization"] = f"Bearer {self.api_key}"
        return hdrs

    def _probe_models(self, timeout: float = 2.0) -> tuple[bool, list[str]]:
        url = f"{self.endpoint}/models"
        req = urllib.request.Request(url, headers=self._headers(), method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status != 200:
                    return False, []
                payload = json.loads(resp.read().decode("utf-8", errors="replace"))
                ids = [str(m.get("id", "")) for m in payload.get("data", []) if isinstance(m, dict)]
                return True, ids
        except Exception:
            return False, []

    def env_info(self) -> dict[str, Any]:
        reachable, models = self._probe_models(timeout=1.5)
        return {
            "backend_id": self.backend_id,
            "endpoint": self.endpoint,
            "model_name": self.model_name,
            "reachable": reachable,
            "available_models": models,
            "loaded_model_id": self.loaded_model_id(),
            "externally_managed": True,
        }

    def is_model_loaded(self, model_id: str | None = None) -> bool:
        if not self._connected_model:
            return False
        return True if model_id is None else self._connected_model == model_id

    def loaded_model_id(self) -> str:
        return self._connected_model

    def load_model(self, entry: LocalModelEntry, models_dir: Path, **kwargs: Any) -> dict[str, Any]:
        reachable, models = self._probe_models(timeout=3.0)
        if not reachable:
            raise ConnectionError(f"External local vision server not reachable at {self.endpoint}.")
        self._connected_model = entry.model_id or self.model_name
        return {
            "already_loaded": True,
            "model_id": self._connected_model,
            "load_seconds": 0.0,
            "available_models": models,
        }

    def unload_model(self) -> dict[str, Any]:
        # Never stop or unload a user-managed external server
        self._connected_model = ""
        return {"unloaded": False, "externally_managed": True}

    def analyze_images(
        self,
        labeled_images: list[tuple[str, Path]],
        system_prompt: str,
        user_prompt: str,
        *,
        json_schema: dict[str, Any] | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.1,
        presence_penalty: float = 0.0,
        cancel_event: threading.Event | None = None,
    ) -> str:
        self._cancel_flag.clear()
        self.last_usage = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "grammar_fallback_used": False,
        }
        messages = build_multimodal_messages(labeled_images, system_prompt, user_prompt)
        body: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "presence_penalty": float(presence_penalty),
            "stream": False,
        }
        if json_schema is not None:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "inspection_response", "strict": True, "schema": json_schema},
            }

        try:
            return self._post_chat(body, cancel_event=cancel_event)
        except urllib.error.HTTPError as exc:
            err_txt = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
            low = err_txt.lower()
            if json_schema is not None and exc.code in (400, 422, 500) and (
                "grammar" in low or "schema" in low or "response_format" in low
            ):
                logger.warning("External server grammar/schema error; retrying without response_format.")
                self.last_usage["grammar_fallback_used"] = True
                body.pop("response_format", None)
                return self._post_chat(body, cancel_event=cancel_event)
            if "out of memory" in low:
                raise VisionOOMError(err_txt) from exc
            raise RuntimeError(f"External vision server HTTP {exc.code}: {err_txt[:1000]}") from exc

    def _post_chat(self, body: dict[str, Any], cancel_event: threading.Event | None = None) -> str:
        if self._cancel_flag.is_set() or (cancel_event and cancel_event.is_set()):
            raise VisionCancelledError("Vision inference cancelled.")

        url = f"{self.endpoint}/chat/completions"
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=self._headers(), method="POST")
        box: dict[str, Any] = {}

        def _do() -> None:
            try:
                with urllib.request.urlopen(req, timeout=240.0) as resp:
                    box["raw"] = resp.read().decode("utf-8", errors="replace")
            except Exception as exc:
                box["exc"] = exc

        t = threading.Thread(target=_do, daemon=True)
        t.start()
        while t.is_alive():
            if self._cancel_flag.is_set() or (cancel_event and cancel_event.is_set()):
                raise VisionCancelledError("Vision inference cancelled by user (external server left running).")
            t.join(timeout=0.15)

        if "exc" in box:
            raise box["exc"]
        parsed = json.loads(box["raw"])
        usage = parsed.get("usage") or {}
        if isinstance(usage, dict):
            self.last_usage["prompt_tokens"] = int(usage.get("prompt_tokens", 0) or 0)
            self.last_usage["completion_tokens"] = int(usage.get("completion_tokens", 0) or 0)
        return str(parsed["choices"][0]["message"]["content"])

    def request_cancel(self) -> None:
        self._cancel_flag.set()

    def shutdown(self) -> None:
        # Never terminate a user-managed external server
        self._connected_model = ""

    def emergency_stop(self) -> int:
        # Never terminate a user-managed external server
        self._connected_model = ""
        return 0
