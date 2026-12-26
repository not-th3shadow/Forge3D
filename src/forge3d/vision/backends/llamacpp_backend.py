"""Local llama.cpp (llama-server.exe) VLM backend bound strictly to 127.0.0.1 with API-key auth."""

from __future__ import annotations

import base64
import json
import logging
import mimetypes
import os
import secrets
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import psutil

from forge3d.models.catalog import LocalModelEntry
from forge3d.vision.backends.base import (
    VisionBackendAdapter,
    VisionCancelledError,
    VisionOOMError,
)

logger = logging.getLogger(__name__)


def _find_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _normalize_endpoint_url(url: str) -> str:
    """Normalize an attach-mode endpoint URL (scheme default http://, no trailing slash)."""
    cleaned = url.strip().rstrip("/")
    if not cleaned:
        return ""
    if "://" not in cleaned:
        cleaned = f"http://{cleaned}"
    return cleaned


def exe_name_hint() -> str:
    """Platform-specific llama-server executable name."""
    return "llama-server.exe" if os.name == "nt" else "llama-server"


def exe_candidate_names() -> list[str]:
    """Executable names to probe on PATH, classic llama-server first, unified CLI second."""
    if os.name == "nt":
        return ["llama-server.exe", "llama.exe"]
    return ["llama-server", "llama"]


def _encode_image_data_uri(path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(path))
    if not mime:
        mime = "image/png"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def build_multimodal_messages(
    labeled_images: list[tuple[str, Path]],
    system_prompt: str,
    user_prompt: str,
) -> list[dict[str, Any]]:
    """Interleave short text labels between images to prevent multi-image token merging quirks in llama.cpp."""
    content: list[dict[str, Any]] = []
    for idx, (label, path) in enumerate(labeled_images, start=1):
        content.append({"type": "text", "text": f"[Image {idx}: {label}]"})
        content.append({"type": "image_url", "image_url": {"url": _encode_image_data_uri(path)}})
    content.append({"type": "text", "text": user_prompt})
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content},
    ]


class LlamaCppVisionBackend(VisionBackendAdapter):
    """Supervises a Forge3D-owned local llama-server process for GGUF vision inference.

    When ``endpoint_url`` is provided (e.g. ``http://127.0.0.1:8081``), the backend runs in
    *attach mode*: it talks to an already-running OpenAI-compatible server instead of spawning
    and supervising its own process. Attach mode skips binary resolution, mmproj validation and
    process lifecycle management entirely. Pass ``api_key`` when the external server was started
    with ``--api-key`` so health probes and chat completions authenticate.
    """

    backend_id = "llamacpp_local"
    display_name = "llama.cpp Local Server (CUDA GGUF)"

    def __init__(
        self,
        server_executable: str | Path = "",
        context_size: int = 16384,
        endpoint_url: str = "",
        api_key: str = "",
    ) -> None:
        self.server_executable = str(server_executable or "")
        self.context_size = int(context_size)
        self._endpoint_url = _normalize_endpoint_url(endpoint_url)
        self._attach_api_key = str(api_key or "").strip()
        self._attach_probe_ok = False
        self._attach_probe_until = 0.0
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._owned_pid: int | None = None
        self._port: int = 0
        self._api_key: str = ""
        self._loaded_model: str = ""
        self._log_file: Path | None = None
        self._log_fh = None
        self._cancel_flag = threading.Event()

    def _resolve_server_exe(self, models_dir: Path | None = None) -> Path | None:
        if self.server_executable:
            p = Path(self.server_executable)
            if p.exists():
                return p
        names = exe_candidate_names()
        candidates: list[Path] = []
        if models_dir is not None:
            for name in names:
                candidates.append(models_dir / "runtime" / "llama_cpp_bin" / name)
        repo_root = Path(__file__).resolve().parents[4]
        for name in names:
            candidates.append(repo_root / "llama_cpp_bin" / name)
        for c in candidates:
            if c.exists():
                return c
        if os.name != "nt":
            for name in names:
                on_path = shutil.which(name)
                if on_path:
                    return Path(on_path)
        return None

    def is_running(self) -> bool:
        if self._proc is None:
            if self._endpoint_url:
                return self._probe_attached()
            return False
        if self._proc.poll() is not None:
            self._owned_pid = None
            self._loaded_model = ""
            return False
        return True

    def _probe_attached(self) -> bool:
        """Cached /health probe against an externally managed llama-server endpoint."""
        now = time.monotonic()
        if now < self._attach_probe_until:
            return self._attach_probe_ok
        ok = False
        try:
            headers: dict[str, str] = {}
            if self._attach_api_key:
                headers["Authorization"] = f"Bearer {self._attach_api_key}"
            req = urllib.request.Request(f"{self._endpoint_url}/health", headers=headers)
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                ok = resp.status == 200
        except Exception:
            ok = False
        self._attach_probe_ok = ok
        self._attach_probe_until = now + 2.0
        return ok

    def _probe_served_model(self) -> str:
        """Best-effort GET of the model id/path an attached endpoint serves (mismatch warnings only)."""
        headers: dict[str, str] = {}
        if self._attach_api_key:
            headers["Authorization"] = f"Bearer {self._attach_api_key}"
        try:
            req = urllib.request.Request(f"{self._endpoint_url}/v1/models", headers=headers)
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            models = data.get("data") or []
            if models and isinstance(models[0], dict):
                return str(models[0].get("id") or models[0].get("name") or "")
        except Exception:
            pass
        return ""

    def env_info(self) -> dict[str, Any]:
        exe = self._resolve_server_exe()
        return {
            "backend_id": self.backend_id,
            "server_found": exe is not None,
            "server_path": str(exe) if exe else "",
            "running": self.is_running(),
            "pid": self._owned_pid,
            "loaded_model_id": self.loaded_model_id(),
            "context_size": self.context_size,
            "attach_mode": bool(self._endpoint_url),
            "attach_endpoint": self._endpoint_url,
        }

    def is_model_loaded(self, model_id: str | None = None) -> bool:
        if not self.is_running() or not self._loaded_model:
            return False
        return True if model_id is None else self._loaded_model == model_id

    def loaded_model_id(self) -> str:
        return self._loaded_model if self.is_running() else ""

    def load_model(self, entry: LocalModelEntry, models_dir: Path, **kwargs: Any) -> dict[str, Any]:
        if self._endpoint_url:
            # Attach mode: the external server already owns its model; just verify reachability.
            if not self._probe_attached():
                raise RuntimeError(
                    f"Attach endpoint unreachable at {self._endpoint_url}/health. "
                    "Start the llama-server (or set 'llama_server_url' in Settings)."
                )
            with self._lock:
                already = self.is_model_loaded(entry.model_id)
                self._loaded_model = entry.model_id
            result: dict[str, Any] = {"already_loaded": already, "model_id": entry.model_id, "load_seconds": 0.0}
            served = self._probe_served_model()
            if served and Path(served).name != Path(entry.checkpoint_rel_path or "").name:
                logger.warning(
                    "Attach endpoint serves '%s' but the vision model entry is '%s' — reports may be mislabeled.",
                    served,
                    entry.model_id,
                )
                result["served_model"] = served
            return result

        exe = self._resolve_server_exe(models_dir)
        if exe is None:
            raise FileNotFoundError(
                "No llama-server executable found (classic 'llama-server' or unified 'llama' CLI). "
                "Install the llama.cpp runtime in Model Manager or configure 'llama_server_path' in Settings."
            )

        target_dir = entry.model_dir(models_dir)
        model_path = target_dir / entry.checkpoint_rel_path
        mmproj_rel = ""
        for f in entry.files:
            if "mmproj" in f.rel_path.lower():
                mmproj_rel = f.rel_path
                break
        mmproj_path = (target_dir / mmproj_rel) if mmproj_rel else Path()

        if not model_path.exists():
            raise FileNotFoundError(f"Vision model GGUF missing: {model_path}. Install '{entry.model_id}' first.")
        if not mmproj_rel or not mmproj_path.exists():
            raise FileNotFoundError(
                f"Vision projector mmproj GGUF missing in {target_dir} "
                f"(catalog entry '{entry.model_id}' needs a file matching 'mmproj')."
            )

        with self._lock:
            if self.is_model_loaded(entry.model_id):
                return {"already_loaded": True, "model_id": entry.model_id, "load_seconds": 0.0}
            self._shutdown_locked()

            port = _find_free_loopback_port()
            api_key = secrets.token_hex(32)
            tmp_dir = Path(tempfile.gettempdir()) / "forge3d_vision_ipc"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            log_file = tmp_dir / f"llama_server_{secrets.token_hex(6)}.log"
            log_fh = log_file.open("wb")

            n_ctx = int(kwargs.get("context_size", self.context_size))
            cmd: list[str] = [str(exe)]
            if Path(exe).name == "llama":
                # Unified llama.cpp CLI (b13xxx): server flags live under the `serve` subcommand.
                cmd.append("serve")
            cmd.extend(
                [
                    "-m", str(model_path),
                    "--mmproj", str(mmproj_path),
                    "--host", "127.0.0.1",
                    "--port", str(port),
                    "--api-key", api_key,
                    "-ngl", "99",
                    "-c", str(n_ctx),
                    "--parallel", "1",
                    "--no-webui",
                ]
            )
            t0 = time.monotonic()
            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
            logger.info("Launching local llama-server on 127.0.0.1:%d for %s", port, entry.model_id)
            proc = subprocess.Popen(
                cmd,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                creationflags=creation_flags,
            )
            self._proc = proc
            self._owned_pid = proc.pid
            self._port = port
            self._api_key = api_key
            self._log_file = log_file
            self._log_fh = log_fh

            # Wait for /health == 200 (strictly loopback, offline)
            health_url = f"http://127.0.0.1:{port}/health"
            deadline = time.monotonic() + float(kwargs.get("startup_timeout", 90.0))
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    tail = self._read_log_tail()
                    self._shutdown_locked()
                    if "out of memory" in tail.lower() or "cuda_error_out_of_memory" in tail.lower():
                        raise VisionOOMError(f"llama-server ran out of GPU VRAM:\n{tail}")
                    raise RuntimeError(f"llama-server exited prematurely (code {proc.returncode}):\n{tail}")
                try:
                    req = urllib.request.Request(health_url, headers={"Authorization": f"Bearer {api_key}"})
                    with urllib.request.urlopen(req, timeout=2.0) as resp:
                        if resp.status == 200:
                            load_s = round(time.monotonic() - t0, 3)
                            self._loaded_model = entry.model_id
                            logger.info("llama-server ready in %.2fs (PID %d)", load_s, proc.pid)
                            return {"already_loaded": False, "model_id": entry.model_id, "load_seconds": load_s, "pid": proc.pid}
                except Exception:
                    pass
                time.sleep(0.25)

            tail = self._read_log_tail()
            self._shutdown_locked()
            raise TimeoutError(f"Timed out waiting for llama-server startup.\n{tail}")

    def unload_model(self) -> dict[str, Any]:
        with self._lock:
            self._shutdown_locked()
            return {"unloaded": True}

    def analyze_images(
        self,
        labeled_images: list[tuple[str, Path]],
        system_prompt: str,
        user_prompt: str,
        *,
        json_schema: dict[str, Any] | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.1,
        cancel_event: threading.Event | None = None,
    ) -> str:
        if not self.is_running():
            raise RuntimeError("Local llama-server vision model is not loaded.")
        self._cancel_flag.clear()

        messages = build_multimodal_messages(labeled_images, system_prompt, user_prompt)
        body: dict[str, Any] = {
            "model": self._loaded_model or "qwen3-vl",
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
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
            # Graceful fallback if grammar stack rejects complex schema with multimodal tokens
            if json_schema is not None and exc.code in (400, 422, 500) and "grammar" in err_txt.lower():
                logger.warning("llama-server grammar error; retrying without response_format constraint.")
                body.pop("response_format", None)
                return self._post_chat(body, cancel_event=cancel_event)
            if "out of memory" in err_txt.lower():
                raise VisionOOMError(err_txt) from exc
            raise RuntimeError(f"llama-server HTTP {exc.code}: {err_txt[:1000]}") from exc

    def _post_chat(self, body: dict[str, Any], cancel_event: threading.Event | None = None) -> str:
        if self._cancel_flag.is_set() or (cancel_event and cancel_event.is_set()):
            raise VisionCancelledError("Vision inference cancelled.")

        base = self._endpoint_url or f"http://127.0.0.1:{self._port}"
        url = f"{base}/v1/chat/completions"
        data = json.dumps(body).encode("utf-8")
        headers: dict[str, str] = {"Content-Type": "application/json"}
        auth_key = self._api_key or self._attach_api_key
        if auth_key:
            headers["Authorization"] = f"Bearer {auth_key}"
        req = urllib.request.Request(
            url,
            data=data,
            headers=headers,
            method="POST",
        )
        # Execute request in a thread so cancellation stops promptly without hanging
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
                self.emergency_stop()
                raise VisionCancelledError("Vision inference cancelled by user.")
            t.join(timeout=0.15)

        if "exc" in box:
            raise box["exc"]
        parsed = json.loads(box["raw"])
        return str(parsed["choices"][0]["message"]["content"])

    def request_cancel(self) -> None:
        self._cancel_flag.set()

    def shutdown(self) -> None:
        with self._lock:
            self._shutdown_locked()

    def emergency_stop(self) -> int:
        with self._lock:
            return self._kill_locked()

    def _shutdown_locked(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=3.0)
            except Exception:
                self._kill_locked()
        self._proc = None
        self._owned_pid = None
        self._port = 0
        self._loaded_model = ""
        self._cleanup_log_locked()

    def _kill_locked(self) -> int:
        pid = self._owned_pid
        killed = 0
        if pid is not None:
            try:
                parent = psutil.Process(pid)
                for ch in parent.children(recursive=True):
                    try:
                        ch.kill()
                        killed += 1
                    except psutil.Error:
                        pass
                parent.kill()
                killed += 1
            except psutil.NoSuchProcess:
                pass
            except Exception as exc:
                logger.warning("Failed terminating llama-server PID %d: %s", pid, exc)
        self._proc = None
        self._owned_pid = None
        self._port = 0
        self._loaded_model = ""
        self._cleanup_log_locked()
        return killed

    def _read_log_tail(self) -> str:
        if self._log_file and self._log_file.exists():
            try:
                return self._log_file.read_text(encoding="utf-8", errors="replace")[-1600:].strip()
            except Exception:
                pass
        return ""

    def _cleanup_log_locked(self) -> None:
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except OSError:
                pass
            self._log_fh = None
        if self._log_file and self._log_file.exists():
            try:
                self._log_file.unlink()
            except OSError:
                pass
        self._log_file = None
