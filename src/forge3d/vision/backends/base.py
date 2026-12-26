"""Abstract interchangeable interface for local Vision-Language Model backends."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from forge3d.models.catalog import LocalModelEntry


class VisionOOMError(RuntimeError):
    """Raised when local VLM inference exceeds available GPU VRAM."""


class VisionCancelledError(InterruptedError):
    """Raised when local VLM inference is cancelled by the user."""


class VisionMalformedOutputError(ValueError):
    """Raised when a VLM returns invalid JSON or fails Pydantic schema validation."""


class VisionBackendAdapter(ABC):
    """Common contract for llama.cpp GGUF, Transformers safetensors, or future local VLM runtimes."""

    backend_id: str = ""
    display_name: str = ""

    @abstractmethod
    def env_info(self) -> dict[str, Any]:
        """Return runtime availability, loaded model info, and CUDA/VRAM stats."""

    @abstractmethod
    def is_model_loaded(self, model_id: str | None = None) -> bool:
        """Check whether a specific (or any) vision model is currently resident."""

    @abstractmethod
    def loaded_model_id(self) -> str:
        """Return the currently resident vision model ID, or empty string."""

    @abstractmethod
    def load_model(self, entry: LocalModelEntry, models_dir: Path, **kwargs: Any) -> dict[str, Any]:
        """Load the vision model weights locally (never downloading implicitly)."""

    @abstractmethod
    def unload_model(self) -> dict[str, Any]:
        """Unload vision model weights and free GPU VRAM."""

    @abstractmethod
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
        """Send multiple labeled local images to the VLM and return raw text/JSON response."""

    def analyze_text(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_schema: dict[str, Any] | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.1,
        cancel_event: threading.Event | None = None,
    ) -> str:
        """Run text-only reasoning using the loaded model with zero image tokens."""
        return self.analyze_images(
            [],
            system_prompt,
            user_prompt,
            json_schema=json_schema,
            max_tokens=max_tokens,
            temperature=temperature,
            cancel_event=cancel_event,
        )

    @abstractmethod
    def request_cancel(self) -> None:
        """Signal best-effort cancellation of any in-flight inference."""

    @abstractmethod
    def shutdown(self) -> None:
        """Gracefully terminate the underlying worker/server process."""

    @abstractmethod
    def emergency_stop(self) -> int:
        """Immediately terminate ONLY Forge3D-owned vision worker PIDs."""
