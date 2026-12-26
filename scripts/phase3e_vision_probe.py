#!/usr/bin/env python3
"""Phase 3E sensitivity probe — free-form VLM questions over paired image sets.

Set A and Set B are the same asset rendered from canonical views; exactly one contains a
known synthetic defect. The probe asks which set shows it in plain language, bypassing the
structured inspection prompt so prompt-level suppression cannot hide the answer.

Example:
    .venv/bin/python scripts/phase3e_vision_probe.py \
        --clean renders/mesh_clean --defect renders/mesh_defect

Environment:
    FORGE3D_VISION_API_KEY   API key for an attached external server, if required.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]

try:  # editable install or pytest pythonpath
    import forge3d  # noqa: F401
except ImportError:  # plain checkout — fall back to the src layout
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from forge3d.config.settings import AppSettings
from forge3d.models.catalog import get_model_entry
from forge3d.vision.backends.llamacpp_backend import LlamaCppVisionBackend

_VIEW_KEYS = ("front", "back", "left", "right", "three_quarter", "detail")
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}

SYSTEM_PROMPT = (
    "You are an objective, technical 3D asset inspection assistant comparing standardized "
    "orthographic clay renders. Answer the question asked with concrete visual evidence cited per image number."
)

DEFAULT_QUESTION = (
    "Set A and Set B each show the same 3D creature rendered from front, back, left and right views. "
    "Exactly one set contains a localized geometric defect: a smooth bulge/deformation on one side of the upper body.\n"
    "Answer precisely:\n"
    "1. Which set (A or B) contains the defect?\n"
    "2. Which view(s) reveal it most clearly?\n"
    "3. Describe the defect: region, direction of displacement, approximate size relative to the body.\n"
    "If neither set shows a defect, say so explicitly."
)


def collect_pairs(clean_dir: Path, defect_dir: Path) -> list[tuple[str, Path]]:
    """Interleaved labeled pairs — 'Set A - FRONT', 'Set B - FRONT', ... sorted by view key."""

    def by_view(d: Path, prefix: str) -> dict[str, tuple[str, Path]]:
        out: dict[str, tuple[str, Path]] = {}
        for p in sorted(d.iterdir()):
            if p.suffix.lower() not in _IMAGE_SUFFIXES:
                continue
            stem = p.stem.lower()
            view = next((v for v in _VIEW_KEYS if v in stem), "")
            key = view or stem
            out[key] = (f"{prefix} - {(view or stem).upper()}", p)
        return out

    a, b = by_view(clean_dir, "Set A"), by_view(defect_dir, "Set B")
    labels: list[tuple[str, Path]] = []
    for key in sorted(set(a) | set(b)):
        if key in a:
            labels.append(a[key])
        if key in b:
            labels.append(b[key])
    return labels


def run_probe(
    backend: LlamaCppVisionBackend,
    entry: Any,
    models_dir: Path,
    labeled: list[tuple[str, Path]],
    question: str,
    *,
    max_tokens: int = 1024,
    startup_timeout: float = 120.0,
    report_out: Path | None = None,
) -> dict[str, Any]:
    """One load → free-form probe pass; returns the report dict (also written to disk)."""
    if not labeled:
        raise SystemExit("No paired images found in --clean/--defect directories")

    t0 = time.monotonic()
    load_res = backend.load_model(entry, models_dir, startup_timeout=startup_timeout)
    load_seconds = round(time.monotonic() - t0, 2)

    t1 = time.monotonic()
    raw = backend.analyze_images(labeled, SYSTEM_PROMPT, question, max_tokens=max_tokens, temperature=0.1)
    inference_seconds = round(time.monotonic() - t1, 2)

    try:
        parsed: Any = json.loads(raw.strip())
    except Exception:
        parsed = None

    report: dict[str, Any] = {
        "model_id": entry.model_id,
        "backend_mode": "attach" if getattr(backend, "_endpoint_url", "") else "spawn",
        "load_result": load_res,
        "load_seconds": load_seconds,
        "inference_seconds": inference_seconds,
        "question": question,
        "images": [lbl for lbl, _ in labeled],
        "parsed": parsed,
        "raw_text": raw,
    }
    if report_out:
        report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Model loaded in {load_seconds}s; probe {inference_seconds}s")
    print("--- response ---")
    print(raw.strip()[:1500])
    if report_out:
        print(f"Report written to {report_out}")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 3E sensitivity probe over paired image sets.")
    parser.add_argument("--clean", required=True, type=Path, help="Directory of Set A (clean) renders")
    parser.add_argument("--defect", required=True, type=Path, help="Directory of Set B (defect) renders")
    parser.add_argument("--question", default=DEFAULT_QUESTION)
    parser.add_argument("--model-id", default="")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--startup-timeout", type=float, default=120.0)
    parser.add_argument("--report-out", type=Path, default=Path("/tmp/opencode/phase3e_probe_report.json"))
    parser.add_argument("--force-spawn", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    settings = AppSettings.load()
    models_dir = settings.resolve_models_dir()
    model_id = args.model_id or settings.default_vision_model
    entry = get_model_entry(model_id, models_dir=models_dir)
    if entry is None:
        raise SystemExit(f"Unknown vision model id '{model_id}' in the catalog.")
    if not entry.installed:
        raise SystemExit(f"'{model_id}' is not installed under {models_dir}.")

    backend = LlamaCppVisionBackend(
        server_executable=settings.resolve_llama_server_path(),
        endpoint_url="" if args.force_spawn else settings.llama_server_url,
        api_key=os.environ.get("FORGE3D_VISION_API_KEY", ""),
    )
    try:
        labeled = collect_pairs(args.clean, args.defect)
        run_probe(
            backend, entry, models_dir, labeled, args.question,
            max_tokens=args.max_tokens, startup_timeout=args.startup_timeout, report_out=args.report_out,
        )
    finally:
        backend.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())