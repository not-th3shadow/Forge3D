#!/usr/bin/env python3
"""Phase 3E live VLM benchmark driver — headless Qwen3-VL inspection without the GUI.

Loads a GGUF vision model through LlamaCppVisionBackend (spawn or attach mode, per Settings)
and runs one full inspection pass over a directory of reference views: structured findings
JSON out, timing stats in a report file.

Examples:
    .venv/bin/python scripts/phase3e_live_vision_test.py \
        --images ~/Projects/Forge3D/Drake_Test/references/prepared_gen/job_914f87d4db38

    # attach to an externally managed server (Settings llama_server_url):
    FORGE3D_VISION_API_KEY=... .venv/bin/python scripts/phase3e_live_vision_test.py --images DIR

Environment:
    FORGE3D_VISION_API_KEY   API key for an attached external server (--api-key), if required.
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
_SRC = _REPO_ROOT / "src"

try:  # editable install or pytest pythonpath
    import forge3d  # noqa: F401
except ImportError:  # plain checkout — fall back to the src layout
    sys.path.insert(0, str(_SRC))

from forge3d.config.settings import AppSettings
from forge3d.core.models import AssetCategory
from forge3d.models.catalog import LocalModelEntry, get_model_entry
from forge3d.vision.backends.llamacpp_backend import LlamaCppVisionBackend
from forge3d.vision.inspector import VisionInspectionResponse, parse_vision_json_response
from forge3d.vision.prompts import SYSTEM_PROMPT, build_inspection_user_prompt

_VIEW_KEYS = ("front", "back", "left", "right", "three_quarter", "detail")
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


def collect_labeled_images(images_dir: Path) -> list[tuple[str, Path]]:
    """Deterministic (sorted) labeled-image list; view keys detected from filenames."""
    labeled: list[tuple[str, Path]] = []
    for p in sorted(images_dir.iterdir()):
        if p.suffix.lower() not in _IMAGE_SUFFIXES:
            continue
        stem = p.stem.lower()
        view = next((v for v in _VIEW_KEYS if v in stem), "")
        tail = view.upper() if view else p.stem
        # The inspection prompt compares clay renders against source references — label each kind.
        kind = "Clay render" if "render" in stem else "Reference image"
        labeled.append((f"{kind} - {tail}", p))
    return labeled


def run_pipeline(
    backend: LlamaCppVisionBackend,
    entry: LocalModelEntry,
    models_dir: Path,
    images_dir: Path,
    *,
    category: AssetCategory = AssetCategory.CHARACTER,
    max_tokens: int = 2048,
    startup_timeout: float = 120.0,
    report_out: Path | None = None,
) -> dict[str, Any]:
    """One full load → inspect → parse pass; returns the report dict (also written to disk)."""
    labeled = collect_labeled_images(images_dir)
    if not labeled:
        raise SystemExit(f"No reference images (*.png/jpg/jpeg/webp) in {images_dir}")

    image_labels = [lbl for lbl, _ in labeled]
    views = [v for v in _VIEW_KEYS if any(v in lbl.lower() for lbl in image_labels)]
    user_prompt = build_inspection_user_prompt(category, image_labels, views or ["reference"])

    t_load0 = time.monotonic()
    load_res = backend.load_model(entry, models_dir, startup_timeout=startup_timeout)
    load_seconds = round(time.monotonic() - t_load0, 2)

    schema = VisionInspectionResponse.model_json_schema()
    t_inf0 = time.monotonic()
    raw = backend.analyze_images(
        labeled,
        SYSTEM_PROMPT,
        user_prompt,
        json_schema=schema,
        max_tokens=max_tokens,
        temperature=0.1,
    )
    inference_seconds = round(time.monotonic() - t_inf0, 2)

    parsed = parse_vision_json_response(raw)
    report: dict[str, Any] = {
        "model_id": entry.model_id,
        "display_name": entry.display_name,
        "backend_mode": "attach" if getattr(backend, "_endpoint_url", "") else "spawn",
        "load_result": load_res,
        "load_seconds": load_seconds,
        "inference_seconds": inference_seconds,
        "images": [str(p) for _, p in labeled],
        "category": category.value,
        "response": parsed.model_dump(),
        "raw_text": raw,
    }
    out = report_out or (images_dir.parent / "phase3e_report.json")
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    findings = parsed.findings
    print(f"Model loaded in {load_seconds}s; inference {inference_seconds}s")
    print(f"Findings: {len(findings)} | Summary: {parsed.summary[:160]}")
    for f in findings[:10]:
        d = f.model_dump() if hasattr(f, "model_dump") else dict(f)  # type: ignore[union-attr]
        print(f"  - [{d.get('severity', '?')}] {d.get('category', '?')}: {d.get('region_label', '?')}")
    print(f"Report written to {out}")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Phase 3E live VLM benchmark: load a GGUF vision model and run one inspection pass."
    )
    parser.add_argument("--images", required=True, type=Path, help="Directory of reference view images")
    parser.add_argument("--model-id", default="", help="Catalog model id (default: settings.default_vision_model)")
    parser.add_argument(
        "--category",
        choices=[c.value for c in AssetCategory],
        default=AssetCategory.CHARACTER.value,
        help="Asset inspection profile (default: character)",
    )
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--startup-timeout", type=float, default=120.0)
    parser.add_argument("--report-out", type=Path, default=None, help="Report JSON path (default: <images>/../phase3e_report.json)")
    parser.add_argument("--force-spawn", action="store_true", help="Spawn a local server even if llama_server_url is set")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    settings = AppSettings.load()
    models_dir = settings.resolve_models_dir()
    model_id = args.model_id or settings.default_vision_model
    entry = get_model_entry(model_id, models_dir=models_dir)
    if entry is None:
        raise SystemExit(f"Unknown vision model id '{model_id}' in the catalog.")
    if not entry.installed:
        raise SystemExit(f"'{model_id}' is not installed under {models_dir} — install it via Model Manager first.")

    backend = LlamaCppVisionBackend(
        server_executable=settings.resolve_llama_server_path(),
        endpoint_url="" if args.force_spawn else settings.llama_server_url,
        api_key=os.environ.get("FORGE3D_VISION_API_KEY", ""),
    )
    try:
        run_pipeline(
            backend,
            entry,
            models_dir,
            args.images,
            category=AssetCategory(args.category),
            max_tokens=args.max_tokens,
            startup_timeout=args.startup_timeout,
            report_out=args.report_out,
        )
    finally:
        backend.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())