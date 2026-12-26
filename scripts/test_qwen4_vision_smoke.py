"""Step 3: Live synthetic single-image & two-image vision validation for Qwen4-35B-A3B local reuse.

Tests strictly local loopback inference via Forge3D's LlamaCppVisionBackend (16K context,
reasoning off, temperature 0.1, presence_penalty 0.0) without modifying any user configs.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import psutil
from PIL import Image, ImageDraw

from forge3d.config.settings import AppSettings
from forge3d.hardware.gpu_manager import GpuResourceManager
from forge3d.models.catalog import get_model_entry
from forge3d.vision.backends.llamacpp_backend import LlamaCppVisionBackend

OUT_DIR = Path(r"C:\Users\Dylan\.gemini\antigravity\brain\aef7a2ff-d318-4e6a-b6fe-bfb2813b5fb9\scratch\qwen4_smoke")


def _make_synthetic_images(out_dir: Path) -> tuple[Path, Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Single-image test: 3 distinct colored shapes in distinct quadrants
    single_p = out_dir / "single_shapes.png"
    img = Image.new("RGB", (512, 512), (128, 128, 128))
    draw = ImageDraw.Draw(img)
    draw.ellipse((48, 48, 168, 168), fill=(220, 40, 40), outline=(120, 10, 10), width=3)
    draw.rectangle((196, 196, 316, 316), fill=(40, 90, 230), outline=(10, 30, 120), width=3)
    draw.polygon([(400, 336), (468, 464), (332, 464)], fill=(40, 195, 70), outline=(10, 100, 30), width=3)
    img.save(single_p)

    # 2. Two-image blind comparison test: reference has top notch + left circle only
    ref_p = out_dir / "compare_ref.png"
    ref = Image.new("RGB", (512, 512), (235, 235, 235))
    dr = ImageDraw.Draw(ref)
    dr.rectangle((112, 144, 400, 392), fill=(155, 155, 160), outline=(70, 70, 75), width=4)
    # Clear rectangular notch cut out of the top center
    dr.rectangle((216, 140, 296, 200), fill=(235, 235, 235))
    dr.line([(216, 144), (216, 200), (296, 200), (296, 144)], fill=(70, 70, 75), width=4)
    # Dark circular knob ONLY on the left side
    dr.ellipse((140, 240, 204, 304), fill=(65, 65, 70), outline=(30, 30, 35), width=3)
    ref.save(ref_p)

    # Render omits top notch AND duplicates circular knob on the right side
    ren_p = out_dir / "compare_render.png"
    ren = Image.new("RGB", (512, 512), (235, 235, 235))
    dd = ImageDraw.Draw(ren)
    dd.rectangle((112, 144, 400, 392), fill=(155, 155, 160), outline=(70, 70, 75), width=4)
    # Left circle
    dd.ellipse((140, 240, 204, 304), fill=(65, 65, 70), outline=(30, 30, 35), width=3)
    # Duplicate right circle
    dd.ellipse((308, 240, 372, 304), fill=(65, 65, 70), outline=(30, 30, 35), width=3)
    ren.save(ren_p)

    return single_p, ref_p, ren_p


class _PeakMonitor:
    def __init__(self) -> None:
        self._stop = threading.Event()
        self.peak_vram_used_mb = 0.0
        self.min_vram_free_mb = 999999.0
        self.peak_sys_ram_used_mb = 0.0
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def _run(self) -> None:
        while not self._stop.is_set():
            snap = GpuResourceManager._probe_nvidia_smi()
            if snap.available:
                self.peak_vram_used_mb = max(self.peak_vram_used_mb, snap.used_mb)
                self.min_vram_free_mb = min(self.min_vram_free_mb, snap.free_mb)
            vm = psutil.virtual_memory()
            self.peak_sys_ram_used_mb = max(self.peak_sys_ram_used_mb, vm.used / (1024**2))
            self._stop.wait(0.5)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    single_p, ref_p, ren_p = _make_synthetic_images(OUT_DIR)

    settings = AppSettings.load()
    models_dir = Path(settings.models_dir)
    entry = get_model_entry("qwen4-35b-a3b-local-mmproj", models_dir=models_dir)
    assert entry is not None, "qwen4-35b-a3b-local-mmproj catalog entry not found"
    assert entry.installed, f"Model/mmproj not installed: {entry.install_status}"

    gpu_mgr = GpuResourceManager(reserve_mb=float(settings.gpu_vram_reserve_mb))
    base_vram = gpu_mgr.query_vram()
    base_vm = psutil.virtual_memory()
    print(
        f"Baseline VRAM: used={base_vram.used_mb:.0f} MiB, free={base_vram.free_mb:.0f} MiB, total={base_vram.total_mb:.0f} MiB",
        flush=True,
    )
    print(
        f"Baseline System RAM: used={base_vm.used / (1024**2):.0f} MiB, avail={base_vm.available / (1024**2):.0f} MiB, total={base_vm.total / (1024**2):.0f} MiB",
        flush=True,
    )

    ok_cap, cap_msg, unloaded = gpu_mgr.ensure_capacity_for(
        "vision", required_vram_mb=entry.estimated_vram_gb * 1024.0, prefer_sequential=True
    )
    print(f"GPU Capacity Check: ok={ok_cap} | unloaded={unloaded} | {cap_msg}", flush=True)

    backend = LlamaCppVisionBackend(server_executable=settings.llama_server_path, context_size=16384)
    mon = _PeakMonitor()
    results: dict[str, Any] = {
        "baseline_vram_mb": {
            "used": base_vram.used_mb,
            "free": base_vram.free_mb,
            "total": base_vram.total_mb,
        },
        "baseline_ram_used_mb": round(base_vm.used / (1024**2), 1),
        "capacity_check": {"ok": ok_cap, "message": cap_msg, "unloaded": unloaded},
    }

    try:
        mon.start()
        print("Launching dedicated Forge3D llama-server for Qwen4-35B-A3B...", flush=True)
        load_info = backend.load_model(entry, models_dir, context_size=16384, startup_timeout=180.0)
        results["load_info"] = load_info
        print("Loaded:", json.dumps(load_info, indent=2), flush=True)

        # --- Test 1: Single-image shape/color/position JSON ---
        schema_1 = {
            "type": "object",
            "properties": {
                "shape_count": {"type": "integer"},
                "background_color": {"type": "string"},
                "shapes": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "shape": {"type": "string"},
                            "color": {"type": "string"},
                            "position": {"type": "string"},
                        },
                        "required": ["shape", "color", "position"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["shape_count", "background_color", "shapes"],
            "additionalProperties": False,
        }
        t0 = time.monotonic()
        raw_1 = backend.analyze_images(
            [("Test image", single_p)],
            "You are an objective image analyzer. Respond ONLY with valid JSON matching the schema.",
            "List every geometric shape visible in the image, including its color, shape type, and position (e.g., top-left, center, bottom-right), plus total count and background color.",
            json_schema=schema_1,
            max_tokens=512,
            temperature=0.1,
            presence_penalty=0.0,
        )
        t1_s = round(time.monotonic() - t0, 3)
        try:
            parsed_1 = json.loads(raw_1)
            valid_1 = True
        except Exception as exc:
            parsed_1 = None
            valid_1 = False
            print("Test 1 JSON parse error:", exc, flush=True)
        results["test1_single_image"] = {
            "inference_seconds": t1_s,
            "json_valid": valid_1,
            "usage": dict(backend.last_usage),
            "server_rss_mb": backend.process_memory_mb(),
            "parsed": parsed_1,
            "raw": raw_1,
        }
        print(f"\n--- TEST 1 (Single Image, {t1_s}s, valid_json={valid_1}) ---", flush=True)
        print(raw_1, flush=True)
        print("usage:", backend.last_usage, "rss_mb:", backend.process_memory_mb(), flush=True)

        # --- Test 2: Two-image blind comparison ---
        schema_2 = {
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "differences": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string"},
                            "location": {"type": "string"},
                            "description": {"type": "string"},
                        },
                        "required": ["type", "location", "description"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["summary", "differences"],
            "additionalProperties": False,
        }
        t0 = time.monotonic()
        raw_2 = backend.analyze_images(
            [("Image A - Reference", ref_p), ("Image B - Candidate render", ren_p)],
            "You are an objective visual comparison assistant. Respond ONLY with valid JSON matching the schema.",
            "Compare Image A (Reference) and Image B (Candidate render). Report every geometric difference between Image B and Image A without guessing or inventing differences.",
            json_schema=schema_2,
            max_tokens=768,
            temperature=0.1,
            presence_penalty=0.0,
        )
        t2_s = round(time.monotonic() - t0, 3)
        try:
            parsed_2 = json.loads(raw_2)
            valid_2 = True
        except Exception as exc:
            parsed_2 = None
            valid_2 = False
            print("Test 2 JSON parse error:", exc, flush=True)
        results["test2_two_image_compare"] = {
            "inference_seconds": t2_s,
            "json_valid": valid_2,
            "usage": dict(backend.last_usage),
            "server_rss_mb": backend.process_memory_mb(),
            "parsed": parsed_2,
            "raw": raw_2,
        }
        print(f"\n--- TEST 2 (Two-Image Compare, {t2_s}s, valid_json={valid_2}) ---", flush=True)
        print(raw_2, flush=True)
        print("usage:", backend.last_usage, "rss_mb:", backend.process_memory_mb(), flush=True)

        mon.stop()
        results["peak_vram_used_mb"] = round(mon.peak_vram_used_mb, 1)
        results["min_vram_free_mb"] = round(mon.min_vram_free_mb, 1)
        results["peak_sys_ram_used_mb"] = round(mon.peak_sys_ram_used_mb, 1)
        print(
            f"\nPeaks: VRAM used={mon.peak_vram_used_mb:.0f} MiB (min free={mon.min_vram_free_mb:.0f} MiB) | System RAM used={mon.peak_sys_ram_used_mb:.0f} MiB",
            flush=True,
        )
    finally:
        mon.stop()
        backend.shutdown()
        time.sleep(1.5)
        post_vram = gpu_mgr.query_vram()
        results["post_shutdown_vram_mb"] = {
            "used": post_vram.used_mb,
            "free": post_vram.free_mb,
            "total": post_vram.total_mb,
        }
        print(f"Post-shutdown VRAM: used={post_vram.used_mb:.0f} MiB, free={post_vram.free_mb:.0f} MiB", flush=True)
        out_json = OUT_DIR / "smoke_results.json"
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved: {out_json}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
