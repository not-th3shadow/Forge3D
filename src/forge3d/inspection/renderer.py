"""Host-side orchestration and content-addressed caching for standardized Blender inspection renders."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from forge3d.config.settings import atomic_write_text

logger = logging.getLogger(__name__)

STANDARD_VIEWS: tuple[str, ...] = (
    "front",
    "back",
    "left",
    "right",
    "front_left_3q",
    "front_right_3q",
    "rear_left_3q",
    "rear_right_3q",
    "top",
    "bottom",
)

CORE_ORTHO_VIEWS: tuple[str, ...] = ("front", "back", "left", "right")

SUPPORTED_PASSES: tuple[str, ...] = (
    "clay",
    "silhouette",
    "depth",
    "normal",
    "ao",
    "wireframe",
    "original_material",
)


@dataclass
class InspectionRenderConfig:
    """Configuration defining a repeatable inspection render suite."""

    views: list[str] = field(default_factory=lambda: list(STANDARD_VIEWS))
    passes: list[str] = field(default_factory=lambda: ["clay", "silhouette", "depth", "normal"])
    resolution: int = 512
    camera_type: str = "ORTHO"
    transparent_bg: bool = True
    fixed_normalization: dict[str, Any] | None = None

    def normalized_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "pipeline_version": 3,
            "views": list(self.views),
            "passes": list(self.passes),
            "resolution": int(self.resolution),
            "camera_type": self.camera_type,
            "transparent_bg": bool(self.transparent_bg),
        }
        if self.fixed_normalization is not None:
            d["fixed_normalization"] = self.fixed_normalization
        return d


@dataclass
class InspectionRenderResult:
    """Result manifest returned by an inspection render or cache hit."""

    cache_key: str
    output_dir: Path
    cameras_json_path: Path
    resolution: int
    views: list[str]
    passes: list[str]
    files: dict[str, dict[str, str]]
    cameras: dict[str, Any]
    normalization: dict[str, Any]
    cache_hit: bool = False
    duration_seconds: float = 0.0

    def get_pass(self, view: str, pass_name: str) -> Path | None:
        p = self.files.get(view, {}).get(pass_name)
        if not p:
            return None
        path = Path(p)
        return path if path.exists() else None


def _hash_file_fast(path: Path) -> str:
    """SHA-256 content hash for reliable render cache invalidation."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_render_cache_key(mesh_path: Path, config: InspectionRenderConfig, extra_tag: str = "") -> str:
    mesh_hash = _hash_file_fast(mesh_path)
    payload = {
        "mesh_sha256": mesh_hash,
        "config": config.normalized_dict(),
        "extra": extra_tag,
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return digest[:20]


def _load_result_from_dir(cache_key: str, out_dir: Path, cache_hit: bool, duration: float) -> InspectionRenderResult:
    cam_path = out_dir / "cameras.json"
    data = json.loads(cam_path.read_text(encoding="utf-8"))
    return InspectionRenderResult(
        cache_key=cache_key,
        output_dir=out_dir,
        cameras_json_path=cam_path,
        resolution=int(data["resolution"]),
        views=list(data["views"]),
        passes=list(data["passes"]),
        files=data["files"],
        cameras=data["cameras"],
        normalization=data["normalization"],
        cache_hit=cache_hit,
        duration_seconds=duration,
    )


def _addon_root() -> Path:
    return Path(__file__).resolve().parents[3] / "blender_addon"


_BLENDER_HEADLESS_RUNNER = r"""
import json
import sys
from pathlib import Path

addon_parent = sys.argv[-2]
cfg_path = Path(sys.argv[-1])
if addon_parent not in sys.path:
    sys.path.insert(0, addon_parent)

import bpy
from forge3d_bridge import inspection_render

cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
mesh_path = Path(cfg["mesh_path"]).resolve()

bpy.ops.wm.read_factory_settings(use_empty=True)
ext = mesh_path.suffix.lower()
if ext in (".glb", ".gltf"):
    bpy.ops.import_scene.gltf(filepath=str(mesh_path))
elif ext == ".obj":
    bpy.ops.wm.obj_import(filepath=str(mesh_path))
elif ext == ".stl":
    bpy.ops.wm.stl_import(filepath=str(mesh_path))
elif ext == ".blend":
    bpy.ops.wm.open_mainfile(filepath=str(mesh_path))
else:
    raise ValueError(f"Unsupported mesh format for inspection render: {ext}")

mode = cfg.get("mode", "suite")
if mode == "closeup":
    res = inspection_render.render_region_closeup(
        output_dir=cfg["output_dir"],
        bbox_min=cfg["bbox_min"],
        bbox_max=cfg["bbox_max"],
        views=cfg.get("views"),
        passes=cfg.get("passes"),
        resolution=int(cfg.get("resolution", 1024)),
        margin=float(cfg.get("margin", 1.35)),
        camera_type=str(cfg.get("camera_type", "ORTHO")),
        transparent_bg=bool(cfg.get("transparent_bg", True)),
    )
else:
    res = inspection_render.render_inspection_suite(
        output_dir=cfg["output_dir"],
        views=cfg.get("views"),
        passes=cfg.get("passes"),
        resolution=int(cfg.get("resolution", 512)),
        camera_type=str(cfg.get("camera_type", "ORTHO")),
        transparent_bg=bool(cfg.get("transparent_bg", True)),
        fixed_normalization=cfg.get("fixed_normalization"),
    )
print("FORGE3D_RENDER_OK:" + str(Path(cfg["output_dir"]) / "cameras.json"), flush=True)
"""


def _run_blender_render_subprocess(
    blender_executable: str,
    cfg: dict[str, Any],
    cancel_event: threading.Event | None = None,
    timeout: float = 300.0,
) -> None:
    exe = Path(blender_executable)
    if not exe.exists():
        raise FileNotFoundError(f"Blender executable not found: {exe}")

    with tempfile.TemporaryDirectory(prefix="forge3d_inspect_render_") as td:
        tmp = Path(td)
        script_path = tmp / "run_render.py"
        cfg_path = tmp / "render_cfg.json"
        script_path.write_text(_BLENDER_HEADLESS_RUNNER, encoding="utf-8")
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        proc = subprocess.Popen(
            [
                str(exe),
                "--background",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "--python",
                str(script_path),
                "--",
                str(_addon_root()),
                str(cfg_path),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creation_flags,
        )
        t0 = time.monotonic()
        stdout_buf: list[str] = []
        assert proc.stdout is not None

        def _drain() -> None:
            for line in proc.stdout:  # type: ignore[union-attr]
                stdout_buf.append(line)

        reader = threading.Thread(target=_drain, daemon=True)
        reader.start()

        try:
            while proc.poll() is None:
                if cancel_event is not None and cancel_event.is_set():
                    proc.terminate()
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    raise InterruptedError("Inspection rendering cancelled by user.")
                if (time.monotonic() - t0) > timeout:
                    proc.kill()
                    raise TimeoutError(f"Inspection rendering timed out after {timeout:.0f}s.")
                time.sleep(0.1)
        finally:
            reader.join(timeout=2.0)

        if proc.returncode != 0:
            tail = "".join(stdout_buf)[-2400:]
            raise RuntimeError(f"Blender inspection render failed (exit {proc.returncode}):\n{tail}")


def _cache_complete(out_dir: Path, views: list[str], passes: list[str]) -> bool:
    cam_path = out_dir / "cameras.json"
    if not cam_path.exists():
        return False
    try:
        data = json.loads(cam_path.read_text(encoding="utf-8"))
        if int(data.get("pipeline_version", 1)) != 3:
            return False
        files = data.get("files") or {}
        for v in views:
            vf = files.get(v) or {}
            for p in passes:
                fp = vf.get(p)
                if not fp or not Path(fp).exists():
                    return False
        return True
    except Exception:
        return False


def render_inspection_for_mesh(
    mesh_path: str | Path,
    blender_executable: str,
    cache_root: str | Path,
    config: InspectionRenderConfig | None = None,
    force_rerender: bool = False,
    cancel_event: threading.Event | None = None,
    status_cb: Callable[[str], None] | None = None,
    render_bridge: Any | None = None,
) -> InspectionRenderResult:
    """Render (or load cached) standardized multi-angle inspection passes in an isolated Blender session.

    When ``render_bridge`` (a dedicated headless ``BlenderBridge``) is supplied and connected,
    renders execute over the persistent loopback session (saving Blender startup overhead on
    every candidate) with automatic fallback to an isolated subprocess on any error.
    """
    target = Path(mesh_path).resolve()
    if not target.exists():
        raise FileNotFoundError(f"Mesh file not found: {target}")
    cfg = config or InspectionRenderConfig()
    cache_key = compute_render_cache_key(target, cfg)
    out_dir = Path(cache_root).resolve() / cache_key

    if not force_rerender and _cache_complete(out_dir, cfg.views, cfg.passes):
        logger.info("Inspection render cache hit: %s (%s)", target.name, cache_key)
        if status_cb:
            status_cb(f"Loaded cached inspection renders ({len(cfg.views)} views, {cfg.resolution}px).")
        return _load_result_from_dir(cache_key, out_dir, cache_hit=True, duration=0.0)

    if status_cb:
        status_cb(
            f"Rendering {len(cfg.views)} standardized view(s) × {len(cfg.passes)} pass(es) "
            f"at {cfg.resolution}px in isolated Blender…"
        )
    t0 = time.monotonic()
    used_bridge = False
    managed_pool = render_bridge if hasattr(render_bridge, "acquire_bridge") and hasattr(render_bridge, "record_job_completed") else None
    if render_bridge is not None and (managed_pool is not None or getattr(render_bridge, "is_connected", False)):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Inspection rendering cancelled by user.")
        active_bridge = None
        try:
            active_bridge = managed_pool.acquire_bridge(blender_executable) if managed_pool is not None else render_bridge
            out_dir.mkdir(parents=True, exist_ok=True)
            active_bridge.execute_tool("reset_scene", {}, timeout=30.0)
            active_bridge.execute_tool(
                "import_model",
                {"path": str(target), "merge_vertices": True, "import_shading": "NORMALS"},
                timeout=60.0,
            )
            suite_params: dict[str, Any] = {
                "output_dir": str(out_dir),
                "views": list(cfg.views),
                "passes": list(cfg.passes),
                "resolution": int(cfg.resolution),
                "camera_type": cfg.camera_type,
                "transparent_bg": bool(cfg.transparent_bg),
            }
            if cfg.fixed_normalization is not None:
                suite_params["fixed_normalization"] = cfg.fixed_normalization
            active_bridge.execute_tool("render_inspection_suite", suite_params, timeout=180.0)
            if _cache_complete(out_dir, cfg.views, cfg.passes):
                used_bridge = True
            if managed_pool is not None:
                managed_pool.record_job_completed(f"render:{target.name}")
                managed_pool.maybe_recycle_at_boundary()
        except Exception as br_exc:
            if managed_pool is not None:
                try:
                    managed_pool.release_bridge()
                    managed_pool.maybe_recycle_at_boundary(force=True, reason=f"render_error:{type(br_exc).__name__}")
                except Exception:
                    pass
            logger.warning("Persistent render_bridge failed (%s); falling back to isolated subprocess.", br_exc)

    if not used_bridge:
        payload = {
            "mode": "suite",
            "mesh_path": str(target),
            "output_dir": str(out_dir),
            **cfg.normalized_dict(),
        }
        _run_blender_render_subprocess(blender_executable, payload, cancel_event=cancel_event)
    dur = time.monotonic() - t0
    logger.info(
        "Rendered inspection suite for %s (%d views, %s, %dpx, bridge=%s) in %.2fs -> %s",
        target.name,
        len(cfg.views),
        cfg.passes,
        cfg.resolution,
        used_bridge,
        dur,
        out_dir,
    )
    return _load_result_from_dir(cache_key, out_dir, cache_hit=False, duration=round(dur, 3))


def render_region_closeup_for_mesh(
    mesh_path: str | Path,
    blender_executable: str,
    cache_root: str | Path,
    region_id: str,
    bbox_min_blender: list[float],
    bbox_max_blender: list[float],
    views: list[str] | None = None,
    passes: list[str] | None = None,
    resolution: int = 1024,
    margin: float = 1.35,
    camera_type: str = "ORTHO",
    force_rerender: bool = False,
    cancel_event: threading.Event | None = None,
) -> InspectionRenderResult:
    """Render tight high-resolution close-up inspection passes for a localized 3D region."""
    target = Path(mesh_path).resolve()
    if not target.exists():
        raise FileNotFoundError(f"Mesh file not found: {target}")
    req_views = list(views or ("front", "front_left_3q", "front_right_3q"))
    req_passes = list(passes or ("clay", "depth", "normal"))
    cfg = InspectionRenderConfig(
        views=req_views,
        passes=req_passes,
        resolution=resolution,
        camera_type=camera_type,
        transparent_bg=True,
    )
    extra = json.dumps(
        {
            "region_id": region_id,
            "bbox_min": [round(float(x), 5) for x in bbox_min_blender],
            "bbox_max": [round(float(x), 5) for x in bbox_max_blender],
            "margin": round(float(margin), 3),
        },
        sort_keys=True,
    )
    cache_key = compute_render_cache_key(target, cfg, extra_tag=extra)
    out_dir = Path(cache_root).resolve() / f"region_{region_id}_{cache_key[:10]}"

    if not force_rerender and _cache_complete(out_dir, req_views, req_passes):
        return _load_result_from_dir(cache_key, out_dir, cache_hit=True, duration=0.0)

    t0 = time.monotonic()
    payload = {
        "mode": "closeup",
        "mesh_path": str(target),
        "output_dir": str(out_dir),
        "bbox_min": [float(x) for x in bbox_min_blender],
        "bbox_max": [float(x) for x in bbox_max_blender],
        "margin": float(margin),
        **cfg.normalized_dict(),
    }
    _run_blender_render_subprocess(blender_executable, payload, cancel_event=cancel_event)
    dur = time.monotonic() - t0
    return _load_result_from_dir(cache_key, out_dir, cache_hit=False, duration=round(dur, 3))


def render_studio_preview(
    mesh_path: str | Path,
    blender_executable: str,
    cache_root: str | Path,
    resolution: int = 1024,
    pass_name: str = "clay",
    views: list[str] | None = None,
    cancel_event: threading.Event | None = None,
) -> InspectionRenderResult:
    """Render an on-demand high-quality Blender EEVEE studio preview without modifying user assets."""
    req_views = list(views or ("front_left_3q", "front", "back", "left", "right"))
    passes = [pass_name] if pass_name in ("clay", "original_material") else ["clay"]
    cfg = InspectionRenderConfig(
        views=req_views,
        passes=passes,
        resolution=resolution,
        camera_type="ORTHO",
        transparent_bg=False,
    )
    return render_inspection_for_mesh(
        mesh_path=mesh_path,
        blender_executable=blender_executable,
        cache_root=cache_root,
        config=cfg,
        cancel_event=cancel_event,
    )
