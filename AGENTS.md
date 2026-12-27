# AGENTS.md — Forge3D Contributor & Coding Agent Guide

This file documents the invariants, architecture, commands, and workflows that AI coding agents and contributors must follow when working in **Forge3D**.

---

## 1. Project Overview & Current Milestone Gate

**Forge3D** is a local, offline-first, AI-assisted 3D asset creation studio for **Windows 11**, built with **PySide6**, an **OpenGL 3.3 Core** viewport, an authenticated **Blender 5.2 LTS** IPC bridge, isolated local **Hunyuan3D-2mv** image-to-3D generation, and Phase 3 geometry/silhouette inspection & local VLM infrastructure.

- **Current State**: Phase 1 / 1.1 (foundation & Blender bridge), Phase 2 / 2.1 (local AI generation, async desktop & recovery), Phase 3A–3E (hybrid deterministic+CV+advisory VLM inspection), and **Phase 4 Milestones 4A, 4A.1, 4B, 4C, 4C.1 & 4D** (transactional deterministic-first refinement engine, guarded Blender 5.2 repair/deformation/relaxation ops, GLB export fidelity & manifold-safe degenerate collapse, render-vs-geometric topology separation, geodesic vertex-group masks, DT-gradient multi-view silhouette & tube-slice correction, strict 8-gate + independent per-defect & surface-quality completion criteria, canonical `Red=Missing, Blue=Excess` discrepancy semantics & inverse-registered proposal cards, paired contour-shift detection preventing blind trimming, bounded multi-step iterative refinement with `StageProfiler` & `ManagedRenderWorker` boundary recycling, interactive `Refine Studio` UI with 4 approval modes, non-destructive `dry_run_no_commit` previews, persistent branching SQLite `refinement_timeline`/`refinement_rejections`, OpenGL 3.3 Core `normals`/`curvature`/draggable `wipe` comparison & 3D overlays, live Blender `Forge3D_Refined` sync with manual-edit conflict detection & disconnect recovery, and frozen-camera standalone embedded HTML proofs) are **complete and verified**.
- **Active Gate**: **Phase 4 Complete (4A–4D)** — Phase 4.5 (Regional Reconstruction), Phase 5 (Texturing), and subsequent phases are **pending explicit user approval**.
- **Scope Rule**: Do **not** download additional models/runtimes or begin Phase 4.5, Phase 5, texturing, or rigging unless the user explicitly asks.

---

## 2. Three-Environment Isolation (Strict Rule)

Never mix dependencies across environments:

| Environment | Location | Python | Purpose & Hard Rule |
| --- | --- | --- | --- |
| **Desktop Orchestrator** | `.venv` | **3.13** *(do NOT use 3.15)* | PySide6 UI, PyOpenGL, OpenCV/Pillow, Trimesh, NumPy, Pydantic v2, SQLite, psutil, pytest. Keep free of PyTorch/CUDA. |
| **AI Generation Worker** | `.venv-ai` | **3.13** | Isolated PyTorch `2.14.1+cu126` + `hy3dgen v2.0.2` (`--no-deps`). Runs `src/forge3d/generation/worker_server.py`. |
| **Vision Worker** *(optional)* | `.venv-vision` | **3.13** | Optional isolated Transformers Qwen3-VL worker (`src/forge3d/vision/vision_worker_server.py`). |
| **Blender Runtime** | Blender 5.2.3 LTS | Bundled 3.13 | Runs `blender_addon/forge3d_bridge/`. **MUST import only Python stdlib, `bpy`, `bmesh`, and `mathutils`** — zero third-party pip packages. |

Binary wheels for Qt, OpenCV, and PyTorch lag behind bleeding-edge CPython; always target Python 3.13 (or 3.11–3.13 as checked in `scripts/setup_venv.ps1`).

---

## 3. Hard Architectural Invariants & Pitfalls

### Security & Offline Boundary
- All IPC (`forge3d_bridge`, `worker_server.py`, `vision_worker_server.py`, `llama-server.exe`) **must bind strictly to `127.0.0.1`** on an OS-assigned ephemeral port (`port=0`).
- Authenticate requests with a per-session 256-bit random token (`secrets.token_hex(32)` via `FORGE3D_IPC_TOKEN` or `--api-key`), verified in constant time with `hmac.compare_digest`.
- Never expose `eval`, `exec`, or arbitrary shell execution over IPC or to AI/VLM outputs. Every tool call must dispatch through the allowlisted `ToolRegistry` (`src/forge3d/tools/registry.py`) with Pydantic v2 validation.
- AI and vision workers must keep strict offline guards enabled: `FORGE3D_STRICT_OFFLINE=1` (loopback-only socket guard blocking outbound non-local traffic), `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and `HF_DATASETS_OFFLINE=1`.
- Never automatically download model weights or external runtimes. Always display exact files, sizes, destination, disk space, and license terms and require explicit user confirmation first.

### Main-Thread UI Responsiveness
- **Never** run mesh loading, Blender IPC calls, checkpoint save/restore, exports, AI model load/unload, mesh cleanup copies, or SHA-256 verification synchronously on the Qt main thread.
- Use `GLViewportWidget.load_model_async()` / `load_compare_model_async()` for viewport meshes and `BackgroundTaskWorker` (`src/forge3d/ui/async_tasks.py`) for background work.
- **Avoid SciPy-missing Trimesh traps**: Without `scipy`, Trimesh's lazy `vertex_normals`, edge, and connected-component helpers fall back to `O(V × F)` pure Python and will freeze the app on dense AI meshes (250k–1M+ tris). Keep mesh loading and topology analysis `O(F)` / `O(F log F)` using pure NumPy (`src/forge3d/viewport/mesh_loader.py`, `src/forge3d/inspection/geometry.py`).
- `GuiResponsivenessWatchdog` (`src/forge3d/diagnostics/watchdog.py`) polls at `100ms` and writes full thread stack traces to `%APPDATA%\Forge3D\logs\gui_freeze_dumps.log` on stalls `>= 2.0s`.

### OpenGL 3.3 Core Profile
- Do **not** use legacy fixed-function / immediate-mode calls (`glBegin`, `glEnd`, etc.) — enforced by `tests/test_gl_desktop_validation.py`.
- Do **not** pass `glLineWidth > 1.0` (raises `GLError 1281` in OpenGL 3.3 Core Profile).
- Upload VAOs/VBOs strictly inside `paintGL()` on the Qt GUI thread after background mesh parsing completes.

### Canonical Coordinate & Anatomical Convention
- `front`: `-Y` (subject faces camera)
- `back`: `+Y`
- `left`: `+X` (**subject's anatomical left**, not viewer's left)
- `right`: `-X` (**subject's anatomical right**, not viewer's right)
- Never horizontally mirror multiview references during preprocessing. Keep `OrbitCamera` presets (`src/forge3d/viewport/camera.py`) aligned with this convention.

### Blender 5.2 Compatibility & Process Hygiene
- Check `getattr(mat, "node_tree", None)` instead of unconditionally setting `mat.use_nodes = True` (deprecated in Blender 5.2).
- Use Principled BSDF 4+/5+ socket names (`'Transmission Weight'`, `'Coat Weight'`, `'Specular IOR Level'`, `'Emission Color'`).
- Use `bpy.ops.wm.obj_import`, `bpy.ops.wm.obj_export`, and `bpy.ops.export_scene.gltf`.
- Emergency Stop must terminate **only** Forge3D-spawned PIDs via `psutil` — never touch unrelated user Blender sessions.
- Preserve `FORGE3D_CLEAN_STARTUP=1` (removes only the untouched factory-startup `Cube` with `8v/6f`, keeping all user-created objects) and the `FORGE3D_PARENT_PID` watchdog in worker servers so orphaned GPU processes cannot leak VRAM after forced exits.
- In `blender_addon/forge3d_bridge/server.py`, keep idle `socket.timeout` ignored so long-running AI generations do not drop the bridge socket.

### Data Integrity & Non-Destructive Workflow
- Persist config/metadata atomically with `atomic_write_text()` (temp file → `flush()` + `fsync()` → `os.replace()` + `.bak` backup).
- Per-project history uses SQLite (`project.db`) in **WAL** mode.
- Exports must never silently overwrite existing user files (use versioned filenames on collision).
- Preserve raw AI-generated meshes untouched in `meshes/generated_raw/`; run cleanup only on working copies, and import into Blender non-destructively inside the `Forge3D_Generated` collection.

### GPU VRAM Coordination
- Coordinate residency across `generation`, `vision`, `blender_render`, `viewport`, and future `texture` slots via `GpuResourceManager` (`src/forge3d/hardware/gpu_manager.py`).
- Respect `gpu_vram_reserve_mb` and user-pinned models.
- Never silently switch to a different model after a CUDA OOM error.

---

## 4. Repository Layout

```text
Forge3D/
  blender_addon/forge3d_bridge/   # Zero-dep Blender 5.2 add-on (IPC, geometry, inspection render, demo assets)
  scripts/                        # Venv setup (.ps1), benchmark, audit & desktop validation scripts
  src/forge3d/
    config/                       # AppSettings (atomic Pydantic v2) & structured logging
    core/                         # Domain models & SQLite WAL database
    diagnostics/                  # Stage timers, StageProfiler & GuiResponsivenessWatchdog
    hardware/                     # Hardware detection, live VRAM monitor & GpuResourceManager
    project/                      # Atomic ProjectManager, recovery & safe non-overwriting exporter
    models/                       # Model catalog, resumable HTTP Range downloader & ModelManagerService
    generation/                   # Preprocessing, O(F) validator, worker_server, job runner & backends/
    inspection/                   # Standardized render wrapper, O(F) geometry, silhouette comparison,
                                  #   depth-aware regions, reports, scoring, HTML/JSON export, agent_interface
    refinement/                   # Phase 4A–4D sandbox, clustering, authority gate, cutter, evaluator, completion,
                                  #   iterative, silhouette_solver, candidates, residuals, RepairTransaction, RefinementEngine,
                                  #   worker_pool, blender_sync, session, session_worker, visual_report/_4b/_4c & eval-only fixtures/_4b/_4c/_4c1
    vision/                       # Prompts, structured inspector, vision_worker_server & backends/
    references/                   # 9 canonical slots & OpenCV non-destructive processor
    tools/                        # Allowlisted Pydantic-validated ToolRegistry
    blender/                      # Detector, IPC protocol/client, PID process manager & bridge
    viewport/                     # O(F) NumPy MeshLoader, OrbitCamera & OpenGL 3.3 Core GLViewportWidget (incl. normals/curvature/wipe/3D overlays)
    ui/                           # Theme, icons, async_tasks, MainWindow, pages/ & widgets/ (incl. RefineWorkspacePanel, Approval/Sync dialogs, Timeline)
  tests/                          # Unit, Blender integration, UI smoke & real-GPU GL validation suites
  launch_forge3d.ps1              # PowerShell launcher
  launch_forge3d.bat              # Double-click Windows launcher
```

---

## 5. Common Commands (Windows PowerShell)

```powershell
# 1. Environment setup (run only what is needed)
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_venv.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_ai_venv.ps1       # optional local AI gen
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_vision_venv.ps1   # optional Transformers VLM

# 2. Launch app / diagnostics
.\launch_forge3d.ps1
.\.venv\Scripts\python.exe -m forge3d --diagnostics

# 3. Tests
.\.venv\Scripts\python.exe -m pytest -v                                # full suite
.\.venv\Scripts\python.exe -m pytest -v -m "not blender and not ui"    # fast unit tests
.\.venv\Scripts\python.exe -m pytest -v -m blender                     # real Blender 5.2 integration

# UI smoke tests (offscreen)
$env:QT_QPA_PLATFORM = "offscreen"
.\.venv\Scripts\python.exe -m pytest -v -m ui

# Real-GPU OpenGL 3.3 Core desktop validation (visible window)
Remove-Item Env:QT_QPA_PLATFORM -ErrorAction SilentlyContinue
.\.venv\Scripts\python.exe -m pytest -v tests/test_gl_desktop_validation.py
```

### Permanent 4-Tier Testing Efficiency Workflow

Use the narrowest tier matching your change. Never repeatedly run the full geometry suite during routine UI development, and never weaken final acceptance or safety gates:

| Tier | Target Time | Scope | Representative Commands |
| --- | --- | --- | --- |
| **Tier 1 — Rapid checks** | `< 30 s` | Unit checks, schema/authority guards, offscreen UI smoke tests | `pytest -v tests/test_phase4d_unit.py` |
| **Tier 2 — Targeted validation** | `1–5 min` | Selected fixtures (`--only`) and affected Blender integration paths | `pytest -v tests/test_phase4d_blender_integration.py` · `run_phase4c1_validation.py --stage dev --only <name>` |
| **Tier 3 — Feature validation** | `5–15 min` | Representative cases, safety scenarios, real-GPU visual acceptance | `python scripts/run_phase4d_validation.py` |
| **Tier 4 — Comprehensive** | Full run / overnight | Reserved for milestone closure, shared architecture changes, release readiness | Full `pytest -v` + `tests/test_gl_desktop_validation.py` + `run_phase4c1_validation.py --stage all` |

### Locating `git` on Windows
If `git` is not on `PATH` and GitHub Desktop is installed:
```powershell
$git = Get-ChildItem "$env:LOCALAPPDATA\GitHubDesktop\app-*\resources\app\git\cmd\git.exe" |
  Sort-Object FullName -Descending | Select-Object -First 1 -ExpandProperty FullName
```

---

## 6. Extension Checklists

### Adding a New Blender Tool
1. Define a Pydantic parameter model and register a `ToolDefinition` in `src/forge3d/tools/registry.py`.
2. Implement the pure `bpy`/`bmesh` handler in `blender_addon/forge3d_bridge/geometry_ops.py` (or a dedicated module under `blender_addon/forge3d_bridge/`).
3. Register the handler key in `TOOL_HANDLERS` inside `blender_addon/forge3d_bridge/tool_executor.py`.
4. Add schema validation tests in `tests/test_tool_registry.py` and an integration check in `tests/test_blender_integration.py`.

### Adding a Generation or Vision Backend
- **Generation**: Subclass the adapter base in `src/forge3d/generation/backends/base.py`, wire into the worker/job runner, and register full verified metadata (sizes, SHA-256, license) in `src/forge3d/models/catalog.py`. Keep inference in an isolated subprocess with strict offline guards and `GpuResourceManager` coordination.
- **Vision**: Subclass `VisionBackendAdapter` in `src/forge3d/vision/backends/base.py`, enforce strict loopback IPC and offline guards, validate JSON responses with Pydantic bounded retries, and keep outputs strictly advisory (no arbitrary Blender execution).

---

## 7. Coding Standards & Git Hygiene

- Add type annotations on all public functions, methods, and Pydantic models.
- Use `logging.getLogger(__name__)` for structured logging (routed to rotating file, JSONL diagnostics, and UI console).
- Avoid hardcoded user paths in production code; read configurable directories from `AppSettings` (`%APPDATA%\Forge3D\settings.json`).
- Keep modules focused and concise.
- **Never commit**: `.venv/`, `.venv-ai/`, `.venv-vision/`, `llama_cpp_bin/`, model weights (`.safetensors`, `.gguf`, `.pt`, `.pth`, `.ckpt`, `.onnx`), 3D binary artifacts (`.blend`, `.glb`, `.gltf`, `.obj`, `.fbx`, `.stl`), logs (`*.log`, `*.jsonl`), `settings.json`, backups/temp files, or personal paths/credentials.
