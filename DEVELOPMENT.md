# Forge3D Development Guide

## 1. Environment Setup

Forge3D uses **Python 3.13** in an isolated virtual environment at `d:\Forge3D\.venv`. Do **not** use Python 3.15 (which may be first on `PATH`) because binary wheels for Qt/OpenCV/PyTorch often lag behind bleeding-edge CPython releases.

```powershell
# Create/populate .venv using Python 3.13
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_venv.ps1

# Force clean rebuild of .venv if needed
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_venv.ps1 -ForceRecreate
```

### Git Note on Windows
If `git` is not on `PATH` and GitHub Desktop is installed, locate it with:
```powershell
Get-ChildItem "$env:LOCALAPPDATA\GitHubDesktop\app-*\resources\app\git\cmd\git.exe" | Sort-Object FullName -Descending | Select-Object -First 1
```

## 2. Project Structure

```text
Forge3D/
  blender_addon/forge3d_bridge/   # Zero-dependency Blender 5.2 add-on
  scripts/                        # Environment setup helpers
  src/forge3d/
    config/                       # Settings persistence & structured logging
    core/                         # Pydantic v2 domain models & SQLite DB
    diagnostics/                  # Stage timers, StageProfiler & GuiResponsivenessWatchdog
    hardware/                     # Environment detection & live VRAM monitor
    project/                      # Atomic project manager, recovery & safe exporter
    models/                       # Model catalog, resumable downloader & ModelManagerService
    generation/                   # Phase 2 preprocessor, validator, worker_server, backends, job_runner
    inspection/                   # Phase 3 renderer, O(F) geometry, CV comparison, hybrid fusion, regions, reports, eval_metrics
    refinement/                   # Phase 4A–4D sandbox, clustering, authority, cutter, residuals, evaluator, completion, iterative, worker_pool, blender_sync, session, session_worker, transaction, engine, visual_report(_4b/_4c), fixtures(_4b/_4c/_4c1)
    vision/                       # Phase 3D/3E prompts, Observe-Then-Compare v5, loopback llama.cpp/external/transformers backends
    references/                   # 9-slot definitions & OpenCV processor
    tools/                        # Extensible Pydantic-validated tool registry
    blender/                      # Detector, IPC client, PID manager, bridge
    viewport/                     # Fast O(F) mesh loader, OrbitCamera, OpenGL 3.3 Core widget (normals/curvature/wipe/3D overlays)
    ui/                           # Theme, icons, async_tasks, widgets (incl. GenerationPanel, InspectionPanel, RefineWorkspacePanel, Timeline, Approval/Sync dialogs), nav pages, MainWindow
  tests/                          # Unit, Blender integration, UI smoke & real-GPU GL tests
  launch_forge3d.ps1              # PowerShell launcher
  launch_forge3d.bat              # Double-click Windows batch launcher
```

See [PHASE4_ARCHITECTURE.md](PHASE4_ARCHITECTURE.md) for the Phase 3 readiness classification, Deterministic-First Authority Model, and staged Phase 4 implementation plan (Milestones 4A–4D complete & verified; Phase 4.5 / Phase 5 pending explicit approval).

## 3. Coding Standards

- **Type annotations** on all public functions, methods, and Pydantic models.
- **Modular files**: keep modules focused and concise (avoid monolithic files).
- **No hardcoded user paths**: read configurable paths from `AppSettings` and detect tools dynamically.
- **Structured logging**: use `logging.getLogger(__name__)`; logs route to rotating text file, JSONL diagnostics file, and UI console emitter.
- **Blender add-on isolation**: code under `blender_addon/forge3d_bridge/` must import **only** Python stdlib, `bpy`, `bmesh`, and `mathutils`.
- **Blender 5.2 compatibility**:
  - Avoid unconditionally setting `mat.use_nodes = True` (emits a deprecation warning in 5.2); check `getattr(mat, "node_tree", None)` first.
  - Use Principled BSDF 4+/5+ socket names (`'Transmission Weight'`, `'Coat Weight'`, `'Specular IOR Level'`, `'Emission Color'`).
  - Use `bpy.ops.wm.obj_import` / `bpy.ops.wm.obj_export` and `bpy.ops.export_scene.gltf`.
- **Never commit** `.venv/`, generated `.glb`/`.blend`/`.obj` files, logs, or model weights.

## 4. Adding a New Blender Tool

1. Define a Pydantic parameter model in `src/forge3d/tools/registry.py` and register a `ToolDefinition` with `implemented_in_phase1=True`.
2. Implement the pure `bpy`/`bmesh` handler inside `blender_addon/forge3d_bridge/geometry_ops.py` (or a dedicated submodule).
3. Add the handler key to `TOOL_HANDLERS` in `blender_addon/forge3d_bridge/tool_executor.py`.
4. Add unit validation tests in `tests/test_tool_registry.py` and an integration assertion in `tests/test_blender_integration.py`.

## 5. Running the App & Tests

```powershell
# Launch desktop app
.\launch_forge3d.ps1

# CLI diagnostics (no GUI)
.\.venv\Scripts\python.exe -m forge3d --diagnostics

# Run all tests
.\.venv\Scripts\python.exe -m pytest -v

# Skip real Blender subprocess tests if running quick unit checks
.\.venv\Scripts\python.exe -m pytest -v -m "not blender"

# Phase 4B unit + Blender integration tests (10 checks)
.\.venv\Scripts\python.exe -m pytest -v tests/test_phase4b_unit.py tests/test_phase4b_blender_integration.py

# Phase 4C unit + Blender integration tests (9 checks)
.\.venv\Scripts\python.exe -m pytest -v tests/test_phase4c_unit.py tests/test_phase4c_blender_integration.py

# Phase 4C.1 unit + Blender integration tests (8 checks)
.\.venv\Scripts\python.exe -m pytest -v tests/test_phase4c1_unit.py tests/test_phase4c1_blender_integration.py

# Phase 4C.1 profiling (baseline vs post-opt with persistent render bridge)
.\.venv\Scripts\python.exe .\scripts\profile_phase4c_bottlenecks.py --tag baseline
.\.venv\Scripts\python.exe .\scripts\profile_phase4c_bottlenecks.py --tag post_opt --use-render-bridge

# Phase 4C.1 Tier 3 validation (targeted --only, dev / realworld / all)
.\.venv\Scripts\python.exe .\scripts\run_phase4c1_validation.py --stage dev --only def_distorted_tail
.\.venv\Scripts\python.exe .\scripts\run_phase4c1_validation.py --stage all

# Phase 4D Tier 1 unit + offscreen UI tests (7 checks)
$env:QT_QPA_PLATFORM = "offscreen"
.\.venv\Scripts\python.exe -m pytest -v tests/test_phase4d_unit.py

# Phase 4D Tier 2 Blender sync & ManagedRenderWorker integration tests (2 checks)
.\.venv\Scripts\python.exe -m pytest -v tests/test_phase4d_blender_integration.py

# Phase 4D Tier 3 real-GPU interactive visual acceptance (13 checks)
Remove-Item Env:QT_QPA_PLATFORM -ErrorAction SilentlyContinue
.\.venv\Scripts\python.exe .\scripts\run_phase4d_validation.py
```

## 6. Permanent 4-Tier Testing Efficiency Workflow

Use existing `--only`, `--stage`, and reusable fixture caches to keep inner-loop checks fast without weakening milestone closure safety gates:

- **Tier 1 — Rapid checks (`< 30 s`)**: Unit checks and focused offscreen UI smoke tests (e.g., `pytest -v tests/test_phase4d_unit.py`). Run after every edit.
- **Tier 2 — Targeted validation (`1–5 min`)**: Selected fixtures and affected Blender integration paths (e.g., `pytest -v tests/test_phase4d_blender_integration.py`, `run_phase4c1_validation.py --stage dev --only <fixture>`).
- **Tier 3 — Feature validation (`5–15 min`)**: Representative end-to-end cases, safety scenarios, and real-GPU visual acceptance (e.g., `scripts/run_phase4d_validation.py`).
- **Tier 4 — Comprehensive validation**: Full `pytest -v`, `tests/test_gl_desktop_validation.py`, and full geometry suites (`--stage all`). Reserve for milestone closure, significant shared architecture changes, release readiness, and overnight runs.
