# Linux Port — Forge3D on Linux/macOS (AMD-friendly)

Documents the platform-support patch set that makes Forge3D run on **CachyOS/Arch Linux**
(AMD RX 9070 XT, gfx1201) while keeping every change upstreamable for Windows.

Verified on: CachyOS (kernel 6.x, Wayland), Blender 5.3.1, CPython 3.13.18 via uv.

---

## Patch set (one commit each)

| # | Area | Change |
| - | ---- | ------ |
| 1 | `config/settings.py` | Default projects/export/models dirs resolve via `os.name` instead of hardcoded `H:\` paths; `resolve_ai_worker_python()` / `resolve_vision_worker_python()` pick `Scripts/python.exe` (Windows) or `bin/python3` (POSIX). New optional `llama_server_url` setting. **Path normalization**: `_normalize_path()` expands `~` and resolves relative paths against CWD; `resolve_projects_dir()`, `resolve_export_dir()`, `resolve_models_dir()`, `resolve_llama_server_path()` return absolute `Path`/`str`. |
| 2 | `blender/detector.py` | `_search_posix_blender()` detects Blender from snap (`/snap/blender`), system + per-user flatpak deployments, `/opt/blender*/`, and `~/blender*/`. Windows registry/Steam paths untouched. |
| 3 | `hardware/detector.py` | `query_amd_gpu()` reads amdgpu sysfs VRAM counters (`/sys/class/drm/card*/device/mem_info_vram_total|used`) with rocm-smi product-name lookup and PCI-id fallback; `detect_environment()` falls back to it when `nvidia-smi` is absent; CPU name read from `/proc/cpuinfo` on Linux. |
| 4 | `vision/backends/llamacpp_backend.py` | **Attach mode**: `LlamaCppVisionBackend(endpoint_url=...)` talks to an already-running OpenAI-compatible llama-server instead of spawning its own process (`/health` probe cached 2 s; `load_model()` only verifies reachability). `_resolve_server_exe()` looks for `llama-server` (not `.exe`) on POSIX and falls back to `PATH`. |
| 5 | `scripts/setup_venv.sh`, `launch_forge3d.sh` | POSIX counterparts of `setup_venv.ps1` / `launch_forge3d.ps1`. Prefers uv-managed CPython 3.13 (distros like Arch have no `python3.13` package), falls back to system 3.12/3.11. |
| 6 | `scripts/setup_ai_venv.sh` | ROCm AI worker venv setup: torch/torchvision from ROCm wheel index (`FORGE3D_TORCH_INDEX` override), hy3dgen `--no-deps`, offline guards, verified Phase 2 generation on gfx1201. |
| 7 | `LINUX_PORT.md` | This document. |
| 8 | `vision/backends/llamacpp_backend.py` | Unified llama.cpp CLI support: spawn argv inserts `serve` directly after the executable (`llama serve -m ...`), and `exe_candidate_names()` probes both `llama-server` and `llama` on PATH. |
| 9 | `ui/main_window.py` | Wire vision backend + project/export/models dirs through the new `resolve_*` accessors so `~`-relative settings work end-to-end in the GUI. |
| 10 | `models/manager.py` | `list_installed_vision_models(backend_id=...)` filter — each vision backend only receives catalog entries it can actually load (llamacpp vs transformers). |
| 11 | `vision/backends/llamacpp_backend.py`, `config/settings.py`, `ui/pages/settings_page.py` | Attach-mode API key (`llama_server_api_key` setting → Bearer auth on health probe + chat completions) plus a best-effort `/v1/models` served-model cross-check that warns when the external server runs a different GGUF. |
| 12 | `ui/pages/settings_page.py` | Platform-aware llama-server label/placeholder (Windows `llama-server.exe` hint vs POSIX unified `llama` CLI on PATH). |
| 13 | `scripts/phase3e_live_vision_test.py` | Headless Phase 3E benchmark driver: load a GGUF vision model and run one full inspection pass over reference views, with a JSON timing report. |
| 14 | `blender_addon/forge3d_bridge/geometry_ops.py`, `tool_executor.py`, `tools/registry.py` | **Phase 4 headless sculpt brushes**: falloff-weighted `sculpt_draw` (normal / toward-/away-from-center displacement), `sculpt_grab` (weighted region translation), and `smooth_region` (falloff Laplacian smoothing) in pure bpy/bmesh/mathutils with optional vertex-group region locking; registered as active tools with real Pydantic param models. |
| 15 | `src/forge3d/agent/sculpt_agent.py` | **Phase 4 autonomous sculpt agent**: checkpoint-guarded Observe→Plan→Checkpoint→Modify→Evaluate→Accept/Revert loop over a `BlenderBridge`, deterministic geometry-only evaluation reports, regression protection, stall exclusion via `CorrectionAttemptTracker`; Qt-free and headless-usable. |
| 16 | `scripts/phase4_sculpt_agent.py` | Headless Phase 4 driver: launches Forge3D-owned background Blender, imports the target mesh, runs the agent with tunables, exports the corrected GLB + JSON run summary. Plus a `-m blender` integration check for the sculpt brushes. |
| 17 | `src/forge3d/agent/sculpt_agent.py`, `scripts/phase4_sculpt_agent.py` | **Phase 3E → Phase 4 handoff**: `SculptAgentConfig.vision_findings` injects VLM-sourced findings (stable ids) into the geometry target pool; an injected finding accepted with improvement is treated as addressed. Driver `--vision-report` loads a persisted inspection report and injects its `AI_VISUAL_INFERENCE` findings. |
| 18 | `src/forge3d/ui/sculpt_worker.py`, `ui/main_window.py`, `ui/widgets/inspection_panel.py` | **In-app autonomous sculpt**: `SculptAgentWorker` QThread (own background Blender, live status signal, cancel event) + "Autonomous Sculpt (Phase 4)" button on the inspection panel; AI findings from the current report are injected as targets. Cancel cancels whichever active job is running. |
| 19 | `scripts/run_vision_handoff_validation.py` | **Handoff validation sweep**: headless Phase 3E hybrid inspection (local Qwen3-VL, spawn-mode llama-server) → `--vision-report` handoff into the Phase 4 agent → summary JSON with per-iteration VLM targeting verdict. |
| 20 | `src/forge3d/reconstruction/`, `core/database.py` | **Phase 4.5 regional reconstruction core**: `RegionalReconstructionEngine` (plain library class — no Qt) that plans candidates from inspection regions, generates a component per candidate via the Hunyuan worker, aligns it onto the source mesh (`compute_alignment`, glTF Y-up → Blender Z-up), boolean-unions + seam-cleans it in a private background Blender scene, and exports the stitched GLB; `regional_refs.py` crops croppable reference views per region; `reconstruction_runs` SQLite table with summary JSON. |
| 21 | `blender_addon/forge3d_bridge/repair_ops.py`, `tool_executor.py`, `tools/registry.py` | **`stitch_component` addon op**: imports the generated component GLB, aligns it (bounds-matched scale + offset baked into local mesh data), boolean-union onto the primary mesh with pre-union target-bounds capture for a seam-cleanup guard (residual fragments removed only where the union actually cut geometry), welds split corners on closed meshes, and auto-selects the largest non-component mesh by AABB volume as the stitch target. |
| 22 | `ui/reconstruction_worker.py`, `ui/widgets/reconstruct_panel.py`, `ui/main_window.py` | **Reconstruct tab**: `ReconstructionWorker` QThread wrapping the engine (status/succeeded/failed signals, cancel between candidates only — never mid-generation) + "Reconstruct" right-panel widget (model combo, options, candidate list, plan-from-inspection, run/cancel + summary with stitched-export path). |
| 23 | `scripts/run_phase45_validation.py` | **Phase 4.5 validation sweep**: headless driver that reuses the newest saved inspection report that actually yields candidates, filters whole-view regions via `--max-region-coverage`, plans regional candidates, runs the engine live (Hunyuan generation + stitch), and writes a summary JSON with pre/post mesh hashes. |

## Setup (Linux)

```bash
# one-time: uv + Blender from your distro
sudo pacman -S uv blender        # or apt/dnf equivalents

./scripts/setup_venv.sh          # creates .venv, installs -e ".[dev]"
./launch_forge3d.sh              # launches the desktop app
```

Settings live in `~/.forge3d/settings.json` (no `%APPDATA%`; the existing
`get_app_data_dir()` fallback already handles this). Point `blender_executable` at
`/usr/bin/blender` or leave it empty — detection finds it via `PATH`.

## Tests

```bash
.venv/bin/python -m pytest -v                          # unit + UI (offscreen) + Blender integration
QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest   # UI smoke without a display
.venv/bin/python -m pytest -v tests/test_gl_desktop_validation.py  # real-GPU OpenGL (DISPLAY=:0)
```

Result on the reference box: **126 passed** in the fast unit selection (`-m "not blender and not ui"`,
21 deselected), plus offscreen UI smoke (3 passed, 2 skipped) and 4/4 real-GPU OpenGL validations
with `DISPLAY=:0`.

## AMD / ROCm notes

- **Desktop app**: fully platform-neutral (PySide6 + PyOpenGL) — no GPU-vendor code paths.
- **VRAM telemetry**: sysfs counters work on any amdgpu driver; `nvidia-smi` is optional.
- **Vision (Phase 3E)**: instead of downloading Qwen3-VL-8B + spawning a dedicated
  llama-server, set `llama_server_url` in Settings to an existing multimodal server, e.g.
  `"llama_server_url": "http://127.0.0.1:8081"`. Verified end-to-end with a Qwen4-35B-A3B
  server answering image questions ("Red" test through the backend's `analyze_images()`).
- **Headless benchmark**: `scripts/phase3e_live_vision_test.py` runs one full inspection pass
  without the GUI (spawn or attach per Settings; `FORGE3D_VISION_API_KEY` for attach auth):

  ```bash
  .venv/bin/python scripts/phase3e_live_vision_test.py --images <references-dir> [--force-spawn]
  ```
- **AI generation (Phase 2)**: `.venv-ai` needs **ROCm** PyTorch (`+cu126` wheels are CUDA-only).
  `scripts/setup_ai_venv.sh` installs torch/torchvision from the ROCm wheel index
  (override with `FORGE3D_TORCH_INDEX=https://download.pytorch.org/whl/rocm7.0` etc.), then
  `requirements-ai.txt` and hy3dgen `--no-deps`:

  ```bash
  ./scripts/setup_ai_venv.sh
  ```

  Verified on gfx1201 (RX 9070 XT) with ROCm 10.2: `torch==2.13.0+rocm7.1`,
  `torch.cuda.is_available() == True`, capability `(12, 0)`, `AI_ENV_OK` import check passed,
  and Hunyuan3D-2mv weights (4.59 GiB, sha256 `d36f5881...`) verified under
  `Models/tencent/Hunyuan3D-2mv/`. VRAM budgeting: a 16 GB card running a ~16 GB LLM leaves
  little headroom — use llama.cpp `--sleep-idle-seconds`, lower `-ngl`, or burst juggling.

## Phase 4 — autonomous sculpting (headless)

The agent loop needs no GUI and no VLM: evaluation is deterministic geometry inspection only.

```bash
# live run against a project + mesh (Blender launched headlessly by the driver)
.venv/bin/python scripts/phase4_sculpt_agent.py \
    --project ~/Projects/Forge3D/Drake_Test \
    --mesh ~/Projects/Forge3D/Drake_Test/meshes/generated_raw/<mesh>.glb \
    --max-iterations 6
```

- Every modification is guarded by a project checkpoint (`sculpt_iter_NN`); regressions revert.
- Tool planning maps finding focus bounds → region bounds → mesh bounds into Blender-local
  coordinates (glTF Y-up → Blender Z-up via `gltf_to_blender`).
- Unit tests: `tests/test_sculpt_agent.py` (planner mapping + scripted loop logic with a fake
  bridge) and `tests/test_tool_registry.py`; real-Blender check: `-m blender` integration test.
- Run summary lands at `/tmp/opencode/phase4_sculpt_report.json`; corrected mesh exports to
  `<project>/meshes/sculpt_agent_final.glb`.

### Phase 3E → Phase 4 handoff + in-app trigger

- `--vision-report <report.json>` injects a Phase 3E inspection report's `AI_VISUAL_INFERENCE`
  findings into the agent's target pool (accepts a full report JSON or a bare findings array),
  so aesthetic defects (e.g. VLM-detected bulges) get targeted alongside geometry findings.
- Injected findings carry stable ids, so per-id exclusion and region stall tracking apply to them;
  an injected finding accepted with improvement counts as addressed (geometry evaluation cannot
  confirm aesthetic resolution).
- In-app: the inspection panel's **"Autonomous Sculpt (Phase 4)"** button runs the same loop via
  `SculptAgentWorker` (background Blender, live status in the panel, Cancel cancels the active job)
  and injects AI findings from the currently displayed report automatically.

Verified end-to-end headless (Blender 5.3.1 background mode): a synthetic bulged icosphere with
an injected degenerate triangle ran 5 full Observe→Plan→Checkpoint→Modify→Evaluate→Accept cycles
in ~1.2 s, persisting checkpoints, operation records, and per-iteration inspection reports into
`project.db`. Note: the geometry-only evaluator sees *deterministic* mesh defects (degenerate /
non-manifold / boundary findings) — aesthetic bulges still require a VLM-sourced finding in the
report to be targeted.

Live run on Drake_Test (384k-tri marching-cubes mesh with 1.15M boundary edges, 959k near-duplicate
verts, floater islands): iteration 1 smoothed real artifacts (Mesh Integrity +3.8, Game Readiness
+20.0), later over-smoothing attempts regressed integrity and were reverted via checkpoint, then
the region-level stall counter excluded the Global findings and the loop converged on
`no_actionable_defects` in 4 iterations / ~40 s — no iteration cap burned.

### Live handoff validation sweep

`scripts/run_vision_handoff_validation.py` runs the whole chain headlessly against an existing
project: Phase 3E `standard_hybrid` inspection (geometry + reference comparison + local Qwen3-VL
hybrid fusion, backend supervising its own llama-server) → report JSON → Phase 4 driver with
`--vision-report` → summary JSON (vision status, finding source counts, whether any agent iteration
targeted an injected VLM finding id). Stop the Qwen4 harness server (`llamaqwen -stop`) first —
the vision model needs its ~9 GB.

Validated live on Drake_Test (2026-12-26): inspection completed in 278 s with `vision_status=completed`,
producing 12 findings (7 measured geometry + **5 AI visual inference**). The Phase 4 run then targeted
two injected VLM findings first thing — `fnd_44b52a67383b` (Upper Structure/Crown FRONT, HIGH) and
`fnd_7665e4f68fe7` (Primary Body Structure RIGHT, HIGH), both accepted with `smooth_region` — before
cycling into geometry findings; 4 accepted / 2 reverted across 6 iterations. The remaining three VLM
findings were lower-priority (MEDIUM count mismatches) and never out-ranked the fresh geometry pool.
Handoff confirmed: VLM-sourced aesthetic defects now ride into the agent's target pool with stable ids.

### Milestone 4D — approval workspace, governance & Live sync

Four commits complete Milestone 4D on Linux:

1. **Governance core** (`4434f22`) — `RefinementGovernor` owns the cancel/pause/emergency events plus
   the set of Forge3D-owned Blender PIDs an Emergency Stop may terminate (SIGTERM → grace → SIGKILL,
   never a user's interactive session). The engine waits on `pause_event` *between* steps only, and
   `_stop_status()` makes emergency outrank cooperative cancel at every check point, persisting
   `emergency_stopped`. Rollback target = the sandbox's last-accepted GLB/blend.
2. **Refine tab** (`0dc5b57`) — right-panel approval workspace: 4-mode selector, step/wall budgets,
   deformation toggle, Pause/Resume/Stop/E-Stop, proposal queue, step timeline with one-click
   Restore Checkpoint (re-imports the step's pre-edit checkpoint into the live session), and a
   before/after metrics table. `RefinementWorker` QThread drives the engine with the governor events.
3. **Live Blender sync** (`71803b0`) — addon ops `fingerprint_mesh` (deterministic SHA-256 over sorted
   per-object geometry) and `find_refined_objects` (adopt/rename under `Forge3D_Refined`); desktop
   `RefinementSessionSync` records the accepted SHA, re-imports engine output into a connected live
   session, and detects manual artist edits by fingerprint mismatch — artist edits are never
   overwritten unless they match engine output.
4. **Desktop validation** — `test_real_desktop_refinement_workspace_validation` runs all four 4D
   acceptance criteria on the real GPU desktop (`DISPLAY=:0`): worker run with stall < 250 ms and
   0 GL errors, sync + manual-edit detection + replace-on-resync, checkpoint records/blend files
   preserved across Background↔Live mode switches, and E-Stop killing only the owned PID while an
   unregistered sentinel process survived.

Reference-box results: **126 passed** fast unit selection, 3 offscreen UI smoke (+2 real-desktop
skips), **4/4 real-GPU desktop validations**, full Milestone 4D suite green in ~7 s for the 4D test.

### Phase 4.5 — regional reconstruction & component integration

`scripts/run_phase45_validation.py` drives the whole Phase 4.5 chain headlessly against an existing
project: pick the newest saved inspection report that actually yields candidates (mere regions are not
enough — geometry-only runs save unflagged band regions), filter whole-view regions with
`--max-region-coverage` (default 0.5 — asset-wide regeneration is not regional reconstruction), plan
croppable-reference candidates, then run the `RegionalReconstructionEngine`: per candidate, generate a
component via the isolated Hunyuan worker, align it onto the source mesh (`compute_alignment` converts
component bounds through the glTF Y-up → Blender Z-up rotation before computing scale/offset), and
boolean-union + seam-clean it in the engine's **private factory-startup Blender scene** — which is why
the engine imports the primary mesh into that scene once per bridge instance (a live connected session
that already holds the mesh skips re-import). When anything stitched, the scene is exported back to
`meshes/reconstructed/<run_id>_stitched.glb`; the sweep hashes the export when present. Stop the Qwen4
harness server (`llamaqwen -stop`) first — Hunyuan needs its ~9 GB (the backend supervises its own
llama-server on a free port in spawn mode).

Live run on Drake_Test (2026-12-26, 384k-tri marching-cubes mesh): the sweep reused handoff report
`insp_b7c3f2301af1`, kept **2 truly local candidates** (*Front Hardware & Surface Detail* front view,
*CV Discrepancy cv1 (lower_anatomical_right)* right view) and dropped 4 whole-view regions (coverage
0.78–0.91). Dance #1 exposed a real gap — generation worked but both stitches failed with *"No primary
mesh object found to stitch onto"* because the engine's private scene had no mesh; fixed in Patch 4b
(`b47b4c3`). Dance #2 verdict: **status=completed, 2/2 stitched** in 114.9 s wall (33.6 s + 36.7 s per
component), plausible per-axis scales applied, checkpoint rollbacks armed, and the union provably fused
into the scene mesh — vertex count grew 357k → **524k** after the second union (`geometry_0`). Dances #1/#2
also exposed the export gap (unions lived only in the private scene; `mesh_mutated=False`), fixed in Patch
4c. Confirmation pass (dance #3): **status=completed, 2/2 stitched** in 98.3 s wall (35.6 s + 36.9 s),
`mesh_mutated=True`, and the stitched scene exported to `meshes/reconstructed/rrun_a90a71d44033_stitched.glb`
(**87.8 MB**).

Reference results: **12 Phase 4.5 tests** (10 unit + 2 Blender integration) green, full fast unit
selection 148 passed / 1 skipped, offscreen UI smoke green.

## Non-goals / untouched Windows assumptions

- `os.name == "nt"` guards elsewhere (CREATE_NO_WINDOW, `os.startfile`, registry) already
  degrade gracefully on POSIX — no changes needed.
- `llama_cpp_bin/` Model Manager runtime install remains Windows-centric; on POSIX the
  backend finds `llama-server` via `PATH` or an explicit `llama_server_path`.