# Forge3D Architecture

## 1. Design Principles

1. **Three-Environment Isolation**:
   - **Desktop Orchestrator (`d:\Forge3D\.venv`, Python 3.13)**: PySide6 UI, PyOpenGL viewport, OpenCV/Pillow image processing, Trimesh inspection, SQLite metadata, Pydantic validation, Blender process orchestration.
   - **Blender Runtime (Blender 5.2.3 LTS bundled Python 3.13.13)**: Runs `blender_addon/forge3d_bridge/` using strictly stdlib + `bpy`/`bmesh`/`mathutils`. Zero third-party pip dependencies required inside Blender.
   - **AI Inference Environment (`d:\Forge3D\.venv-ai`, Python 3.13)**: Isolated PyTorch `2.14.1+cu126` + `hy3dgen v2.0.2` (`--no-deps`) worker process (`src/forge3d/generation/worker_server.py`) communicating over authenticated `127.0.0.1` length-prefixed JSON TCP IPC (`HF_HUB_OFFLINE=1`). Keeps PyTorch/CUDA completely isolated from the desktop UI and Blender.
2. **Local-Only Security Boundary**:
   - IPC binds strictly to `127.0.0.1` on an ephemeral OS-assigned port (`port=0`).
   - Every launch generates a fresh 256-bit cryptographically random session token (`secrets.token_hex(32)`) passed via environment variable `FORGE3D_IPC_TOKEN` and verified using constant-time `hmac.compare_digest`.
   - No arbitrary `eval`/`exec` or shell execution is exposed to IPC clients or future AI model outputs. All requests dispatch through a strict allowlisted `ToolRegistry` with Pydantic parameter validation.
3. **Responsive UI & Main-Thread Safety**:
   - Long-running operations run inside worker threads (`QThread`) or separate subprocesses (Blender, future AI workers).
   - Blender `bpy` calls execute strictly on Blender's main thread:
     - **Live GUI Mode**: A persistent `bpy.app.timers` callback drains the thread-safe request queue every 50 ms without freezing Blender's viewport. A `@bpy.app.handlers.persistent` `load_post` handler re-registers the timer after `wm.open_mainfile` checkpoint restores.
     - **Background Headless Mode**: `run_background_loop()` drains the queue directly on Blender's main thread until shutdown.
4. **Data Integrity & Crash Recovery**:
   - Project metadata saves are atomic (write temp file → `flush()` + `fsync()` → `os.replace()` while retaining `project.json.bak`).
   - Project history lives in a per-project SQLite database (`project.db`, WAL mode).
   - Exports never silently overwrite existing user files (versioned filenames are generated when a collision exists, protecting `H:\Blender Assets`).
   - Emergency Stop tracks **only** Forge3D-spawned PIDs via `psutil.Process` and terminates only that process tree—never unrelated user Blender sessions.

## 2. High-Level Component Diagram

```text
+-------------------------------------------------------------------+
| Forge3D Desktop App (PySide6 + PyOpenGL, Python 3.13 .venv)       |
|                                                                   |
|  UI Shell (MainWindow, Left/Right/Bottom Panels, Nav Pages)       |
|    |-- ControlBar (Pause/Resume/Stop/E-Stop/Checkpoint/Mode)      |
|    |-- GLViewportWidget (Solid/Material/Wire, Compare, RefOver)   |
|    |-- HardwareMonitor (QThread: nvidia-smi + psutil)             |
|    +-- ProgressiveJobWorker (QThread: step-by-step execution)     |
|                                                                   |
|  Core Services                                                    |
|    |-- AppSettings (%APPDATA%\Forge3D\settings.json)              |
|    |-- ProjectManager (atomic JSON + SQLite project.db)           |
|    |-- ReferenceProcessor (OpenCV/Pillow, 9 canonical slots)      |
|    |-- ToolRegistry (Pydantic-validated allowlisted tool schemas) |
|    |-- ModelCatalog (Phase 2 local backend metadata registry)     |
|    +-- BlenderBridge (ProcessManager + IPCClient + mode switch)   |
+---------------------------------+---------------------------------+
                                  | 127.0.0.1 ephemeral TCP port
                                  | 4-byte BE length + UTF-8 JSON
                                  | HMAC token auth, tool allowlist
+---------------------------------v---------------------------------+
| Owned Blender 5.2 Subprocess (Live GUI or Headless Background)    |
|  blender_addon/forge3d_bridge/                                    |
|    |-- server.py (socket thread -> Queue -> main-thread drain)    |
|    |-- tool_executor.py (strict allowlist dispatch)               |
|    |-- geometry_ops.py (bmesh, inspect, import/export, checkpt)   |
|    +-- potion_bottle.py (8-step progressive medieval flask)       |
+-------------------------------------------------------------------+
```

## 3. Authenticated Local IPC Protocol

- **Transport**: TCP loopback `127.0.0.1`, port `0` (OS ephemeral port).
- **Discovery**: Server writes `{"host": "127.0.0.1", "port": <int>, "pid": <int>}` atomically to the temp port file path specified in `FORGE3D_IPC_PORT_FILE`.
- **Framing**: 4-byte big-endian unsigned integer payload length (`struct.pack("!I", len(data))`) followed by UTF-8 JSON bytes. Maximum frame size: 16 MiB.
- **Request envelope**:
  ```json
  {
    "id": "uuid-string",
    "token": "<256-bit hex session token>",
    "tool": "potion_step",
    "params": { "step": 1, "preview_glb_path": "..." }
  }
  ```
- **Response envelope**:
  ```json
  {
    "id": "uuid-string",
    "ok": true,
    "result": { ... },
    "error": null
  }
  ```

## 4. Live ↔ Background Mode Switching

A running headless Blender process cannot become a GUI process in-place. Forge3D implements a safe synchronization-point transition:

1. Save current scene to a checkpoint `.blend` file inside `<project>/checkpoints/`.
2. Send graceful `shutdown` command and wait for the owned Blender PID to exit.
3. Relaunch Blender in the target mode (`live` or `background`) with a fresh auth token and ephemeral port.
4. Connect, verify `ping`, and execute `restore_checkpoint` to load the saved `.blend`.
5. Refresh `live_preview.glb` and update the interactive viewport.

## 5. Multi-Image Reference Coordinate System

- **9 Canonical Slots**: `front`, `back`, `left`, `right`, `top`, `bottom`, `three_quarter_front`, `three_quarter_rear`, `detail`.
- **Anatomical Convention**: `Left` and `Right` always represent the **subject's anatomical left and right** (not the viewer's left/right when facing the front). This convention is surfaced directly in the UI.
- **Non-Destructive Storage**: Original files are copied unmodified to `references/originals/`. Transforms (crop, rotation, mirror, GrabCut background removal, 80%-height scale normalization) produce derived PNGs in `references/processed/`.
- **No Silent Drops**: `partition_references_for_backend()` explicitly labels each populated reference as either *Passed to Generator* or *Inspection / Refinement Only*.

## 6. Project Directory Layout

```text
<ProjectRoot>/
  project.json          # Atomic metadata & settings
  project.json.bak      # Previous valid metadata for crash recovery
  project.db            # SQLite (WAL): jobs, operations, checkpoints, exports
  references/
    originals/          # Untouched user reference files
    processed/          # Cropped/aligned/background-removed PNGs
  blender/              # Working .blend files
  checkpoints/          # Versioned .blend snapshots
  meshes/
    source/             # High-resolution working/preview GLBs
    optimized/          # Decimated/LOD meshes (Phase 7+)
  renders/              # Standardized renders & previews (Phase 3+)
  exports/              # Project-local exports
  logs/                 # Per-project logs
```

## 7. Phase 2.1 Non-Blocking Desktop & Recovery Architecture

- **Vectorized Mesh Loading (`src/forge3d/viewport/mesh_loader.py`)**: Pure NumPy `O(F)` angle-weighted normals (`np.bincount`), packed-`int64` edge sorting, and fast `.tolist()` Union-Find eliminate Trimesh's `O(V × F)` pure-Python `scipy`-missing fallback on dense AI meshes.
- **Async Viewport & Background Task Runner**: `GLViewportWidget.load_model_async()` / `load_compare_model_async()` parse meshes on `_MeshLoadThread` and upload VAOs/VBOs strictly inside `paintGL()` on the Qt GUI thread. `BackgroundTaskWorker` (`src/forge3d/ui/async_tasks.py`) keeps Blender IPC, checkpoints, exports, AI load/unload, cleanup copies, and SHA-256 verification off the main thread.
- **Stage Diagnostics & GUI Watchdog (`src/forge3d/diagnostics/watchdog.py`)**: Millisecond thread-identified logging, `log_stage` timers on pipeline stages, and `GuiResponsivenessWatchdog` (`100ms` heartbeat, `2.0s` freeze threshold writing full thread stack traces to `%APPDATA%\Forge3D\logs\gui_freeze_dumps.log`).
- **Process Hygiene & Recovery**: `FORGE3D_PARENT_PID` watchdog inside `worker_server.py` prevents orphaned GPU workers after force-closes; `FORGE3D_CLEAN_STARTUP=1` removes only Blender's untouched factory-startup `Cube` (`8v/6f`); Blender post-import errors are decoupled from raw mesh saving; `src/forge3d/project/recovery.py` reconciles interrupted jobs and unregistered raw `.glb` candidates on project open/restart.

## 8. Phase 3 Local Inspection, GPU Residency & Vision Architecture

- **Standardized Nondestructive Rendering (`blender_addon/forge3d_bridge/inspection_render.py`, `src/forge3d/inspection/renderer.py`)**: 10 canonical angles (`front=-Y`, `back=+Y`, `left=+X` anatomical, `right=-X` anatomical, 4× 3/4 views, `top`, `bottom`) rendered in an isolated temporary scene via `BLENDER_EEVEE` + `view_layer.material_override` (`pipeline_version=3` balanced 5-light sculptural `AgX` + crevice-AO clay rig), supporting `clay`, `silhouette`, 16-bit linear `depth`, world-space `normal`, `ao`, `wireframe`, and `original_material` passes with content-addressed caching and `cameras.json` metadata.
- **Deterministic Geometry & Reference Comparison (`geometry.py`, `comparison.py`)**: Pure `O(F)` / `O(F log F)` topology inspection (zero SciPy fallback) paired with isotropic silhouette registration (no reference stretching, no RGB-vs-clay distortion), Red/Blue missing/excess overlays, and left/right asymmetry consistency checking.
- **Depth-Aware Region Projection & Reporting (`regions.py`, `regional.py`, `scoring.py`, `storage.py`, `exporter.py`, `agent_interface.py`)**: Transforms 2D detections using saved camera matrices + 16-bit depth maps so opposite-side occluded geometry is never selected. Generalizable `propose_regional_inspection_crops()` builds category- and silhouette-driven high-resolution crops. Reports persist atomically to JSON (with `verification_status` and `evidence_provenance`) with SQLite indexing, self-contained HTML export, review state persistence, transparent 8-indicator scoring (`N/A` when unmeasured), and read-only advisory hooks for Phases 4 & 4.5.
- **Centralized GPU Resource Manager (`src/forge3d/hardware/gpu_manager.py`)**: Tracks residency across `generation`, `vision`, `blender_render`, `viewport`, and future `texture` slots, enforces `gpu_vram_reserve_mb`, defaults to unloading Hunyuan3D before loading a VLM when memory is uncertain, respects user pinning, and performs graceful OOM recovery.
- **Interchangeable Local Vision Backends (`src/forge3d/vision/`)**: `VisionBackendAdapter` supports `LlamaCppVisionBackend` (loopback `127.0.0.1` `llama-server.exe` with random 256-bit `--api-key`, neutral mid-gray RGBA compositing, and `json_schema` output), `ExternalOpenAIVisionBackend` (loopback-only non-destructive adapter), and `TransformersVisionBackend` (isolated `.venv-vision` worker). Responses pass strict Pydantic validation (required `view_name` enums, no silent `"front"`/`"Global"` defaults, `<think>` stripping) with bounded retries and zero arbitrary code/Blender execution.
- **Hybrid Inspection Engine (`src/forge3d/inspection/comparison.py`, `hybrid.py`, `eval_metrics.py`, `job_runner.py`)**: Combines three explicit channels across `quick_deterministic`, `standard_hybrid`, and `deep_comprehensive` tiers:
  - **Channel A (`channel:measured_geometry`)**: `O(F)` deterministic mesh topology checks (always preserved verbatim).
  - **Channel B (`channel:deterministic_visual_cv`)**: Multi-start body-anchored isotropic alignment (`isotropic_multistart_iou`, zero warping), distance-transform thickness filtering, canonical anatomical-side tagging, interior negative-space `filled_opening`/`extra_opening` detection (`cv2.RETR_CCOMP`), independent front/back + L/R asymmetry axes, cross-view clustering (`front`↔`back`), and clay-only depth/normal relief helper (`analyze_clay_surface_relief`). Strong mathematical discrepancies (`area_ratio >= 6%`, multi-view, opening, or asymmetry-corroborated) are **never silently erased** by VLM disagreement.
  - **Channels C+D (`src/forge3d/vision/observe_compare.py`, `obs_v5`)**: Domain-neutral geometric `PROP`/`PRECISION` slots (7 canonical slots, zero duplicate asymmetry key, non-countable body/groove slots excluded from `count_mismatch`) + anatomical `CHARACTER`/`ORGANIC` slots + extensible `extra_components`, post-Stage-1 reference component inventory (zero confirmation bias on clay), observed-description Stage 3 neutral probes, zero-diff `summary`/`completeness_label` synthesis, clean-control unconfirmed-outer-claim filter, and single-preload honest 2D→3D projection (`localization:no_generated_surface_at_expected_bbox`). `eval_metrics.py` is strictly evaluation-only (GT mask IoU, recall, side accuracy, 3D face overlap).

## 9. Phase 4A Transactional Deterministic-First Refinement Architecture

- **Package (`src/forge3d/refinement/`)**: Implements the complete reversible loop (`Inspect → Consolidate → Classify → Authorize → Localize → Propose → Working Copy → Checkpoint → Repair → Reinspect → Evaluate Protected Regions → Accept/Rollback → Record`).
  - `schemas.py`: Decoupled `EvidenceTier` (`tier1_verified`, `tier2_suspected`, `tier3_ai_observation`), `EvidenceQuality`, `LocalizationAccuracyClass`, `OperationRiskTier` (`T0`–`T4`), `ApprovalMode` (default `suggest_only`), `DefectCluster`, `CutterVolumeSpec`, `AcceptanceVerdict`, `TransactionState`.
  - `clustering.py`: Consolidates findings across views/channels without dropping `linked_finding_ids` or `ai_notes`; honors `confirmed_defect=False` on glTF seam-split `duplicate_vertices` so clean meshes are never needlessly welded.
  - `authority.py`: Hard-blocks Tier 3 AI-only observations, enforces operation-specific eligibility, reference alignment/perspective compatibility (`check_reference_alignment_compatibility`), stall/budget limits, and blocks `T2` on real user projects.
  - `cutter.py`: Shape-aware orthographic contour-prism cutter with opening border-thickness guard, triangle-bridged ray-slab separation (declines `protected_geometry_behind_cutter`), `ref_guard` margin against un-annotated reference bodies, outer-air dilation to avoid hollow rinds, and seam-clearance trimming.
  - `sandbox.py`: Immutable raw SHA-256 verification before/after every step, atomic temp→`fsync`→`os.replace` promotion, crash-recovery `state.json` journal, retention pruning never deleting `base_snapshot`/`accepted_current`, and `recover_incomplete_refinement_runs()` integrated into `project/recovery.py`.
  - `evaluator.py`: 11 independent mandatory category checks (no aggregate score can hide any regression), `O(N)` voxel-grid spatial protected-region correspondence (zero SciPy, zero stale vertex indices), multi-view projected cutter masking, cumulative drift checks vs immutable original, and exact preexisting-SI Moller verification (`_preexisting_intersection_near_point`).
  - `transaction.py` & `engine.py`: Journaled `RepairTransaction` with cancel/timeout/Blender-crash relaunch recovery and `RefinementEngine` recomputing fresh localization after every accepted topology edit. `Qwen3-VL` stays completely outside the fast inner loop.
  - `visual_report.py`: Identical-camera before/after overlays, target/protected box overlays, rollback 0-diff proof panels, and HTML/Markdown report export.
- **Guarded Blender 5.2 Repair Ops (`blender_addon/forge3d_bridge/repair_ops.py`)**: Pure stdlib + `bpy`/`bmesh`/`mathutils` handlers (`clean_degenerate_geometry`, `remove_doubles_safe`, `recalculate_normals_safe`, `fill_small_holes`, `remove_small_floaters_guarded`, `boolean_carve_region` using verified Blender 5.2 `EXACT`/`FLOAT`/`MANIFOLD` solvers, and `clean_boolean_residual_fragments` removing only explicitly authorized detached unreferenced fragments).
- **Milestone 4A.1 Hardening Additions**:
  - **GLB Export Fidelity**: `import_model(..., merge_vertices=True, import_shading="NORMALS")` and `export_glb(..., export_normals=bool(original_geo.has_vertex_normals_attr))` preserve source normal-attribute contracts across round-trips (fixing the `247k→1.47M` fabricated-normal explosion on `Treasure Chest Test`). `_collapse_degenerates_manifold_safe()` prevents hole-punching during degenerate cleanup (`bd_e: 0→0`).
  - **Render-vs-Geometric Topology (`inspection/geometry.py`, `schemas.py`)**: 13 separate metrics distinguish render seam-split vertices from real per-object geometric topology.
  - **Residual Analysis (`refinement/residuals.py`) & `RepairOutcome`**: Needle-sliver check (`AR > 35 & alt < 0.002 * diag`), multi-view `min` reference-silhouette support protecting thin structures (antennae/hinges), bounded tight/conservative cutters (`build_boolean_cutter_candidates`), atomic carve+clean retry, single-component front/back wall ray-slab detection, morphological opening fringe removal, and explicit `RepairOutcome` (`fully_repaired`, `improved_but_incomplete`, `unchanged`, `rejected`, `rolled_back`, `requires_human_review`).
  - **Frozen Cameras & Standalone Proof (`inspection_render.py`, `renderer.py`, `visual_report.py`)**: `fixed_normalization` freezes camera matrices, `ortho_scale`, and lighting identically across before/after comparisons; `export_milestone4a1_reports()` embeds every PNG as base64 in a standalone HTML file (`4.83 MB`).
- **Milestone 4B Protected Deformation, Multi-View Silhouette Correction & Seam Cleanup**:
  - **Blender Deformation & Seam Cleanup (`blender_addon/forge3d_bridge/deform_ops.py`)**: Pure stdlib + `bpy`/`bmesh`/`mathutils` implementations registered as `build_deformation_mask` (`T0`), `deform_localized_region` (`T2`: `normal_push_pull`, `directional_displace`, `proportional_adjust`, `contour_pull`, `surface_project`), and `blend_seam_and_cleanup_residual` (`T2`). Uses quantized split-safe per-object adjacency + bounded multi-source Dijkstra falloff (`linear`, `smoothstep`, `gaussian`, `custom_bounded`), persistent `Forge3D_Target_*` / `Forge3D_Lock_*` vertex groups, neighboring-object root anchoring, sharp/UV/material/component guards, coincident corner displacement (zero seam tearing), Taubin transition smoothing, local inversion damping guard (bypassed when `enforce_internal_safety=False`), and face-centroid surface-area protected-coverage checks for embedded carved stubs.
  - **Multi-View Solver & Bounded Multi-Candidate Search (`silhouette_solver.py`, `candidates.py`)**: Euclidean DT-gradient local direction & gap-width estimation, perpendicular-view & coherence radial bloat detection, cross-view opposite-sign/vector conflict rejection (supporting shifted shapes while blocking true conflicts), and bounded 3-candidate + baseline evaluation (`dry_run_no_commit=True`) from the exact same accepted working state. `compute_candidate_rank_score()` returns `None` if ANY mandatory safety gate fails.
  - **Index-Permutation-Safe Evaluation (`evaluator.py`, `transaction.py`, `residuals.py`)**: Because Blender's GLB import/export re-indexes vertices/faces, `deform_localized_region` computes exact pre/post `bmesh` inversion, collapse, stretch, and shrink ratios before export and passes them into `evaluate_repair_candidate()` alongside independent GLB-level degenerate, winding, self-intersection, signed-volume, and spatial protected-region checks (`locked_disp <= 1e-4`, `worst_view_d >= -0.008`). Falloff-aware 2D `eval_mask` expansion is clamped away from protected AABBs; stub-deletion checks exclude only removed stub component vertices (`<15%` area) so protected bodies remain checked at `<= 1e-4`.
  - **Visual Reporting & Fixtures (`visual_report_4b.py`, `fixtures_4b.py`)**: 8-tile frozen-camera deformation & residual panels with geodesic heatmaps and split wireframes embedded as base64 in standalone HTML (`4.17 MB`). Evaluation-only `DEV_4B_FIXTURES` (15) and frozen `HOLDOUT_4B_FIXTURES` (4) are never imported by production refinement code.
- **Milestone 4C Honest Completion Criteria, Iterative Multi-Step Refinement & Supervised Proposals**:
  - **Strict Completion Evaluation (`src/forge3d/refinement/completion.py`, `evaluator.py`)**: Separates measurable improvement from genuine defect resolution via 8 independent pre-registered gates (`DeformationCompletionCriteria`: target discrepancy resolved `>= 75%`, local DT p90 contour error `<= 0.014` or `>= 70%` reduction & `<= 0.018`, excess & missing each `<= 1.5%`, faceting edges `<= 4`, multiview consistency vs original, protected intact `<= 1e-4` / `>= 0.995`, mesh integrity, global fidelity floor `>= 0.960` or `>= 70%` global resolved).
  - **Iterative Multi-Step Runner (`src/forge3d/refinement/iterative.py`)**: `IterativeDeformationRunner` re-renders with frozen cameras after every accepted step, rebuilds masks/plans, evaluates against both previous accepted state and immutable original, preserves the best checkpoint, injects synthetic residual follow-up clusters (`< 2.2%` area before completion), applies optional `T1` `relax_and_smooth_region` faceting polish, and enforces adaptive step decay plus convergence, diminishing-returns, oscillation, cumulative-displacement, iteration, and wall-time guards.
  - **Tube-Slice, Symmetry & Relaxation Ops (`deform_ops.py`, `silhouette_solver.py`, `candidates.py`, `authority.py`, `ToolRegistry`)**: Adds `mode="tube_slice_correct"` with `_find_matching_1d_run()` isolating target tubes from adjacent disconnected surfaces, smooth Shepard `contour_pull` with peak-tip `core_seeds`, smooth-shaded tip unlocking (flat sharp edges/UV/material splits strictly locked), guarded `adaptive_subdivide` (`<= 35%` face growth), `relax_and_smooth_region` (`T1` tangential Taubin smoothing), and `check_reference_lr_symmetry()` (`>= 0.94`).
  - **Visual Reporting & Unseen Fixtures (`visual_report_4c.py`, `fixtures_4c.py`)**: Iteration progression strips, supervised `suggest_only` real-world proposal cards, standalone base64-embedded HTML (`11.63 MB`), and 7 evaluation-only unseen `HOLDOUT_4C_FIXTURES` generated after freezing production code.
- **Milestone 4C.1 Surface Quality, Evaluation Integrity & Performance Hardening**:
  - **Canonical Discrepancy Semantics & ROI Mapping (`comparison.py`, `visual_report.py`, `visual_report_4b.py`, `visual_report_4c.py`)**: Exported `OVERLAY_MISSING_RGBA` (Red), `OVERLAY_EXCESS_RGBA` (Blue), and `OVERLAY_LEGEND_TEXT`; added `map_ref_bbox_to_render_bbox()` inverse registration, full tile-width unclipped proposal headers with wrapped structured footers, cached immutable `extract_foreground_mask()`, and Clay Normal-Grad diagnostic tiles.
  - **Per-Defect & Surface-Quality Evaluation (`completion.py`, `schemas.py`, `evaluator.py`)**: Pure-NumPy `O(F log F)` `_vectorized_mesh_quality_stats()` (faceting, sliver triangles, p95 normal dispersion, Laplacian curvature spikes, smooth-surface concave craters excluding sharp `>=72°` corners) + clay depth/normal relief cavity check + independent `DefectCompletionRecord` list separating `reference_fidelity_ok` from `surface_quality_ok`.
  - **Profiling & Persistent Render Bridge (`diagnostics/profiler.py`, `renderer.py`, `transaction.py`, `iterative.py`, `geometry_ops.py`)**: `StageProfiler` tracks 9 buckets + full process-tree RSS/VRAM. Dedicated persistent `render_bridge` (with subprocess fallback), shared pre-edit checkpoints, skipped dry-run `.blend` exports, early rejection before multi-view rendering, candidate render/geo/comp reuse, and orphan datablock cleanup in `reset_scene()` deliver `2.27×` faster rendering and `2.11×` faster full Tier 3 validation (`3,364s → 1,592s`).
  - **Evaluation-Only Fixtures (`fixtures_4c1.py`)**: 4 unseen holdouts (`h4c1_dual_asymmetric_bulge_dent`, `h4c1_beveled_bracket_protrusion`, `h4c1_s_curved_tail_twist`, `h4c1_nested_collar_gap_isolation`), never imported by production code.
- **SQLite Persistence (`src/forge3d/core/database.py`)**: Added `refinement_runs`, `refinement_steps`, `refinement_timeline`, and `refinement_rejections` tables with indexes and thread-safe CRUD methods. `meshes/refinement_work` added to `ProjectManager`.

## 10. Milestone 4D Interactive Refine Studio, Live Blender Sync & Resource Management

- **Paired Contour-Shift Detection (`inspection/schemas.py`, `comparison.py`, `hybrid.py`, `refinement/clustering.py`, `engine.py`)**: `detect_paired_contour_shift()` marks paired opposite-side Red+Blue contour errors as `contour_deviation` (carrying `paired_opposite_ratio`, `is_positional_or_curvature_shift`, `shift_direction_2d`). Both `comparison_to_findings()` and `fuse_hybrid_evidence()` preserve `contour_deviation` and route proposals to `deform_localized_region` (`T2`, requires explicit human approval) — never blind `boolean_carve_region` trimming.
- **Managed Render Worker (`src/forge3d/refinement/worker_pool.py`, `config/settings.py`, `inspection/renderer.py`)**: Thread-safe persistent headless `BlenderBridge` with configurable RSS (`render_worker_max_rss_mb=1800`), job count (`render_worker_max_jobs=24`), and idle timeout (`render_worker_idle_timeout_s=300.0`) recycling strictly at safe transaction boundaries, telemetry reporting, `shutdown()`, and PID-scoped `emergency_stop()`.
- **Live Blender `Forge3D_Refined` Sync (`src/forge3d/refinement/blender_sync.py`, `blender_addon/forge3d_bridge/geometry_ops.py`, `tool_executor.py`, `tools/registry.py`)**: Zero-dep `get_collection_fingerprint` (`array('f')` + SHA-256), non-destructive `sync_refined_collection` (leaving `Forge3D_Generated` & user objects untouched), and `export_collection_glb`. `RefinedBlenderSyncManager` blocks silent overwrites on manual artist edits, supports `pull_manual_edits`, `open_refined_in_live_blender`, disconnect recovery, and surfaces explicit GLB round-trip limitations.
- **Interactive Session & Branching Timeline (`src/forge3d/refinement/session.py`, `session_worker.py`)**: `InteractiveRefinementSession` enforces the 4 approval modes (`suggest_only` default, `approve_each`, `supervised_auto_safe`, `bounded_auto_verified`), hard-blocks AI-only edits, enforces non-bypassable `can_accept=bool(verdict.accepted)`, invalidates stale proposals when the active mesh changes, isolates `dry_run_no_commit` previews, preserves history on `return_to_original`, supports `save_version_copy`, and runs bounded sessions off-thread via `RefinementSessionWorker(QThread)` with Pause/Resume/Stop/E-Stop.
- **OpenGL 3.3 Core & Refine UI (`viewport/gl_viewport.py`, `viewport_panel.py`, `ui/widgets/refine_panel.py`, `approval_dialog.py`, `refinement_timeline_widget.py`, `right_panel.py`, `bottom_panel.py`, `settings_page.py`, `main_window.py`)**: Adds GPU-side `normals` (`u_mode=3`) & GLSL `dFdx`/`dFdy` `curvature` (`u_mode=4`) shading, draggable scissor-test `wipe` compare (`set_direct_compare_mode()`), categorized 3D `Target`/`Protected`/`Defect` overlays (`glLineWidth(1.0)` only, Z-up↔Y-up AABB conversion), `Refine Studio` nav & `Refine` tab, `Refine History` bottom tab (index 4), `F11` expanded viewport, and `RepairApprovalDialog` / `ProtectedRegionDialog` / `SyncConflictDialog` / `RejectionHistoryDialog`.

## 11. Future Extension Points (Phases 4.5–9)

- **AI Generation Backends (Phase 2)**: Implement an adapter interface (`generate_mesh(references, params, progress_cb, cancel_event)`) backed by isolated worker processes (`Hunyuan3D-2mv`, `TRELLIS`, `TripoSG`, `Step1X-3D`, or local ComfyUI server). Sequential load/unload protects the 16 GB VRAM budget.
- **Autonomous VLM Agent (Phases 3–4)**: Multi-view inspection renders + quantitative geometry metrics (`trimesh` + Blender `bmesh`) + silhouette overlap drive Pydantic-validated tool calls against `ToolRegistry`. Best accepted checkpoint is always preserved with stall detection.
- **Specialized Pipelines (Phases 6–7)**: Character Engine (anatomical base meshes, rigging, blend shapes), Organic Engine (sculpt/remesh), Precision Engine (bevel/boolean/CAD-style hard surface).
- **Godot Export Preset (Phase 9)**: Scale/axis normalization, PBR materials, LODs, collision hulls, skeleton/animations.
