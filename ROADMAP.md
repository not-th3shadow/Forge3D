# Forge3D Development Roadmap

## Phase 1 — Foundation & Blender Integration *(Complete & Verified)*
- [x] Environment inspection & documentation baseline
- [x] Isolated Python 3.13 virtual environment & PySide6 desktop shell
- [x] Interactive OpenGL 3D viewport (Solid, Material Preview, Wireframe, Compare, Reference Overlay)
- [x] Atomic project management, SQLite history, safe export handling
- [x] 9-slot multi-image reference manager with OpenCV processing & consistency warnings
- [x] Authenticated local-only Blender 5.2 IPC bridge (`forge3d_bridge`)
- [x] Live GUI & Background Headless modes + safe checkpoint/relaunch switching
- [x] Progressive 8-step Medieval Potion Bottle genuine geometry demo
- [x] Pause / Resume / Stop / PID-scoped Emergency Stop / Checkpoint save & restore
- [x] Hardware/VRAM monitor, diagnostics, Windows launch scripts, automated tests

## Phase 2 — Local Image-to-3D Generation *(Complete & Live-Verified)*
- [x] Isolated AI worker environment (`D:\Forge3D\.venv-ai`, PyTorch `2.14.1+cu126`, `hy3dgen v2.0.2` `--no-deps`)
- [x] Backend adapter abstraction (`GenerationBackendAdapter`) + `Hunyuan3DLocalBackend` over authenticated localhost IPC
- [x] Functioning Model Manager (exact HF manifests, pre-download confirmation, resumable HTTP Range download, SHA-256 + safetensors header verification, Load/Unload/Remove)
- [x] Multiview reference preprocessing & preview (aspect-preserving 512×512 cutouts, verified anatomical Left/Right alignment, explicit retained view reporting)
- [x] 13-state generation job runner, sequential VRAM candidate generation, cancellation, CUDA OOM handling, non-destructive validation, Blender `Forge3D_Generated` import
- [x] Downloaded & verified `tencent/Hunyuan3D-2mv` (`4.59 GiB`, SHA-256 verified) and completed live offline GPU single-view/multiview benchmarks on RTX 4070 Ti SUPER
- [x] Phase 2.1 async `O(F)` mesh loading/validation, `GuiResponsivenessWatchdog` stack dumps, clean startup Cube removal, parent PID watchdog & project recovery

## Phase 3 — Local AI Vision, Inspection & Visual Quality Analysis *(3A–3E Implemented & Evaluated — Deterministic-First Hybrid Architecture Adopted)*
- [x] **3A**: Standardized 10-angle nondestructive Blender 5.2 inspection rendering pipeline (`clay`, `silhouette`, `depth`, `normal`, `ao`, `wireframe`, `original_material`, content-addressed cache, `pipeline_version=3`), viewport lighting presets (`Neutral Studio`, `Sculpt Inspection`, `Soft Studio`, `High Contrast`, `Original Material`), clay shader, exposure, grid-below-asset controls, fixed progress reporting, and on-demand Blender EEVEE Studio Preview
- [x] **3B**: Deterministic `O(F)` / `O(F log F)` geometry inspection engine (non-manifold, boundary loops, degenerate, NaN/Inf, duplicates, connected components & floater heuristic, inconsistent winding, watertight/volume, aspect ratios, polygon density, bounded self-intersection/thin-region/curvature checks) + Phase 3B+ multi-start isotropic silhouette comparison, thickness filtering, negative-space opening detection (`filled_opening`/`extra_opening`), and front/back + L/R asymmetry axes
- [x] **3C**: Depth-aware visibility-correct 2D→3D region projection, manual rectangular ROI selector, regional reference provenance & 1024px close-ups, versioned Pydantic inspection report schemas, SQLite indexing, JSON/HTML export, transparent 8-indicator Quality Scorecard (`N/A` when unmeasured), candidate report diffs, read-only agent advisory interfaces, and full Inspect Workspace UI
- [x] **3D**: Centralized `GpuResourceManager` (sequential residency, VRAM reserve, OOM recovery, pinning), interchangeable `VisionBackendAdapter` (`LlamaCppVisionBackend`, `ExternalOpenAIVisionBackend`, `TransformersVisionBackend`), category-specific anti-hallucination prompts, bounded-retry structured JSON validation, `.gguf` header verification, and Model Manager/Settings integration
- [x] **3E**: Installed & verified `Qwen3-VL-8B-Instruct Q8_0` + `F16 mmproj` (`9.19 GiB`, zero extra deps); implemented **Observe-Then-Compare (`obs_v5`) + Hybrid Fusion (`hybrid.py`) + GT Evaluator (`eval_metrics.py`)**; completed frozen 3-tier validation. **Readiness split**: Deterministic mesh & CV layers validated (`100%` CV precision, `88.9%` recall, `100%` fresh holdout localization accuracy, `0/4` control FPs); uncorroborated VLM-only findings remain **advisory-only** (`~41%` precision, `0/8` Tier-3 GT accuracy). See [PHASE4_ARCHITECTURE.md](PHASE4_ARCHITECTURE.md) §1.

## Phase 4 — Reversible, Deterministic-First Geometry Refinement *(4A–4D Complete & Verified — See [PHASE4_ARCHITECTURE.md](PHASE4_ARCHITECTURE.md))*
- [x] **4A — Transactional Repair Loop & Deterministic T0/T1/T2-Proof**: Immutable raw SHA-256 guard, `WorkingCopySandbox`, `RepairTransaction`, `DefectCluster` consolidation, Deterministic-First Authority Gate (`suggest_only` default; Tier 3 AI-only **never** auto-edits; T2 restricted to isolated validation fixtures), SQLite `refinement_runs`/`refinement_steps`, crash recovery, 6 pure `bpy`/`bmesh` guarded repair ops, shape-aware contour prism cutter with border/rear/alignment guards, 11-category Accept/Reject Oracle (with spatial protected-region & preexisting-SI Moller verification), automatic rollback (`2–55 ms`, crash relaunch `1,353 ms`), isolated `Treasure Chest Test` T0 smoke, HTML/MD visual proof panels, **`79 passed, 1 skipped`**, desktop **`max_stall_ms=198.5 ms`, `0` GL errors**
- [x] **4A.1 — Geometry Integrity, Export Fidelity & Repair Quality Hardening**: Fixed GLB normal-attribute fabrication (`export_normals=has_vertex_normals_attr`, `merge_vertices=True`) & degenerate hole-punching (manifold-safe edge collapse); verified exact byte-identical `RT1=RT2=RT3` (`8,896,328 B`) & repaired re-export (`8,894,276 B`, `deg=0, bd=0, nm=0`) on `Treasure Chest Test` disposable copy; separated 13 render-vs-geometric topology metrics; added `residuals.py`, `clean_boolean_residual_fragments` (`T2`), bounded tight/conservative cutters, explicit `RepairOutcome` (`fully_repaired` / `improved_but_incomplete` / `rejected` / `rolled_back` / `requires_human_review` / `unchanged`), frozen-camera multi-view + wireframe close-up panels, standalone base64-embedded HTML report (`4.83 MB`), 3 fresh generalization fixtures, 6 actual post-edit rollback validations (all targeted checks PASS), **`88 passed, 1 skipped` + `3/3` real-GPU**, desktop **`max_stall_ms=224.9 ms`, `0` GL errors**
- [x] **4B — Protected Deformation Masks & Silhouette Envelope Correction**: Persistent quantized geodesic vertex groups (`Forge3D_Target_*`, `Forge3D_Lock_*`) with zero air-gap leakage, 5 headless `bmesh` deformation modes + `blend_seam_and_cleanup_residual`, DT-gradient multi-view silhouette correction solver with conflict/radial detection, bounded 3-candidate + baseline search, index-safe pre/post deformation gates, **9/11** dev `fully_repaired`, **4/4** controls, **7/7** unsafe rollbacks, **2/3** residual seam cases upgraded to `fully_repaired` (`t3_duplicated_rear_exhaust` `0.991`, `duplicated_asymmetry` `0.993`), **2/4** fresh holdouts `fully_repaired` (reported separately), real-world audit + dense 771k-vert Drake mask benchmark (`17.03s`, all 4 source SHA-256 intact), standalone HTML report (`4.17 MB`), **`98 passed, 1 skipped` + `3/3` real-GPU**, desktop **`max_stall_ms=228.8 ms`, `0` GL errors**
- [x] **4C.1 — Surface Quality, Evaluation Integrity, Performance Optimization & Real-World Readiness**: Canonical `Red=Missing, Blue=Excess` semantics unified across overlays/proofs/cards + inverse-registered clay ROIs + unclipped structured proposal footers + Clay Normal-Grad diagnostic tile; independent per-defect `DefectCompletionRecord` tracking + vectorized `O(F log F)` surface-quality/crater/cavity evaluation separating `reference_fidelity_ok` from `surface_quality_ok` (`h4c_multi_defect_twin_bulge_dent` honestly reclassified from 4C's false `fully_repaired` → `improved_but_incomplete`, `1/2` unresolved); manifold-safe `adaptive_subdivide`, Hermite root taper, inverse-edge-length tangential Taubin smoothing, progressive dent bowl recovery, and opposite-view slice consistency; `StageProfiler` + persistent `render_bridge` + early rejection + shared checkpoints (**`228.92s → 121.12s`, `1.89×` profiler; `3,364s → 1,592s`, `2.11×` full suite**); `4/4` fresh unseen 4C.1 holdouts reported separately; disposable-copy `T0` hygiene **PASS** on `Treasure Chest Test` (`deg 52→0, bd 0→0`) & `Drake Creature Test` (`deg 1,022→5, bd 0→0`) with all 4 sources intact; **`115 passed, 1 skipped` + `3/3` real-GPU**, desktop **`max_stall_ms=227.2 ms`, `0` GL errors**, `0` orphans; standalone HTML (`19.40 MB`)
- [x] **4D — Live Blender Sync, Approval Workspace UI & Budget Governance**: `Refine Studio` UI (`RefineWorkspacePanel`, `Approval`/`Protected`/`SyncConflict` dialogs, `Refine History` timeline, `F11` expanded viewport), OpenGL 3.3 Core `normals`/`curvature`/draggable `wipe` compare & 3D `Target`/`Protected`/`Defect` overlays (with Z-up↔Y-up AABB conversion), 4 approval modes (`suggest_only` default, `approve_each`, `supervised_auto_safe`, `bounded_auto_verified`), non-destructive `dry_run_no_commit` previews, stale approval invalidation, non-bypassable `can_accept` gates, persistent branching SQLite `refinement_timeline`/`refinement_rejections`, paired contour-shift detection (`contour_deviation` → `T2 deform_localized_region`, never blind trim), live Blender `Forge3D_Refined` sync w/ manual-edit conflict block/pull & disconnect recovery, `ManagedRenderWorker` RSS/job/idle boundary recycling, permanent 4-tier testing workflow, **`7/7` Tier 1 (`1.81s`), `2/2` Tier 2, `13/13` Tier 3 real-GPU acceptance (`PASS`, `166.61s`, `gl_errors=0`, `orphans=0`, `originals_sha256_intact=True`), `124 passed, 1 skipped` full offscreen pytest, `3/3` real-GPU desktop (`7.78s`)**, standalone embedded HTML (`4.53 MB`, 14 real screenshots)

## Phase 4.5 — Regional Reconstruction and Component Integration
- Independent high-resolution generation of localized regions (heads, hands, boots, equipment, mechanical parts) using dedicated regional references
- Depth-aware seam extraction, non-destructive alignment, boolean/voxel stitching, and transition blending back onto the primary asset
- Before/after regional inspection comparison and regression rollback per component

## Phase 5 — Materials, UV Mapping & Texturing
- Automated UV unwrapping & packing
- Split-stage local texture generation (Hunyuan3D-Paint / SDXL-based PBR) within 16 GB VRAM
- Normal, AO, curvature, roughness & metallic baking
- Principled BSDF material library

## Phase 6 — Specialized Character Engine
- Licensed, animation-ready anatomical base meshes
- Body proportion & facial landmark fitting
- Separate eyes, teeth, fingers, clothing layers, hair cards

## Phase 7 — Retopology, Rigging & Deformation Testing
- Target game-budget retopology & LOD generation
- Skeleton generation, skinning, weight painting
- Pose/animation deformation stress checks

## Phase 8 — Extended Autonomous Processing & Optimization
- Overnight (4–12h) and Precision (12–24h) multi-candidate refinement orchestration
- Intelligent checkpoint pruning & disk usage management
- Thermal/VRAM watchdog and automatic recovery

## Phase 9 — Godot Export, Validation & Windows Packaging
- Dedicated Godot 4.x export preset (orientation, transforms, PBR, skeletons, animations, collisions, LODs)
- Automated export validation suite
- Packaged Windows distribution & installer
