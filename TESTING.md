# Forge3D Testing Guide

## 1. Automated Test Suites

Run the entire suite from `d:\Forge3D`:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

| Test Module | Marker | Scope |
| --- | --- | --- |
| `tests/test_config_and_project.py` | unit | `AppSettings` persistence, project scaffold creation/open, atomic save & `.bak` crash recovery, SQLite CRUD, safe non-overwriting export naming |
| `tests/test_references.py` | unit | All 9 slots, anatomical Left/Right metadata, untouched original copy, OpenCV crop/rotate/mirror/background-removal/normalization, consistency warning detection, backend view routing |
| `tests/test_hardware_and_blender_detect.py` | unit | Hardware environment detection, `nvidia-smi` parsing, Blender 5.2 detection |
| `tests/test_tool_registry.py` | unit | Valid/invalid Pydantic parameter validation, allowlist rejection for unknown tools |
| `tests/test_viewport_and_mesh.py` | unit | `OrbitCamera` math/presets/projections, `MeshLoader` GLB/OBJ geometry & stats |
| `tests/test_blender_integration.py` | `blender` | Real headless Blender 5.2 IPC launch, auth token rejection, 8-step Medieval Potion Bottle build, checkpoint save/restore rollback, GLB & BLEND export, `trimesh` verification, clean PID shutdown |
| `tests/test_ui_smoke.py` | `ui` | Offscreen PySide6 `MainWindow` launch, navigation pages, temp project creation, reference slot addition, clean shutdown |
| `tests/test_gl_desktop_validation.py` | `ui` + unit | Dark palette luminance check, regression check banning legacy `glBegin`/`glEnd`, and visible real-GPU OpenGL 3.3 Core desktop validation (grid, resize, orbit/pan/zoom, shading, presets, live Blender 5.2 Medieval Potion Bottle, reference overlay, Ghost & Split comparison) |
| `tests/test_phase2_model_manager.py` | unit + installed | Model catalog completeness, download plan, local HTTP Range cancel/resume (`.part` preservation), SHA-256 & safetensors header verification, safe removal, plus real installed-model manifest & strict offline socket guard check (skips cleanly if weights absent) |
| `tests/test_phase2_generation.py` | unit + AI worker | Aspect-preserving 512×512 preprocessing, all 5 multiview routing combinations, zero-dependency Union-Find mesh validator & non-destructive cleanup, 13-stage job runner lifecycle/cancel/OOM/invalid mesh rejection, real `.venv-ai` worker auth/missing-model/crash-recovery |
| `tests/test_phase2_blender_assets.py` | `blender` + unit | Real headless Blender 5.2 asymmetric test totem creation, 4-view orthographic RGBA rendering (`front`/`back`/`left`/`right` distinction), non-destructive `import_generated_asset` into `Forge3D_Generated` collection with `Mat_Forge3D_StudioClay`, and `BlenderIPCClient` stale-socket reconnect regression test |
| `tests/test_phase2_1_freeze_and_recovery.py` | unit + `blender` | Fast `O(F)` mesh loader (no SciPy fallback), `GuiResponsivenessWatchdog` stall/stack-dump verification, raw mesh preservation on Blender post-import failure, interrupted job & orphan candidate recovery, and clean startup Cube removal preserving user-created `"Cube"` |
| `tests/test_phase3a_render_and_viewport.py` | unit + `blender` + `ui` | Inspection tool allowlist, lighting preset shader checks, real 10-angle nondestructive Blender 5.2 inspection suite (clay/silhouette/16-bit depth/normal), cache hit & invalidation, regional close-up render, progress bar reset |
| `tests/test_phase3b_geometry_and_comparison.py` | unit | Clean closed cube, synthetic defects (boundary hole, non-manifold edge, degenerate tri, flipped winding, NaN vert, equal 2-part vs tiny floater, self-intersections), isotropic silhouette alignment (incl. 1024 vs 512), Red/Blue overlay verification, intentional vs duplicated asymmetry |
| `tests/test_phase3c_regions_reports_and_ui.py` | unit + `blender` + `ui` | Depth-aware 2D→3D projection strictly excluding occluded back faces, Pydantic report persistence & review state updates, JSON/HTML export, transparent `N/A` scoring, report diff/regression detection, agent advisory interfaces, offscreen `InspectionPanel` filter tests |
| `tests/test_phase3d_vision_and_gpu_manager.py` | unit | `GpuResourceManager` sequential unload & pinning & OOM recovery, category prompt coverage & anti-hallucination rules, malformed JSON rejection & bounded retries, tool allowlist stripping, `llama.cpp` multimodal message interleaving, `.gguf` header verification & vision catalog |
| `tests/test_phase4a_unit.py` | unit | 16 tests: ToolRegistry schemas for 7 repair ops (incl. `clean_boolean_residual_fragments`), AI-only hard-block, default `suggest_only`, `T2` blocked on real user projects, cross-view `DefectCluster` consolidation, perspective/alignment rejection, `WorkingCopySandbox` immutability/atomic promotion/retention, regression blocking (boundary loops, new components, fabricated normal splits, spatial SI), explicit `RepairOutcome` (`fully_repaired` vs `improved_but_incomplete`), render-vs-geometric topology separation, multi-view `min` ref-support protection, needle-sliver vs normal fan separation, SQLite persistence & crash recovery, last-checkpoint retention |
| `tests/test_phase4a_blender_integration.py` | `blender` | 5 real headless Blender 5.2 tests: all repair handlers & guards, auto-rollback on no-op/cancel/crash relaunch, 3-pass GLB round-trip stability on mixed smooth/sharp UV+2-material cube, manifold-safe `clean_degenerate_geometry` zero hole-punching, and bit-identical `fixed_normalization` camera matrices |
| `tests/test_phase4b_unit.py` | unit | 7 tests: Phase 4B ToolRegistry schemas, falloff math, multi-view displacement conflict detection, candidate bounds, evaluator inversion/distortion/volume/cross-view gates, embedded stub guard, and authority blocking |
| `tests/test_phase4b_blender_integration.py` | `blender` | 3 real headless Blender 5.2 tests: FingerA/FingerB 5 mm gap geodesic isolation, vertex-group rebuild & round-trip stability, and embedded stub cleanup preserving protected body |
| `tests/test_phase4c_unit.py` | unit | 7 tests: Phase 4C ToolRegistry schemas, strict completion criteria blocking high-IoU incomplete repairs, faceting regression spike detection, L/R reference symmetry check, 1D-run adjacent-surface isolation, tube-slice candidate scaling/subdivision, and bounded iterative config defaults |
| `tests/test_phase4c_blender_integration.py` | `blender` | 2 real headless Blender 5.2 tests: `tube_slice_correct` scaling target tube while locking adjacent neighbor, and `relax_and_smooth_region` preserving locked & sharp boxes |
| `tests/test_phase4c1_unit.py` | unit | 6 tests: canonical Red=Missing/Blue=Excess color parity across overlay & remaining-diff, inverse-registration ROI mapping, unclipped proposal card w/ footer, per-defect completion blocking unresolved 2nd defect, concave crater/spike diagnostics, and `StageProfiler`/cached-mask immutability |
| `tests/test_phase4c1_blender_integration.py` | `blender` | 2 real headless Blender 5.2 tests: persistent `render_bridge` matching subprocess cameras & silhouettes, and tangential Taubin `relax_and_smooth_region` preserving locked region & sharp box |
| `tests/test_phase4d_unit.py` | unit + `ui` | 7 tests: paired contour-shift detection (`contour_deviation`, never blind trim), 4 approval modes & AI-only hard block, non-bypassable `can_accept` & stale invalidation, branching timeline/return-to-original preserving history & restart persistence, conflict detection & disconnect recovery, `RefineWorkspacePanel` offscreen UI interactions |
| `tests/test_phase4d_blender_integration.py` | `blender` | 2 real headless Blender 5.2 tests: `Forge3D_Refined` sync/conflict block/pull preserving `UserKeepCube`, and `ManagedRenderWorker` safe boundary-only recycling |

## 2. Permanent 4-Tier Testing Efficiency Workflow

Use the lowest tier that covers the code you changed. Never weaken final acceptance or safety gates, and avoid re-running hour-scale geometry suites during routine UI development:

| Tier | Target Runtime | Purpose | Commands |
| --- | --- | --- | --- |
| **Tier 1 — Rapid checks** | `< 30 s` | Unit checks, authority/schema guards, offscreen UI smoke tests | `pytest -v tests/test_phase4d_unit.py` (`1.81s`) · `pytest -v -m "not blender and not ui"` |
| **Tier 2 — Targeted validation** | `1–5 min` | Selected fixtures (`--only`, `--stage`) and affected Blender integration paths | `pytest -v tests/test_phase4d_blender_integration.py` · `run_phase4c1_validation.py --stage dev --only <case>` |
| **Tier 3 — Feature validation** | `5–15 min` | Representative workflows, safety scenarios, real-GPU visual acceptance | `python scripts/run_phase4d_validation.py` (`166.61s`) |
| **Tier 4 — Comprehensive validation** | Closure / overnight | Milestone closure, significant shared architecture changes, release readiness | Full `pytest -v` + `tests/test_gl_desktop_validation.py` + `run_phase4c1_validation.py --stage all` |

## 4. Phase 3 Verification Results (2026-12-26, RTX 4070 Ti SUPER)

- **Offscreen Regression Suite**: **47 passed, 1 skipped** (`test_real_desktop_opengl_and_ui_validation` skipped offscreen).
- **Real-GPU OpenGL 3.3 Core Desktop Test (`tests/test_gl_desktop_validation.py`)**: **3 passed** in `7.66s` (`0` GL errors).
- **Visible GPU Phase 3 Desktop Validation (`scripts/validate_phase3_desktop.py`)**:
  - Live `reference_comparison` inspection on 247k-vert / 494k-tri `Treasure Chest Test` (read-only copy): **5 findings, `9.07s`, `mean_iou=0.9093`**
  - Watchdog during inspection + continuous orbiting: **`max_stall_ms=196.2 ms`, `0` stalls > 250ms, `0` GL errors**
  - Caught & fixed `GL.glLineWidth(2.0)` raising `GLError 1281` in OpenGL 3.3 Core Profile (`_draw_highlight_box`).
- **Read-Only Deterministic Benchmark Baseline (`scripts/run_phase3_readonly_audit.py`, zero writes to `H:\Forge3D\Projects\*`)**:

| Benchmark | Category | Verts / Tris | Components (Floaters) | Non-Manifold | Degen | Watertight | Mesh Integrity | Mean IoU | Mean Prop | L/R Asym (Ref / Ren) |
| --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | --- |
| Treasure Chest Test | `prop` | 247,094 / 494,204 | 1 (0) | 0 | 52 | Yes | **98%** | **0.9093** | **0.9635** | 0.0011 / 0.0003 |
| Drake Creature Test | `organic` | 771,564 / 1,543,116 | 7 (**6**) | 16 | 1,022 | No | **66%** | **0.8767** | **0.9753** | 0.0500 / 0.0016 |
| Scout Human Test | `character` | 79,974 / 159,948 | 1 (0) | 4 | 54 | No | **82%** | **0.9018** | **0.9850** | 0.0754 / 0.0793 |
| Scout Head Test | `character` | 287,012 / 573,964 | 22 (**21**) | 4 | 196 | No | **80%** | **0.9401** | **0.9698** | 0.0377 / 0.0163 |

*(Option A Qwen4 Milestone 3E blind evaluation results below.)*

### Option A — Qwen4-35B-A3B (`AD-IQ2_XS`) + F16 `mmproj` Milestone 3E Evaluation (2026-12-26)

- **Smoke Validation (`scripts/test_qwen4_vision_smoke.py`)**: Cold load `12.42s` (`-ngl 99`, `--no-mmproj-offload`); single-image shape test `4.48s` (`347/123` tokens, exact match, valid JSON); two-image blind diff test `6.50s` (`612/164` tokens, caught missing top notch & duplicate right circle, valid JSON); `grammar_fallback_used=False`.
- **Resource Envelope (16 GB RTX 4070 Ti SUPER / 32 GB RAM)**: Warm load `7.01s`; peak VRAM **`15,085 MiB` used** (`977 MiB` free); `llama-server` RSS `12.86–13.54 GiB` pushing system RAM to **`29,104 MiB` / `31,842 MiB` (`91.4%`)**; clean shutdown returned VRAM to `2,819 MiB` used (`0` orphaned processes).
- **Blind Four-Project Results (`scripts/run_phase3e_qwen4_benchmarks.py`, 10 images/project, 100% first-try valid JSON, 0 retries)**:

| Benchmark | Category | Infer (s) | Completeness | AI Findings | 3D Localized | Hits | Missed | False Positives / Hallucinations |
| --- | --- | ---: | --- | ---: | ---: | --- | --- | --- |
| Treasure Chest Test | `prop` | 70.20 | `well_defined` | 3 | 3/3 | Mild lock/keyhole bevel note | **Duplicated right gemstone**, plank separation, uneven rivets | High-conf (`0.95`) "jagged/stair-step" arch; tilted ring handle (`0.80`) |
| Drake Creature Test | `organic` | 51.02 | `partial` | 4 | 4/4 | Smoother horns, reduced scales, softer brow/jaw, back harness; **single shoulder armor respected** | Simplified claws, specific eye/mouth loss | Mild horn direction wording ("inward") |
| Scout Human Test | `character` | 65.52 | `partial` | 3 | 3/3 | Softened face, smooth hair cap; **right-hip pouch not falsely flagged** | **Fused fingers**, boots, explicit eyelids/mouth | Minor pouch vertical offset claim |
| Scout Head Test | `character` | 41.21 | `well_defined` | 3 | 3/3 | **Floating hair specks (`0.95`)**, slightly smoothed lips/beard; **ranked > Scout Human** | Remaining eye asymmetry/softness | High-conf (`0.90`) **"receding high forehead / missing front locks"** (locks are present) |

- **Verdict (v1 overexposed clay)**: Not recommended for production QA (missed key defects and hallucinated high-confidence geometry flaws under tight VRAM/RAM margins).

### Controlled 3E Comparison v2 — Corrected AgX+AO Clay (`1024px`) + Mid-Gray Alpha + Generalizable Regional Crops (`scripts/run_phase3e_comparison.py`)

Both models ran identically on the same v2 `1024×1024` renders, mid-gray composited RGBA encoding, strict `view_name`/specific `region_label` JSON schema, and blind Global + Regional prompts (`100%` first-try valid JSON, `0` retries, `0` grammar fallbacks on all 16 calls):

| Metric | Qwen4 `AD-IQ2_XS` (`--no-mmproj-offload`) | Qwen3-VL-8B `Q8_0` (`mmproj_offload=True`) |
| --- | ---: | ---: |
| Load time | `16.63s` | `57.76s` cold / `4.94s` warm |
| Global inference (4 projects) | `92.7–130.0s` each | `5.74–38.66s` each |
| Regional inference (4 projects) | `13.8–38.8s` each | `2.01–3.26s` each |
| Peak VRAM used (min free) | `15,060 MiB` (`1,002 MiB` free) | `13,539 MiB` (`2,523 MiB` free) |
| Peak System RAM (`llama-server` RSS) | `29,797 MiB` (`12.86 GiB`) | `27,044 MiB` (`8.32 GiB`) |
| Post-shutdown VRAM used | `2,339 MiB` (`0` orphans) | `2,280 MiB` (`0` orphans) |
| Global / Regional findings (`Treasure Chest`) | `6 / 0` (caught 4 plank defs; missed dup gem) | `0 / 0` (shortest-path `findings: []`) |
| Global / Regional findings (`Drake`) | `3 / 6` (caught scales, horns, claws) | `0 / 0` (shortest-path `findings: []`) |
| Global / Regional findings (`Scout Human`) | `3 / 3` (caught fused fingers, face, hair) | `0 / 0` (shortest-path `findings: []`) |
| Global / Regional findings (`Scout Head`) | `5 / 2` (`well_defined`, over-flagged beard/ear) | `6 / 0` (repeated identical hair bbox 5×) |

**Critical Root-Cause Diagnostic (`Qwen3-VL-8B Q8_0`, plain text, no `findings: []` escape hatch):**
- **Scout Hands crop (`3.06s`)**: Correctly distinguished detailed separated fingers (ref) vs fused, blocky, mitten-like fingers (clay).
- **Drake Face crop (`6.13s`)**: Correctly identified absent/featureless eyes, smooth snout with no nostrils, indistinct mouth, and smooth horns.
- **Chest L/R 4-image call (`2.39s`)**: Cross-image visual-prior leak caused `RIGHT_CLAY` to echo `RIGHT_REF` (`"No diamond"`).
- **Chest single-image-per-call (`0.57–0.73s` each)**: **100% accurate** — `LEFT_CLAY` = Yes diamond + no plank grooves; `RIGHT_CLAY` = **Yes diamond** + no plank grooves; `RIGHT_REF` = **No diamond** + clear plank grooves.

**Conclusion**: `Qwen3-VL-8B-Instruct Q8_0` has vastly better speed, VRAM/RAM headroom, and visual acuity — the multi-image `findings: []` prompt design is the bottleneck, motivating the 3-stage **Observe-Then-Compare** pipeline evaluated below.

### Milestone 3E v3 — 3-Stage Observe-Then-Compare Validation (`scripts/run_phase3e_observe_compare_validation.py`, `Qwen3-VL-8B Q8_0`, `mmproj_offload=True`, `pipeline_version=3`)

- **Resource Envelope**: Load `18.04s`; peak VRAM **`14,660 MiB`** (`1,402 MiB` free); peak System RAM **`31,377 MiB`** (`server_rss=8.32 GiB`); post-shutdown VRAM `3,047 MiB` (`0` orphans); **100% schema compliance (`0` retries, `0` grammar fallbacks)**.
- **Warm `ObservationCache` Effectiveness (`Treasure Chest`)**: Cold `196.9s` (`s1=146.5s`) → Warm **`14.8s`** (`s1=0.59s`, `22 hits / 0 misses`, **`13.3×` speedup**).
- **Battery A — Blind 4-Project Benchmarks**:

| Project | s1 (s) | s2 (s) | s3 (s) | Total (s) | Obs / Diffs | Stage 3 Verdicts | Final Findings | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| Treasure Chest Test | 146.5 | 8.7 | 41.8 | 196.9 | 16 / 3 | `confirmed: 1, rejected: 2` | 1 | **FP**: `lid (front)`; **Stage 1+2A CAUGHT duplicated `upper emblem (right)` (`unintentional_symmetry`)**, then **Stage 3 wrongly rejected it** |
| Drake Creature Test | 202.5 | 5.9 | 31.1 | 239.5 | 16 / 1 | `confirmed: 1` | 1 | **TP**: `missing_component` — teeth absent in clay render (`0.95`); missed eyes/mouth/scales/claws |
| Scout Human Test | 189.5 | 2.3 | 0.0 | 191.9 | 16 / 0 | `{}` | 0 | **FN**: missed face/fused fingers/boots (Stage 2A synonym gap + Stage 2B `[]` shortcut) |
| Scout Head Test | 110.9 | 1.6 | 0.0 | 112.4 | 12 / 0 | `{}` | 0 | **FN**: missed eye softness / floating hair specks |

- **Battery B — Negative Control**: `scout_head_identical_clay_self`: `0` diffs, `0` findings (**100% specificity**).
- **Battery C — Unseen Synthetic 3D Variations**: `clean_asym_control`: **`0` findings** (PASS); `missing_component`, `duplicated_asymmetry`, `fused_geometry`: **`0` findings each** (`0/3` recall — free-form Stage 1 component names broke Stage 2A matching and Stage 2B emitted `suspected_findings: []`).
- **Battery D — Controlled Ablation (`Treasure Chest L/R`)**: 4-image paired plain text = **`3/4`** (wrongly echoed `Ref R`'s `"No diamond"` onto `Clay R`); **1-image isolated plain text = `4/4` (`100%` accurate)**.
- **Verdict**: Architecture eliminates cross-image prior leakage and proves strong caching/specificity, **but Phase 3 is NOT yet production-ready** (`50%` blind precision, `~8–10%` blind recall, `0/3` synthetic defect recall). Next iteration: fixed canonical observation slot keys + mandatory per-slot deterministic diff + targeted feature-presence verification (never equating omission with contradiction).

### Milestone 3E v4 — Observe-Then-Compare v3 Frozen 5-Suite Validation (`scripts/run_phase3e_v4_validation.py`, `Qwen3-VL-8B Q8_0`, `-c 16384`, `--load-mode none`, `mmproj_offload=True`)

- **Regression & Desktop Verification**:
  - Full offscreen pytest suite: **`62 passed, 1 skipped in 60.40s`** (`0` regressions).
  - Visible GPU desktop validation (`scripts/validate_phase3_desktop.py`): first run right after the 44-minute benchmark recorded transient `3385.3 ms` startup stall + `max_stall_ms=273.8 ms` (`stalls_over_250ms=1`, `gl_errors=0`); warm re-run passed cleanly with **`max_stall_ms=179.7 ms`, `stalls_over_250ms=0`, `gl_errors=0`** (`5` findings, `7.09s`, `mean_iou=0.9093`).
- **Resource Envelope & Schema Reliability**:
  - Load `2.90s` (`server_rss=1,284.8 MiB` post-load vs `8,323 MiB` with default `mmap`); peak `llama-server` RSS `9,690.4 MiB`, peak `self` RSS `676.2 MiB` (settled to `79–87 MiB`), **peak host RAM `23,160.9 / 31,841.8 MiB (72.7%)`** (`8,680.9 MiB` free — **`-8.2 GiB` vs `obs_v2`'s `98.5%`**), swap flat (`1,088.5 → 1,093.6 MiB`).
  - Peak VRAM **`14,301.0 MiB`** (`1,761 MiB` free); post-shutdown VRAM `3,017 MiB` (base `3,083 MiB`), RAM `13,191 MiB` (base `13,614 MiB`), `0` lingering processes.
  - **100% first-try valid JSON**: **`0` retries, `0` grammar fallbacks** across all 13 distinct runs.
  - **Warm `ObservationCache` (`Treasure Chest Test`)**: Cold `314.0s` → Warm **`14.7s`** (`s1=0.68s`, `s3=2.78s`, `42 hits / 0 misses`, **`21.4×` speedup**).
  - **Localization**: **`27/27` (`100%`)** final findings retained valid 2D `bbox_2d_norm` (up from `0/2` in `obs_v2`); `26/27` projected to 3D faces and `1/27` honestly tagged `localization:2d_bbox_retained_no_depth_hit`.
- **Stage Funnel Summary (All 5 Suites — Production Code Frozen Before Holdout)**:

| Suite | Asset / Project | s1 / s2 / s3 (s) | Funnel (`Obs → 2A → 2B → S3[C/U/R] → Final`) | BBox / 3D | Outcome Notes |
| --- | --- | --- | --- | --- | --- |
| **1. Real-World** | Treasure Chest Test | `273.6 / 12.2 / 28.2` | `16 → 30 → 13 → [7/2/4] → 6` | `6 / 5` | **TP**: dup right gem (`confirmed` + `unintentional_symmetry` deduped), plank grooves (`count_mismatch` `confirmed` + `fused_geometry` `uncertain`). **FP**: back handle/lock/hinge claims |
| **1. Real-World** | Drake Creature Test | `230.0 / 13.1 / 40.0` | `16 → 33 → 17 → [5/2/10] → 5` | `5 / 5` | **TP**: missing eyes/snout (`confirmed`), missing scales (`confirmed`), claw/limb count (`confirmed`). **Uncertain**: armor/tail (`2`) |
| **1. Real-World** | Scout Human Test | `220.0 / 16.6 / 28.4` | `16 → 41 → 15 → [3/4/8] → 5` | `5 / 5` | **TP**: fused/missing eyelids (`2`, `uncertain`), fused nose/mouth (`uncertain`), fused surface relief (`confirmed`). Up from `0` in `v2` & `obs_v2` |
| **1. Real-World** | Scout Head Test | `122.0 / 9.7 / 0.5` | `12 → 0 → 0 → [0/0/0] → 0` | `0 / 0` | Cleanest real asset (`0` findings vs `5` on Scout Human); `completeness_label` defaulted to `uncertain` |
| **2. Existing Synth** | `clean_asym_control` | `176.2 / 10.9 / 15.1` | `16 → 18 → 13 → [1/1/11] → 2` | `2 / 2` | Stage 3 rejected `11/13` noise; **2 FP** (`1` confirmed high `panel_grooves`, `1` uncertain `top_lid`; `0` critical) |
| **2. Existing Synth** | `missing_component` | `160.0 / 8.6 / 7.7` | `16 → 7 → 7 → [0/0/7] → 0` | `0 / 0` | **FN**: Stage 3 rejected all `7` generic slot diffs |
| **2. Existing Synth** | `duplicated_asymmetry` | `189.2 / 14.9 / 18.4` | `16 → 21 → 16 → [0/5/11] → 4` | `4 / 4` | Stage 2A caught `unintentional_symmetry` on `upper_panel_emblem`, **Stage 3 wrongly rejected it** (`ref=absent, clay=absent`); `4` uncertain slot findings |
| **2. Existing Synth** | `fused_geometry` | `166.4 / 11.6 / 14.5` | `16 → 10 → 10 → [3/2/5] → 4` | `4 / 4` | Caught missing/count plank grooves (`confirmed`/`uncertain`) + `top_lid` diffs |
| **3. Fresh Holdout** | `holdout_clean_lighting_control` | `173.6 / 11.7 / 9.8` | `16 → 7 → 7 → [0/2/5] → 2` | `2 / 2` | **0 confirmed / 0 critical FPs**; `2` uncertain `panel_grooves` slot mislabels |
| **3. Fresh Holdout** | `holdout_missing_side_pipe` | `171.3 / 11.7 / 14.4` | `16 → 17 → 11 → [0/3/8] → 2` | `2 / 2` | Flagged `side_handles_or_attachments` count `2→1` (`uncertain`, front, 21 faces — matches missing pipe!) + `1` FP `panel_grooves` |
| **3. Fresh Holdout** | `holdout_visually_similar_shape_swap` | `148.2 / 13.1 / 13.6` | `16 → 5 → 5 → [5/0/0] → 2` | `2 / 2` | **2/2 TP confirmed**: crown count `2→1` (`200` faces) + `fused_geometry` dome vs teeth (`160` faces) |
| **3. Fresh Holdout** | `holdout_duplicated_top_fin` | `141.5 / 10.7 / 4.8` | `16 → 6 → 4 → [0/1/3] → 1` | `1 / 1` | **TP (uncertain)**: `top_lid_or_upper_structure` count `1→2` (front, `1` face); Stage 3 rejected `extra_or_duplicated_component` |
| **4. Neg. Controls** | `scout_head_identical_clay_self` | `127.9 / 9.1 / 0.5` | `12 → 0 → 0 → [0/0/0] → 0` | `0 / 0` | **PASS** (`0` findings, `100%` specificity) |

- **Verdict**: Major engineering breakthroughs on **memory stability (`98.5% → 72.7%` peak RAM)**, **schema compliance (`0` retries)**, **caching (`21.4×`)**, **localization (`0% → 100%` 2D bboxes)**, and **real-asset detection** (chest dup gem, Drake eyes/scales/claws, Scout Human facial defects, unseen holdout shape-swap & duplicated top fin). **Still NOT production-ready** because precision/recall on generic props/machinery fall short of the `≥90% / ≥80%` engineering targets due to chest-biased canonical slot labels causing Stage 1/3 probe misinterpretation.
- **Reconciliation Audit of v4 Findings (`27` vs `33` vs `37`)**: Auditing `validation_summary.json` directly:
  - Total entries across all 4 listed JSON sections (`suite1`=16, `suite2`=10, `suite3`=7, `suite4`=4): **`37`** (because `clean_asym_control` [2] and `holdout_clean_lighting_control` [2] were duplicated in `suite4_negative_controls`).
  - Unique findings across the **13 unique assets**: **`33`** (`15` `confirmed`, `18` `uncertain`; `33/33` bbox coverage, `32/33` 3D faces). Stage 3 audit records across unique assets: `24` confirmed, `22` uncertain, `72` rejected.
  - The prior report's `27` was an arithmetic error summing the prose bullets — `33` unique (`37` with 2 repeated controls) is exact.

### Milestone 3E v5 — Hybrid Inspection Architecture (`scripts/run_phase3e_hybrid_validation.py`, Phase 3B+ CV + Domain-Neutral `obs_v5` + `hybrid.py`)

Validated via a 3-tier strategy (**zero extra downloads**; production code **frozen** before generating & evaluating the fresh Tier-3 holdout assets; prior `v4` holdout assets explicitly classified as regression, NOT unseen):

- **Defect-Class Detectability Boundaries (Deterministic Phase 3B+ CV)**:
  - **Reliably detected**: Missing/excess outer-silhouette protrusions (`area_ratio >= 2.2%`, thickness-filtered), filled/extra interior through-openings (`cv2.RETR_CCOMP`), front/back and L/R mirrored-duplication asymmetry drops, and shape swaps altering silhouette envelope.
  - **Cannot reliably detect from silhouettes alone**: Interior surface seams/grooves (`fused_geometry`), flat painted/textured details with no 3D relief, and facial/eye/mouth relief inside an unchanged head silhouette (handled by VLM + `analyze_clay_surface_relief()`).
- **Regression, Desktop GPU & Memory Verification**:
  - Offscreen pytest: **`67 passed, 1 skipped in 56.08s`** (`0` regressions).
  - Visible GPU desktop validation (`scripts/validate_phase3_desktop.py`): **`max_stall_ms=141.2 ms`, `stalls_over_250ms=0`, `gl_errors=0`** (`5` findings, `7.96s`, `mean_iou=0.9263`). Preserved `gui_freeze_dumps.log` traced the intermittent `2.15–3.38s` startup stall to `win.show()` → `GLViewportWidget.resizeEvent` (NVIDIA OpenGL 3.3 Core driver init right after heavy CUDA/llama.cpp runs).
  - Resource Envelope (37m40s Tier-3 run): load `8.37s` (`1,285.0 MiB` RSS post-load), peak `llama-server` RSS `9,693.1 MiB`, **peak RAM `23,766.2 / 31,841.8 MiB (74.6%)`** (`8,075.6 MiB` free), swap flat (`1,029.2 MiB`), peak VRAM `14,462.0 MiB` (`1,600 MiB` free), clean shutdown (`2,189 MiB` VRAM, `12,335 MiB` RAM, `0` orphans).
  - Schema & Speed: **`1` retry / `0` grammar fallbacks** across `17` unique assets (`220` Stage 1 obs, mean **`8.56s/img`** vs `10–17s/img` in `v4`); warm cache (`Treasure Chest`): `244.2s → 23.3s` (`s1=0.11s`, `32/32` hits, **`10.5×`**).
- **Deterministic-Only vs VLM-Only vs Hybrid Comparison (9 Unique Controlled Defect Assets + 4 Negative Controls)**:

| Engine / Mode | Unique-Defect TP | FP (non-rejected) | FN | Precision | Recall | F1 | Clean Controls (4) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Deterministic-Only (CV)** | `8` | `0` | `1` *(interior `fused_geometry`)* | **`100.0%`** | `88.9%` | **`94.1%`** | **`0/4` FP** |
| **VLM-Only (`obs_v5`, all non-rej)** | `7` | `10` | `2` | `41.2%` | `77.8%` | `53.8%` | `1` uncertain FP |
| **VLM-Only (`obs_v5`, confirmed)** | `2` | `3` | `7` | `40.0%` | `22.2%` | `28.6%` | `0/4` confirmed |
| **Hybrid (all non-rejected)** | **`9`** | `10` *(all VLM-only)* | **`0`** | `47.4%` | **`100.0%`** | `64.3%` | **`0` confirmed / `0` crit** |
| **Hybrid (confirmed-only)** | `3` | `3` | `6` | `50.0%` | `33.3%` | `40.0%` | **`0/4` confirmed** |

- **Fresh Unseen Tier-3 Holdout — Coverage vs Measured Localization Accuracy (`gt_masks` + `gt_metadata.json`)**:
  - **Coverage**: `12/12` (`100%`) bbox coverage, `12/12` (`100%`) 3D-projected or honest-missing tag.
  - **Measured Accuracy**: **`4/4` (`100%`)** on CV-backed detections (`t3_missing_arch_opening`: `f3d_ov=1.0`, `side_ok=True`; `t3_duplicated_rear_exhaust`: `rec=0.9855`, `f3d_ov=1.0`, `side_ok=True`; `t3_missing_lower_stabilizer`: `rec=0.9605`, `miss_hon=True`, `side_ok=True`) vs **`0/8` (`0%`)** on VLM-only items (**`4/12` = `33.3%`** overall).

### Selective Runs

```powershell
# Fast unit tests only
.\.venv\Scripts\python.exe -m pytest -v -m "not blender and not ui"

# Blender 5.2 end-to-end integration test only
.\.venv\Scripts\python.exe -m pytest -v -m blender

# UI smoke test only (offscreen)
$env:QT_QPA_PLATFORM = "offscreen"
.\.venv\Scripts\python.exe -m pytest -v -m ui

# Real desktop GPU OpenGL 3.3 Core validation (visible window, NVIDIA GPU)
Remove-Item Env:QT_QPA_PLATFORM -ErrorAction SilentlyContinue
.\.venv\Scripts\python.exe -m pytest -v tests/test_gl_desktop_validation.py
```

## 3. Verified Phase 2 Live GPU Benchmarks (RTX 4070 Ti SUPER, 16 GB VRAM)

Executed offline (`FORGE3D_STRICT_OFFLINE=1`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`) using `scripts/run_phase2_benchmarks.py` and rendered with `scripts/render_phase2_comparison.py`. All outputs are saved in `H:\Forge3D\Projects\Phase2_Asymmetric_Benchmark`.

| Benchmark (`seed=42`) | Views | Steps / Octree | Load (s) | Infer (s) | Mesh MC (s) | Total Gen (s) | Peak VRAM (MiB) | Verts | Tris | Non-Manifold | Degen Tris | Components | Watertight |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Original Test Object | — | Procedural | — | — | — | — | — | 482 | 940 | 0 | 0 | 6 | — |
| 1. Single-Image Balanced | 1 (`front`) | 30 / 256³ | 22.09\* | 13.41 | 13.21 | 26.62 | 5,310 | 126,498 | 252,988 | 0 | 29 | 2 | Yes |
| 2. 4-View Balanced | 4 (`F/L/B/R`) | 30 / 256³ | 22.75\* | 33.87 | 13.46 | 47.33 | 5,687 | 157,140 | 314,276 | 0 | 26 | 2 | Yes |
| 3. 4-View High | 4 (`F/L/B/R`) | 50 / 380³ | 22.03\* | 59.51 | 45.25 | 104.75 | 5,820 | 348,860 | 697,720 | 4 | 99 | 2 | No |

*\*OS page-cached reload time after unloading from VRAM; initial cold-from-disk load in the live probe measured `52.44s` (`4,918.5 MiB` resident).*

### Additional Live Verification Results
- **Strict Offline Verification**: External socket connection to `huggingface.co:443` actively blocked by `worker_server.py`; `0` files written to empty temp `HF_HOME` and `TORCH_HOME`.
- **Asymmetric Feature Orientation**: Front prow (`-Y`), rear dorsal fin (`+Y`), anatomical-left long cannon (`+X`), and anatomical-right low shield (`-X`) matched ground truth on both 4-view runs with zero rotation or mirroring. Single-image run matched front well but hallucinated a rear cone and round right-side cylinder due to occlusion.
- **Mid-Inference Cancellation & Recovery**: Requested cancel at step `5/30` (`elapsed=5.60s`), cleanly stopped at next step boundary in `1.325s` (`error_code='CANCELLED'`, `0` DB records saved), then immediately completed a follow-up `Draft` (`seed=99`, `83,668v / 167,336t`, `21.78s`) on the same worker.
- **Live Bugs Caught & Fixed**:
  1. `transformers 5.27.1` renamed `Dinov2Model` attention/SwiGLU keys relative to `model.fp16.safetensors` — fixed via lossless `_remap_dinov2_v4_to_v5` in `worker_server.py`.
  2. `blender_addon/forge3d_bridge/server.py` dropped idle sockets after `120s` (hit after `134s` during 4-View High generation) — fixed by ignoring `socket.timeout` on idle reads plus single `ConnectionError` reconnect retry in `src/forge3d/blender/protocol.py`.
  3. Viewport `Left`/`Right` camera preset yaw signs swapped in `src/forge3d/viewport/camera.py` to match anatomical `+X` Left / `-X` Right.

## 4. Phase 2.1 Visible Desktop Responsiveness Measurements (`scripts/validate_phase2_1_desktop.py`)

Measured on visible PySide6 + OpenGL 3.3 Core window (RTX 4070 Ti SUPER) with continuous `200ms` interactive orbiting and `GuiResponsivenessWatchdog` (`100ms` heartbeat, `2.0s` freeze threshold) using the real `Treasure Chest Test` 4-view references:

| Stage | Workflow | Peak VRAM | Mesh Density | Max Event-Loop Stall | Stalls > 250ms | Freeze Dumps | Blender Badge |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- |
| A | Open recovered `Treasure Chest Test` | — | 247,094v / 494,204t | **`78.0 ms`** | 0 | 0 | Disconnected |
| B | `Balanced` + Viewport Only | 5,687 MiB | 247,094v / 494,204t | **`173.3 ms`** | 0 | 0 | Disconnected |
| C | `Balanced` + Live Blender + Checkpoint | 5,687 MiB | 247,094v / 494,204t | **`95.1 ms`** | 0 | 0 | `Blender: Live` (1 obj, no Cube) |
| D | `High` + Live Blender + Checkpoint | 5,820 MiB | 546,072v / 1,092,156t | **`195.6 ms`** | 0 | 0 | `Blender: Live` (2 obj preserved) |

*Note: Immediately after Stage D completed, the validation script itself ran one raw synchronous `win.bridge.execute_tool("inspect_mesh")` directly on `MainThread` (outside `BackgroundTaskWorker`) against the `1.6M`-triangle combined scene, which the watchdog accurately caught and logged as a `2.13s` dump in `%APPDATA%\Forge3D\logs\gui_freeze_dumps.log` — confirming the watchdog operates in real time.*

## 5. Manual Phase 1 Verification Checklist

1. Launch via `launch_forge3d.bat` or `.\launch_forge3d.ps1`.
2. Confirm dark studio layout, resizable/collapsible Left, Right, and Bottom panels, and clean typography.
3. Verify Bottom Panel → **Hardware & VRAM** displays live RTX 4070 Ti SUPER VRAM, CPU %, and RAM %.
4. Create a new project in a test directory and verify folder scaffold & `project.db`.
5. Drag-and-drop or browse a reference image into **Front** and **Left** slots; confirm anatomical tooltip and editor dialog (crop, rotate, mirror, background removal, normalize).
6. Navigate to **Blender Connection** and verify Blender 5.2.3 LTS is detected.
7. Launch Blender in **Background Mode**, run the **Medieval Potion Bottle (8 Steps)** demo, verify live viewport updates after each step, test **Pause / Resume**, inspect mesh metrics, save/restore checkpoints, and compare Before/After checkpoint in the viewport.
8. Switch to **Live Mode** (verify safe checkpoint & relaunch opens visible Blender 5.2 with the potion bottle). Edit slightly, click **Sync Manual Edits**, and verify viewport updates.
9. Export `.glb` and `.blend` and confirm existing files in `H:\Blender Assets` are never overwritten.
10. Close Forge3D and confirm the Forge3D-owned Blender process exits cleanly without touching any unrelated Blender instance.

## 6. Milestone 4A.1 Hardening & Export Fidelity Verification (2026-12-26)

- **Offscreen Full Regression Suite**: **`88 passed, 1 skipped in 91.55s`** (`test_real_desktop_opengl_and_ui_validation` skipped offscreen).
- **Real-GPU OpenGL 3.3 Core Desktop (`tests/test_gl_desktop_validation.py`)**: **`3 passed in 6.30s`**.
- **Visible Desktop Validation (`scripts/validate_phase3_desktop.py`)**: **`max_stall_ms=224.9 ms`, `stalls_over_250ms=0`, `gl_errors=0`**, `0` orphaned `blender`/`llama-server` processes.
- **Tier 3 Hardened Validation (`scripts/run_phase4a_validation.py`, `PASS` in `405.25s`)**:

| Case | Category | Outcome | Status | Key Delta |
| --- | --- | --- | :---: | --- |
| `synthetic_mesh_integrity` | `defect_integrity` | `fully_repaired` | PASS | `degen:2->0, bad_n:16->0, g_loops:1->0, g_bd:4->0, g_comps:3->2, g_float:1->0` (`acc=4, rej=0`) |
| `t3_missing_arch_opening` | `defect_boolean_opening` | `fully_repaired` | PASS | `open:2->0, iou:0.825->0.975` |
| `t3_duplicated_rear_exhaust` | `defect_boolean_dup` | `improved_but_incomplete` | PASS | `iou:0.912->0.974` *(thin seam stub honestly flagged)* |
| `duplicated_asymmetry` | `defect_boolean_dup` | `improved_but_incomplete` | PASS | `iou:0.960->0.990` *(thin edge wafer honestly flagged)* |
| `gen_curved_arch_opening` | `generalization_curved_arch` | `fully_repaired` | PASS | `open:2->0, iou:0.890->0.996` (`acc=1, rej=0`) |
| `gen_angled_excess_fin` | `generalization_angled_fin` | `improved_but_incomplete` | PASS | `iou:0.978->0.991` *(flush stub honestly flagged)* |
| `gen_thin_protected_antenna_guard` | `generalization_thin_antenna_guard` | `fully_repaired` | PASS | `iou:0.938->0.980` *(thin antenna untouched)* |
| 8 Negative Controls | `negative_*` | `requires_human_review` | PASS (8/8) | `0` false edits, `0` AI-only edits |
| Pre-check + 6 Post-Edit Rollbacks + Timeout/Cancel/Crash + Restart Recovery | `rollback_test` / `recovery_test` | `rolled_back` | PASS (11/11) | Every targeted post-edit check fired (`protected_region_intact`, `no_unintended_new_components`, `no_self_intersection_regression`, `target_defect_improved`+`multiview_reference_consistent`, `multiview_reference_consistent`), byte-identical restore |
| `TreasureChest_T0_Smoke_Copy` | `real_mesh_t0_smoke` | `fully_repaired` | PASS | `degen:52->0, dup_v:8->0, bd:0->0, nm:0->0`, source SHA-256 unchanged |

- **Treasure Chest GLB Stage-by-Stage Export Fidelity (Disposable Copy)**:

| Stage | Bytes | Render V | Geom V | Faces | Degen | Bd Edges | NM | Normals Attr |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `Original GLB` | `8,896,364` | `247,094` | `247,086` | `494,204` | `52` | `0` | `0` | `False` |
| `Imported Blender (merge_v=True)` | — | `247,094` | `247,094` | `494,204` | `0` | `0` | `0` | `False` |
| `No-Op RT1 GLB (export_nrm=False)` | `8,896,328` | `247,094` | `247,086` | `494,204` | `52` | `0` | `0` | `False` |
| `No-Op RT2 GLB (export_nrm=False)` | `8,896,328` | `247,094` | `247,086` | `494,204` | `52` | `0` | `0` | `False` |
| `No-Op RT3 GLB (export_nrm=False)` | `8,896,328` | `247,094` | `247,086` | `494,204` | `52` | `0` | `0` | `False` |
| `Exported Repaired GLB` | `8,894,276` | `247,037` | `247,037` | `494,090` | `0` | `0` | `0` | `False` |
| `Reimported Repaired Blender` | — | `247,037` | `247,037` | `494,090` | `0` | `0` | `0` | `False` |
| `Repaired Re-Exported GLB` | `8,894,276` | `247,037` | `247,037` | `494,090` | `0` | `0` | `0` | `False` |

- **Standalone Embedded Report**: `milestone4a1_proof/milestone4a1_report.html` (`4.83 MB`, all PNGs base64-embedded).

## 7. Milestone 4B Protected Deformation, Multi-View Silhouette & Seam Cleanup Verification (2026-12-26)

- **Offscreen Full Regression Suite**: **`98 passed, 1 skipped in 99.85s`** (`test_real_desktop_opengl_and_ui_validation` skipped offscreen).
- **Phase 4B Tier 1 + Tier 2 Suite**: **`10 passed in 12.74s`** (`test_phase4b_unit.py`: 7; `test_phase4b_blender_integration.py`: 3, including FingerA/FingerB 5 mm gap isolation with FingerB moving exact `0.0`).
- **Real-GPU OpenGL 3.3 Core Desktop (`tests/test_gl_desktop_validation.py`)**: **`3 passed in 5.73s`**.
- **Visible Desktop Validation (`scripts/validate_phase3_desktop.py`)**: **`max_stall_ms=228.8 ms`, `stalls_over_250ms=0`, `gl_errors=0`**, `0` orphaned `blender`/`llama-server` processes.
- **Tier 3 Frozen Validation (`scripts/run_phase4b_validation.py --stage all`, `798.99s`, peak RSS `116.1 MiB`, code frozen before holdouts & real-world)**:
  - **Controlled Dev Deformation (9/11 `fully_repaired`, `worst_v=+0.000`, `locked_disp=0.000000`; 2 honestly kept baseline)**:
    - Passed: `def_oversized_protrusion` (`0.965→0.978`), `def_curved_silhouette` (`0.960→0.965`), `def_outward_bulge` (`0.961→0.967`), `def_inward_dent` (`0.967→0.981`), `def_incorrect_taper` (`0.801→0.813`), `def_distorted_curved_horn` (`0.873→0.898`), `def_distorted_tail` (`0.902→0.910`), `def_thin_protected_neighbor` (`0.946→0.955`), `def_nearby_disconnected_surfaces` (`0.827→0.852`).
    - Kept baseline (strict safety gates): `def_undersized_protrusion` (`self_intersection` `19→38..53`), `def_hard_mechanical_edges` (`min_shrink < 0.35`).
  - **Negative Controls & Conflict/Perspective Guards (4/4 PASS)**: `neg_4b_intentional_asymmetry`, `neg_4b_conflicting_multiview` (declined opposite-sign), `neg_4b_ambiguous_perspective` (declined), `neg_4b_already_correct`.
  - **Milestone 4A.1 Residual Seam Cleanup (3/3 PASS)**: `t3_duplicated_rear_exhaust` (**`fully_repaired`**, `0.912→0.991`, `3.0%` rem, `lock=0.0`), `duplicated_asymmetry` (**`fully_repaired`**, `0.960→0.993`, `5.1%` rem, `lock=0.0`), `gen_angled_excess_fin` (`improved_but_incomplete`, `0.978→0.991`, tiny 6 mm stub).
  - **7 Deliberately Unsafe Candidate Rollbacks (7/7 PASS)**: excessive displacement, locked-region movement, real `triangle inversion (82)`, new self-intersection/component, surface collapse, cross-view regression, excessive cumulative drift.
  - **Fresh Holdout Suite (code frozen, reported separately — 2/4 `fully_repaired`, 2/4 kept baseline)**:
    - Passed: `holdout_mechanical_flange_dent` (`0.972→0.984`, `worst_v=+0.000`, `lock=0.0`), `holdout_close_fingers_isolation` (`0.818→0.866`, `worst_v=+0.000`, adjacent finger `0.000000`).
    - Kept baseline: `holdout_organic_shoulder_bulge` (`iou_d=0.000`), `holdout_curved_blade_taper` (`stretch=3.45..4.56 > 2.5`).
  - **Real-World Read-Only Audit & Disposable-Copy Benchmarks (`all_originals_intact=True`)**:
    - `Treasure Chest Test` *(disposable copy)*: `import=1.06s`, `mask=4.75s` (`16,721` masked v), `mean_iou=0.926`, `elig_t1=0`.
    - `Drake Creature Test` *(disposable copy, dense 771k-vert mesh)*: `import=3.59s`, **`mask=17.03s`** (`82,302` masked v), `mean_iou=0.886`, `elig_t1=0`.
    - `Scout Human Test` *(read-only)*: `79,974v / 159,948t`, 4 refs.
    - `Scout Head Test` *(read-only)*: `287,012v / 573,964t`, 4 refs.
- **Standalone Embedded Report**: `milestone4b_proof/milestone4b_report.html` (`4.17 MB`, 14 frozen-camera PNG panels base64-embedded).

## 8. Milestone 4C Honest Completion Criteria, Iterative Refinement & Supervised Proposals Verification (2026-12-26)

- **Offscreen Full Regression Suite**: **`107 passed, 1 skipped in 124.10s`** (`test_real_desktop_opengl_and_ui_validation` skipped offscreen).
- **Phase 4C Tier 1 + Tier 2 Suite**: **`9 passed in 5.56s`** (`test_phase4c_unit.py`: 7; `test_phase4c_blender_integration.py`: 2).
- **Real-GPU OpenGL 3.3 Core Desktop (`tests/test_gl_desktop_validation.py`)**: **`3 passed in 6.75s`**.
- **Visible Desktop Validation (`scripts/validate_phase3_desktop.py`)**: Cold run right after pytest recorded one transient `max_stall_ms=253.1 ms` (`stalls_over_250ms=1`, `gl_errors=0`); warm re-run passed **`max_stall_ms=221.2 ms`, `stalls_over_250ms=0`, `gl_errors=0`** (`5` findings, `8.27s`, `mean_iou=0.9263`), `0` orphaned `blender`/`llama-server` processes.
- **Tier 3 Frozen Validation (`scripts/run_phase4c_validation.py --stage all`, `3,364.41s`, peak RSS `124.7 MiB`, `all_originals_intact=True`, `ai_only_authorized_count=0`)**:
  - **4B Re-Evaluation Under Strict 4C Criteria**: **All `11/11`** prior 4B `fully_repaired` claims honestly reclassified → `improved_but_incomplete` (`8.4%–44.4%` target discrepancy resolved).
  - **4B Dev Suite (Iterative 4C — `3/11` `fully_repaired`, `7/11` `improved_but_incomplete`, `1/11` `unchanged`, `locked_disp=0.000000` on all)**:

| Case | Outcome | IoU Delta | Resolved | Iters | Notes / Unmet Criteria |
| --- | --- | --- | ---: | ---: | --- |
| `def_incorrect_taper` | `fully_repaired` | `0.801→0.984 (+0.183)` | `92.9%` | 2 | converged |
| `def_outward_bulge` | `fully_repaired` | `0.961→0.991 (+0.030)` | `84.2%` | 3 | converged |
| `def_curved_silhouette` | `fully_repaired` | `0.960→0.990 (+0.030)` | `84.1%` | 2 | converged |
| `def_oversized_protrusion` | `improved_but_incomplete` | `0.965→0.991 (+0.025)` | `77.5%` | 5 | `wall_budget(222.8s)`, `faceting(+60>4)` |
| `def_distorted_curved_horn` | `improved_but_incomplete` | `0.873→0.971 (+0.098)` | `81.9%` | 5 | `p90=0.0254`, `excess=2.18%`, `faceting(+5>4)` |
| `def_distorted_tail` | `improved_but_incomplete` | `0.902→0.970 (+0.068)` | `73.8%` | 5 | `res<75%`, `p90=0.0180`, `excess=4.02%` |
| `def_nearby_disconnected_surfaces` | `improved_but_incomplete` | `0.827→0.971 (+0.144)` | `88.8%` | 5 | `missing=2.40%`, `faceting(+9>4)` |
| `def_thin_protected_neighbor` | `improved_but_incomplete` | `0.946→0.977 (+0.031)` | `66.4%` | 5 | `res<75%`, `p90=0.0332`, `ex=1.92%`, `mi=2.06%` |
| `def_inward_dent` | `improved_but_incomplete` | `0.967→0.982 (+0.015)` | `50.0%` | 3 | oscillation stop, `faceting(+9>4)` |
| `def_hard_mechanical_edges` | `improved_but_incomplete` | `0.940→0.960 (+0.020)` | `40.5%` | 5 | `wall_budget(218.8s)`, `faceting(+33>4)` |
| `def_undersized_protrusion` | `unchanged` | `0.951` (baseline) | `0.0%` | 3 | no candidate passed mandatory gates |

  - **Negative Controls (`4/4 PASS`)**: `neg_4b_intentional_asymmetry` (`0.993`), `neg_4b_conflicting_multiview` (`0.964`, declined opposite-sign), `neg_4b_ambiguous_perspective` (declined), `neg_4b_already_correct` (`0.995`).
  - **4B Holdouts Re-Tested (Regression — `2/4` `fully_repaired`, `2/4` `improved_but_incomplete`)**: `holdout_curved_blade_taper` (`0.770→0.989`, `95.6%`, `it=2`, `fully_repaired`), `holdout_close_fingers_isolation` (`0.818→0.976`, `92.7%`, `it=5`, `fully_repaired`), `holdout_organic_shoulder_bulge` (`0.958→0.985`, `67.9%`, `it=4`), `holdout_mechanical_flange_dent` (`0.972→0.983`, `46.1%`, `it=4`).
  - **4A.1 Residual Seam Cleanup (`2/3` `fully_repaired`, `1/3` `improved_but_incomplete`)**: `t3_duplicated_rear_exhaust` (`0.912→0.991`), `duplicated_asymmetry` (`0.960→0.993`), `gen_angled_excess_fin` (`0.978→0.991`).
  - **Unsafe Rollbacks (`6/6 PASS`)**: excessive displacement, locked-region movement, `triangle inversion (82)`, new component/SI, surface collapse, cross-view regression — all byte-identically restored.
  - **Fresh Unseen 4C Holdouts (code frozen, reported separately — `2/7` `fully_repaired`, `5/7` `improved_but_incomplete`)**:

| Case | Outcome | IoU Delta | Resolved | Iters | Notes / Unmet Criteria |
| --- | --- | --- | ---: | ---: | --- |
| `h4c_tapered_spike_swell` | `fully_repaired` | `0.769→0.990 (+0.221)` | `96.2%` | 2 | converged |
| `h4c_multi_defect_twin_bulge_dent` | `fully_repaired` | `0.957→0.990 (+0.034)` | `84.4%` | 2 | converged |
| `h4c_adjacent_tubes_close` | `improved_but_incomplete` | `0.811→0.978 (+0.167)` | `93.3%` | 6 | `missing=2.08%>1.5%` |
| `h4c_organic_hip_bulge` | `improved_but_incomplete` | `0.964→0.988 (+0.025)` | `73.2%` | 6 | `res<75%`, `p90=0.0328` |
| `h4c_mechanical_housing_dent` | `improved_but_incomplete` | `0.975→0.989 (+0.014)` | `66.6%` | 3 | oscillation stop, `faceting(+11>4)` |
| `h4c_curved_antler_bend` | `improved_but_incomplete` | `0.906→0.958 (+0.052)` | `64.8%` | 2 | stopped on `front_vs_left_opposite_sign` |
| `h4c_thin_vane_protected_neighbor` | `improved_but_incomplete` | `0.952→0.965 (+0.014)` | `36.2%` | 4 | `res<75%`, `p90=0.0664`, `ex=4.50%` |

  - **Real-World Supervised Proposals (`suggest_only`, 0 real edits, all 4 sources SHA-256 intact)**: `Treasure Chest Test` (`iou=0.926`, proposal cards), `Drake Creature Test` (`iou=0.886`, proposal cards), `Scout Human Test` (`79,974v/159,948t`, 4 refs, read-only), `Scout Head Test` (`287,012v/573,964t`, 4 refs, read-only).
- **Standalone Embedded Report**: `milestone4c_proof/milestone4c_report.html` (`11.63 MB` / `12,194,894 B`, all PNGs base64-embedded).

## 9. Milestone 4C.1 Surface Quality, Evaluation Integrity, Performance & Real-World Readiness Verification (2026-12-26)

- **Offscreen Full Regression Suite**: **`115 passed, 1 skipped in 147.90s`** (`test_real_desktop_opengl_and_ui_validation` skipped offscreen).
- **Phase 4C + 4C.1 Tier 1 + Tier 2 Suite**: **`17 passed in 19.69s`**.
- **Real-GPU OpenGL 3.3 Core Desktop (`tests/test_gl_desktop_validation.py`)**: **`3 passed in 7.95s`**.
- **Visible Desktop Validation (`scripts/validate_phase3_desktop.py`)**: **`max_stall_ms=227.2 ms`, `stalls_over_250ms=0`, `gl_errors=0`** (`5` findings, `8.75s`, `mean_iou=0.9263`), `0` orphaned `blender`/`llama-server` processes.
- **Profiler Comparison (`scripts/profile_phase4c_bottlenecks.py`, `def_incorrect_taper`, `def_outward_bulge`, `h4c_multi_defect_twin_bulge_dent` + `Treasure Chest Test` copy)**:

| Bucket | Baseline (s) | Base % | Post-Opt (s) | Post % | Speedup / Δ |
| --- | ---: | ---: | ---: | ---: | --- |
| `blender_init` | `2.24` | `1.0%` | `4.48` | `3.7%` | `+2.24s` *(2nd persistent bridge)* |
| `mesh_import_export` | `2.67` | `1.2%` | `6.02` | `5.0%` | `+3.35s` |
| `rendering` | **`191.85`** | **`86.1%`** | **`84.46`** | **`70.4%`** | **`2.27× faster`** |
| `geometric_analysis` | `2.63` | `1.2%` | `3.91` | `3.3%` | `+1.28s` |
| `evaluation` | `22.83` | `10.2%` | `20.69` | `17.3%` | `1.10× faster` *(+3D quality/cavity)* |
| `checkpoint_persistence` | `0.67` | `0.3%` | `0.35` | `0.3%` | **`1.93× faster`** |
| **Total Wall Time** | **`228.92s`** | — | **`121.12s`** | — | **`1.89× faster`** |

- **Tier 3 Frozen Validation (`scripts/run_phase4c1_validation.py --stage all`, `1,592.01s` vs 4C's `3,364.41s` = `2.11×` faster; peak tree RSS `4,414.7 MB`, VRAM `3,378 MB`, `all_originals_intact=True`, `ai_only_authorized_count=0`)**:
  - **Key Outcome Shifts vs 4C**: `def_distorted_tail` → **`fully_repaired`** (`0.902→0.983`, `83.8%`, `fac=+1`, `cav=0.00`); `holdout_organic_shoulder_bulge` → **`fully_repaired`** (`0.958→0.989`, `80.6%`, `fac=+0`, `cav=0.00`); `h4c_multi_defect_twin_bulge_dent` honestly reclassified → `improved_but_incomplete` (`0.957→0.989`, `79.7%`, `fac=+0`, `cav=0.25`, **`unresolved_individual_defects(1/2)`**); `def_hard_mechanical_edges` `fac=+0` (down from `+33`); `def_oversized_protrusion` `0.965→0.988`, `fac=+29` (down from `+60`), `cav=0.00`; `holdout_close_fingers_isolation` `0.818→0.988` (`96.3%`, `fac=+0`, `cav=0.00`).
  - **Negative Controls / Rollbacks / Residuals**: **`4/4`** negative controls PASS, **`6/6`** unsafe rollbacks PASS, **`2/3`** residual seam cases `fully_repaired` (`1/3` `improved_but_incomplete`).
  - **Fresh Unseen 4C.1 Holdouts (code frozen, reported separately — `4/4` `improved_but_incomplete`)**:
    - `h4c1_dual_asymmetric_bulge_dent`: `0.959→0.990 (+0.031)`, `77.2%`, `fac=+0`, `cav=0.30` *(cavity gate caught shallow pocket)*
    - `h4c1_beveled_bracket_protrusion`: `0.951→0.973 (+0.022)`, `49.4%`, `fac=+2`, `cav=0.00` *(beveled bracket untouched)*
    - `h4c1_s_curved_tail_twist`: `0.923→0.974 (+0.051)`, `72.8%`, `fac=+4`, `cav=0.00`
    - `h4c1_nested_collar_gap_isolation`: `0.812→0.925 (+0.113)`, `61.3%`, `fac=+18`, `cav=1.00` *(collar locked `0.000000`)*
  - **Real-World Disposable-Copy `T0` Hygiene & Export Fidelity**:
    - `Treasure Chest Test`: **`PASS`** (`8,896,364→8,894,276 B`, `rv: 247,094→247,037`, `deg: 52→0`, `bd: 0→0`, `nrm_ok=True`)
    - `Drake Creature Test`: **`PASS`** (`27,776,952→27,738,456 B`, `rv: 771,564→770,501`, `deg: 1,022→5`, `bd: 0→0`, `nrm_ok=True`)
    - All 4 source assets (`Treasure Chest Test`, `Drake Creature Test`, `Scout Human Test`, `Scout Head Test`) SHA-256 byte-identical.
- **Standalone Embedded Report**: `milestone4c1_proof/milestone4c1_report.html` (`19.40 MB`, all PNGs base64-embedded).

## 10. Milestone 4D Interactive Refine Studio, Live Blender Sync & Resource Management Verification (2026-12-26)

- **Tier 1 (`tests/test_phase4d_unit.py`)**: **`7 passed in 1.81s`** (offscreen).
- **Tier 2 (`tests/test_phase4d_blender_integration.py`)**: **`2 passed`** (real headless Blender 5.2 `Forge3D_Refined` sync/conflict block/pull preserving `UserKeepCube`, and `ManagedRenderWorker` safe boundary-only recycling).
- **Tier 4 Offscreen Full Regression Suite**: **`124 passed, 1 skipped in 155.91s`** (`test_real_desktop_opengl_and_ui_validation` skipped offscreen).
- **Real-GPU OpenGL 3.3 Core Desktop (`tests/test_gl_desktop_validation.py`)**: **`3 passed in 7.78s`**, `0` orphan `blender`/`llama-server` processes.
- **Tier 3 Real-GPU Visual Acceptance (`scripts/run_phase4d_validation.py`, `PASS`, `166.61s`, `max_stall_ms=995.2 ms`, `stalls_over_250ms=0`, `gl_errors=0`, `orphans=[]`)**:

| Check | Status | Measured Detail |
| --- | :---: | --- |
| `drake_tail_shift_classification` | PASS | `class=contour_deviation, op=deform_localized_region, tier=T2` (paired Red+Blue shift, NOT trimming) |
| `drake_t0_hygiene_preview_accept` | PASS | Accepted `T0` checkpoint `ckpt_076982be85ef` (`deg 1022→5 · dup 95→0`) |
| `stale_approval_rejected` | PASS | `can_accept=False`, `proposal_stale:active_mesh_changed_reinspect_required` |
| `blender_disconnect_recovery` | PASS | `state=disconnected, connected=False, checkpoints_intact=3` |
| `blender_refined_sync_conflict_pull` | PASS | `synced=True, conflict_blocked=True, pulled=blender_manual_20261226_185132.glb` |
| `managed_render_worker_recycle` | PASS | `peak_rss=870.84MB, recycles=1, last_reason=validation_recycle_proof` |
| `return_to_original_preserves_history` | PASS | `timeline_entries=3`, returned to `20261226_021211_hunyuan3d-2mv_c1_s42_b7a4dc.glb` |
| `chest_t0_hygiene_accept` | PASS | `accepted=True` (`deg 52→0`) |
| `procedural_t2_approval_reject_safety_gate` | PASS | `fixture=t3_missing_arch_opening`, rejected preview left SHA unchanged (`rejections=1`), retry honestly blocked by non-bypassable `no_residual_slivers_regression:excessive new high-aspect sliver triangles in target region` |
| `app_restart_persistence` | PASS | Reloaded 3 timeline checkpoints + Drake 771k/1.54M mesh + aligned protected box |
| `originals_sha256_intact` | PASS | `drake_intact=True (42 files), chest_intact=True (21 files)` |
| `opengl_zero_errors` | PASS | `gl_errors=[]` |
| `zero_orphan_processes` | PASS | `orphans=[]` |

- **Standalone Embedded Report**: `milestone4d_proof/milestone4d_report.html` (`4.53 MB`, 14 real application screenshots base64-embedded).
