# Forge3D — Phase 3 Closure Review & Phase 4 Architectural Plan

**Status**: **Milestones 4A, 4A.1, 4B, 4C & 4D Implemented & Verified**  
**Last Updated**: 2026-12-26  
**Selected Direction**: **Deterministic-First Hybrid Inspection & Transactional Refinement Architecture**  
**Target Hardware**: Windows 11 · AMD Ryzen 9 7900X · NVIDIA RTX 4070 Ti SUPER (16 GB VRAM) · 32 GB DDR5 · Blender 5.2.3 LTS

> [!IMPORTANT]
> **Milestones 4A, 4A.1, 4B & 4C** (transactional refinement loop, Authority Gate, `WorkingCopySandbox`, `RepairTransaction`, guarded Blender 5.2 repair/deformation/relaxation ops, GLB export fidelity & manifold-safe degenerate collapse, render-vs-geometric topology separation, geodesic vertex-group masks, DT-gradient multi-view silhouette & tube-slice correction, strict 8-gate `DeformationCompletionCriteria`, bounded multi-step `IterativeDeformationRunner`, supervised `suggest_only` real-world proposal cards, frozen-camera standalone embedded HTML proofs, SQLite `refinement_runs`/`refinement_steps`, and crash recovery) are **complete and verified** (`107 passed, 1 skipped` + `3/3` real-GPU pytest, warm desktop `max_stall_ms=221.2 ms`, `0` GL errors, `0` orphans). Re-evaluating Milestone 4B under strict 4C criteria honestly reclassified all 11/11 prior `fully_repaired` claims to `improved_but_incomplete`; under iterative 4C: **3/11** 4B dev `fully_repaired`, **2/4** 4B holdouts `fully_repaired`, **2/3** residual seam cases `fully_repaired`, **6/6** unsafe rollbacks, **2/7** fresh unseen 4C holdouts `fully_repaired` (`5/7` honest `improved_but_incomplete`). Milestone 4D remains pending explicit user approval.

---

## 1. Phase 3 Readiness Classification

Do **not** describe the entire Phase 3 inspection stack as production-ready based solely on controlled synthetic benchmarks. Each layer carries a distinct readiness level:

| Layer | Status | What Is Implemented & Verified | Measured Limits / Caveats |
| --- | --- | --- | --- |
| **A. Deterministic Mesh Integrity Inspection** (`src/forge3d/inspection/geometry.py`) | **Implemented & Validated** *(Production-Ready for Measurement)* | Pure NumPy `O(F)` / `O(F log F)` topology engine (zero SciPy fallback freeze): vertex/face/tri counts, non-manifold edges, boundary edges/loops, degenerate tris, NaN/Inf coords, near-duplicates, Union-Find connected components, floater heuristic, inconsistent winding, watertight/volume, aspect ratios, polygon density, bounded self-intersection/thin-region/curvature checks, and exact vertex/face index selections. | Disconnected components can be intentional (accessories, eyes, armor plates); open shells can be intentional (cloth, glass, vessels). Cleanup requires explicit safety guards — measurement alone never authorizes deletion. |
| **B. Deterministic Reference & Silhouette Inspection** (`src/forge3d/inspection/comparison.py`, `regions.py`) | **Implemented & Validated** *(Strong on Outer Envelope; Limited on Interior)* | Multi-start body-anchored isotropic registration (`isotropic_multistart_iou`, uniform scale + translation only, zero warping), distance-transform thickness filtering, canonical anatomical-side tagging (`+X` left, `-X` right), interior negative-space hole diffing (`filled_opening` / `extra_opening`), independent front/back + L/R asymmetry axes, clay-only depth/normal relief helper (`analyze_clay_surface_relief`), and depth-aware 2D→3D projection. **`100.0%` precision, `88.9%` recall (`8/9`) on controlled procedural defects, `0/4` clean-control FPs, `4/4` (`100%`) measured GT localization accuracy on fresh Tier-3 holdout (`f3d_ov=1.0`, `rec=0.96–0.99`, `side_ok=4/4`).** | Requires orthographic or low-perspective aligned references; cannot detect interior surface defects that leave outer silhouettes unchanged (e.g., `fused_geometry`, smoothed eyes/nose/mouth, missing wooden plank grooves, flat paint details). Real-world multiview photos with mild pose/perspective offsets (`Treasure Chest`, `Scout Human`) still produce modest silhouette discrepancy regions (`IoU=0.886–0.943`). |
| **C. AI-Assisted Semantic Inspection** (`src/forge3d/vision/observe_compare.py`, `Qwen3-VL-8B-Instruct Q8_0`) | **Implemented & Experimentally Evaluated** *(Advisory-Only — NOT Repair-Authoritative)* | Local loopback `llama.cpp` server (`--load-mode none`, `-c 16384`, `mmproj_offload=True`, random 256-bit `--api-key`), isolated single-image Stage 1 (`obs_v5`), domain-neutral `PROP`/`PRECISION` slots + anatomical `CHARACTER`/`ORGANIC` slots + extensible `extra_components`, post-Stage-1 reference component inventory, observed-description Stage 3 neutral probes, content-addressed `ObservationCache` (`10.5–21.4×` warm speedup), `99.5%` first-try JSON compliance (`1` retry / `0` fallbacks across `220` obs), and peak RAM `74.6%` (`23,766 MiB`, `8.08 GiB` free). Detected interior `fused_geometry`, Drake claws/eyes/scales, Scout Head eyelid fusion, and `t3_duplicated_rear_exhaust` count mismatch. | **Not reliable enough to drive autonomous edits**: `41.2%` non-rejected precision (`40.0%` confirmed-only), `22.2%` confirmed-only recall on controlled assets, **`0/8` GT localization accuracy on Tier-3 holdout VLM-only items** (loose/misplaced bboxes), misses fine real-world cues inconsistently (missed duplicated chest gemstone in `v5` though caught in `v4`; missed `t3_missing_arch_opening`), and averages `8.56s/img` cold Stage 1. |
| **D. Hybrid Evidence Aggregation** (`src/forge3d/inspection/hybrid.py`, `job_runner.py`) | **Implemented & Validated as Non-Erasure Advisory Framework** | Combines Channel A (geometry), Channel B (CV discrepancies), Channel C (isolated VLM), and Channel D (targeted probes) across `quick_deterministic`, `standard_hybrid`, and `deep_comprehensive` tiers. Cross-view clusters opposite views (`front`↔`back`), preserves strong mathematical discrepancies even under VLM disagreement, filters unconfirmed outer-silhouette claims on spotless controls, and logs provenance per channel. **`100.0%` (`9/9`) all-non-rejected recall across controlled defect classes, `0` confirmed / `0` critical FPs on all 4 negative controls (`0` total on 3/4).** | Aggregate non-rejected precision is **`47.4%`** solely because all `10` FPs are uncorroborated VLM-only findings. Requires formal **Phase 4 Authority Gating** (§2) before connecting to any mesh-modifying tool. |
| **E. Autonomous Repair Authorization** (`src/forge3d/inspection/agent_interface.py`, `src/forge3d/tools/registry.py`) | **Not Implemented** *(Intentionally Gated)* | Read-only helper interfaces exist (`select_highest_priority_defect`, `select_affected_region`, `evaluate_before_after`, `detect_regression`, `identify_reconstruction_candidates`, `CorrectionAttemptTracker`). Planned Blender tool names (`sculpt_draw`, `sculpt_grab`, `voxel_remesh`, `boolean_operation`, `separate_components`, `remove_doubles`, etc.) are registered with `implemented_in_phase1=False`. | Zero autonomous geometry modification, transactional rollback, protected-region locking, or approval-mode execution exists yet. |

### Preserved Benchmark Evidence Baseline
- **Audit reconciliation (`v4`)**: `33` unique findings across 13 unique assets (`15` confirmed, `18` uncertain; `37` entries across 4 JSON sections due to 2 repeated negative controls; prior `27` was an arithmetic error). Full tables preserved in [TESTING.md](file:///d:/Forge3D/TESTING.md#L106-L169).
- **Frozen `v5` Tier-3 validation (9 controlled defect assets + 4 negative controls)**:
  - Deterministic-Only (CV): `TP=8, FP=0, FN=1` → **`P=100.0%, R=88.9%, F1=94.1%`**, `0/4` control FPs.
  - VLM-Only (`obs_v5`, all non-rejected): `TP=7, FP=10, FN=2` → `P=41.2%, R=77.8%, F1=53.8%`; confirmed-only: `TP=2, FP=3, FN=7` → `P=40.0%, R=22.2%, F1=28.6%`.
  - Hybrid (all non-rejected): `TP=9, FP=10, FN=0` → `P=47.4%, R=100.0%, F1=64.3%`; confirmed-only: `TP=3, FP=3, FN=6` → `P=50.0%, R=33.3%, F1=40.0%`.
  - Fresh Tier-3 Holdout localization accuracy: **`4/4` (`100%`)** on CV-backed detections vs **`0/8` (`0%`)** on VLM-only items (`12/12` coverage).
- **Real-world baseline & stability**: `67 passed, 1 skipped` pytest; desktop `max_stall_ms=141.2 ms`, `0` runtime stalls > 250ms, `0` GL errors; peak RAM `74.6%`, peak VRAM `14,462 MiB`, `0` orphaned processes.

### Remaining Phase 3 Maintenance Items *(Non-Blocking, Can Run Alongside 4A–4B)*
1. **Multi-view / CV corroboration tag for VLM-only findings**: Prevent single-view uncorroborated `count_mismatch` / `missing_component` claims from ever crowding the default Inspect view (keep accessible under an "AI Observations" filter).
2. **Perspective-mismatch alignment guard**: Detect strong perspective foreshortening between handheld/AI-concept references and orthographic renders so CV confidence degrades gracefully before marking a discrepancy repair-eligible.
3. **Cold-start OpenGL context notice**: Preserve `gui_freeze_dumps.log` and document the intermittent `2.15–3.38s` `win.show()` → `GLViewportWidget.resizeEvent` NVIDIA driver init stall after heavy CUDA sessions (no code workaround required unless it worsens).
4. **Stage 1 latency**: Current mean is `8.56s/img` cold (`0.11s` cached); future optimization should focus on selective view triggering (only run VLM on views/crops where CV or geometry indicates risk, or on explicit user Deep Inspection).

---

## 2. Deterministic-First Authority Model

Future autonomous or semi-autonomous refinement **must** enforce a strict evidence hierarchy. Model self-reported confidence (`0.0–1.0`) is **never** sufficient to authorize a mesh edit.

### 2.1 Three Formal Evidence Tiers

| Tier | Name | Qualifying Criteria | Repair Eligibility | UI Visibility |
| --- | --- | --- | --- | --- |
| **Tier 1** | **Verified Defect** | Supported by **validated deterministic measurement**: (a) exact mesh topology index set (`measured_geometry`: degenerate tris, duplicate verts, non-manifold edges, inconsistent winding, NaN/Inf), OR (b) high-confidence aligned CV discrepancy (`alignment_confidence >= 0.72`, thickness-filtered, `area_ratio >= 0.04`, and corroborated across ≥2 views, negative-space opening, or asymmetry drop), OR (c) human reviewer explicitly set `status=CONFIRMED`. | **Eligible** *(subject to operation risk tier, localization accuracy gate, and user approval mode)* | Primary Defects list (eligible badge) |
| **Tier 2** | **Suspected Defect** | Meaningful discrepancy needing independent verification: single-view CV discrepancy without multi-view/asymmetry corroboration, low-confidence alignment (`0.50–0.72`), ambiguous floater islands (may be intentional), or CV-vs-VLM disagreement. | **Blocked from Auto-Repair** *(may trigger targeted close-up inspection, additional views, or human prompt)* | Suspected / Needs Verification list |
| **Tier 3** | **AI Observation** | Uncorroborated `Qwen3-VL` semantic finding (no deterministic topology or CV silhouette backing, or VLM-only `count_mismatch`/`missing_component`/`fused_geometry`/`lost_surface_detail`). | **NEVER Eligible for Autonomous Repair** *(advisory only; always preserved verbatim so human artists never lose insight)* | AI Observations drawer (never deleted) |

> [!CAUTION]
> **Hard Architectural Rule**: An **AI-only finding** (`Tier 3`) must **never** independently authorize a destructive geometry modification. A human artist **may** promote an AI Observation to `Tier 1 (human_confirmed)` after visual inspection — at which point the exact target region and risk-tier approval gate still apply.

### 2.2 Decoupling Confidence, Evidence Quality, Localization Accuracy & Repair Eligibility

These four properties must be stored and evaluated **independently** (never collapsed into one number):

| Property | Definition | Example |
| --- | --- | --- |
| **Confidence** (`float 0..1`) | Internal score of a detector (e.g., VLM softmax/self-report or alignment IoU score). | VLM says `confidence=0.92` on a chest ornament. *High confidence does NOT equal high evidence quality!* |
| **Evidence Quality** (`measured_exact` / `cv_corroborated` / `cv_single_view` / `ai_semantic_only` / `human_confirmed`) | Provenance class measuring how objective and repeatable the signal is. | `measured_exact` (exact edge indices) > `cv_corroborated` (2-view aligned masks + asymmetry) > `ai_semantic_only` (single-image LLM claim). |
| **Localization Accuracy Class** (`exact_indices` / `cv_mask_anchored` / `projected_depth_verified` / `coarse_bbox_only` / `unlocalized`) | Reliability of the 2D/3D spatial anchor. | Tier-3 holdout showed `cv_mask_anchored` achieved **`100%`** GT accuracy vs **`0%`** on VLM `coarse_bbox_only` anchors. |
| **Repair Eligibility** (`bool` + `blocking_reasons[]`) | Computed deterministically from Tier + Localization + Risk Tier + User Approval Mode + Attempt Budget. | `eligible=False` if `tier != VERIFIED`, OR `localization not in (exact_indices, cv_mask_anchored, projected_depth_verified)`, OR `target_is_stalled`, OR `approval_mode` blocks risk tier. |

### 2.3 Defect Consolidation (`DefectCluster`)
To prevent counting or repairing the same physical defect multiple times across views (`front` + `back`), passes, or channels (`CV` + `VLM` + `Geometry`), Phase 4 introduces a **`DefectCluster`** schema before proposing any repair:
- **Clustering keys** (same physical defect → 1 target):
  1. Exact geometry defect type (global/component index overlap ≥ 0.50).
  2. Opposite orthographic views (`front`↔`back` or `left`↔`right`) with compatible defect class (`missing_*`, `excess_*`, `filled_opening`), matching `anatomical_side`, and vertical `[y0, y1]` overlap ≥ 0.55.
  3. Same view with 2D bbox IoU ≥ 0.25 and compatible defect class (deterministic CV anchor wins as primary localization; VLM text enriches semantic description!).
- **Non-lossy preservation**: Losing/merged findings are attached inside `cluster.linked_finding_ids` and `cluster.ai_notes` — **nothing is silently dropped**.
- **One target = one repair transaction**: Repair attempts, checkpoints, and `CorrectionAttemptTracker` stall counters are keyed to `cluster.cluster_id` + `mesh_version_id`.

---

## 3. Phase 4 Staged Architectural Plan

### 3.1 Existing Infrastructure vs New Phase 4 Components

| Capability | Already Exists (Phases 1–3E) | New in Phase 4 |
| --- | --- | --- |
| **Immutable original generated assets** | Raw AI outputs stored untouched in `meshes/generated_raw/` | Hard read-only enforcement in `RefinementEngine` (SHA-256 verified before & after every run; write operations reject raw paths) |
| **Independent working copies** | Basic `cleaned` working copy during Phase 2 validation | Dedicated `WorkingCopySandbox` (`meshes/refinement_work/<run_id>/step_XX.glb` + `.blend`), auto-pruned on reject |
| **Automatic Blender checkpoints** | `save_checkpoint` / `restore_checkpoint` IPC + SQLite `checkpoints` | Automated pre-edit & post-accept `.blend` snapshots tagged with `run_id`, `step_id`, `cluster_id`, and metrics delta |
| **Transactional geometry operations** | Allowlisted `ToolRegistry` + Pydantic validation | `RepairTransaction` context manager: `create copy → apply mask → save pre-ckpt → run tool → export → reinspect → verify → commit or rollback` |
| **Localized mesh editing** | Whole-object `bevel`, `subdivide`, `decimate`, `smooth_normals`, `recalculate_normals` | Pure `bmesh`/Blender-5.2 masked ops: `remove_doubles`, `clean_degenerate`, `fill_small_holes`, `remove_small_floaters`, `localized_boolean_op`, `separate_components`, `localized_smooth` |
| **Region masks & protected geometry** | `AssetRegion` + depth-aware `affected_face_indices` / `affected_vertex_indices` | Blender vertex groups (`Forge3D_Target_<id>`, `Forge3D_Lock_<id>`) + invariance checker measuring displacement & silhouette delta outside target mask |
| **Before-and-after render comparisons** | Standardized 10-angle Blender render cache + Phase 3B+ CV overlays | Paired `before`/`after` regional & canonical render diffs using identical camera matrices and lighting (`pipeline_version=3`) |
| **Automatic quality evaluation** | `compute_quality_scorecard()` + `compare_inspection_reports()` | Deterministic **Accept/Reject Oracle** evaluating target improvement, global non-regression, protected-region invariance, and topology health |
| **Candidate repair generation** | Single-shot tool dispatch only | Bounded **Multi-Candidate Repair Search** (e.g., 2–3 conservative parameter variants per defect; pick best passing candidate) |
| **Repair acceptance & rejection** | `detect_regression()` stub in `agent_interface.py` | Policy-enforced acceptance gate (`target_improved AND no_topology_regression AND protected_region_intact`) |
| **Automatic rollback** | Manual checkpoint restore | Automatic rollback on rejection, regression, protected-mask breach, tool error, timeout, or cancel |
| **Iteration limits** | `CorrectionAttemptTracker` (`max_attempts_per_target=3`) | Persistent per-cluster & per-run attempt caps + no-progress stall detection (`delta < epsilon` for 2 consecutive steps) |
| **Resource & execution budgets** | `GpuResourceManager` + `BackgroundTaskWorker` | `RefinementBudget` (`max_wall_seconds`, `max_steps_per_run`, `max_disk_mb`, `max_vram_mb`, sequential GPU residency) |
| **User-controlled approval modes** | Manual `Confirm`/`Dismiss` buttons in Inspect UI | 4 explicit modes: `Suggest-Only` (default), `Approve-Each`, `Supervised-Auto-Safe` (T0 only), `Bounded-Auto-Verified` (T0+T1 Verified only) |
| **Complete modification history** | SQLite `operations` + `checkpoints` + `inspections` | New SQLite tables: `refinement_runs` & `refinement_steps` (tool, params, authority tier, before/after metrics, verdict, rollback reason, checkpoint path) |
| **Live Blender synchronization** | Live/Background bridge + mode switching + `sync_manual_edits` | Push accepted working copy cleanly to Live Blender collection (`Forge3D_Refined`) while keeping `Forge3D_Generated` untouched; detect concurrent manual edits |
| **Pause, Stop & Emergency Stop** | `Pause`/`Resume`/`Stop`/PID-scoped `Emergency Stop` | Safe transaction-boundary pause/stop (finishes or cleanly rolls back active step, never leaves corrupt working state) + PID-scoped E-Stop |

### 3.2 Transactional Refinement Loop

```mermaid
flowchart TD
    A["Load Immutable Raw/Base Asset (SHA-256 Verified)"] --> B["Deterministic Geometry + Phase 3B+ CV Inspection"]
    B --> C["Consolidate into DefectClusters & Classify Authority Tier"]
    C --> D{"Verified Defect Eligible?"}
    D -- "No (Tier 2/3 Only or Budget/Stall)" --> E["Report Advisory Findings & Stop"]
    D -- "Yes" --> F{"Approval Mode Allows?"}
    F -- "Needs Artist Approval" --> G["Queue Proposal in UI / Wait"]
    F -- "Authorized" --> H["Create Disposable Working Copy + Pre-Edit .blend Checkpoint"]
    H --> I["Bind Forge3D_Target & Forge3D_Lock Vertex Groups"]
    I --> J["Execute Allowlisted Blender 5.2 Repair Tool"]
    J --> K{"Tool Succeeded?"}
    K -- "No" --> R["Automatic Rollback + Record Failed Attempt"]
    K -- "Yes" --> L["Reinspect Copy (Geometry + Canonical CV + Protected Region Check)"]
    L --> M{"Target Improved AND Zero Regressions AND Protected Mask Intact?"}
    M -- "No" --> R
    M -- "Yes" --> N["Accept Copy, Save Post-Edit Checkpoint & Log History"]
    R --> O{"Attempts / Budget Remaining?"}
    N --> O
    O -- "Yes" --> B
    O -- "No" --> P["Finish: Present Summary & Diffs (Raw Asset Untouched)"]
```

### 3.3 Staged Phase 4 Milestones & Acceptance Criteria

- **Milestone 4A — Transactional Refinement Loop & Deterministic T0/T1 Repair Proof** *(Recommended First Milestone — see §6)*:
  - Implement `WorkingCopySandbox`, `RepairTransaction`, `DefectCluster`, Authority Gate, Accept/Reject Oracle, SQLite `refinement_runs`/`refinement_steps`, and Blender 5.2 handlers for safe T0/T1 ops (`clean_degenerate`, `remove_doubles`, `recalculate_normals`, `fill_small_holes`, `remove_small_floaters` with safety guards, `localized_boolean_difference` for verified excess/opening repairs).
  - **Acceptance**: End-to-end loop passes on controlled procedural defects (`t3_missing_arch_opening`, `t3_duplicated_rear_exhaust`, `duplicated_asymmetry`, synthetic broken cube), injected bad-repair auto-rollback passes, raw asset SHA-256 unchanged, protected-region invariance `>= 0.995`, `0` AI-only edits authorized, `0` GUI stalls > 250ms, all regression tests pass.
- **Milestone 4B — Protected Deformation Masks & Silhouette Envelope Correction**:
  - Implement Blender vertex-group masking (`Forge3D_Target_*`, `Forge3D_Lock_*`), multi-candidate parameter search, localized `bmesh` falloff displacement (`sculpt_grab` headless equivalent), and bounded silhouette push/pull against verified CV red/blue regions.
  - **Acceptance**: Improves silhouette IoU materially on controlled missing/excess bump assets without displacing locked vertices or degrading mesh integrity / watertightness; automatically rejects & rolls back over-deforming candidates.
- **Milestone 4C — Supervised Multi-Step Refinement & Surface Relief Operations**:
  - Add localized smoothing/sharpening (`bmesh` Laplacian/Taubin inside target mask), `separate_components` for verified detached parts, `mirror_modifier` only when explicitly authorized for symmetric designs (never overriding intentional asymmetry), and artist-confirmed promotion flow for Tier 2/3 findings.
  - **Acceptance**: Preserves intentional asymmetry on asymmetric benchmarks (`clean_asym_control`, `Treasure Chest`, `Drake`, `Scout Human`); supports human-promoted repairs with full checkpoint history and undo/rollback; never auto-runs T3/T4 ops.
- **Milestone 4D — Live Blender Sync, Approval Workspace UI & Budget Governance**:
  - Add **Refine** tab / controls in Forge3D UI (4 approval modes, before/after split & overlay comparison, proposal queue, step timeline with one-click Restore Checkpoint, Pause/Stop/E-Stop safe rollback, disk/time budget controls, Live Blender `Forge3D_Refined` sync detecting manual artist edits).
  - **Acceptance**: Real-GPU desktop validation passes (`max_stall_ms < 250 ms`, `0` GL errors), Live ↔ Background mode switching preserves refinement checkpoints, manual artist edits never overwritten, Emergency Stop terminates only Forge3D-owned PIDs cleanly.
  - **Status: Implemented & Verified** *(Linux port, 2026-12-26)* — `RefinementGovernor` (cancel/pause/emergency events + owned-PID registry), engine pause-between-steps + `_stop_status` emergency-outranks-cancel semantics, `RefinePanel` approval workspace + `RefinementWorker` QThread, one-click checkpoint restore, `fingerprint_mesh`/`find_refined_objects` bridge ops + `RefinementSessionSync` manual-edit detection. Validated on the real-GPU desktop (`test_real_desktop_refinement_workspace_validation`): stall < 250 ms, `0` GL errors, checkpoints preserved across Background↔Live switches, artist edit detected & re-sync replaces cleanly, E-Stop killed only the owned PID (unregistered sentinel survived).

---

## 4. Repair Capability & Risk Matrix

Operations are classified by Risk Tier: **`T0` (Hygiene/Minimal)** · **`T1` (Low-Risk Localized)** · **`T2` (Moderate Geometric)** · **`T3` (High-Risk Structural)** · **`T4` (Specialized / Beyond Phase 4)**.

| Repair Operation | Risk | Complexity | Required Evidence | Current Feasibility (Blender 5.2 / Python) | Mandatory Safety Guards (Preserve Asset Intent) |
| --- | :---: | :---: | --- | --- | --- |
| **Degenerate geometry cleanup** | T0 | Low | `measured_geometry` exact indices | **Ready now** (`bmesh.ops.dissolve_degenerate`) | Verify face count drop ≤ 1% & silhouette IoU Δ ≥ -0.002 |
| **Duplicate vertices & faces** | T0 | Low | `measured_geometry` exact indices | **Ready now** (`bmesh.ops.remove_doubles` tiny `eps`) | Scale-relative `eps` (`<= 1e-5 * diag`); never collapse thin edges |
| **Normal correction** | T0 | Low | `measured_geometry` inconsistent winding | **Ready now** (`recalculate_normals` exists) | Skip non-manifold/open thin shells if flipped area increases |
| **Floating component removal** | T1 | Low–Med | `measured_geometry` + **confirmed non-intentional** | **Ready now** (`bmesh` island filter) | **Never delete blindly!** Protect components ≥ 0.5% area, symmetric pairs, or islands overlapping reference silhouette |
| **Hole filling** | T1 | Medium | `measured_geometry` boundary loop + closed-asset check | **Ready now** (`bmesh.ops.holes_fill` / `edgeloop_fill`) | Small unintended loops only; never cap intentional openings (vessels, arches, sleeves, eye sockets) |
| **Non-manifold repair** | T1–T2 | Medium | `measured_geometry` exact edges | **Partial** (`bmesh` split/dissolve for simple fans; complex needs remesh) | Snapshot pre-edit; reject if boundary loop count jumps or volume shifts > 1% |
| **Localized smoothing** | T1 | Low | Verified region or human-promoted target | **Ready now** (masked Taubin/Laplacian in `bmesh`) | Strict vertex-group lock outside mask; preserve sharp crease edges (`angle > 35°`) |
| **Surface sharpening** | T2 | Medium | Verified region or human-promoted target | **Partial** (crease weighting / masked unsharp offset) | Guard against self-intersection & noise amplification on dense marching-cubes meshes |
| **Silhouette correction** | T2 | Med–High | `cv_corroborated` missing/excess region + orthographic alignment | **Ready (4B)** (masked proportional pull / cage delta) | Uniform displacement cap per step; reject on topology/self-intersection regression |
| **Unintended duplication removal** | T2 | Medium | `cv_corroborated` excess + `asymmetry_loss` **OR** human-confirmed | **Ready (4A)** (`boolean_difference` / masked island delete) | **Never remove intentional asymmetry!** Verify mirrored side still matches reference |
| **Filled-opening carving** | T2 | Medium | `cv_corroborated` `filled_opening` | **Ready (4A)** (extruded ortho-bbox `boolean_difference`) | Confirm silhouette matches reference hole mask across ≥1 ortho view; protect border thickness |
| **Missing component reconstruction** | T3 | High | `cv_corroborated` missing region + reference crop | **Future** (Phase 4.5 regional gen or template insertion) | Simple primitives only in 4C; complex parts routed to **Phase 4.5** |
| **Fused geometry separation** | T3 | High | Multi-view / depth discontinuity / human-confirmed | **Research / Future** (voxel/boolean cut + surface patch) | Never slice blindly from a single 2D bbox; human approval mandatory |
| **Armor & accessory separation** | T3 | High | Connected component / semantic segmentation + human confirm | **Partial** (`separate_components` for detached only) | Attached armor requires segmentation + seam reconstruction (Phase 4.5/6) |
| **Finger & claw reconstruction** | T4 | Very High | High-res regional refs + landmark/anatomy oracle | **Specialized Model / Phase 4.5 & 6** | Route to Phase 4.5 regional gen or Phase 6 parametric hand rigs — **not** raw brush sculpting |
| **Facial reconstruction** | T4 | Very High | Dedicated head/face ref + anatomical landmarks | **Specialized Model / Phase 4.5 & 6** | Independent high-res head generation (validated by `Scout Head Test`) or base mesh fitting |
| **Anatomical refinement** | T4 | Very High | Multi-view pose + landmark model | **Future (Phase 6)** | Requires canonical body proportions & skeleton awareness |
| **Fine surface sculpting** | T4 | Very High | High-res surface detail ref + curvature oracle | **Future (Phase 4.5 / 5)** | Micro-relief (scales, plank grooves, fabric weave) belongs in displacement/normal maps (Phase 5) or regional sculpt |
| **Regional regeneration** | T4 | High | Dedicated regional ref + seam extraction | **Phase 4.5** | Out of scope for Phase 4; Phase 3/4.5 interfaces prepare region bounds & provenance |
| **Multi-resolution detail refinement** | T4 | High | Clean quad base mesh + multires stack | **Phase 5 / 7** | Requires retopology (Phase 7) before multi-res subdivision sculpting |

---

## 5. Advanced Inspection Roadmap *(Beyond Outer Silhouettes)*

Outer-silhouette CV (`Phase 3B+`) cannot detect defects entirely inside the silhouette boundary. All future interior extensions below analyze **actual generated 3D geometry & rendered clay passes** — **never assuming RGB reference images contain ground-truth depth or normals**:

| Extension | Signal Source | Interior Defect Class Improved | Key Constraint / Honesty Rule |
| --- | --- | --- | --- |
| **1. Mesh curvature analysis** | Principal / mean curvature on 3D mesh (`O(F)` discrete) | Over-smoothed faces, melted scales, collapsed bevels, abrupt marching-cubes spikes | Compare against asset-category expectations or before/after deltas — not raw RGB |
| **2. Surface normals analysis** | World-space rendered normal pass + mesh face normals | Flat/featureless interior panels, inverted patches, plank-groove loss | Clay-side only; compares normal-edge density against baseline/previous iteration |
| **3. Depth discontinuities** | 16-bit linear rendered depth pass | Missing eye sockets, shallow nostrils/mouth, merged limbs against torso | Detect absence of expected step edges inside focal regions (no RGB depth assumption) |
| **4. Geometric feature extraction** | Crease/ridge/valley edge graphs on 3D mesh | Hard-surface panel gaps, mechanical seams, edge sharpness drift | Useful for `PRECISION` & `PROP` before/after sharpening checks |
| **5. Negative-space analysis** | Extended `RETR_CCOMP` + 3D raycast cavity check | Partially filled arches, blocked trigger guards, closed ear/handle loops | Already seeded in `comparison.py`; extend to 3/4 & top/bottom views |
| **6. Cross-sectional slicing** | Planar `bmesh`/NumPy mesh slices along X/Y/Z | Hollow/pinched waists, collapsed ankles, unintended internal bulk | Fast pure-NumPy slicing; compares width/thickness continuity smoothly |
| **7. Connected-component spatial graph** | Component AABBs, adjacency, containment & symmetry | Distinguishes intentional nested eyes/buckles from stray floating specks | Directly protects intentional multi-part assets from aggressive cleanup |
| **8. Local topology diagnostics** | Per-region valence, aspect ratio, pole density | Local pinching, bad triangulation around joints/faces before rigging | Guides Phase 7 retopology and local Phase 4 smoothing |
| **9. Repeated structure detection** | Autocorrelation / spacing of rivets, teeth, planks, fins | Uneven rivets, missing tooth/prong, irregular slats | Deterministic periodicity checks on clay normal/depth + 3D ridge positions |
| **10. Multi-view geometric consistency** | Back-projecting 3D mesh features into all 10 cameras | Catches single-view hallucinations & verifies true 3D protrusions | Eliminates VLM single-view contradictions (`t3_duplicated_rear_exhaust` back-side error) |
| **11. Regional high-resolution renders** | Existing `render_region_closeup` (`1024–2048px`) | Eye softness, nostril/lip definition, claw separation, keyhole relief | Triggered selectively only on flagged/focal regions to preserve speed |
| **12. Regional geometry reconstruction** | `identify_reconstruction_candidates()` + dedicated refs | Hands, heads, boots, ornate hardware | Hands off cleanly to **Phase 4.5** independent high-res generation |
| **13. Reference-derived feature inventories** | Post-Stage-1 `AssetComponentItem` inventory (existing) | Asset-agnostic checklist for props, vehicles, weapons, machinery | Strict separation: reference inventory is never fed into blind clay observation |
| **14. Specialized anatomy inspection** | Phase 6 landmark fitting (body/face ratios, digit counts) | Humanoid/creature proportions, eyelid/mouth placement, 5-finger checks | Requires explicit category & pose alignment; optional future local landmark model |

---

## 6. Practical First Phase 4 Milestone — **Milestone 4A**

**Goal**: Prove the complete **reversible, measurable, deterministic-first refinement loop** end-to-end on small, objectively verifiable defects — *separating refinement architecture proof from advanced autonomous sculpting*.

```text
Inspect → Consolidate & Authorize → Localize → Propose →
Modify Disposable Copy → Reinspect → Compare & Verify Protected Regions →
Accept or Automatic Rollback
```

### 6.1 Scope of Milestone 4A (Strictly Tier 0 / Tier 1 + Safe Boolean Proof)
1. **Infrastructure**: `WorkingCopySandbox`, `RepairTransaction`, `DefectCluster`, Authority Gate (hard-blocking Tier 3 AI-only edits), Accept/Reject Oracle, `refinement_runs`/`refinement_steps` SQLite tables, immutable raw SHA-256 guard, and `CorrectionAttemptTracker` integration.
2. **Blender 5.2 Handlers** (pure `bpy`/`bmesh`, registered in `ToolRegistry` + `tool_executor.py`):
   - `clean_degenerate_geometry` (`T0`)
   - `remove_doubles_safe` (`T0`)
   - `recalculate_normals` *(already exists — reuse!)* (`T0`)
   - `fill_small_holes` (`T1`, bounded loop size & closed-asset guard)
   - `remove_small_floaters_guarded` (`T1`, protects reference-overlapping & symmetric components)
   - `boolean_carve_region` (`T2` proof: ortho-projected cutter box for verified `filled_opening` or confirmed excess/duplicated protrusion)
3. **Controlled Test Suite (Run BEFORE Touching Any Real Generated Character)**:
   - Synthetic mesh-integrity asset (degenerate tris + duplicates + flipped normals + 1 tiny stray speck + 1 intentional large companion part).
   - `t3_missing_arch_opening` (carve verified `filled_opening` → verify opening restored).
   - `t3_duplicated_rear_exhaust` (remove verified duplicated right exhaust → verify left exhaust & main engine body untouched!).
   - `duplicated_asymmetry` (remove verified duplicated right block → verify intentional left feature untouched!).
   - `clean_asym_control` & `t3_clean_multi_part_control` (negative controls → `0` edits proposed, `0` modifications!).
   - **Injected bad-repair test** (deliberately destructive cutter hitting a locked region → verify automatic rollback restores exact pre-edit checkpoint).
   - **Real-mesh safety smoke** (read-only copy of `Treasure Chest Test` → T0 cleanup improves degenerate count without harming silhouette IoU or raw file hash).

### 6.2 Explicit Acceptance Criteria & Failure Conditions
- **Accept criterion (per step)**: `target_metric_improved == True` AND `no_topology_regression` (`non_manifold_delta <= 0`, `degenerate_delta <= 0`, `invalid_verts == 0`) AND `protected_region_intact` (`protected_mask_iou >= 0.995` and `max_locked_vert_displacement <= 1e-4 * diag`) AND `global_iou_delta >= -0.005`.
- **Automatic rollback triggered if**: tool throws/times out, any regression occurs, protected region shifts, target metric fails to improve, user clicks Stop/Emergency Stop, or SHA-256 check fails.
- **Milestone 4A passes only when**:
  1. `100%` of controlled defects improve measurably on their target metric.
  2. `0` modifications occur on clean negative controls.
  3. `100%` of injected bad-repair tests automatically roll back cleanly.
  4. `0` Tier-3 AI-only findings are authorized for autonomous execution.
  5. Raw source asset SHA-256 is byte-identical before and after every run.
  6. Offscreen pytest + real-GPU desktop validation pass (`0` runtime stalls > 250ms, `0` GL errors).

---

## 7. Hardware Compatibility & Long-Term Vision

Designed strictly for the user's existing local workstation — **zero cloud dependencies, zero mandatory subscriptions, zero silently dropped roadmap scope**:

| Resource | Reference Host | Phase 4 Budget / Policy |
| --- | --- | --- |
| **GPU** | RTX 4070 Ti SUPER (**16 GB VRAM**) | Inner Milestone 4A refinement loop uses **CPU `bmesh` + Blender EEVEE (`~1–2 GB` VRAM)** — leaves `>13 GB` free! Sequential `GpuResourceManager` unloads Hunyuan3D (`~5.8 GB`) before loading Qwen3-VL (`~14.3 GB` peak with `--load-mode none`, `1.6 GB` headroom). |
| **RAM** | **32 GB DDR5** | Keep `--load-mode none` + PIL `.close()` + single mesh preload (`peak <= 74.6%`, `~8 GB` free even during long VLM runs). Inner deterministic loop stays `< 2 GB` Forge3D + Blender. |
| **CPU** | AMD Ryzen 9 7900X (12c/24t) | Fast `O(F)` NumPy geometry/CV checks (`< 1–3s` per step) + headless Blender 5.2 renders (`~1.5–3s` for 4 ortho views at 512px). |

**Preserved Long-Term Vision (Phases 4.5–9 — 100% Intact)**:
- **Phase 4.5**: Regional reconstruction & component integration (independent high-res generation of heads, hands, boots, equipment using dedicated references + seam blending).
- **Phase 5**: Automated UV unwrapping, local PBR texture generation (Hunyuan3D-Paint / SDXL within 16 GB VRAM), and normal/AO/curvature/roughness/metallic baking.
- **Phase 6**: Specialized Character Engine (anatomical base meshes, landmarks, separate eyes/teeth/fingers/clothing/hair).
- **Phase 7**: Retopology, LODs, rigging, weight painting & deformation testing.
- **Phase 8**: Extended overnight (4–12h) / precision (12–24h) multi-candidate refinement, checkpoint pruning & watchdogs.
- **Phase 9**: Dedicated Godot 4.x export preset, validation suite & Windows packaging.

---

## 8. Honest Architectural Disagreements & Caveats

1. **Do NOT attempt VLM-guided freehand sculpting of faces, hands, or claws inside Phase 4 proper.**  
   Our own benchmarks prove `Qwen3-VL-8B` has `0/8` GT localization accuracy on uncorroborated VLM-only items, and `Scout Head Test` proved independent high-resolution generation dramatically outperforms whole-body sculpting. Route facial/hand/equipment defects directly to **Phase 4.5 Regional Reconstruction** and **Phase 6 Anatomical Base Meshes** — keep Phase 4 focused on measurable, reversible geometry & silhouette operations.
2. **Do NOT treat "simple" cleanup (`floater removal`, `hole filling`) as universally safe.**  
   Raw `Hunyuan3D` meshes produce intentional small accessories (e.g., buttons, buckles, hair wisps in `Scout Head Test` with `22` components) and intentional open shells. Every T0/T1 cleanup op **must** remain gated by reference-overlap/symmetry/volume guards and automatic rollback.
3. **Keep `Qwen3-VL` OUT of the fast inner accept/reject loop of Milestone 4A.**  
   At `8.56s/img` cold (`~60–240s` per asset) with `~41%` VLM-only precision, calling the VLM inside every inner edit iteration would be both slow and noisy. Use the **`< 3s` deterministic geometry + Phase 3B+ CV oracle** for every inner edit step, and reserve `Qwen3-VL` for outer session review, human-requested deep checks, and generating advisory descriptions.
4. **Milestone 4B Status & Readiness Assessment (Complete & Verified — 2026-12-26)**:
   - **Verified**: Persistent geodesic vertex-group masks (`Forge3D_Target_*`, `Forge3D_Lock_*`, zero air-gap leakage), 5 headless `bmesh` deformation modes + `blend_seam_and_cleanup_residual`, DT-gradient multi-view silhouette correction solver, bounded 3-candidate + baseline search, and index-permutation-safe pre/post deformation gates are implemented and validated.
   - **Measured Outcomes (`scripts/run_phase4b_validation.py --stage all`, `798.99s`, code frozen before holdouts & real-world)**:
     - Controlled dev deformation: **`9/11` `fully_repaired`** (`worst_v = +0.000`, `locked_disp = 0.000000`); `2/11` honestly kept baseline by strict SI/shrink gates.
     - Negative controls & conflict/perspective guards: **`4/4 PASS`**.
     - Unsafe candidate rollbacks: **`7/7 PASS`** (including real `triangle inversion (82)`).
     - Milestone 4A.1 residual seam cleanups: **`2/3` upgraded to `fully_repaired`** (`t3_duplicated_rear_exhaust`: `0.912→0.991`, `duplicated_asymmetry`: `0.960→0.993`); `gen_angled_excess_fin` honestly kept `improved_but_incomplete` (`0.978→0.991`).
     - Fresh holdouts (separate, code frozen): **`2/4` `fully_repaired`** (`holdout_mechanical_flange_dent`: `0.972→0.984`, `holdout_close_fingers_isolation`: `0.818→0.866`, adjacent finger `0.000000`); `2/4` honestly kept baseline (`holdout_organic_shoulder_bulge` `iou_d=0.000`; `holdout_curved_blade_taper` blocked by `stretch=3.45..4.56 > 2.5`).
     - Real-world audit (`H:\Forge3D\Projects\*`, all 4 source SHA-256 intact): `Treasure Chest Test` (`import=1.06s`, `mask=4.75s`, `16,721` masked v, `elig_t1=0`), `Drake Creature Test` (`import=3.59s`, **`mask=17.03s`**, `82,302` masked v, `elig_t1=0`), `Scout Human Test` & `Scout Head Test` strictly read-only.
     - Regression & GPU desktop: **`98 passed, 1 skipped in 99.85s`**, real-GPU GL **`3 passed in 5.73s`**, `validate_phase3_desktop.py` **`max_stall_ms=228.8 ms`, `stalls_over_250ms=0`, `gl_errors=0`**, `0` orphans, peak RSS `116.1 MiB`, standalone HTML report (`4.17 MB`).
   - **Recommended Next Milestone (4C — Pending Explicit Approval)**: Iterative multi-step deformation loops (addressing two-flank parallel tubes & deeper dent pockets), adaptive local edge-relaxation/remeshing for high-stretch tapers, symmetry-safe / masked surface relief ops, and supervised T2 promotion workflow before Milestone 4D's full approval workspace UI & Live Blender sync.
