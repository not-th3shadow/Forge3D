# Forge3D

**Forge3D** is a local, offline-first, AI-assisted 3D asset creation studio for **Windows 11** that integrates directly with **Blender 5.2**.

It is designed for artist-directed and future autonomous 3D asset creation with **no mandatory cloud services, paid APIs, external accounts, or asset uploads**.

> **Status**: Phases 1/1.1, 2/2.1, 3A–3E, and **Phase 4 Milestones 4A, 4A.1, 4B, 4C, 4C.1 & 4D** (transactional deterministic-first refinement engine, GLB export fidelity hardening, geodesic deformation masks, multi-view silhouette correction, strict 8-gate + per-defect & surface-quality completion criteria, paired contour-shift detection, interactive **Refine Studio** workspace with 4 approval modes, non-destructive previews, persistent branching timeline, OpenGL 3.3 Core `normals`/`curvature`/draggable `wipe` compare & 3D overlays, live Blender `Forge3D_Refined` sync with manual-edit conflict detection, `ManagedRenderWorker` boundary recycling, and standalone embedded HTML proofs) are **complete and verified** (`124 passed, 1 skipped` + `3/3` real-GPU pytest; `13/13` real-GPU interactive acceptance `PASS`). Default mode remains `suggest_only`; Phase 4.5 / Phase 5 are pending explicit approval. See [PHASE4_ARCHITECTURE.md](PHASE4_ARCHITECTURE.md) and [PROJECT_STATUS.md](PROJECT_STATUS.md).

---

## Capabilities

### Phase 1 & 1.1 — Studio Shell, OpenGL Viewport & Blender 5.2 Bridge
- Native **PySide6** dark-theme desktop UI with collapsible/resizable studio panels and live CPU/RAM/VRAM telemetry.
- Modern **OpenGL 3.3 Core** viewport (Solid, Material Preview, Wireframe, Ghost/Split Compare, Reference Overlay).
- **9-slot multi-image reference system** with non-destructive OpenCV editing, anatomical Left/Right orientation convention, and consistency warnings.
- Authenticated localhost-only **Blender 5.2 IPC bridge** (`forge3d_bridge`) supporting Live GUI and headless Background modes, safe checkpoint/relaunch switching, and PID-scoped Emergency Stop.
- Atomic project storage (`project.json` + `.bak`), per-project SQLite database (WAL mode), and non-overwriting versioned exports.

### Phase 2 & 2.1 — Local AI Image-to-3D & Non-Blocking Desktop
- Isolated AI worker (`.venv-ai`) running **`hy3dgen v2.0.2`** (`Tencent-Hunyuan/Hunyuan3D-2`) on PyTorch `2.14.1+cu126` CUDA — completely separated from the desktop UI and Blender.
- **Model Manager** with confirmation-gated resumable HTTP Range downloads, disk-space checks, SHA-256 + safetensors/GGUF header verification, Load/Unload VRAM controls, and zero duplicate HuggingFace caches.
- **Multiview Generation Panel** supporting 1–4 views, Draft/Balanced/High/Custom presets, seed/randomize, sequential candidates, low-VRAM CPU offload, auto-unload, processed AI input preview, 13-stage progress, peak VRAM telemetry, and clean mid-inference cancellation.
- **Non-destructive mesh handling**: raw AI meshes preserved untouched; optional cleaned working copy; non-destructive Blender import into `Forge3D_Generated`.
- **Responsive async pipeline**: `O(F)` NumPy mesh loader/validator (no SciPy fallback freeze), async viewport loading, `BackgroundTaskWorker` for IPC/IO, `GuiResponsivenessWatchdog` with freeze stack dumps, and interrupted job/candidate recovery.

### Phase 3 (3A–3E) — Deterministic-First Hybrid Inspection & Local VLM
- **Standardized Blender 5.2 Rendering**: 10-angle nondestructive inspection suite (`clay`, `silhouette`, 16-bit linear `depth`, `normal`, `ao`, `wireframe`, `original_material`, `pipeline_version=3`) with content-addressed caching and on-demand Blender EEVEE Studio Preview.
- **Viewport Lighting Upgrades**: 5 lighting presets (`Neutral Studio`, `Sculpt Inspection`, `Soft Studio`, `High Contrast`, `Original Material`), Clay shader, exposure control, grid-below-asset, and fixed progress/ETA resets.
- **Deterministic Geometry & Phase 3B+ CV Comparison**: Pure `O(F)` / `O(F log F)` topology inspection + multi-start isotropic silhouette registration, thickness filtering, negative-space opening detection (`filled_opening`/`extra_opening`), Red/Blue overlays, and front/back + L/R asymmetry axes (`100%` precision, `88.9%` recall, `0/4` clean-control FPs on controlled defects).
- **Depth-Aware Regions, Reporting & Inspect UI**: Visibility-correct 2D→3D surface projection, manual rectangular ROI selector, regional close-ups with provenance tracking, versioned Pydantic reports, JSON/HTML exports, transparent 8-indicator Quality Scorecard (`N/A` when unmeasured), candidate report diffs, read-only Phase 4 / 4.5 advisory interfaces, and full `InspectionPanel` workspace.
- **Local VLM & Hybrid Evidence Fusion (`hybrid.py`)**: Sequential VRAM coordination (`GpuResourceManager`), interchangeable `VisionBackendAdapter` (`LlamaCppVisionBackend`, `ExternalOpenAIVisionBackend`, `TransformersVisionBackend`), verified local `Qwen3-VL-8B-Instruct Q8_0` (`9.19 GiB`, `--load-mode none`, `74.6%` peak RAM), domain-neutral `obs_v5` Observe-Then-Compare pipeline, and non-erasure hybrid fusion (`100%` recall across controlled defect classes; uncorroborated VLM-only claims strictly advisory).

---

## Requirements

- **OS**: Windows 11 (64-bit)
- **Python**: **3.13** (64-bit; compatible 3.11–3.13). *Avoid Python 3.15 — binary wheels for Qt/OpenCV/PyTorch lag behind.*
- **Blender**: **Blender 5.2+ LTS** (optional for pure UI/unit tests; required for Live/Background bridge and inspection renders)
- **GPU** *(recommended for local AI generation / VLM)*: NVIDIA CUDA GPU (16 GB VRAM target; reference host is RTX 4070 Ti SUPER)

---

## Quick Start

1. **Clone the repository**:
   ```powershell
   git clone <your-repo-url>
   cd Forge3D
   ```

2. **Create the desktop environment (`.venv`)**:
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_venv.ps1
   ```

3. *(Optional)* **Set up local AI 3D generation (`.venv-ai`)**:
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_ai_venv.ps1
   ```
   Then open Forge3D → **Model Manager** to install `tencent/Hunyuan3D-2mv` (`4.59 GiB`). Nothing is downloaded automatically without displaying file sizes/licenses and getting explicit confirmation.

4. *(Optional)* **Set up the isolated Transformers vision worker (`.venv-vision`)**:
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_vision_venv.ps1
   ```

5. **Launch Forge3D**:
   - Double-click `launch_forge3d.bat`, **or**
   - Run `.\launch_forge3d.ps1` from PowerShell.

6. **Configure directories** *(first run)*:
   Default paths (`H:\Forge3D\Projects`, `H:\Blender Assets`, `H:\Forge3D\Models`) can be changed in **Settings** and are persisted to `%APPDATA%\Forge3D\settings.json`.

7. **Run diagnostics & tests**:
   ```powershell
   .\.venv\Scripts\python.exe -m forge3d --diagnostics
   .\.venv\Scripts\python.exe -m pytest -v
   ```

---

## Architecture: Three-Environment Isolation

- **Desktop Orchestrator (`.venv`, Python 3.13)**: PySide6 UI, PyOpenGL viewport, OpenCV/Pillow, Trimesh, NumPy, Pydantic v2, SQLite. No PyTorch dependency.
- **Blender Add-on (`blender_addon/forge3d_bridge/`)**: Runs on Blender's bundled Python using **only** stdlib, `bpy`, `bmesh`, and `mathutils`.
- **AI / Vision Workers (`.venv-ai`, optional `.venv-vision`)**: Isolated subprocesses communicating over authenticated `127.0.0.1` IPC with strict offline socket guards.

---

## Reference Hardware & Verified Benchmarks

| Component | Reference Host |
| --- | --- |
| OS | Microsoft Windows 11 Home 10.0.26300 (64-bit) |
| GPU | NVIDIA GeForce RTX 4070 Ti SUPER (16,376 MiB VRAM, CC 8.9) |
| Driver / CUDA | Driver 595.79 / CUDA Driver 13.2 |
| CPU | AMD Ryzen 9 7900X (12 cores / 24 threads) |
| Memory | 32 GB DDR5 (31.1 GB usable) |
| Blender | Blender 5.2.3 LTS (bundled Python 3.13.13) |
| Desktop Python | Python 3.13.3 in isolated `.venv` |

**Measured `Hunyuan3D-2mv` (`fp16`) offline performance on reference host**:
- Cold load: `52.4s` (`~22s` OS page-cached reload) · Peak VRAM: `5.3–5.8 GiB`
- Single-image Balanced (`30` steps, `256³`): `26.6s`
- 4-view Balanced (`30` steps, `256³`): `47.3s`
- 4-view High (`50` steps, `380³`): `104.8s`
- Mid-inference cancellation: `~1.3s` clean stop & recovery on the same worker
- Phase 3 desktop validation: `max_stall_ms=196.2 ms`, `0` stalls > 250ms, `0` GL errors

---

## Privacy & Offline Guarantee

- No mandatory cloud APIs or external accounts.
- No telemetry or asset uploads.
- All IPC binds strictly to `127.0.0.1` with per-session 256-bit random authentication tokens (`hmac.compare_digest`).
- AI and vision workers run with loopback-only offline socket guards (`FORGE3D_STRICT_OFFLINE=1`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`).
- Model weights and external runtimes are never downloaded without explicit user confirmation.

---

## Documentation Index

- [AGENTS.md](AGENTS.md) — AI coding agent & contributor invariants, commands, and pitfalls
- [PHASE4_ARCHITECTURE.md](PHASE4_ARCHITECTURE.md) — Phase 3 readiness classification, Deterministic-First Authority Model & Phase 4 plan
- [MODEL_SETUP.md](MODEL_SETUP.md) — Local model installation, offline layout, `transformers 5.x` compatibility, and VLM setup
- [ARCHITECTURE.md](ARCHITECTURE.md) — System design, 3-environment isolation, IPC security, and extension points
- [ROADMAP.md](ROADMAP.md) — Phase 1–9 development plan
- [DEVELOPMENT.md](DEVELOPMENT.md) — Developer workflow, coding standards, and adding Blender tools
- [DEPENDENCIES.md](DEPENDENCIES.md) — Verified environment, dependencies, and backend research
- [TESTING.md](TESTING.md) — Test suites, benchmark tables, and verification checklists
- [PROJECT_STATUS.md](PROJECT_STATUS.md) — Live milestone tracker and disk footprint
