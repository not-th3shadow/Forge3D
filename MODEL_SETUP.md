# Forge3D Model Setup & Local AI Backend Guide

## 1. Selected Architecture (Option A: Direct `hy3dgen` Worker)

Forge3D Phase 2 uses **direct local `hy3dgen` inference** (`Tencent-Hunyuan/Hunyuan3D-2`, `v2.0.2`) running inside an isolated Python 3.13 virtual environment at `D:\Forge3D\.venv-ai`, communicating with the desktop app (`D:\Forge3D\.venv`) over authenticated `127.0.0.1` length-prefixed JSON TCP IPC.

### Why Option A Instead of Option B (ComfyUI)?

| Factor | Option A (`.venv-ai` + `hy3dgen`) | Option B (ComfyUI Server) |
| --- | --- | --- |
| Existing install | Not needed; self-contained | ComfyUI not installed on host |
| Dependencies | All binary wheels verified on Py 3.13 Win11 (`torch 2.14.1+cu126`); zero C++ compilation for shape | Separate server + custom node updates |
| Model footprint | One `4.59 GiB` `model.fp16.safetensors` + `config.yaml` | Split UNET/CLIP/VAE checkpoints |
| Progress & cancel | Per-step diffusion callback (`callback_steps=1`) + immediate cancel | WebSocket queue polling |
| Peak VRAM telemetry | Exact `torch.cuda.max_memory_allocated()` | Indirect `nvidia-smi` polling |
| Offline & cache control | Loads directly from `H:\Forge3D\Models` with `HF_HUB_OFFLINE=1` | Must manage ComfyUI model paths |
| Web-demo bloat | Excluded (`hy3dgen` installed with `--no-deps`, no Gradio/FastAPI) | Includes HTTP web frontend |

## 2. Isolated Environment Setup (Already Completed on Host)

To rebuild `.venv-ai` cleanly on another Windows machine with Python 3.13 and an NVIDIA GPU:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_ai_venv.ps1
```

This script:
1. Creates `D:\Forge3D\.venv-ai` using Python 3.13 (leaves `D:\Forge3D\.venv` and system Python untouched).
2. Installs `torch 2.14.1+cu126` and `torchvision 0.29.1+cu126` from PyTorch's CUDA 12.6 index.
3. Installs shape-generation dependencies from `requirements-ai.txt`.
4. Installs `hy3dgen` (`v2.0.2`) from the official `Tencent-Hunyuan/Hunyuan3D-2` archive with `--no-deps`.
5. Verifies CUDA availability on the GPU. **No model weights are downloaded automatically.**

Actual disk footprint on this host:
- `D:\Forge3D\.venv` (desktop UI): **0.89 GiB**
- `D:\Forge3D\.venv-ai` (AI worker): **4.83 GiB**

## 3. Model Weights Storage (`H:\Forge3D\Models`)

Default storage path is `H:\Forge3D\Models` (configurable in **Settings → Local AI Models Dir**). No duplicate `~/.cache/huggingface` copies are created because the worker runs with `HF_HUB_OFFLINE=1` and loads checkpoints directly via `from_single_file`.

### Primary Recommended Model: `tencent/Hunyuan3D-2mv` (`hunyuan3d-dit-v2-mv`)

| File | Size | SHA-256 |
| --- | --- | --- |
| `hunyuan3d-dit-v2-mv/config.yaml` | `1,608` bytes | Size-checked |
| `hunyuan3d-dit-v2-mv/model.fp16.safetensors` | `4,928,151,562` bytes (**4.59 GiB / 4.93 GB**) | `d36f5881bcdc56726b73e517cd444c13c60732431622da7268145355c8d38e9c` |
| `LICENSE` *(optional)* | `17,828` bytes | Size-checked |
| `NOTICE` *(optional)* | `32,064` bytes | Size-checked |

**Destination**: `H:\Forge3D\Models\tencent\Hunyuan3D-2mv\`  
**License**: Tencent Hunyuan 3D Community License (check regional terms in `LICENSE` prior to commercial use).

### Installing via Model Manager
1. Open Forge3D → **Model Manager** (left navigation rail).
2. Select **Tencent Hunyuan3D 2mv (Shape)**.
3. Click **Install / Download…**.
4. Review the confirmation dialog (exact files, sizes, destination, live free space, and license link).
5. Click **Confirm & Download**. You can click **Cancel Download** at any time; partial `.part` files are preserved for **Resume Download**.
6. Once finished, Forge3D automatically verifies file sizes, safetensors framing, and published SHA-256 checksum, writing `install_manifest.json`.

## 4. Multiview Orientation Convention

Verified mathematically against `MVImageProcessorV2` and all 14 official `assets/example_mv_images` sets in `Tencent-Hunyuan/Hunyuan3D-2`:

- `front`: Subject facing camera (Blender camera at `-Y` looking `+Y`).
- `left`: **Subject's anatomical Left** (Blender camera at `+X` looking `-X`; subject's front/nose points viewer-left).
- `back`: Subject facing away (Blender camera at `+Y` looking `-Y`).
- `right`: **Subject's anatomical Right** (Blender camera at `-X` looking `+X`; subject's front/nose points viewer-right).

No horizontal mirroring is applied during preprocessing.

## 5. VRAM Management & Troubleshooting (16 GB RTX 4070 Ti SUPER)

- **Only one model is loaded at a time** in the AI worker. Switching models unloads the previous pipeline and clears CUDA cache first.
- **CUDA Out of Memory**:
  - Enable **Low-VRAM CPU offload** in the **Generate** tab (or default it in **Settings**).
  - Lower **Octree Res** (e.g., `192` for Draft instead of `380`).
  - Close other GPU-heavy apps or click **Unload Model** in **Model Manager**.
  - Forge3D **never** silently switches to a different model after an OOM error.
- **Worker crash or hang**:
  - Click **Emergency Stop** in the top bar (terminates only Forge3D-owned Blender and AI worker PIDs).
  - The next `Load Model` or `Generate` action automatically spawns a fresh worker process.
- **Corrupted download**:
  - Click **Verify Installation** in **Model Manager**. If verification fails, remove the corrupted file or click **Remove Model** and re-download.
- **Offline mode**:
  - Once weights are verified in `H:\Forge3D\Models`, no internet connection is required for loading or generation.
  - The AI worker runs with `FORGE3D_STRICT_OFFLINE=1` (loopback-only socket guard blocking non-local outbound TCP/UDP), plus `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and `HF_DATASETS_OFFLINE=1`.
- **`transformers 5.x` compatibility**:
  - `worker_server.py` automatically detects and remaps legacy `transformers 4.x` `Dinov2Model` attention and SwiGLU keys inside `model.fp16.safetensors` using the official lossless `transformers.conversion_mapping` rules (zero weight modification on disk, zero network access).
- **Verified Installation & Footprints (2026-12-26)**:
  - `H:\Forge3D\Models\tencent\Hunyuan3D-2mv\`: **4.59 GiB** (`4,928,204,045` bytes including `install_manifest.json`), `installed_verified`, SHA-256 `d36f5881bcdc56726b73e517cd444c13c60732431622da7268145355c8d38e9c` (`1,645` tensors).
  - First cold load from disk: **52.44s** (`4,918.5 MiB` VRAM resident); OS page-cached reloads: **~22.0–22.8s**.
  - Typical peak VRAM on RTX 4070 Ti SUPER: **5.3–5.8 GiB** (`Balanced` `256³` / `High` `380³`).

## 6. Phase 3 Local Vision-Language Model Setup

### Option A Evaluated: Local `Qwen4-35B-A3B-Uncensored-GGUF` (`AD-IQ2_XS`) Reuse + F16 `mmproj`
- **Installed (user-authorized, 2026-12-26)**: `H:\Forge3D\Models\AtomicChat\Qwen4-35B-A3B-Uncensored-GGUF\mmproj-Qwen4-35B-A3B-F16.gguf` — `899,283,104` B (`857.6 MiB`), SHA-256 `2cbab98319622627295d8bc182e79e504e5417c868633119fe1c0037561f1855`, GGUF v3 (`334` tensors, `26` kv entries).
- **Reuses (read-only)**: `D:\llama.cpp\llama-server.exe` (`b13718`, CUDA 12.4) and `D:\models\Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00001/00002-of-00002.gguf`. User OpenCode config and port `8081` are untouched.
- **Dedicated Forge3D profile**: Ephemeral `127.0.0.1` port + 256-bit random `--api-key`, `-c 16384`, `--parallel 1`, `--no-webui`, `--no-mmproj-offload` (auto-selected on tight 16 GB VRAM), `--load-mode mmap --lazy-mode on --reasoning off -fa on --cache-type-k q8_0 --cache-type-v q8_0 -b 1024 -ub 256 --jinja`, `temperature=0.1`, `presence_penalty=0.0`.
- **Optional external server adapter**: `ExternalOpenAIVisionBackend` (`external_openai_local`) allows connecting to an already-running loopback `/v1` server without modifying or terminating it.
- **Measured Outcome**: `100%` JSON validity and fast load (`7.0s` warm), **but not recommended for production QA** (`15.09 GiB` peak VRAM, `29.10 GiB` / `31.84 GiB` system RAM, missed duplicated gemstone & fused fingers, and produced high-confidence hallucinations). See `TESTING.md` §4.

### Installed & Evaluated Primary Model: `Qwen/Qwen3-VL-8B-Instruct-GGUF` (`Q8_0` + `F16 mmproj`)
- **Installed (user-authorized, 2026-12-26)**: `H:\Forge3D\Models\Qwen\Qwen3-VL-8B-Instruct-GGUF\` — **`9.19 GiB`** (`9,868,549,280` bytes), SHA-256 & GGUF v3 verified (`install_manifest.json` written).
  - `Qwen3VL-8B-Instruct-Q8_0.gguf` — `8,709,519,456` B (`8.11 GiB`), SHA-256 `0d264b3941185d00a74f75c4245521dae088ff1efc90ab8d1754e83f5844adb0`, GGUF v3 (`399` tensors, `30` kv entries)
  - `mmproj-Qwen3VL-8B-Instruct-F16.gguf` — `1,159,029,824` B (`1.08 GiB`), SHA-256 `ca524100ebf825c9a870db1c580d03879e0da0ab2541697e2458e64891cf9d38`, GGUF v3 (`352` tensors, `23` kv entries)
- **Runtime Reused (read-only)**: `D:\llama.cpp\llama-server.exe` (`b13718`, CUDA 12.4) — no extra runtime zip download required.
- **Why not `Qwen3-VL-8B-Instruct-FP8`?** Verified directly on this host that `transformers 5.27.1`'s `FineGrainedFP8` backend fails with `ModuleNotFoundError: No module named 'triton'` and attempts an online Hub kernel download (`kernels-community/finegrained-fp8`).
- **Measured Footprint (RTX 4070 Ti SUPER 16 GB / 32 GB RAM)**:
  - Single-shot v2 (`-c 16384`, default `mmap`, `mmproj_offload=True`): peak VRAM `13,539 MiB` (`2,523 MiB` free), `llama-server` RSS `8.32 GiB`, peak host RAM `27.04 GiB`, single-image plain-text inference `0.57–0.73s` (`4.94s` warm load).
  - Observe-Then-Compare `obs_v2` (`-c 16384`, default `mmap`): peak VRAM `14,660 MiB` (`1,402 MiB` free), `llama-server` RSS `8.32 GiB`, peak host RAM `31.38 GiB` (`98.5%` — triggered memory mitigation).
  - **Observe-Then-Compare `obs_v3` (`-c 16384`, `--load-mode none`, `mmproj_offload=True`, PIL `.close()`, single mesh preload, `gc.collect()` safeguard)**: post-load `llama-server` RSS **`1.25 GiB`** (peaked at `9.46 GiB` over sustained 13-run session), **peak host RAM `22.62 GiB` (`72.7%`, `8.48 GiB` free)**, swap flat (`1.06–1.07 GiB`), **peak VRAM `14,301 MiB` (`1,761 MiB` free)**, `2.90s` warm load, clean shutdown (`3,017 MiB` VRAM, `12.88 GiB` host RAM, `0` orphans).
  - **Hybrid Inspection `obs_v5` (Tier-3 frozen 37m40s session, `17` unique assets, `220` Stage 1 obs)**: post-load `llama-server` RSS **`1.25 GiB`** (peak `9.47 GiB`), **peak host RAM `23.21 GiB` (`74.6%`, `7.89 GiB` free)**, swap flat (`1.01 GiB`), peak VRAM `14,462 MiB` (`1,600 MiB` free), mean Stage 1 **`8.56s/img`**, clean shutdown (`2,189 MiB` VRAM, `12.05 GiB` host RAM, `0` orphans).
- **License**: Apache 2.0 (`Qwen3-VL`), MIT (`llama.cpp`, CUDA redistributables follow NVIDIA CUDA EULA).
- *(Optional standalone runtime zips, not downloaded)*: `llama-b13718-bin-win-cuda-12.4-x64.zip` (`374.2 MiB`), `cudart-llama-bin-win-cuda-12.4-x64.zip` (`373.3 MiB`).
- **Alternative Options**:
  - Lighter 8B (`Q4_K_M` + `F16 mmproj`): `5.76 GiB` weights (~`7.0–8.5 GiB` VRAM)
  - Compact 4B (`Q8_0` + `F16 mmproj`): `4.77 GiB` weights (~`6.0–7.0 GiB` VRAM)
  - Optional Transformers backend: `scripts/setup_vision_venv.ps1` (creates isolated `.venv-vision`, leaving `.venv` and `.venv-ai` untouched)
