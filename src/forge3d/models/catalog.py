"""Local image-to-3D model catalog with exact verified HuggingFace manifests."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field


class ModelFileSpec(BaseModel):
    """Exact specification for a single downloadable model weight/config file."""

    rel_path: str
    url: str
    size_bytes: int = Field(ge=0)
    sha256: str = ""
    required: bool = True


class LocalModelEntry(BaseModel):
    """Full Model Manager metadata for a local AI generation backend/model."""

    model_id: str
    display_name: str
    provider: str
    version: str = "1.0"
    description: str = ""
    repository: str
    source_url: str = ""
    hf_repo_url: str = ""
    supported_views: list[str]
    output_types: list[str] = Field(default_factory=lambda: ["GLB (untextured geometry)"])
    files: list[ModelFileSpec] = Field(default_factory=list)
    estimated_download_gb: float
    estimated_vram_gb: float
    license_name: str
    license_url: str = ""
    license_notes: str
    windows_compatibility: str
    phase_available: str = "Phase 2"
    model_role: str = "generation"  # generation, vision, texture, runtime
    installable_in_phase2: bool = False
    installable_in_current_phase: bool = False
    required_dependencies: list[str] = Field(default_factory=list)
    backend_id: str = "hy3dgen_local"
    pipeline_subfolder: str = ""
    checkpoint_rel_path: str = ""
    external_checkpoint_path: str = ""
    extra_launch_args: list[str] = Field(default_factory=list)
    config_rel_path: str = ""
    supports_guidance_scale: bool = True
    default_steps: int = 30
    default_guidance_scale: float = 5.0
    relative_subdir: str
    installed: bool = False
    install_status: str = "not_installed"  # not_installed, partial_download, installed_unverified, installed_verified
    disk_usage_gb: float = 0.0
    notes: str = ""
    tags: list[str] = Field(default_factory=list)

    @property
    def total_download_bytes(self) -> int:
        return sum(f.size_bytes for f in self.files if f.required)

    def model_dir(self, models_dir: Path) -> Path:
        return models_dir / self.relative_subdir


def get_model_catalog(models_dir: Path | None = None, gpu_vram_gb: float = 16.0) -> list[LocalModelEntry]:
    """Return the researched local AI backend catalog checked against models_dir."""
    entries = [
        LocalModelEntry(
            model_id="hunyuan3d-2mv",
            display_name="Tencent Hunyuan3D 2mv (Shape)",
            provider="Tencent Hunyuan",
            version="2.0-mv (fp16)",
            description=(
                "Multiview-conditioned flow-matching DiT + ShapeVAE + DINOv2-Giant encoder "
                "packaged in one self-contained safetensors checkpoint. Supports 1–4 orthogonal views "
                "(front, left, back, right) for accurate asymmetric geometry generation."
            ),
            repository="https://github.com/Tencent-Hunyuan/Hunyuan3D-2",
            source_url="https://github.com/Tencent-Hunyuan/Hunyuan3D-2",
            hf_repo_url="https://huggingface.co/tencent/Hunyuan3D-2mv",
            supported_views=["front", "left", "back", "right"],
            output_types=["GLB (untextured geometry)"],
            files=[
                ModelFileSpec(
                    rel_path="hunyuan3d-dit-v2-mv/config.yaml",
                    url="https://huggingface.co/tencent/Hunyuan3D-2mv/resolve/main/hunyuan3d-dit-v2-mv/config.yaml",
                    size_bytes=1608,
                    sha256="",
                ),
                ModelFileSpec(
                    rel_path="hunyuan3d-dit-v2-mv/model.fp16.safetensors",
                    url="https://huggingface.co/tencent/Hunyuan3D-2mv/resolve/main/hunyuan3d-dit-v2-mv/model.fp16.safetensors",
                    size_bytes=4928151562,
                    sha256="d36f5881bcdc56726b73e517cd444c13c60732431622da7268145355c8d38e9c",
                ),
                ModelFileSpec(
                    rel_path="LICENSE",
                    url="https://huggingface.co/tencent/Hunyuan3D-2mv/resolve/main/LICENSE",
                    size_bytes=17828,
                    required=False,
                ),
                ModelFileSpec(
                    rel_path="NOTICE",
                    url="https://huggingface.co/tencent/Hunyuan3D-2mv/resolve/main/NOTICE",
                    size_bytes=32064,
                    required=False,
                ),
            ],
            estimated_download_gb=4.59,
            estimated_vram_gb=8.0,
            license_name="Tencent Hunyuan 3D Community License",
            license_url="https://huggingface.co/tencent/Hunyuan3D-2mv/blob/main/LICENSE",
            license_notes=(
                "Open for research and qualifying commercial use; excludes certain territories "
                "(notably EU, UK, South Korea per LICENSE). Review LICENSE before commercial use."
            ),
            windows_compatibility="Supported — isolated .venv-ai (PyTorch CUDA 12.6, zero C++ builds for shape)",
            phase_available="Phase 2",
            installable_in_phase2=True,
            required_dependencies=[
                "Isolated .venv-ai (Python 3.13)",
                "torch / torchvision (cu126)",
                "hy3dgen v2.0.2 (--no-deps)",
                "diffusers, transformers, accelerate, safetensors, scikit-image, trimesh",
            ],
            backend_id="hy3dgen_local",
            pipeline_subfolder="hunyuan3d-dit-v2-mv",
            checkpoint_rel_path="hunyuan3d-dit-v2-mv/model.fp16.safetensors",
            config_rel_path="hunyuan3d-dit-v2-mv/config.yaml",
            supports_guidance_scale=True,
            default_steps=30,
            default_guidance_scale=5.0,
            relative_subdir="tencent/Hunyuan3D-2mv",
            notes=(
                "Primary Phase 2 multiview geometry model. Runs offline from H:\\Forge3D\\Models with "
                "no duplicate HuggingFace cache. Requires RGBA cutout images with subject centered."
            ),
            tags=["multiview", "geometry", "recommended", "safetensors"],
        ),
        LocalModelEntry(
            model_id="hunyuan3d-2mv-turbo",
            display_name="Tencent Hunyuan3D 2mv Turbo (Shape)",
            provider="Tencent Hunyuan",
            version="2.0-mv-turbo (fp16)",
            description=(
                "Guidance-distilled fast multiview variant of Hunyuan3D-2mv. Uses fewer inference "
                "steps without classifier-free guidance overhead."
            ),
            repository="https://github.com/Tencent-Hunyuan/Hunyuan3D-2",
            source_url="https://github.com/Tencent-Hunyuan/Hunyuan3D-2",
            hf_repo_url="https://huggingface.co/tencent/Hunyuan3D-2mv",
            supported_views=["front", "left", "back", "right"],
            output_types=["GLB (untextured geometry)"],
            files=[
                ModelFileSpec(
                    rel_path="hunyuan3d-dit-v2-mv-turbo/config.yaml",
                    url="https://huggingface.co/tencent/Hunyuan3D-2mv/resolve/main/hunyuan3d-dit-v2-mv-turbo/config.yaml",
                    size_bytes=1667,
                    sha256="",
                ),
                ModelFileSpec(
                    rel_path="hunyuan3d-dit-v2-mv-turbo/model.fp16.safetensors",
                    url="https://huggingface.co/tencent/Hunyuan3D-2mv/resolve/main/hunyuan3d-dit-v2-mv-turbo/model.fp16.safetensors",
                    size_bytes=4930777530,
                    sha256="172d7a989b99f66af760da0080d8c6f6350c72609536cf0c55b87a4afa574e45",
                ),
                ModelFileSpec(
                    rel_path="LICENSE",
                    url="https://huggingface.co/tencent/Hunyuan3D-2mv/resolve/main/LICENSE",
                    size_bytes=17828,
                    required=False,
                ),
                ModelFileSpec(
                    rel_path="NOTICE",
                    url="https://huggingface.co/tencent/Hunyuan3D-2mv/resolve/main/NOTICE",
                    size_bytes=32064,
                    required=False,
                ),
            ],
            estimated_download_gb=4.59,
            estimated_vram_gb=8.0,
            license_name="Tencent Hunyuan 3D Community License",
            license_url="https://huggingface.co/tencent/Hunyuan3D-2mv/blob/main/LICENSE",
            license_notes=(
                "Open for research and qualifying commercial use; review regional LICENSE terms."
            ),
            windows_compatibility="Supported — isolated .venv-ai (PyTorch CUDA 12.6)",
            phase_available="Phase 2",
            installable_in_phase2=True,
            required_dependencies=[
                "Isolated .venv-ai (Python 3.13)",
                "torch / torchvision (cu126)",
                "hy3dgen v2.0.2 (--no-deps)",
            ],
            backend_id="hy3dgen_local",
            pipeline_subfolder="hunyuan3d-dit-v2-mv-turbo",
            checkpoint_rel_path="hunyuan3d-dit-v2-mv-turbo/model.fp16.safetensors",
            config_rel_path="hunyuan3d-dit-v2-mv-turbo/config.yaml",
            supports_guidance_scale=False,
            default_steps=10,
            default_guidance_scale=5.0,
            relative_subdir="tencent/Hunyuan3D-2mv-turbo",
            notes=(
                "Optional fast distilled variant sharing the same architecture. "
                "Do not install unless rapid Draft iterations are needed alongside 2mv."
            ),
            tags=["multiview", "geometry", "fast", "safetensors"],
        ),
        LocalModelEntry(
            model_id="hunyuan3d-2-shape",
            display_name="Tencent Hunyuan3D 2 (Single-View DiT)",
            provider="Tencent Hunyuan",
            version="2.0 (fp16)",
            description="Single-image shape generator. Hunyuan3D-2mv already covers single-view Front input.",
            repository="https://github.com/Tencent-Hunyuan/Hunyuan3D-2",
            source_url="https://github.com/Tencent-Hunyuan/Hunyuan3D-2",
            hf_repo_url="https://huggingface.co/tencent/Hunyuan3D-2",
            supported_views=["front"],
            output_types=["GLB (untextured geometry)"],
            estimated_download_gb=5.2,
            estimated_vram_gb=6.5,
            license_name="Tencent Hunyuan 3D Community License",
            license_url="https://huggingface.co/tencent/Hunyuan3D-2/blob/main/LICENSE.txt",
            license_notes="Check regional restrictions before commercial deployment.",
            windows_compatibility="Supported",
            phase_available="Catalog Only",
            installable_in_phase2=False,
            relative_subdir="tencent/Hunyuan3D-2",
            notes="Superseded for Phase 2 by Hunyuan3D-2mv, which supports both 1-view and 4-view inputs.",
            tags=["single-image", "geometry"],
        ),
        LocalModelEntry(
            model_id="hunyuan3d-paint",
            display_name="Tencent Hunyuan3D-Paint (Texture)",
            provider="Tencent Hunyuan",
            version="2.0-paint",
            description="Multi-view texture synthesis stage (out of scope for Phase 2 geometry focus).",
            repository="https://github.com/Tencent-Hunyuan/Hunyuan3D-2",
            source_url="https://github.com/Tencent-Hunyuan/Hunyuan3D-2",
            hf_repo_url="https://huggingface.co/tencent/Hunyuan3D-2",
            supported_views=["front", "left", "back", "right"],
            output_types=["PBR Albedo / Texture Maps"],
            estimated_download_gb=7.5,
            estimated_vram_gb=14.0,
            license_name="Tencent Hunyuan 3D Community License",
            license_url="https://huggingface.co/tencent/Hunyuan3D-2/blob/main/LICENSE.txt",
            license_notes="Check regional restrictions before commercial deployment.",
            windows_compatibility="Requires custom rasterizer build (MSVC + CUDA)",
            phase_available="Phase 5",
            installable_in_phase2=False,
            relative_subdir="tencent/Hunyuan3D-Paint",
            notes="Deferred to Phase 5 texturing. Must run split-stage after unloading shape model.",
            tags=["texturing", "split-stage"],
        ),
        LocalModelEntry(
            model_id="triposg",
            display_name="TripoSG (1.5B Rectified Flow)",
            provider="VAST AI Research",
            version="1.5B",
            description="Lightweight single-image rectified-flow mesh generator.",
            repository="https://github.com/VAST-AI-Research/TripoSG",
            source_url="https://github.com/VAST-AI-Research/TripoSG",
            supported_views=["front"],
            output_types=["GLB (untextured geometry)"],
            estimated_download_gb=3.8,
            estimated_vram_gb=8.0,
            license_name="MIT",
            license_notes="Permissive open-source license.",
            windows_compatibility="Supported (future backend adapter)",
            phase_available="Future Adapter",
            installable_in_phase2=False,
            relative_subdir="triposg",
            notes="Commercial-friendly MIT fallback candidate for future adapter expansion.",
            tags=["single-image", "fast", "mit"],
        ),
        LocalModelEntry(
            model_id="step1x-3d",
            display_name="Step1X-3D (1.3B Hybrid VAE-DiT)",
            provider="StepFun AI",
            version="1.3B",
            description="Apache 2.0 geometry DiT + SDXL texture pipeline.",
            repository="https://github.com/stepfun-ai/Step1X-3D",
            source_url="https://github.com/stepfun-ai/Step1X-3D",
            supported_views=["front"],
            output_types=["GLB (geometry)", "Textured GLB (Phase 5)"],
            estimated_download_gb=9.2,
            estimated_vram_gb=15.0,
            license_name="Apache 2.0",
            license_notes="Permissive commercial-friendly license.",
            windows_compatibility="Geometry supported; texture stage tighter on 16 GB",
            phase_available="Future Adapter",
            installable_in_phase2=False,
            relative_subdir="step1x-3d",
            notes="Permissive commercial alternative for future backend adapter expansion.",
            tags=["single-image", "apache-2.0"],
        ),
        LocalModelEntry(
            model_id="trellis-v1",
            display_name="Microsoft TRELLIS (v1)",
            provider="Microsoft",
            version="v1",
            description="High-fidelity single-image shape + texture model (WSL2 recommended for CUDA ext).",
            repository="https://github.com/microsoft/TRELLIS",
            source_url="https://github.com/microsoft/TRELLIS",
            supported_views=["front"],
            output_types=["GLB (geometry + appearance)"],
            estimated_download_gb=6.5,
            estimated_vram_gb=16.0,
            license_name="MIT (verify nvdiffrast dependency terms)",
            license_notes="Core model is MIT; optional CUDA rasterizer deps have separate licenses.",
            windows_compatibility="Recommended via WSL2 for CUDA extensions",
            phase_available="Future Adapter",
            installable_in_phase2=False,
            relative_subdir="trellis-v1",
            notes="TRELLIS.2 targets 24 GB+ VRAM; v1 fits 16 GB. Not required in Phase 2.",
            tags=["single-image", "wsl2-preferred"],
        ),
        LocalModelEntry(
            model_id="comfyui-local",
            display_name="ComfyUI Local Inference Server",
            provider="ComfyUI Community",
            version="Latest",
            description="Alternative external inference host (Option B — not selected for Phase 2).",
            repository="https://github.com/comfyanonymous/ComfyUI",
            source_url="https://github.com/comfyanonymous/ComfyUI",
            supported_views=["front", "left", "back", "right"],
            output_types=["Workflow-dependent"],
            estimated_download_gb=2.5,
            estimated_vram_gb=8.0,
            license_name="GPL-3.0",
            license_notes="Local HTTP/WebSocket host; model licenses apply individually.",
            windows_compatibility="Windows Portable supported",
            phase_available="Optional Alternative",
            installable_in_phase2=False,
            relative_subdir="comfyui",
            notes="Direct .venv-ai worker (Option A) was selected instead to avoid duplicate server maintenance.",
            tags=["backend-host", "optional"],
        ),
        # --- Phase 3 Local Vision-Language Models & Runtimes ---
        LocalModelEntry(
            model_id="qwen4-35b-a3b-local-mmproj",
            display_name="Qwen4 35B-A3B Uncensored (Local Reuse + F16 mmproj)",
            provider="AtomicChat / Qwen4 Community",
            version="AD-IQ2_XS (external) + F16 mmproj",
            description=(
                "Reuses the user's existing local Qwen4-35B-A3B-Uncensored-AD-IQ2_XS GGUF shards "
                "in D:\\models\\ paired with the matching FP16 vision projector stored inside Forge3D's model folder."
            ),
            repository="https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
            source_url="https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
            hf_repo_url="https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
            supported_views=["multi-image"],
            output_types=["Structured JSON Inspection Report"],
            files=[
                ModelFileSpec(
                    rel_path="mmproj-Qwen4-35B-A3B-F16.gguf",
                    url="https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-F16.gguf",
                    size_bytes=899283104,
                    sha256="2cbab98319622627295d8bc182e79e504e5417c868633119fe1c0037561f1855",
                ),
            ],
            estimated_download_gb=0.84,
            estimated_vram_gb=13.8,
            license_name="Apache 2.0",
            license_url="https://www.apache.org/licenses/LICENSE-2.0",
            license_notes="Apache 2.0 license. Reuses existing external weights without modifying them.",
            windows_compatibility="Experimental — reuses D:\\llama.cpp\\llama-server.exe (CUDA 12.4, b13718)",
            phase_available="Phase 3",
            model_role="vision",
            installable_in_current_phase=True,
            required_dependencies=[
                "Existing D:\\models\\Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00001/00002-of-00002.gguf",
                "Existing D:\\llama.cpp\\llama-server.exe (build 13718, CUDA 12.4)",
            ],
            backend_id="llamacpp_local",
            checkpoint_rel_path="mmproj-Qwen4-35B-A3B-F16.gguf",
            external_checkpoint_path=r"D:\models\Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00001-of-00002.gguf",
            extra_launch_args=[
                "--load-mode", "mmap",
                "--lazy-mode", "on",
                "--reasoning", "off",
                "-fa", "on",
                "--cache-type-k", "q8_0",
                "--cache-type-v", "q8_0",
                "-b", "1024",
                "-ub", "256",
                "--jinja",
            ],
            relative_subdir="AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
            notes=(
                "Milestone 3E evaluation candidate reusing existing local Qwen4 AD-IQ2_XS weights. "
                "Shard 2 (PLE table) is lazily mmap'd; VRAM usage is tight on 16 GB GPUs."
            ),
            tags=["vision", "local-reuse", "experimental", "gguf", "apache-2.0"],
        ),
        LocalModelEntry(
            model_id="qwen3-vl-8b-gguf-q8",
            display_name="Qwen3-VL 8B Instruct (GGUF Q8_0) [Recommended]",
            provider="Qwen (Alibaba)",
            version="8B Q8_0 + F16 mmproj",
            description=(
                "Primary recommended local VLM for Phase 3 multi-image 3D asset inspection. "
                "Near-lossless 8-bit LLM paired with full FP16 vision encoder (mmproj) via llama.cpp CUDA."
            ),
            repository="https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF",
            source_url="https://github.com/QwenLM/Qwen3-VL",
            hf_repo_url="https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF",
            supported_views=["multi-image"],
            output_types=["Structured JSON Inspection Report"],
            files=[
                ModelFileSpec(
                    rel_path="Qwen3VL-8B-Instruct-Q8_0.gguf",
                    url="https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/resolve/main/Qwen3VL-8B-Instruct-Q8_0.gguf",
                    size_bytes=8709519456,
                    sha256="0d264b3941185d00a74f75c4245521dae088ff1efc90ab8d1754e83f5844adb0",
                ),
                ModelFileSpec(
                    rel_path="mmproj-Qwen3VL-8B-Instruct-F16.gguf",
                    url="https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/resolve/main/mmproj-Qwen3VL-8B-Instruct-F16.gguf",
                    size_bytes=1159029824,
                    sha256="ca524100ebf825c9a870db1c580d03879e0da0ab2541697e2458e64891cf9d38",
                ),
            ],
            estimated_download_gb=9.19,
            estimated_vram_gb=10.8,
            license_name="Apache 2.0",
            license_url="https://www.apache.org/licenses/LICENSE-2.0",
            license_notes="Permissive open-source license suitable for research and commercial use.",
            windows_compatibility="Supported — llama.cpp CUDA 12.4 binary (zero Triton/MSVC build needed)",
            phase_available="Phase 3",
            model_role="vision",
            installable_in_current_phase=True,
            required_dependencies=[
                "llama.cpp Windows CUDA 12.4 runtime (b13718, ~748 MiB)",
                "RTX 4070 Ti SUPER 16 GB VRAM (sequentially unloads Hunyuan3D first)",
            ],
            backend_id="llamacpp_local",
            checkpoint_rel_path="Qwen3VL-8B-Instruct-Q8_0.gguf",
            extra_launch_args=[
                "--load-mode", "none",
                "-fa", "on",
                "--cache-type-k", "q8_0",
                "--cache-type-v", "q8_0",
                "--jinja",
            ],
            relative_subdir="Qwen/Qwen3-VL-8B-Instruct-GGUF",
            notes="Best visual reasoning fidelity within 16 GB VRAM (~10.8–12.0 GiB resident with 16K context).",
            tags=["vision", "recommended", "gguf", "apache-2.0"],
        ),
        LocalModelEntry(
            model_id="qwen3-vl-8b-gguf-q4km",
            display_name="Qwen3-VL 8B Instruct (GGUF Q4_K_M)",
            provider="Qwen (Alibaba)",
            version="8B Q4_K_M + F16 mmproj",
            description="Lighter 4-bit quantized Qwen3-VL 8B leaving extra VRAM headroom alongside Blender.",
            repository="https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF",
            source_url="https://github.com/QwenLM/Qwen3-VL",
            hf_repo_url="https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF",
            supported_views=["multi-image"],
            output_types=["Structured JSON Inspection Report"],
            files=[
                ModelFileSpec(
                    rel_path="Qwen3VL-8B-Instruct-Q4_K_M.gguf",
                    url="https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/resolve/main/Qwen3VL-8B-Instruct-Q4_K_M.gguf",
                    size_bytes=5027784800,
                    sha256="67d1659bfe71b89d50b45a4ad1a9e5b997e5bb16ce5da66a6a6167abd569e9e2",
                ),
                ModelFileSpec(
                    rel_path="mmproj-Qwen3VL-8B-Instruct-F16.gguf",
                    url="https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/resolve/main/mmproj-Qwen3VL-8B-Instruct-F16.gguf",
                    size_bytes=1159029824,
                    sha256="ca524100ebf825c9a870db1c580d03879e0da0ab2541697e2458e64891cf9d38",
                ),
            ],
            estimated_download_gb=5.76,
            estimated_vram_gb=8.2,
            license_name="Apache 2.0",
            license_url="https://www.apache.org/licenses/LICENSE-2.0",
            license_notes="Permissive open-source license.",
            windows_compatibility="Supported — llama.cpp CUDA 12.4 binary",
            phase_available="Phase 3",
            model_role="vision",
            installable_in_current_phase=True,
            required_dependencies=["llama.cpp Windows CUDA 12.4 runtime (b13718)"],
            backend_id="llamacpp_local",
            checkpoint_rel_path="Qwen3VL-8B-Instruct-Q4_K_M.gguf",
            relative_subdir="Qwen/Qwen3-VL-8B-Instruct-GGUF",
            notes="Good fallback if extra VRAM headroom is needed (~7.0–8.5 GiB).",
            tags=["vision", "gguf", "apache-2.0"],
        ),
        LocalModelEntry(
            model_id="qwen3-vl-4b-gguf-q8",
            display_name="Qwen3-VL 4B Instruct (GGUF Q8_0)",
            provider="Qwen (Alibaba)",
            version="4B Q8_0 + F16 mmproj",
            description="Compact high-precision 4B multimodal model for faster inspection passes.",
            repository="https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF",
            source_url="https://github.com/QwenLM/Qwen3-VL",
            hf_repo_url="https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF",
            supported_views=["multi-image"],
            output_types=["Structured JSON Inspection Report"],
            files=[
                ModelFileSpec(
                    rel_path="Qwen3VL-4B-Instruct-Q8_0.gguf",
                    url="https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/resolve/main/Qwen3VL-4B-Instruct-Q8_0.gguf",
                    size_bytes=4280406144,
                    sha256="054721f478bc5fa6beffb7f38eae575d45298f88cbb8d2f83ef675a727863eb1",
                ),
                ModelFileSpec(
                    rel_path="mmproj-Qwen3VL-4B-Instruct-F16.gguf",
                    url="https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/resolve/main/mmproj-Qwen3VL-4B-Instruct-F16.gguf",
                    size_bytes=836180256,
                    sha256="256f3a43bd4205ffef48d6b92715e1e70b5b0e9aef06522584967513a9985331",
                ),
            ],
            estimated_download_gb=4.77,
            estimated_vram_gb=6.8,
            license_name="Apache 2.0",
            license_url="https://www.apache.org/licenses/LICENSE-2.0",
            license_notes="Permissive open-source license.",
            windows_compatibility="Supported — llama.cpp CUDA 12.4 binary",
            phase_available="Phase 3",
            model_role="vision",
            installable_in_current_phase=True,
            required_dependencies=["llama.cpp Windows CUDA 12.4 runtime (b13718)"],
            backend_id="llamacpp_local",
            checkpoint_rel_path="Qwen3VL-4B-Instruct-Q8_0.gguf",
            relative_subdir="Qwen/Qwen3-VL-4B-Instruct-GGUF",
            notes="Fastest Qwen3-VL option (~6.0–7.0 GiB VRAM).",
            tags=["vision", "fast", "gguf", "apache-2.0"],
        ),
        LocalModelEntry(
            model_id="qwen3-vl-4b-bf16",
            display_name="Qwen3-VL 4B Instruct (Transformers BF16)",
            provider="Qwen (Alibaba)",
            version="4B BF16 safetensors",
            description="Native Transformers safetensors alternative running inside isolated .venv-vision.",
            repository="https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct",
            source_url="https://github.com/QwenLM/Qwen3-VL",
            hf_repo_url="https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct",
            supported_views=["multi-image"],
            output_types=["Structured JSON Inspection Report"],
            estimated_download_gb=8.28,
            estimated_vram_gb=10.5,
            license_name="Apache 2.0",
            license_url="https://www.apache.org/licenses/LICENSE-2.0",
            license_notes="Permissive open-source license.",
            windows_compatibility="Supported via isolated .venv-vision (Transformers 5.x)",
            phase_available="Phase 3 (Alt)",
            model_role="vision",
            installable_in_current_phase=False,
            required_dependencies=["Isolated .venv-vision (scripts/setup_vision_venv.ps1)"],
            backend_id="transformers_vision_local",
            relative_subdir="Qwen/Qwen3-VL-4B-Instruct",
            notes="Alternative backend if Transformers safetensors inference is preferred over llama.cpp GGUF.",
            tags=["vision", "safetensors", "apache-2.0"],
        ),
        LocalModelEntry(
            model_id="llamacpp-win-cuda12",
            display_name="llama.cpp Runtime (Windows CUDA 12.4)",
            provider="ggml-org",
            version="b13718",
            description="Official prebuilt llama-server.exe + CUDA 12.4 runtime DLLs powering local Qwen3-VL GGUF inference.",
            repository="https://github.com/ggml-org/llama.cpp",
            source_url="https://github.com/ggml-org/llama.cpp/releases/tag/b13718",
            supported_views=["runtime"],
            output_types=["Local 127.0.0.1 OpenAI-compatible Server"],
            files=[
                ModelFileSpec(
                    rel_path="llama-b13718-bin-win-cuda-12.4-x64.zip",
                    url="https://github.com/ggml-org/llama.cpp/releases/download/b13718/llama-b13718-bin-win-cuda-12.4-x64.zip",
                    size_bytes=392403381,
                    sha256="bef620e2868ccc8826c800d74545df261291cd049a501afc9ce07708d61ca49e",
                ),
                ModelFileSpec(
                    rel_path="cudart-llama-bin-win-cuda-12.4-x64.zip",
                    url="https://github.com/ggml-org/llama.cpp/releases/download/b13718/cudart-llama-bin-win-cuda-12.4-x64.zip",
                    size_bytes=391443627,
                    sha256="8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6",
                ),
            ],
            estimated_download_gb=0.73,
            estimated_vram_gb=0.0,
            license_name="MIT",
            license_url="https://github.com/ggml-org/llama.cpp/blob/master/LICENSE",
            license_notes="MIT license; CUDA redistributables follow NVIDIA CUDA EULA.",
            windows_compatibility="Windows x64 + RTX 4070 Ti SUPER (CC 8.9)",
            phase_available="Phase 3",
            model_role="runtime",
            installable_in_current_phase=True,
            required_dependencies=["NVIDIA Driver supporting CUDA 12.4+ (host has CUDA 13.2)"],
            backend_id="llamacpp_local",
            relative_subdir="runtime/llama_cpp_bin",
            notes="Unpack both zips into H:\\Forge3D\\Models\\runtime\\llama_cpp_bin after user-confirmed download.",
            tags=["runtime", "vision", "mit"],
        ),
    ]

    for entry in entries:
        if entry.installable_in_phase2:
            entry.installable_in_current_phase = True
        if models_dir:
            target = entry.model_dir(models_dir)
            if target.exists():
                files = [f for f in target.rglob("*") if f.is_file()]
                if files:
                    total_bytes = sum(f.stat().st_size for f in files)
                    entry.disk_usage_gb = round(total_bytes / (1024**3), 3)
                has_part = any(f.name.endswith(".part") for f in files)
                if entry.checkpoint_rel_path:
                    ckpt = target / entry.checkpoint_rel_path
                    cfg = target / entry.config_rel_path if entry.config_rel_path else None
                    ext_ok = (
                        not entry.external_checkpoint_path
                        or Path(entry.external_checkpoint_path).exists()
                    )
                    manifest = target / "install_manifest.json"
                    if ckpt.exists() and (cfg is None or cfg.exists()) and ext_ok:
                        entry.installed = True
                        entry.install_status = "installed_verified" if manifest.exists() else "installed_unverified"
                    elif has_part:
                        entry.install_status = "partial_download"
                    else:
                        entry.install_status = "not_installed"
                elif files:
                    entry.installed = True
                    entry.install_status = "installed_unverified"

        if gpu_vram_gb >= entry.estimated_vram_gb + 1.5:
            entry.tags.append("fits-vram")
        elif gpu_vram_gb >= entry.estimated_vram_gb:
            entry.tags.append("tight-vram")
        else:
            entry.tags.append("exceeds-vram")

    return entries


def get_model_entry(model_id: str, models_dir: Path | None = None, gpu_vram_gb: float = 16.0) -> LocalModelEntry | None:
    for entry in get_model_catalog(models_dir=models_dir, gpu_vram_gb=gpu_vram_gb):
        if entry.model_id == model_id:
            return entry
    return None
