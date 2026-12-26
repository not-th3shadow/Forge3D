#!/usr/bin/env bash
# Creates the isolated .venv-ai for Forge3D Phase 2 (Hunyuan3D-2mv local geometry generation).
# POSIX counterpart of setup_ai_venv.ps1. Installs ROCm PyTorch wheels instead of CUDA 12.6;
# does NOT touch .venv, system Python, or download any model weights.
set -euo pipefail

FORCE_RECREATE=0
if [[ "${1:-}" == "--force-recreate" ]]; then
    FORCE_RECREATE=1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="$REPO_ROOT/.venv-ai"
REQ_FILE="$REPO_ROOT/requirements-ai.txt"
TORCH_INDEX="${FORGE3D_TORCH_INDEX:-https://download.pytorch.org/whl/rocm7.1}"

find_python() {
    if command -v uv >/dev/null 2>&1; then
        local py
        if py="$(uv python find 3.13 2>/dev/null)"; then
            echo "$py"
            return 0
        fi
    fi
    for cand in python3.13 python3.12 python3.11 python3; do
        if command -v "$cand" >/dev/null 2>&1; then
            echo "$(command -v "$cand")"
            return 0
        fi
    done
    echo ""
}

PYTHON_EXE="$(find_python)"
if [[ -z "$PYTHON_EXE" ]]; then
    echo "ERROR: Compatible Python (3.11-3.13) not found." >&2
    exit 1
fi
echo "Using base Python for AI worker: $PYTHON_EXE"
"$PYTHON_EXE" --version

if [[ $FORCE_RECREATE -eq 1 && -d "$VENV_DIR" ]]; then
    echo "Removing existing AI virtual environment: $VENV_DIR"
    rm -rf "$VENV_DIR"
fi

if [[ ! -x "$VENV_DIR/bin/python3" ]]; then
    echo "Creating isolated AI virtual environment at $VENV_DIR ..."
    if command -v uv >/dev/null 2>&1; then
        uv venv --python "$PYTHON_EXE" "$VENV_DIR"
    else
        "$PYTHON_EXE" -m venv "$VENV_DIR"
    fi
else
    echo "AI virtual environment already exists at $VENV_DIR"
fi

echo "Upgrading pip/setuptools/wheel ..."
if command -v uv >/dev/null 2>&1; then
    VIRTUAL_ENV="$VENV_DIR" uv pip install --upgrade pip setuptools wheel
else
    "$VENV_DIR/bin/python3" -m pip install --upgrade pip setuptools wheel
fi

echo "Installing PyTorch + torchvision (ROCm wheels: $TORCH_INDEX) ..."
if command -v uv >/dev/null 2>&1; then
    VIRTUAL_ENV="$VENV_DIR" uv pip install torch torchvision --index-url "$TORCH_INDEX"
else
    "$VENV_DIR/bin/python3" -m pip install torch torchvision --index-url "$TORCH_INDEX"
fi

echo "Installing Hunyuan3D-2mv shapegen dependencies from requirements-ai.txt ..."
if command -v uv >/dev/null 2>&1; then
    VIRTUAL_ENV="$VENV_DIR" uv pip install -r "$REQ_FILE"
else
    "$VENV_DIR/bin/python3" -m pip install -r "$REQ_FILE"
fi

echo "Installing hy3dgen (Tencent-Hunyuan/Hunyuan3D-2 source, --no-deps) ..."
TMP_ROOT="$(mktemp -d /tmp/forge3d_hy3dgen_XXXXXXXX)"
ZIP_PATH="$TMP_ROOT/Hunyuan3D-2-main.zip"
curl -sL -o "$ZIP_PATH" "https://github.com/Tencent-Hunyuan/Hunyuan3D-2/archive/refs/heads/main.zip"
unzip -q "$ZIP_PATH" -d "$TMP_ROOT"
if [[ ! -f "$TMP_ROOT/Hunyuan3D-2-main/setup.py" ]]; then
    echo "ERROR: Extracted Hunyuan3D-2 archive missing setup.py" >&2
    rm -rf "$TMP_ROOT"
    exit 1
fi
if command -v uv >/dev/null 2>&1; then
    VIRTUAL_ENV="$VENV_DIR" uv pip install --no-deps "$TMP_ROOT/Hunyuan3D-2-main"
else
    "$VENV_DIR/bin/python3" -m pip install --no-deps "$TMP_ROOT/Hunyuan3D-2-main"
fi
rm -rf "$TMP_ROOT"

echo "Verifying AI worker environment (NO model weights downloaded) ..."
"$VENV_DIR/bin/python3" -c "import torch, torchvision, trimesh, safetensors, diffusers, transformers, accelerate, einops, omegaconf, skimage, scipy, cv2, PIL, yaml, pymeshlab, psutil; from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline; cuda = torch.cuda.is_available(); name = torch.cuda.get_device_name(0) if cuda else 'CPU'; print('AI_ENV_OK', torch.__version__, 'CUDA=' + str(cuda), name); raise SystemExit(0 if cuda else 2)"

echo "Forge3D isolated AI worker environment (.venv-ai) is ready."