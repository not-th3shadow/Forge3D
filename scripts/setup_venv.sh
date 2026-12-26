#!/usr/bin/env bash
# Creates and populates the isolated Python 3.13 virtual environment for Forge3D (Linux/macOS).
# Mirrors scripts/setup_venv.ps1: venv + pip install -e ".[dev]" + import verification.
set -euo pipefail

FORCE_RECREATE=0
if [[ "${1:-}" == "--force-recreate" ]]; then
    FORCE_RECREATE=1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="$REPO_ROOT/.venv"

find_python() {
    # 1. Prefer uv-managed CPython 3.13 (works on distros without python3.13 packages)
    if command -v uv >/dev/null 2>&1; then
        local py
        if py="$(uv python find 3.13 2>/dev/null)"; then
            echo "$py"
            return 0
        fi
    fi
    # 2. System interpreters, newest compatible first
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
    echo "Install Python 3.13 or uv (https://github.com/astral-sh/uv) and re-run." >&2
    exit 1
fi
echo "Using base Python: $PYTHON_EXE"
"$PYTHON_EXE" --version

if [[ $FORCE_RECREATE -eq 1 && -d "$VENV_DIR" ]]; then
    echo "Removing existing virtual environment: $VENV_DIR"
    rm -rf "$VENV_DIR"
fi

if [[ ! -x "$VENV_DIR/bin/python3" ]]; then
    echo "Creating virtual environment at $VENV_DIR ..."
    if command -v uv >/dev/null 2>&1; then
        uv venv --python "$PYTHON_EXE" "$VENV_DIR"
    else
        "$PYTHON_EXE" -m venv "$VENV_DIR"
    fi
else
    echo "Virtual environment already exists at $VENV_DIR"
fi

echo "Upgrading pip/setuptools/wheel ..."
if command -v uv >/dev/null 2>&1; then
    VIRTUAL_ENV="$VENV_DIR" uv pip install --upgrade pip setuptools wheel
else
    "$VENV_DIR/bin/python3" -m pip install --upgrade pip setuptools wheel
fi

echo "Installing Forge3D (editable) with dev dependencies ..."
cd "$REPO_ROOT"
if command -v uv >/dev/null 2>&1; then
    VIRTUAL_ENV="$VENV_DIR" uv pip install -e ".[dev]"
else
    "$VENV_DIR/bin/python3" -m pip install -e ".[dev]"
fi

echo "Verifying key imports ..."
"$VENV_DIR/bin/python3" -c \
    "import PySide6, OpenGL, numpy, trimesh, cv2, PIL, pydantic, psutil, pytest, pytestqt; print('ALL_IMPORTS_OK')"

echo "Forge3D virtual environment ready."