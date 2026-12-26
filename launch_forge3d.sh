#!/usr/bin/env bash
# Launches Forge3D from the isolated .venv (Linux/macOS counterpart of launch_forge3d.ps1).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PY="$REPO_ROOT/.venv/bin/python3"

if [[ ! -x "$VENV_PY" ]]; then
    echo "ERROR: .venv not found. Run scripts/setup_venv.sh first." >&2
    exit 1
fi

exec "$VENV_PY" -m forge3d "$@"