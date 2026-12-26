"""Dynamic Blender installation detector for Windows/Linux/macOS (zero hardcoded user paths)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

from forge3d.core.models import BlenderInstallation


def _probe_blender_version(exe: Path) -> str:
    try:
        proc = subprocess.run(
            [str(exe), "--version"],
            capture_output=True,
            text=True,
            timeout=6.0,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        first = (proc.stdout or proc.stderr or "").splitlines()
        if first:
            match = re.search(r"Blender\s+([0-9]+\.[0-9]+(?:\.[0-9]+)?(?:\s+LTS)?)", first[0])
            if match:
                return f"Blender {match.group(1)}"
            return first[0].strip()
    except Exception:
        pass
    return "Unknown version"


def _search_registry_for_blender() -> list[Path]:
    found: list[Path] = []
    if os.name != "nt":
        return found
    try:
        import winreg
    except ImportError:
        return found

    roots = (
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall"),
        (winreg.HKEY_CURRENT_USER, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
    )
    for hive, subkey in roots:
        try:
            key = winreg.OpenKey(hive, subkey)
        except OSError:
            continue
        try:
            count = winreg.QueryInfoKey(key)[0]
            for i in range(count):
                try:
                    name = winreg.EnumKey(key, i)
                    entry = winreg.OpenKey(key, name)
                    try:
                        disp, _ = winreg.QueryValueEx(entry, "DisplayName")
                        if "blender" not in str(disp).lower():
                            continue
                        loc, _ = winreg.QueryValueEx(entry, "InstallLocation")
                        if loc:
                            exe = Path(str(loc)) / "blender.exe"
                            if exe.exists():
                                found.append(exe)
                    except OSError:
                        pass
                    finally:
                        winreg.CloseKey(entry)
                except OSError:
                    continue
        finally:
            winreg.CloseKey(key)
    return found


def _search_posix_blender() -> list[tuple[Path, str]]:
    """Locate Blender installs on Linux/macOS from snap, flatpak, /opt and home layouts."""
    found: list[tuple[Path, str]] = []
    home = Path.home()

    # Snap: /snap/blender/<version>/bin/blender (highest version first)
    for exe in sorted(Path("/snap/blender").glob("*/bin/blender"), reverse=True):
        found.append((exe, "snap"))
    if Path("/snap/bin/blender").exists():
        found.append((Path("/snap/bin/blender"), "snap"))

    # Flatpak: system and per-user deployments
    flatpak_roots = (
        Path("/var/lib/flatpak/app/org.blender.Blender/x86_64"),
        home / ".local/share/flatpak/app/org.blender.Blender/x86_64",
    )
    for root in flatpak_roots:
        if root.exists():
            for exe in sorted(root.glob("*/files/bin/blender"), reverse=True):
                found.append((exe, "flatpak"))

    # Manual installs under /opt (e.g. /opt/blender-5.2.3-linux-x64/blender)
    opt = Path("/opt")
    if opt.exists():
        for pattern in ("blender*/blender", "Blender*/blender"):
            for exe in sorted(opt.glob(pattern)):
                found.append((exe, "/opt"))

    # Per-user manual installs (~/blender-5.2.3-linux-x64/blender)
    for exe in sorted(home.glob("blender*/blender"), reverse=True):
        found.append((exe, "home"))

    return found


def detect_blender_installations(custom_path: str = "") -> list[BlenderInstallation]:
    """Detect available Blender executables from custom config, standard dirs, registry, Steam, and PATH."""
    candidates: list[tuple[Path, str]] = []
    seen: set[str] = set()

    def _add(p: Path, source: str) -> None:
        if not p.exists() or not p.is_file():
            return
        norm = str(p.resolve()).lower()
        if norm in seen:
            return
        seen.add(norm)
        candidates.append((p.resolve(), source))

    if custom_path:
        _add(Path(custom_path), "configured")

    on_path = shutil.which("blender")
    if on_path:
        _add(Path(on_path), "PATH")

    for base in (
        Path(r"C:\Program Files\Blender Foundation"),
        Path(r"C:\Program Files (x86)\Blender Foundation"),
        Path(r"D:\Blender"),
        Path(r"H:\Blender"),
    ):
        if base.exists():
            for exe in sorted(base.glob("*/blender.exe"), reverse=True):
                _add(exe, "standard")
            direct = base / "blender.exe"
            if direct.exists():
                _add(direct, "standard")

    for steam_exe in (
        Path(r"C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe"),
        Path(r"D:\SteamLibrary\steamapps\common\Blender\blender.exe"),
        Path(r"H:\SteamLibrary\steamapps\common\Blender\blender.exe"),
    ):
        _add(steam_exe, "Steam")

    for reg_exe in _search_registry_for_blender():
        _add(reg_exe, "registry")

    if os.name != "nt":
        for exe, source in _search_posix_blender():
            _add(exe, source)

    installs: list[BlenderInstallation] = []
    for exe, source in candidates:
        installs.append(
            BlenderInstallation(
                executable=str(exe),
                version=_probe_blender_version(exe),
                source=source,
            )
        )
    return installs


_WINDOWS_BLENDER_EXE = r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"


def resolve_blender_executable() -> str:
    """Platform-aware Blender executable for standalone scripts/tests.

    Prefers `blender` on PATH (pacman/AUR installs on Linux), falls back to the classic
    Windows install path so upstream scripts keep working unchanged on Windows.
    """
    on_path = shutil.which("blender")
    if on_path:
        return on_path
    return _WINDOWS_BLENDER_EXE
