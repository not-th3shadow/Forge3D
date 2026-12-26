"""Environment and hardware detection (OS, CPU, RAM, disks, NVIDIA GPU, Python, Git, WSL, MSVC)."""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import psutil


def _run_text(cmd: list[str], timeout: float = 5.0) -> str:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
        return (proc.stdout + "\n" + proc.stderr).strip()
    except Exception:
        return ""


def parse_nvidia_smi_csv(csv_line: str) -> dict[str, Any]:
    """Parse a single CSV line returned by nvidia-smi --query-gpu."""
    parts = [p.strip() for p in csv_line.split(",")]
    if len(parts) < 6:
        return {}

    def _to_float(val: str) -> float:
        try:
            return float(val)
        except ValueError:
            return 0.0

    temp_val = _to_float(parts[5]) if parts[5] not in ("", "N/A", "[N/A]") else None
    result: dict[str, Any] = {
        "name": parts[0],
        "driver_version": parts[1],
        "memory_total_mb": _to_float(parts[2]),
        "memory_used_mb": _to_float(parts[3]),
        "memory_free_mb": _to_float(parts[4]),
        "temperature_c": temp_val,
    }
    if len(parts) >= 7:
        result["utilization_percent"] = _to_float(parts[6])
    if len(parts) >= 8:
        result["compute_capability"] = parts[7]
    return result


def query_nvidia_gpu() -> dict[str, Any] | None:
    """Query first NVIDIA GPU using nvidia-smi; returns None if unavailable."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    out = _run_text(
        [
            smi,
            "--query-gpu=name,driver_version,memory.total,memory.used,memory.free,temperature.gpu,utilization.gpu,compute_cap",
            "--format=csv,noheader,nounits",
        ],
        timeout=4.0,
    )
    if not out:
        return None
    first_line = out.splitlines()[0].strip()
    parsed = parse_nvidia_smi_csv(first_line)
    if not parsed:
        return None

    banner = _run_text([smi], timeout=4.0)
    cuda_match = re.search(r"CUDA Version:\s*([0-9.]+)", banner)
    parsed["cuda_driver_version"] = cuda_match.group(1) if cuda_match else ""
    return parsed


def _amd_product_name(dev: Path) -> str:
    """Best-effort marketing name for an AMD GPU (rocm-smi, then PCI id fallback)."""
    smi = shutil.which("rocm-smi")
    if smi:
        out = _run_text([smi, "--showproductname"], timeout=4.0)
        match = re.search(r"GPU card:\s*(.+)", out)
        if match:
            return match.group(1).strip()
    pci_id = ""
    uevent = dev / "uevent"
    try:
        for line in uevent.read_text().splitlines():
            if line.startswith("PCI_ID="):
                pci_id = line.split("=", 1)[1].strip()
                break
    except OSError:
        pass
    return f"AMD GPU (PCI:{pci_id})" if pci_id else "AMD GPU"


def query_amd_gpu() -> dict[str, Any] | None:
    """Query first AMD/ROCm GPU via amdgpu sysfs VRAM counters; returns None if unavailable."""
    drm_root = Path("/sys/class/drm")
    if not drm_root.exists():
        return None
    for card in sorted(drm_root.glob("card[0-9]*")):
        dev = card / "device"
        total_file = dev / "mem_info_vram_total"
        used_file = dev / "mem_info_vram_used"
        if not (total_file.exists() and used_file.exists()):
            continue
        try:
            total_mb = int(total_file.read_text()) // (1024 * 1024)
            used_mb = int(used_file.read_text()) // (1024 * 1024)
        except (OSError, ValueError):
            continue
        if total_mb <= 0:
            continue
        driver_version = ""
        try:
            driver_version = Path("/sys/module/amdgpu/version").read_text().strip()
        except OSError:
            pass
        if not driver_version:
            try:
                driver_version = (dev / "vbios_version").read_text().strip()
            except OSError:
                pass
        return {
            "vendor": "amd",
            "name": _amd_product_name(dev),
            "driver_version": driver_version,
            "memory_total_mb": float(total_mb),
            "memory_used_mb": float(used_mb),
            "memory_free_mb": float(max(total_mb - used_mb, 0)),
            "temperature_c": None,
        }
    return None


def find_git_executable() -> str:
    """Locate git on PATH or inside GitHub Desktop / Program Files."""
    on_path = shutil.which("git")
    if on_path:
        return on_path
    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA", "")
        if local_app:
            gh_root = Path(local_app) / "GitHubDesktop"
            if gh_root.exists():
                candidates = sorted(
                    gh_root.glob("app-*/resources/app/git/cmd/git.exe"),
                    reverse=True,
                )
                if candidates:
                    return str(candidates[0])
        prog_git = Path(r"C:\Program Files\Git\cmd\git.exe")
        if prog_git.exists():
            return str(prog_git)
    return ""


def find_msvc_tools() -> str:
    """Check if Visual Studio MSVC C++ tools are installed on Windows."""
    if os.name != "nt":
        return ""
    for base in (
        Path(r"C:\Program Files\Microsoft Visual Studio\2022"),
        Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022"),
    ):
        if not base.exists():
            continue
        for edition in ("Community", "Professional", "Enterprise", "BuildTools"):
            msvc_dir = base / edition / "VC" / "Tools" / "MSVC"
            if msvc_dir.exists():
                versions = sorted(p.name for p in msvc_dir.iterdir() if p.is_dir())
                if versions:
                    return f"VS 2022 {edition} (MSVC {versions[-1]})"
    return ""


def detect_wsl_status() -> str:
    """Report WSL availability without modifying system configuration."""
    wsl = shutil.which("wsl")
    if not wsl:
        return "Not present"
    out = _run_text([wsl, "--status"], timeout=3.0)
    cleaned = out.replace("\x00", "").strip()
    if "not installed" in cleaned.lower():
        return "wsl.exe present (WSL subsystem not installed)"
    if cleaned:
        return cleaned.splitlines()[0][:120]
    return "wsl.exe present"


@dataclass
class EnvironmentReport:
    os_name: str
    os_version: str
    architecture: str
    cpu_name: str
    cpu_cores_physical: int
    cpu_cores_logical: int
    ram_total_gb: float
    ram_available_gb: float
    disks: list[dict[str, Any]] = field(default_factory=list)
    gpu: dict[str, Any] | None = None
    python_executable: str = ""
    python_version: str = ""
    git_executable: str = ""
    msvc_info: str = ""
    wsl_status: str = ""
    blender_installations: list[dict[str, str]] = field(default_factory=list)

    def to_pretty_text(self) -> str:
        lines = [
            "Forge3D Environment Diagnostics",
            "=" * 40,
            f"OS:           {self.os_name} {self.os_version} ({self.architecture})",
            f"CPU:          {self.cpu_name} ({self.cpu_cores_physical}C / {self.cpu_cores_logical}T)",
            f"RAM:          {self.ram_available_gb:.1f} GB free / {self.ram_total_gb:.1f} GB total",
        ]
        if self.gpu:
            g = self.gpu
            lines.append(
                f"GPU:          {g.get('name', 'Unknown')} | "
                f"VRAM: {g.get('memory_free_mb', 0):.0f} / {g.get('memory_total_mb', 0):.0f} MiB free | "
                f"Driver: {g.get('driver_version', '')} | CUDA Driver: {g.get('cuda_driver_version', '')}"
            )
        else:
            lines.append("GPU:          No GPU VRAM telemetry (nvidia-smi / sysfs unavailable)")
        lines.extend(
            [
                f"Python:       {self.python_version} ({self.python_executable})",
                f"Git:          {self.git_executable or 'Not found'}",
                f"C++ Tools:    {self.msvc_info or 'Not detected'}",
                f"WSL2:         {self.wsl_status}",
                "Disks:",
            ]
        )
        for d in self.disks:
            lines.append(
                f"  - {d['mount']}  {d['free_gb']:.1f} GB free / {d['total_gb']:.1f} GB total"
            )
        lines.append("Blender Installations:")
        if self.blender_installations:
            for b in self.blender_installations:
                lines.append(f"  - {b['version']} ({b['source']}): {b['executable']}")
        else:
            lines.append("  - None detected")
        return "\n".join(lines)


def _get_cpu_name() -> str:
    if os.name == "nt":
        try:
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            winreg.CloseKey(key)
            if name:
                return str(name).strip()
        except Exception:
            pass
    else:
        # Linux/macOS: platform.processor() is empty; read /proc/cpuinfo on Linux.
        try:
            proc_file = Path("/proc/cpuinfo")
            for line in proc_file.read_text().splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or "Unknown CPU"


def detect_environment() -> EnvironmentReport:
    """Collect a full snapshot of the host development environment."""
    from forge3d.blender.detector import detect_blender_installations

    vm = psutil.virtual_memory()
    disks: list[dict[str, Any]] = []
    seen_mounts: set[str] = set()
    for part in psutil.disk_partitions(all=False):
        if part.mountpoint in seen_mounts or "cdrom" in part.opts.lower():
            continue
        seen_mounts.add(part.mountpoint)
        try:
            usage = psutil.disk_usage(part.mountpoint)
            disks.append(
                {
                    "mount": part.mountpoint,
                    "free_gb": round(usage.free / (1024**3), 2),
                    "total_gb": round(usage.total / (1024**3), 2),
                }
            )
        except OSError:
            continue

    installs = detect_blender_installations()
    return EnvironmentReport(
        os_name=platform.system(),
        os_version=platform.version(),
        architecture=platform.machine(),
        cpu_name=_get_cpu_name(),
        cpu_cores_physical=psutil.cpu_count(logical=False) or 1,
        cpu_cores_logical=psutil.cpu_count(logical=True) or 1,
        ram_total_gb=round(vm.total / (1024**3), 2),
        ram_available_gb=round(vm.available / (1024**3), 2),
        disks=disks,
        gpu=query_nvidia_gpu() or query_amd_gpu(),
        python_executable=os.path.abspath(__import__("sys").executable),
        python_version=platform.python_version(),
        git_executable=find_git_executable(),
        msvc_info=find_msvc_tools(),
        wsl_status=detect_wsl_status(),
        blender_installations=[
            {"executable": b.executable, "version": b.version, "source": b.source}
            for b in installs
        ],
    )
