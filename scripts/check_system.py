"""Verify Python, venv, ffmpeg, CUDA, VRAM, RAM, and disk space for script2video.

Usage:
    python scripts/check_system.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

BYTES_PER_GB = 1024**3


def _print_result(name: str, passed: bool, detail: str, critical: bool = True) -> bool:
    tag = "PASS" if passed else ("FAIL" if critical else "WARN")
    print(f"[{tag}] {name:<22} {detail}")
    return passed or not critical


def _query_nvidia_smi() -> tuple[str | None, float | None, float | None, float | None]:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None, None, None, None
    try:
        proc = subprocess.run(
            [
                exe,
                "--query-gpu=name,memory.total,memory.free,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None, None, None, None
        parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
        return parts[0], float(parts[1]) / 1024.0, float(parts[2]) / 1024.0, float(parts[3])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None, None, None, None


def main() -> int:
    print("=== script2video System Check ===\n")
    all_ok = True
    project_root = Path(__file__).resolve().parent.parent

    # 1. Python version
    py_ver = sys.version.split()[0]
    py_ok = (3, 11) <= sys.version_info[:2] < (3, 14)
    all_ok &= _print_result(
        "Python version",
        py_ok,
        f"{py_ver} (recommended: 3.11 or 3.12)",
    )

    # 2. Virtual environment active
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    all_ok &= _print_result(
        "Virtual environment",
        in_venv,
        f"active at {sys.prefix}" if in_venv else "NOT active (run .\\.venv\\Scripts\\Activate.ps1)",
    )

    # 3. ffmpeg / ffprobe installed
    ffmpeg_path = shutil.which("ffmpeg")
    ffprobe_path = shutil.which("ffprobe")
    all_ok &= _print_result(
        "ffmpeg",
        ffmpeg_path is not None and ffprobe_path is not None,
        ffmpeg_path or "NOT found (install with: winget install ffmpeg)",
    )

    # 4. PyTorch & CUDA availability
    cuda_available = False
    gpu_name: str | None = None
    vram_free_gb: float | None = None
    vram_total_gb: float | None = None

    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        cuda_ver = torch.version.cuda or "none"
        all_ok &= _print_result(
            "PyTorch CUDA",
            cuda_available,
            f"torch={torch.__version__}, cuda={cuda_ver}, is_available={cuda_available}",
        )
        if cuda_available:
            gpu_name = torch.cuda.get_device_name(0)
            free_b, total_b = torch.cuda.mem_get_info(0)
            vram_free_gb = free_b / BYTES_PER_GB
            vram_total_gb = total_b / BYTES_PER_GB
    except ImportError:
        all_ok &= _print_result(
            "PyTorch CUDA",
            False,
            "torch is NOT installed in this environment (run scripts/setup.ps1)",
        )

    smi_name, smi_total, smi_free, smi_temp = _query_nvidia_smi()
    gpu_name = gpu_name or smi_name
    vram_total_gb = vram_total_gb if vram_total_gb is not None else smi_total
    vram_free_gb = vram_free_gb if vram_free_gb is not None else smi_free

    # 5. GPU name
    all_ok &= _print_result(
        "GPU name",
        gpu_name is not None,
        gpu_name or "No NVIDIA GPU detected via PyTorch or nvidia-smi",
    )

    # 6. Free VRAM
    if vram_free_gb is not None and vram_total_gb is not None:
        all_ok &= _print_result(
            "Free VRAM",
            vram_free_gb >= 6.0,
            f"{vram_free_gb:.2f} GB free / {vram_total_gb:.2f} GB total (min: 6.00 GB)",
        )
    else:
        all_ok &= _print_result("Free VRAM", False, "Unable to read VRAM")

    # 7. Free RAM
    try:
        import psutil

        vm = psutil.virtual_memory()
        ram_free_gb = vm.available / BYTES_PER_GB
        ram_total_gb = vm.total / BYTES_PER_GB
        all_ok &= _print_result(
            "Free RAM",
            ram_free_gb >= 6.0,
            f"{ram_free_gb:.2f} GB free / {ram_total_gb:.2f} GB total (min: 6.00 GB)",
        )
    except ImportError:
        all_ok &= _print_result("Free RAM", False, "psutil not installed", critical=True)

    # 8. Free disk space
    disk_free_gb = shutil.disk_usage(project_root).free / BYTES_PER_GB
    all_ok &= _print_result(
        "Free disk",
        disk_free_gb >= 30.0,
        f"{disk_free_gb:.1f} GB free at {project_root.anchor} (min: 30.0 GB)",
    )

    # 9. GPU temperature (informational)
    if smi_temp is not None:
        _print_result(
            "GPU temperature",
            smi_temp <= 83.0,
            f"{smi_temp:.1f} C (throttle pause threshold: 83.0 C)",
            critical=False,
        )

    print("\nOverall:", "PASS - Ready to run script2video." if all_ok else "FAIL - Fix items above before running.")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
