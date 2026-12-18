"""System, GPU, memory, and thermal monitoring utilities.

Targets the NVIDIA CUDA GPU exclusively (via PyTorch CUDA and `nvidia-smi`),
ignoring integrated AMD graphics and NPUs.
"""

from __future__ import annotations

import gc
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import psutil

from script2video.settings import SafetyConfig
from script2video.utils.logging import get_logger

logger = get_logger("monitor")

BYTES_PER_GB = 1024**3
BYTES_PER_MB = 1024**2


@dataclass(frozen=True)
class ResourceSnapshot:
    """Point-in-time snapshot of system RAM, GPU VRAM, disk, and temperature."""

    ram_total_gb: float
    ram_free_gb: float
    ram_used_gb: float
    disk_free_gb: float
    cuda_available: bool
    gpu_name: str | None
    vram_total_gb: float | None
    vram_free_gb: float | None
    vram_used_mb: float | None
    gpu_temp_c: float | None


def get_free_ram_gb() -> float:
    """Return currently available system RAM in GiB."""
    return psutil.virtual_memory().available / BYTES_PER_GB


def get_free_disk_gb(path: Path) -> float:
    """Return free disk space in GiB on the volume containing `path`."""
    target = path if path.exists() else path.parent
    while not target.exists() and target != target.parent:
        target = target.parent
    return shutil.disk_usage(target).free / BYTES_PER_GB


def query_nvidia_smi() -> tuple[str | None, float | None, float | None, float | None]:
    """Query `nvidia-smi` for GPU name, total VRAM (GiB), free VRAM (GiB), and temp (°C).

    Returns `(None, None, None, None)` if `nvidia-smi` is unavailable or fails.
    """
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
        first_line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 4:
            return None, None, None, None
        name = parts[0]
        total_gb = float(parts[1]) / 1024.0
        free_gb = float(parts[2]) / 1024.0
        temp_c = float(parts[3])
        return name, total_gb, free_gb, temp_c
    except (OSError, ValueError, subprocess.SubprocessError):
        return None, None, None, None


def get_gpu_temperature_c() -> float | None:
    """Return current NVIDIA GPU temperature in Celsius, or None if unavailable."""
    _, _, _, temp_c = query_nvidia_smi()
    return temp_c


def get_resource_snapshot(disk_path: Path, device_index: int = 0) -> ResourceSnapshot:
    """Capture a complete snapshot of RAM, disk, CUDA VRAM, and GPU temperature."""
    vm = psutil.virtual_memory()
    disk_free = get_free_disk_gb(disk_path)

    smi_name, smi_total_gb, smi_free_gb, smi_temp_c = query_nvidia_smi()

    cuda_available = False
    gpu_name = smi_name
    vram_total_gb = smi_total_gb
    vram_free_gb = smi_free_gb
    vram_used_mb: float | None = None

    try:
        import torch

        if torch.cuda.is_available():
            cuda_available = True
            gpu_name = torch.cuda.get_device_name(device_index)
            free_bytes, total_bytes = torch.cuda.mem_get_info(device_index)
            vram_free_gb = free_bytes / BYTES_PER_GB
            vram_total_gb = total_bytes / BYTES_PER_GB
            vram_used_mb = (total_bytes - free_bytes) / BYTES_PER_MB
    except ImportError:
        pass
    except RuntimeError as exc:
        logger.warning("Failed to query PyTorch CUDA memory info: %s", exc)

    if vram_used_mb is None and vram_total_gb is not None and vram_free_gb is not None:
        vram_used_mb = (vram_total_gb - vram_free_gb) * 1024.0

    return ResourceSnapshot(
        ram_total_gb=vm.total / BYTES_PER_GB,
        ram_free_gb=vm.available / BYTES_PER_GB,
        ram_used_gb=(vm.total - vm.available) / BYTES_PER_GB,
        disk_free_gb=disk_free,
        cuda_available=cuda_available,
        gpu_name=gpu_name,
        vram_total_gb=vram_total_gb,
        vram_free_gb=vram_free_gb,
        vram_used_mb=vram_used_mb,
        gpu_temp_c=smi_temp_c,
    )


def cleanup_memory() -> None:
    """Release Python garbage and PyTorch CUDA cached allocations."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except ImportError:
        return
    except RuntimeError as exc:
        logger.debug("CUDA cache cleanup skipped: %s", exc)


def wait_for_thermal_cooldown(safety: SafetyConfig) -> float | None:
    """Pause if GPU temperature exceeds `safety.max_gpu_temp_c` until cooled.

    Returns the latest GPU temperature reading (or None if unavailable).
    """
    temp = get_gpu_temperature_c()
    if temp is None or temp <= safety.max_gpu_temp_c:
        return temp

    logger.warning(
        "GPU temperature %.1f°C exceeds limit %.1f°C. Pausing until below %.1f°C...",
        temp,
        safety.max_gpu_temp_c,
        safety.resume_gpu_temp_c,
    )
    deadline = time.monotonic() + safety.thermal_max_wait_seconds
    while time.monotonic() < deadline:
        time.sleep(safety.thermal_poll_interval_seconds)
        temp = get_gpu_temperature_c()
        if temp is None:
            return None
        logger.info("Cooling check: GPU temperature is %.1f°C", temp)
        if temp <= safety.resume_gpu_temp_c:
            logger.info("GPU cooled to %.1f°C. Resuming generation.", temp)
            return temp

    raise RuntimeError(
        f"Thermal safety timeout: GPU stayed above {safety.resume_gpu_temp_c:.1f}°C "
        f"(last reading: {temp:.1f}°C) for {safety.thermal_max_wait_seconds:.0f}s."
    )


def log_resource_metrics(label: str, disk_path: Path, device_index: int = 0) -> ResourceSnapshot:
    """Log GPU temperature, VRAM usage, and RAM usage for observability."""
    snap = get_resource_snapshot(disk_path=disk_path, device_index=device_index)
    temp_str = f"{snap.gpu_temp_c:.1f}°C" if snap.gpu_temp_c is not None else "n/a"
    vram_str = f"{snap.vram_used_mb:.0f} MB" if snap.vram_used_mb is not None else "n/a"
    logger.info(
        "[%s] GPU temp=%s | VRAM used=%s | RAM used=%.2f GB (free=%.2f GB)",
        label,
        temp_str,
        vram_str,
        snap.ram_used_gb,
        snap.ram_free_gb,
    )
    return snap
