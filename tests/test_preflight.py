"""Unit tests for script2video.preflight."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from script2video.preflight import PreflightError, assert_preflight, run_preflight
from script2video.settings import load_settings
from script2video.utils.monitor import ResourceSnapshot
from script2video.utils.retries import is_cuda_oom_error


def _healthy_snapshot() -> ResourceSnapshot:
    return ResourceSnapshot(
        ram_total_gb=16.0,
        ram_free_gb=8.5,
        ram_used_gb=7.5,
        disk_free_gb=250.0,
        cuda_available=True,
        gpu_name="NVIDIA GeForce RTX 5060 Laptop GPU",
        vram_total_gb=8.0,
        vram_free_gb=7.2,
        vram_used_mb=819.0,
        gpu_temp_c=52.0,
    )


def test_preflight_passes_when_resources_healthy(project_root: Path) -> None:
    settings = load_settings(project_root=project_root)
    with (
        patch("script2video.preflight.get_resource_snapshot", return_value=_healthy_snapshot()),
        patch("script2video.preflight.shutil.which", return_value="C:/ffmpeg/bin/ffmpeg.exe"),
    ):
        report = run_preflight(settings=settings, scene_count=3)
    assert report.passed is True
    assert report.failures == []


def test_preflight_fails_when_ram_vram_disk_low_or_no_cuda(project_root: Path) -> None:
    settings = load_settings(project_root=project_root)
    bad_snap = ResourceSnapshot(
        ram_total_gb=16.0,
        ram_free_gb=3.0,
        ram_used_gb=13.0,
        disk_free_gb=12.0,
        cuda_available=False,
        gpu_name=None,
        vram_total_gb=None,
        vram_free_gb=None,
        vram_used_mb=None,
        gpu_temp_c=None,
    )
    with (
        patch("script2video.preflight.get_resource_snapshot", return_value=bad_snap),
        patch("script2video.preflight.shutil.which", return_value=None),
    ):
        with pytest.raises(PreflightError) as exc_info:
            assert_preflight(settings=settings, scene_count=99)

    failed_names = {c.name for c in exc_info.value.report.failures}
    assert "ffmpeg installed" in failed_names
    assert "CUDA available" in failed_names
    assert "Free VRAM" in failed_names
    assert "Free RAM" in failed_names
    assert "Free disk" in failed_names
    assert "Scene count cap" in failed_names


def test_is_cuda_oom_error_detection() -> None:
    assert is_cuda_oom_error(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"))
    assert is_cuda_oom_error(RuntimeError("CUBLAS_STATUS_ALLOC_FAILED"))
    assert not is_cuda_oom_error(ValueError("Invalid prompt"))
