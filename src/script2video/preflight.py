"""Preflight system, hardware, and supply-chain checks run before each generation."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

from script2video.schemas.models import PreflightCheck, PreflightReport
from script2video.settings import AppSettings
from script2video.utils.monitor import get_resource_snapshot
from script2video.utils.security import SupplyChainError, validate_model_policy


class PreflightError(RuntimeError):
    """Raised when one or more critical preflight checks fail."""

    def __init__(self, report: PreflightReport) -> None:
        self.report = report
        lines = ["Preflight checks failed:"]
        for check in report.failures:
            lines.append(f"  - {check.name}: {check.detail}")
        super().__init__("\n".join(lines))


def run_preflight(
    settings: AppSettings,
    output_dir: Path | None = None,
    scene_count: int | None = None,
) -> PreflightReport:
    """Evaluate all safety, hardware, tool, and policy checks before running."""
    safety = settings.safety
    target_disk = output_dir or settings.default_output_path
    snap = get_resource_snapshot(disk_path=target_disk, device_index=safety.cuda_device_index)
    checks: list[PreflightCheck] = []

    # 1. Python version check.
    py_ok = (3, 11) <= sys.version_info[:2] < (3, 14)
    checks.append(
        PreflightCheck(
            name="Python version",
            passed=py_ok,
            detail=f"{sys.version.split()[0]} (supported: 3.11-3.13; 3.11/3.12 recommended)",
        )
    )

    # 2. Virtual environment check (warning if running outside .venv).
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    checks.append(
        PreflightCheck(
            name="Virtual environment",
            passed=in_venv,
            detail=f"prefix={sys.prefix}" if in_venv else "Not running inside a virtual environment",
            critical=False,
        )
    )

    # 3. ffmpeg / ffprobe availability.
    ffmpeg_path = shutil.which("ffmpeg")
    ffprobe_path = shutil.which("ffprobe")
    checks.append(
        PreflightCheck(
            name="ffmpeg installed",
            passed=ffmpeg_path is not None and ffprobe_path is not None,
            detail=(
                f"ffmpeg={ffmpeg_path}"
                if ffmpeg_path and ffprobe_path
                else "ffmpeg/ffprobe not found on PATH (install with: winget install ffmpeg)"
            ),
        )
    )

    # 4. CUDA availability (required for RTX 5060).
    cuda_ok = snap.cuda_available or not safety.require_cuda
    gpu_label = snap.gpu_name or "none detected"
    checks.append(
        PreflightCheck(
            name="CUDA available",
            passed=cuda_ok,
            detail=f"cuda_available={snap.cuda_available}, gpu={gpu_label}",
        )
    )

    # 5. Free VRAM check.
    if snap.vram_free_gb is None:
        vram_ok = not safety.require_cuda
        vram_detail = "VRAM unreadable (no CUDA / nvidia-smi)"
    else:
        vram_ok = snap.vram_free_gb >= safety.min_free_vram_gb
        vram_detail = f"{snap.vram_free_gb:.2f} GB free (min required: {safety.min_free_vram_gb:.2f} GB)"
    checks.append(PreflightCheck(name="Free VRAM", passed=vram_ok, detail=vram_detail))

    # 6. Free RAM check.
    ram_ok = snap.ram_free_gb >= safety.min_free_ram_gb
    checks.append(
        PreflightCheck(
            name="Free RAM",
            passed=ram_ok,
            detail=f"{snap.ram_free_gb:.2f} GB free (min required: {safety.min_free_ram_gb:.2f} GB)",
        )
    )

    # 7. Free disk space check.
    disk_ok = snap.disk_free_gb >= safety.min_free_disk_gb
    checks.append(
        PreflightCheck(
            name="Free disk",
            passed=disk_ok,
            detail=f"{snap.disk_free_gb:.1f} GB free (min required: {safety.min_free_disk_gb:.1f} GB)",
        )
    )

    # 8. Hard resolution / duration / frame limits.
    video = settings.video
    res_ok = video.width <= safety.max_width and video.height <= safety.max_height
    checks.append(
        PreflightCheck(
            name="Resolution cap",
            passed=res_ok,
            detail=(
                f"{video.width}x{video.height} (max: {safety.max_width}x{safety.max_height})"
            ),
        )
    )

    requested_frames = int(round(video.default_clip_seconds * video.fps)) + 1
    dur_ok = (
        video.default_clip_seconds <= safety.max_clip_seconds
        and requested_frames <= safety.max_frames_per_clip
    )
    checks.append(
        PreflightCheck(
            name="Clip duration/frame cap",
            passed=dur_ok,
            detail=(
                f"{video.default_clip_seconds:.1f}s / {requested_frames} frames "
                f"(max: {safety.max_clip_seconds:.1f}s / {safety.max_frames_per_clip} frames)"
            ),
        )
    )

    # 9. Scene count cap.
    if scene_count is not None:
        count_ok = scene_count <= safety.max_scenes_per_run
        checks.append(
            PreflightCheck(
                name="Scene count cap",
                passed=count_ok,
                detail=f"{scene_count} scenes (max: {safety.max_scenes_per_run})",
            )
        )

    # 10. Supply-chain policy checks for active TTS and video models.
    try:
        validate_model_policy(settings.models.active_tts, settings)
        validate_model_policy(settings.models.active_video, settings)
        checks.append(
            PreflightCheck(
                name="Supply-chain policy",
                passed=True,
                detail=(
                    f"Allow-listed, safetensors_only, trust_remote_code=False "
                    f"({settings.models.active_tts.repo_id}, "
                    f"{settings.models.active_video.repo_id})"
                ),
            )
        )
    except (SupplyChainError, ValueError) as exc:
        checks.append(
            PreflightCheck(name="Supply-chain policy", passed=False, detail=str(exc))
        )

    # 11. GPU temperature informational check.
    if snap.gpu_temp_c is not None:
        temp_ok = snap.gpu_temp_c <= safety.max_gpu_temp_c
        checks.append(
            PreflightCheck(
                name="GPU temperature",
                passed=temp_ok,
                detail=f"{snap.gpu_temp_c:.1f}°C (pause threshold: {safety.max_gpu_temp_c:.1f}°C)",
                critical=False,
            )
        )

    return PreflightReport(checks=checks)


def assert_preflight(
    settings: AppSettings,
    output_dir: Path | None = None,
    scene_count: int | None = None,
) -> PreflightReport:
    """Run preflight checks and raise `PreflightError` on any critical failure."""
    report = run_preflight(settings=settings, output_dir=output_dir, scene_count=scene_count)
    if not report.passed:
        raise PreflightError(report)
    return report
