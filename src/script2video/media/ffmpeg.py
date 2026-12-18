"""ffmpeg helpers for probing, merging clip+narration, and concatenating scenes."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from script2video.settings import AudioConfig, VideoConfig
from script2video.utils.logging import get_logger

logger = get_logger("media.ffmpeg")


class FFmpegError(RuntimeError):
    """Raised when an `ffmpeg` or `ffprobe` invocation fails."""


def _require_executable(name: str) -> str:
    exe = shutil.which(name)
    if exe is None:
        raise FFmpegError(
            f"'{name}' executable not found on PATH. Install it with: winget install ffmpeg"
        )
    return exe


def _run_subprocess(command: list[str], description: str) -> subprocess.CompletedProcess[str]:
    logger.debug("Running %s: %s", description, " ".join(command))
    proc = subprocess.run(command, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise FFmpegError(
            f"{description} failed (exit {proc.returncode}):\n{proc.stderr.strip()}"
        )
    return proc


def probe_duration_seconds(media_path: Path) -> float:
    """Return the duration of a video or audio file in seconds via `ffprobe`."""
    ffprobe = _require_executable("ffprobe")
    proc = _run_subprocess(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(media_path),
        ],
        description=f"ffprobe duration for {media_path.name}",
    )
    try:
        return float(proc.stdout.strip())
    except ValueError as exc:
        raise FFmpegError(f"Could not parse duration for {media_path}: {proc.stdout!r}") from exc


def merge_clip_and_audio(
    clip_path: Path,
    audio_path: Path | None,
    output_path: Path,
    video_cfg: VideoConfig,
    audio_cfg: AudioConfig,
    keep_native_audio: bool = False,
) -> Path:
    """Merge a video clip with narration audio (or keep native audio if enabled).

    If narration is longer than the video clip, the last frame is cloned cleanly
    to match the narration duration. Target dimensions are normalized so all
    merged clips concatenate reliably.
    """
    ffmpeg = _require_executable("ffmpeg")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    target_w = video_cfg.width
    target_h = video_cfg.height
    scale_filter = (
        f"scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,"
        f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2,setsar=1"
    )

    if keep_native_audio or audio_path is None:
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(clip_path),
            "-vf",
            scale_filter,
            "-c:v",
            video_cfg.video_codec,
            "-pix_fmt",
            video_cfg.pixel_format,
            "-crf",
            str(video_cfg.crf),
            "-preset",
            video_cfg.preset,
            "-r",
            str(video_cfg.fps),
            "-c:a",
            video_cfg.audio_codec,
            "-b:a",
            video_cfg.audio_bitrate,
            str(output_path),
        ]
        _run_subprocess(cmd, description=f"ffmpeg normalize native-audio clip {clip_path.name}")
        return output_path

    clip_duration = probe_duration_seconds(clip_path)
    audio_duration = probe_duration_seconds(audio_path)
    pad_seconds = max(0.0, audio_duration - clip_duration)
    vf_chain = (
        f"{scale_filter},tpad=stop_mode=clone:stop_duration={pad_seconds:.3f}"
        if pad_seconds > 0.01
        else scale_filter
    )

    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(clip_path),
        "-i",
        str(audio_path),
        "-vf",
        vf_chain,
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        video_cfg.video_codec,
        "-pix_fmt",
        video_cfg.pixel_format,
        "-crf",
        str(video_cfg.crf),
        "-preset",
        video_cfg.preset,
        "-r",
        str(video_cfg.fps),
    ]
    if audio_cfg.normalize_loudness:
        cmd.extend(["-af", f"loudnorm=I={audio_cfg.target_lufs}:TP=-1.5:LRA=11"])
    cmd.extend(
        [
            "-c:a",
            video_cfg.audio_codec,
            "-b:a",
            video_cfg.audio_bitrate,
            "-ar",
            str(audio_cfg.sample_rate),
            "-ac",
            str(audio_cfg.channels),
            "-shortest",
            str(output_path),
        ]
    )
    _run_subprocess(cmd, description=f"ffmpeg merge {clip_path.name} + {audio_path.name}")
    return output_path


def write_concat_manifest(clip_paths: list[Path], manifest_path: Path) -> Path:
    """Write an ffmpeg concat demuxer manifest file with escaped paths."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for path in clip_paths:
        posix = path.resolve().as_posix().replace("'", r"'\''")
        lines.append(f"file '{posix}'")
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest_path


def concat_videos(
    clip_paths: list[Path],
    output_path: Path,
    temp_dir: Path,
    video_cfg: VideoConfig,
) -> Path:
    """Concatenate ordered scene MP4 files into one final MP4."""
    if not clip_paths:
        raise ValueError("Cannot concatenate an empty list of video clips.")

    ffmpeg = _require_executable("ffmpeg")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = write_concat_manifest(clip_paths, temp_dir / "concat_list.txt")

    # Re-encode cleanly so timestamps and audio streams are guaranteed consistent.
    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(manifest_path),
        "-c:v",
        video_cfg.video_codec,
        "-pix_fmt",
        video_cfg.pixel_format,
        "-crf",
        str(video_cfg.crf),
        "-preset",
        video_cfg.preset,
        "-c:a",
        video_cfg.audio_codec,
        "-b:a",
        video_cfg.audio_bitrate,
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    _run_subprocess(cmd, description=f"ffmpeg concat -> {output_path.name}")
    return output_path
