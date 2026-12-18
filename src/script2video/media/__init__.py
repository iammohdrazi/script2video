"""Media processing helpers backed by ffmpeg."""

from script2video.media.ffmpeg import (
    FFmpegError,
    concat_videos,
    merge_clip_and_audio,
    probe_duration_seconds,
)

__all__ = [
    "FFmpegError",
    "concat_videos",
    "merge_clip_and_audio",
    "probe_duration_seconds",
]
