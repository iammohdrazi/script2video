"""Unit tests for script2video.media.ffmpeg and frame alignment."""

from __future__ import annotations

from pathlib import Path

import pytest

from script2video.media.ffmpeg import concat_videos, write_concat_manifest
from script2video.settings import load_settings
from script2video.video_gen.base import normalize_frame_count


def test_write_concat_manifest_escapes_quotes(tmp_path: Path) -> None:
    clip_a = tmp_path / "scene_001.mp4"
    clip_b = tmp_path / "user's_clip.mp4"
    clip_a.write_bytes(b"")
    clip_b.write_bytes(b"")

    manifest = write_concat_manifest([clip_a, clip_b], tmp_path / "concat_list.txt")
    content = manifest.read_text(encoding="utf-8")
    lines = content.strip().splitlines()

    assert len(lines) == 2
    assert lines[0].startswith("file '") and lines[0].endswith("scene_001.mp4'")
    assert r"user'\''s_clip.mp4" in lines[1]


def test_concat_videos_rejects_empty_list(project_root: Path, tmp_path: Path) -> None:
    settings = load_settings(project_root=project_root)
    with pytest.raises(ValueError, match="empty list"):
        concat_videos([], tmp_path / "out.mp4", tmp_path, settings.video)


@pytest.mark.parametrize(
    ("requested", "max_frames", "expected"),
    [
        (57, 73, 57),
        (58, 73, 57),
        (90, 73, 73),
        (2, 73, 5),
        (41, 73, 41),
    ],
)
def test_normalize_frame_count_aligns_to_4k_plus_1(
    requested: int, max_frames: int, expected: int
) -> None:
    assert normalize_frame_count(requested, max_frames) == expected
