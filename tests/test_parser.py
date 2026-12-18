"""Unit tests for script2video.script_parser."""

from __future__ import annotations

from pathlib import Path

import pytest

from script2video.script_parser import ScriptParseError, parse_script_file, parse_script_text


def test_parse_sample_script_file(project_root: Path) -> None:
    scenes = parse_script_file(project_root / "data" / "scripts" / "sample.md")
    assert len(scenes) == 3
    assert scenes[0].index == 1
    assert scenes[0].slug == "scene_001"
    assert scenes[0].title == "Morning Over the Ridge"
    assert scenes[0].duration_seconds == 2.5
    assert "first step" in scenes[0].narration


def test_parse_multiline_fields_and_bold_labels() -> None:
    script = """
## Scene 1: Intro
**Narration:** Hello world.
This continues on a second line.
**Visual:** A bright sunlit studio
with a smooth camera pan.
**Duration:** 4
"""
    scenes = parse_script_text(script)
    assert len(scenes) == 1
    assert scenes[0].narration == "Hello world. This continues on a second line."
    assert scenes[0].visual_prompt == "A bright sunlit studio with a smooth camera pan."
    assert scenes[0].duration_seconds == 4.0


def test_parse_rejects_empty_script() -> None:
    with pytest.raises(ScriptParseError, match="No scenes found"):
        parse_script_text("# Just a title\n\nNo scene sections here.")


def test_parse_rejects_missing_visual() -> None:
    script = """
## Scene 1: Missing Visual
Narration: Only narration is present.
"""
    with pytest.raises(ScriptParseError, match="missing a 'Visual:' line"):
        parse_script_text(script)


def test_parse_rejects_missing_narration() -> None:
    script = """
## Scene 1: Missing Narration
Visual: Only a visual description.
"""
    with pytest.raises(ScriptParseError, match="missing a 'Narration:' line"):
        parse_script_text(script)
