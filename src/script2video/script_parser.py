"""Parser that turns structured Markdown/text scripts into `Scene` objects.

Supported scene format:
```markdown
## Scene 1: Opening
Narration: Spoken line for the voiceover.
Visual: Cinematic description of the shot to generate.
Duration: 3.5
```
"""

from __future__ import annotations

import re
from pathlib import Path

from script2video.schemas.models import Scene

_HEADING_RE = re.compile(r"^#{1,3}\s*scene\s+\d+\s*(?:[:\-—]\s*(.*))?$", re.IGNORECASE)
_NARRATION_RE = re.compile(
    r"^\*{0,2}(?:narration|voiceover|audio|vo)(?:\s*:\s*\*{0,2}|\*{1,2}\s*:\s*)\s*(.+)$",
    re.IGNORECASE,
)
_VISUAL_RE = re.compile(
    r"^\*{0,2}(?:visual|prompt|video|shot)(?:\s*:\s*\*{0,2}|\*{1,2}\s*:\s*)\s*(.+)$",
    re.IGNORECASE,
)
_DURATION_RE = re.compile(
    r"^\*{0,2}(?:duration|seconds|length)(?:\s*:\s*\*{0,2}|\*{1,2}\s*:\s*)\s*([0-9]+(?:\.[0-9]+)?)\s*s?$",
    re.IGNORECASE,
)


class ScriptParseError(ValueError):
    """Raised when a script file contains no valid scenes or malformed blocks."""


def parse_script_text(text: str) -> list[Scene]:
    """Parse raw script text into an ordered list of validated `Scene` objects."""
    lines = text.splitlines()
    blocks: list[tuple[str, list[str]]] = []
    current_title = ""
    current_lines: list[str] = []
    in_scene = False

    for raw_line in lines:
        line = raw_line.strip()
        heading_match = _HEADING_RE.match(line)
        if heading_match:
            if in_scene:
                blocks.append((current_title, current_lines))
            current_title = (heading_match.group(1) or "").strip()
            current_lines = []
            in_scene = True
            continue
        if in_scene:
            current_lines.append(line)

    if in_scene:
        blocks.append((current_title, current_lines))

    if not blocks:
        raise ScriptParseError(
            "No scenes found. Use headings like '## Scene 1: Title' followed by "
            "'Narration:' and 'Visual:' lines."
        )

    scenes: list[Scene] = []
    for idx, (title, body_lines) in enumerate(blocks, start=1):
        narration_parts: list[str] = []
        visual_parts: list[str] = []
        duration: float | None = None
        active_field: str | None = None

        for line in body_lines:
            if not line or line.startswith("---"):
                continue

            if match := _NARRATION_RE.match(line):
                narration_parts.append(match.group(1).strip())
                active_field = "narration"
            elif match := _VISUAL_RE.match(line):
                visual_parts.append(match.group(1).strip())
                active_field = "visual"
            elif match := _DURATION_RE.match(line):
                duration = float(match.group(1))
                active_field = None
            elif active_field == "narration":
                narration_parts.append(line)
            elif active_field == "visual":
                visual_parts.append(line)

        narration = " ".join(narration_parts).strip()
        visual = " ".join(visual_parts).strip()

        if not narration:
            raise ScriptParseError(f"Scene {idx} ('{title}') is missing a 'Narration:' line.")
        if not visual:
            raise ScriptParseError(f"Scene {idx} ('{title}') is missing a 'Visual:' line.")

        scenes.append(
            Scene(
                index=idx,
                title=title,
                narration=narration,
                visual_prompt=visual,
                duration_seconds=duration,
            )
        )

    return scenes


def parse_script_file(path: Path) -> list[Scene]:
    """Read and parse a script file from disk."""
    if not path.is_file():
        raise FileNotFoundError(f"Script file not found: {path}")
    text = path.read_text(encoding="utf-8")
    return parse_script_text(text)
