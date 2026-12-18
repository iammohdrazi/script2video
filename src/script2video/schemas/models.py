"""Pydantic data models representing scenes, media artifacts, and preflight checks."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field


class Scene(BaseModel):
    """A single parsed scene from a script."""

    index: int = Field(..., ge=1, description="1-based scene number.")
    title: str = Field(default="", description="Optional short scene heading.")
    narration: str = Field(..., min_length=1, description="Spoken narration text for TTS.")
    visual_prompt: str = Field(..., min_length=1, description="Visual prompt for video generation.")
    duration_seconds: float | None = Field(
        default=None,
        gt=0,
        description="Optional requested clip duration in seconds.",
    )

    @property
    def slug(self) -> str:
        """Stable zero-padded filename stem for this scene."""
        return f"scene_{self.index:03d}"


class AudioArtifact(BaseModel):
    """Generated narration audio metadata for a single scene."""

    scene_index: int = Field(..., ge=1)
    path: Path
    sample_rate: int = Field(..., gt=0)
    duration_seconds: float = Field(..., ge=0)
    skipped: bool = False


class GenerationRequest(BaseModel):
    """Validated generation parameters for a single video clip."""

    scene: Scene
    output_path: Path
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)
    fps: int = Field(..., gt=0)
    num_frames: int = Field(..., gt=0)
    seed: int | None = None
    negative_prompt: str = ""
    num_inference_steps: int = Field(default=24, gt=0)
    guidance_scale: float = Field(default=5.0, ge=0.0)


class ClipArtifact(BaseModel):
    """Generated raw video clip metadata for a single scene."""

    scene_index: int = Field(..., ge=1)
    path: Path
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)
    fps: int = Field(..., gt=0)
    num_frames: int = Field(..., gt=0)
    has_native_audio: bool = False
    used_oom_fallback: bool = False
    skipped: bool = False


class SceneResult(BaseModel):
    """End-to-end result for a single scene."""

    scene: Scene
    audio: AudioArtifact | None = None
    clip: ClipArtifact | None = None
    merged_path: Path | None = None
    gpu_temp_c: float | None = None
    vram_used_mb: float | None = None
    ram_used_gb: float | None = None


class PreflightCheck(BaseModel):
    """Result of a single preflight system or safety check."""

    name: str
    passed: bool
    detail: str
    critical: bool = True


class PreflightReport(BaseModel):
    """Aggregated preflight verification report."""

    checks: list[PreflightCheck] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        """True if all critical checks passed."""
        return all(check.passed for check in self.checks if check.critical)

    @property
    def failures(self) -> list[PreflightCheck]:
        """List of failed critical checks."""
        return [check for check in self.checks if check.critical and not check.passed]
