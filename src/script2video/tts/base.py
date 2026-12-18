"""Abstract base class for swappable TTS engines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from script2video.schemas.models import AudioArtifact, Scene


class TTSEngine(ABC):
    """Strategy interface for text-to-speech narration generators."""

    @abstractmethod
    def load(self) -> None:
        """Load model weights into memory (called once before a batch)."""

    @abstractmethod
    def synthesize(self, scene: Scene, output_path: Path) -> AudioArtifact:
        """Generate narration audio for `scene` and save it to `output_path`."""

    @abstractmethod
    def unload(self) -> None:
        """Release model weights and clear GPU/CPU memory."""
