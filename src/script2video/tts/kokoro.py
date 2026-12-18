"""Kokoro-82M TTS engine implementation and TTS factory."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from script2video.schemas.models import AudioArtifact, Scene
from script2video.settings import AppSettings, TTSModelConfig
from script2video.tts.base import TTSEngine
from script2video.utils.logging import get_logger
from script2video.utils.monitor import cleanup_memory
from script2video.utils.security import validate_model_policy

logger = get_logger("tts.kokoro")


class KokoroTTSEngine(TTSEngine):
    """Local neural TTS powered by `hexgrad/Kokoro-82M`."""

    def __init__(self, settings: AppSettings, model_cfg: TTSModelConfig) -> None:
        self._settings = settings
        self._cfg = model_cfg
        self._pipeline: Any = None

    def load(self) -> None:
        """Validate supply-chain policy and initialize Kokoro pipeline."""
        validate_model_policy(self._cfg, self._settings)
        self._settings.configure_hf_environment()

        try:
            import torch
            from kokoro import KPipeline
        except ImportError as exc:
            raise RuntimeError(f"Failed to import Kokoro TTS ({exc}).") from exc

        device = self._cfg.device
        if device.startswith("cuda") and not torch.cuda.is_available():
            if self._settings.safety.require_cuda:
                raise RuntimeError("CUDA is required by config/safety.yaml but unavailable.")
            device = "cpu"

        logger.info(
            "Loading Kokoro TTS (repo=%s, lang=%s, voice=%s, device=%s)",
            self._cfg.repo_id,
            self._cfg.lang_code,
            self._cfg.voice,
            device,
        )
        self._pipeline = KPipeline(lang_code=self._cfg.lang_code, device=device)

    def synthesize(self, scene: Scene, output_path: Path) -> AudioArtifact:
        """Synthesize spoken narration for a single scene to a WAV file."""
        if self._pipeline is None:
            raise RuntimeError("KokoroTTSEngine.load() must be called before synthesize().")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        chunks: list[np.ndarray] = []
        generator = self._pipeline(
            scene.narration,
            voice=self._cfg.voice,
            speed=self._cfg.speed,
        )
        for _graphemes, _phonemes, audio in generator:
            if audio is not None and len(audio) > 0:
                chunks.append(np.asarray(audio, dtype=np.float32))

        if not chunks:
            raise RuntimeError(f"Kokoro returned empty audio for scene {scene.index}.")

        waveform = np.concatenate(chunks, axis=0)
        sample_rate = self._settings.audio.sample_rate
        trailing_samples = int(self._settings.audio.trailing_silence_seconds * sample_rate)
        if trailing_samples > 0:
            waveform = np.concatenate(
                [waveform, np.zeros(trailing_samples, dtype=np.float32)], axis=0
            )

        sf.write(str(output_path), waveform, samplerate=sample_rate)
        duration = len(waveform) / float(sample_rate)
        logger.info("Saved narration for scene %d: %s (%.2fs)", scene.index, output_path.name, duration)
        return AudioArtifact(
            scene_index=scene.index,
            path=output_path,
            sample_rate=sample_rate,
            duration_seconds=duration,
        )

    def unload(self) -> None:
        """Release the Kokoro pipeline and clear CUDA memory."""
        if self._pipeline is not None:
            logger.info("Unloading Kokoro TTS and releasing memory.")
            self._pipeline = None
        cleanup_memory()


def create_tts_engine(settings: AppSettings) -> TTSEngine:
    """Instantiate the configured TTS engine based on `config/models.yaml`."""
    model_cfg = settings.models.active_tts
    if model_cfg.engine == "kokoro":
        return KokoroTTSEngine(settings=settings, model_cfg=model_cfg)
    if model_cfg.engine == "edge":
        from script2video.tts.edge import EdgeTTSEngine

        return EdgeTTSEngine(settings=settings, model_cfg=model_cfg)
    raise ValueError(f"Unsupported TTS engine: '{model_cfg.engine}'.")
