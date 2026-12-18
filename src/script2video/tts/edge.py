"""Pure-Python neural TTS engine using `edge-tts` (zero compiled DLLs)."""

from __future__ import annotations

import asyncio
import shutil
import subprocess
import tempfile
from pathlib import Path

from script2video.media.ffmpeg import probe_duration_seconds
from script2video.schemas.models import AudioArtifact, Scene
from script2video.settings import AppSettings, TTSModelConfig
from script2video.tts.base import TTSEngine
from script2video.utils.logging import get_logger

logger = get_logger("tts.edge")


class EdgeTTSEngine(TTSEngine):
    """Lightweight neural TTS via `edge-tts` (no spacy/thinc DLL dependencies)."""

    def __init__(self, settings: AppSettings, model_cfg: TTSModelConfig) -> None:
        self._settings = settings
        self._cfg = model_cfg
        self._loaded = False

    def load(self) -> None:
        """Verify `edge-tts` and `ffmpeg` are available."""
        try:
            import edge_tts  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(f"Failed to import edge-tts ({exc}).") from exc
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("ffmpeg is required to convert edge-tts audio to WAV.")
        logger.info(
            "Using Edge TTS (voice=%s, speed=%.2fx)",
            self._cfg.voice,
            self._cfg.speed,
        )
        self._loaded = True

    def _speed_to_rate(self) -> str:
        pct = int(round((self._cfg.speed - 1.0) * 100))
        return f"{pct:+d}%"

    def synthesize(self, scene: Scene, output_path: Path) -> AudioArtifact:
        """Synthesize spoken narration for a single scene and write a WAV file."""
        if not self._loaded:
            raise RuntimeError("EdgeTTSEngine.load() must be called before synthesize().")

        import edge_tts

        output_path.parent.mkdir(parents=True, exist_ok=True)
        sample_rate = self._settings.audio.sample_rate
        channels = self._settings.audio.channels
        trailing = self._settings.audio.trailing_silence_seconds

        with tempfile.TemporaryDirectory() as tmp_dir:
            mp3_path = Path(tmp_dir) / f"{scene.slug}.mp3"

            async def _generate() -> None:
                communicate = edge_tts.Communicate(
                    text=scene.narration,
                    voice=self._cfg.voice,
                    rate=self._speed_to_rate(),
                )
                await communicate.save(str(mp3_path))

            asyncio.run(_generate())

            cmd = [
                "ffmpeg",
                "-y",
                "-i",
                str(mp3_path),
            ]
            if trailing > 0:
                cmd.extend(["-af", f"apad=pad_dur={trailing:.3f}"])
            cmd.extend(
                [
                    "-ar",
                    str(sample_rate),
                    "-ac",
                    str(channels),
                    str(output_path),
                ]
            )
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"ffmpeg WAV conversion failed for scene {scene.index}:\n{proc.stderr.strip()}"
                )

        duration = probe_duration_seconds(output_path)
        logger.info(
            "Saved narration for scene %d: %s (%.2fs)",
            scene.index,
            output_path.name,
            duration,
        )
        return AudioArtifact(
            scene_index=scene.index,
            path=output_path,
            sample_rate=sample_rate,
            duration_seconds=duration,
        )

    def unload(self) -> None:
        """No heavy local model weights to release for Edge TTS."""
        self._loaded = False
