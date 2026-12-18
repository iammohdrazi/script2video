"""Centralized typed settings loader (pydantic-settings + YAML + .env).

This is the ONLY module allowed to read environment variables, `.env`, or
`config/*.yaml` files directly. All other modules receive typed settings objects.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def find_project_root(start: Path | None = None) -> Path:
    """Locate the project root containing `pyproject.toml` and `config/`."""
    origin = (start or Path(__file__).resolve()).resolve()
    for candidate in (origin, *origin.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / "config").is_dir():
            return candidate
    return Path.cwd().resolve()


class TTSModelConfig(BaseModel):
    """Configuration for a single TTS engine definition."""

    engine: Literal["kokoro", "edge"] = "kokoro"
    repo_id: str
    revision: str = "main"
    trust_remote_code: bool = False
    safetensors_only: bool = True
    device: str = "cuda:0"
    lang_code: str = "a"
    voice: str = "af_heart"
    speed: float = Field(default=1.0, gt=0.25, le=2.0)


class VideoModelConfig(BaseModel):
    """Configuration for a single video generation model definition."""

    engine: Literal["wan", "ltx"]
    repo_id: str
    revision: str = "main"
    trust_remote_code: bool = False
    safetensors_only: bool = True
    dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    supports_native_audio: bool = False
    use_native_audio: bool = False
    negative_prompt: str = ""
    num_inference_steps: int = Field(default=24, ge=1, le=100)
    guidance_scale: float = Field(default=5.0, ge=0.0, le=20.0)
    flow_shift: float = Field(default=3.0, gt=0.0, le=12.0)


class ModelsConfig(BaseModel):
    """Model registry, active selections, and supply-chain allow-list."""

    allowed_download_host: str = "huggingface.co"
    allowed_repo_ids: list[str] = Field(default_factory=list)
    active_tts_model: str
    active_video_model: str
    tts_models: dict[str, TTSModelConfig]
    video_models: dict[str, VideoModelConfig]

    @property
    def active_tts(self) -> TTSModelConfig:
        """Return the active TTS model configuration."""
        if self.active_tts_model not in self.tts_models:
            raise ValueError(
                f"Active TTS model '{self.active_tts_model}' not found in config/models.yaml"
            )
        return self.tts_models[self.active_tts_model]

    @property
    def active_video(self) -> VideoModelConfig:
        """Return the active video model configuration."""
        if self.active_video_model not in self.video_models:
            raise ValueError(
                f"Active video model '{self.active_video_model}' not found in config/models.yaml"
            )
        return self.video_models[self.active_video_model]


class VideoConfig(BaseModel):
    """Video generation dimensions, memory optimizations, and encoding options."""

    width: int = Field(default=832, gt=0)
    height: int = Field(default=480, gt=0)
    fps: int = Field(default=16, gt=0)
    default_clip_seconds: float = Field(default=3.5, gt=0.0)
    seed: int | None = 42

    use_cpu_offload: bool = True
    enable_vae_tiling: bool = True
    enable_vae_slicing: bool = True
    enable_attention_slicing: bool = True

    oom_fallback_width: int = Field(default=640, gt=0)
    oom_fallback_height: int = Field(default=352, gt=0)
    oom_fallback_fps: int = Field(default=12, gt=0)
    oom_fallback_seconds: float = Field(default=2.5, gt=0.0)

    video_codec: str = "libx264"
    pixel_format: str = "yuv420p"
    crf: int = Field(default=20, ge=0, le=51)
    preset: str = "medium"
    audio_codec: str = "aac"
    audio_bitrate: str = "192k"

    prefer_native_audio: bool = False

    @field_validator("width", "height", "oom_fallback_width", "oom_fallback_height")
    @classmethod
    def must_be_multiple_of_16(cls, value: int) -> int:
        if value % 16 != 0:
            raise ValueError(f"Video dimension {value} must be a multiple of 16.")
        return value


class AudioConfig(BaseModel):
    """Audio output and loudness normalization settings."""

    sample_rate: int = Field(default=24000, gt=0)
    channels: int = Field(default=1, ge=1, le=2)
    output_format: Literal["wav"] = "wav"
    trailing_silence_seconds: float = Field(default=0.25, ge=0.0, le=5.0)
    normalize_loudness: bool = True
    target_lufs: float = Field(default=-16.0, ge=-30.0, le=-5.0)


class PathsConfig(BaseModel):
    """Project-relative directory layout."""

    models_cache_dir: str = "models_cache"
    default_output_dir: str = "data/outputs"
    audio_subdir: str = "audio"
    clips_subdir: str = "clips"
    merged_subdir: str = "merged"
    final_subdir: str = "final"
    temp_subdir: str = "temp"
    logs_subdir: str = "logs"


class SafetyConfig(BaseModel):
    """Hardware, thermal, and supply-chain safety guardrails."""

    min_free_ram_gb: float = Field(default=6.0, ge=0.0)
    min_free_vram_gb: float = Field(default=6.0, ge=0.0)
    min_free_disk_gb: float = Field(default=30.0, ge=0.0)
    require_cuda: bool = True
    cuda_device_index: int = Field(default=0, ge=0)

    max_width: int = Field(default=854, gt=0)
    max_height: int = Field(default=480, gt=0)
    max_clip_seconds: float = Field(default=4.5, gt=0.0)
    max_frames_per_clip: int = Field(default=73, gt=0)
    max_scenes_per_run: int = Field(default=20, ge=1)
    max_clip_retries: int = Field(default=2, ge=0, le=5)

    scene_cooldown_seconds: float = Field(default=8.0, ge=0.0)
    max_gpu_temp_c: float = Field(default=83.0, ge=40.0, le=100.0)
    resume_gpu_temp_c: float = Field(default=72.0, ge=30.0, le=95.0)
    thermal_poll_interval_seconds: float = Field(default=5.0, gt=0.0)
    thermal_max_wait_seconds: float = Field(default=300.0, gt=0.0)

    safetensors_only: bool = True
    trust_remote_code: bool = False
    require_allowlisted_repo: bool = True
    require_pinned_revision: bool = False
    enforce_huggingface_host: bool = True

    resume_enabled: bool = True


class EnvSecrets(BaseSettings):
    """Secret values loaded exclusively from `.env` or process environment."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=True,
    )

    HF_TOKEN: SecretStr | None = None
    HF_HOME: str | None = None
    HF_ENDPOINT: str | None = None


class AppSettings(BaseModel):
    """Unified, strongly typed application settings."""

    project_root: Path
    models: ModelsConfig
    video: VideoConfig
    audio: AudioConfig
    paths: PathsConfig
    safety: SafetyConfig
    secrets: EnvSecrets

    @property
    def hf_token(self) -> str | None:
        """Return raw HF token string if configured and non-placeholder."""
        if self.secrets.HF_TOKEN is None:
            return None
        value = self.secrets.HF_TOKEN.get_secret_value().strip()
        if not value or value == "hf_your_read_only_token_here":
            return None
        return value

    @property
    def hf_endpoint(self) -> str | None:
        """Return configured HF_ENDPOINT env override, if any."""
        return self.secrets.HF_ENDPOINT

    @property
    def models_cache_path(self) -> Path:
        """Resolved absolute path where all model weights are stored."""
        configured = self.secrets.HF_HOME or self.paths.models_cache_dir
        path = Path(configured)
        return path if path.is_absolute() else (self.project_root / path).resolve()

    @property
    def default_output_path(self) -> Path:
        """Resolved default output directory."""
        path = Path(self.paths.default_output_dir)
        return path if path.is_absolute() else (self.project_root / path).resolve()

    def configure_hf_environment(self) -> None:
        """Direct Hugging Face caches into the project-local `models_cache/` folder."""
        cache_dir = self.models_cache_path
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(cache_dir)
        os.environ["HUGGINGFACE_HUB_CACHE"] = str(cache_dir / "hub")
        os.environ["TRANSFORMERS_CACHE"] = str(cache_dir / "transformers")
        os.environ["DIFFUSERS_CACHE"] = str(cache_dir / "diffusers")
        # Ensure we use ONLY the NVIDIA CUDA device, ignoring AMD iGPU.
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(self.safety.cuda_device_index))
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"


def _load_yaml_file(path: Path) -> dict[str, Any]:
    """Read and parse a YAML file into a dictionary."""
    if not path.is_file():
        raise FileNotFoundError(f"Required configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Configuration file {path} must contain a YAML mapping.")
    return data


def load_settings(project_root: Path | None = None) -> AppSettings:
    """Load `.env` secrets and all `config/*.yaml` files into `AppSettings`."""
    root = find_project_root(project_root)
    config_dir = root / "config"
    env_file = root / ".env"

    secrets = EnvSecrets(_env_file=env_file if env_file.is_file() else None)
    models = ModelsConfig.model_validate(_load_yaml_file(config_dir / "models.yaml"))
    video = VideoConfig.model_validate(_load_yaml_file(config_dir / "video.yaml"))
    audio = AudioConfig.model_validate(_load_yaml_file(config_dir / "audio.yaml"))
    paths = PathsConfig.model_validate(_load_yaml_file(config_dir / "paths.yaml"))
    safety = SafetyConfig.model_validate(_load_yaml_file(config_dir / "safety.yaml"))

    return AppSettings(
        project_root=root,
        models=models,
        video=video,
        audio=audio,
        paths=paths,
        safety=safety,
        secrets=secrets,
    )


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Cached singleton accessor for application settings."""
    return load_settings()
