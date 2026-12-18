"""Abstract base class for swappable Hugging Face video generators."""

from __future__ import annotations

from abc import ABC, abstractmethod

from script2video.schemas.models import ClipArtifact, GenerationRequest
from script2video.settings import AppSettings, VideoModelConfig


class VideoGenerator(ABC):
    """Strategy interface for local text-to-video generation models."""

    def __init__(self, settings: AppSettings, model_cfg: VideoModelConfig) -> None:
        self._settings = settings
        self._cfg = model_cfg

    @property
    def supports_native_audio(self) -> bool:
        """Whether this model can output synchronized native audio."""
        return self._cfg.supports_native_audio and (
            self._cfg.use_native_audio or self._settings.video.prefer_native_audio
        )

    @abstractmethod
    def load(self) -> None:
        """Load model weights with memory optimizations enabled."""

    @abstractmethod
    def generate(self, request: GenerationRequest) -> ClipArtifact:
        """Generate a video clip for `request` and write it to `request.output_path`."""

    @abstractmethod
    def unload(self) -> None:
        """Unload model weights and clear GPU/CPU memory."""


def apply_memory_optimizations(pipe: object, settings: AppSettings) -> None:
    """Apply VRAM-saving optimizations suitable for an 8 GB RTX 5060 laptop."""
    video = settings.video
    if video.enable_attention_slicing and hasattr(pipe, "enable_attention_slicing"):
        pipe.enable_attention_slicing("auto")
    if video.enable_vae_slicing and hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
    if video.enable_vae_tiling and hasattr(pipe, "enable_vae_tiling"):
        pipe.enable_vae_tiling()
    if video.use_cpu_offload and hasattr(pipe, "enable_model_cpu_offload"):
        pipe.enable_model_cpu_offload(gpu_id=settings.safety.cuda_device_index)
    elif hasattr(pipe, "to"):
        pipe.to(f"cuda:{settings.safety.cuda_device_index}")


def resolve_torch_dtype(dtype_name: str):
    """Map config dtype string to `torch.dtype`."""
    import torch

    mapping = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    return mapping[dtype_name]


def normalize_frame_count(num_frames: int, max_frames: int) -> int:
    """Clamp and align frame count to `4k + 1` (required by Wan and LTX-Video)."""
    clamped = max(5, min(num_frames, max_frames))
    aligned = ((clamped - 1) // 4) * 4 + 1
    return max(5, aligned)
