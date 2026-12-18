"""LTX-Video generator implementation (swappable alternative to Wan)."""

from __future__ import annotations

from typing import Any

from script2video.schemas.models import ClipArtifact, GenerationRequest
from script2video.settings import AppSettings, VideoModelConfig
from script2video.utils.logging import get_logger
from script2video.utils.monitor import cleanup_memory
from script2video.utils.security import validate_model_policy
from script2video.video_gen.base import (
    VideoGenerator,
    apply_memory_optimizations,
    normalize_frame_count,
    resolve_torch_dtype,
)

logger = get_logger("video_gen.ltx")


class LtxVideoGenerator(VideoGenerator):
    """Diffusers-based LTX-Video generator tuned for 8 GB VRAM."""

    def __init__(self, settings: AppSettings, model_cfg: VideoModelConfig) -> None:
        super().__init__(settings=settings, model_cfg=model_cfg)
        self._pipe: Any = None

    def load(self) -> None:
        """Validate supply-chain policy and load LTX-Video safetensors pipeline."""
        validate_model_policy(self._cfg, self._settings)
        self._settings.configure_hf_environment()

        try:
            from diffusers import LTXPipeline
        except ImportError as exc:
            raise RuntimeError(
                "Diffusers LTXPipeline is unavailable. Ensure diffusers>=0.32.2 is installed "
                "inside .venv via scripts/setup.ps1."
            ) from exc

        dtype = resolve_torch_dtype(self._cfg.dtype)
        logger.info(
            "Loading LTX-Video model (repo=%s, revision=%s, dtype=%s, safetensors_only=%s)",
            self._cfg.repo_id,
            self._cfg.revision,
            self._cfg.dtype,
            self._cfg.safetensors_only,
        )
        self._pipe = LTXPipeline.from_pretrained(
            self._cfg.repo_id,
            torch_dtype=dtype,
            revision=self._cfg.revision,
            use_safetensors=self._cfg.safetensors_only,
            trust_remote_code=False,
            token=self._settings.hf_token,
        )
        apply_memory_optimizations(self._pipe, self._settings)

    def generate(self, request: GenerationRequest) -> ClipArtifact:
        """Generate a clip for `request.scene` and export as MP4."""
        if self._pipe is None:
            raise RuntimeError("LtxVideoGenerator.load() must be called before generate().")

        import torch
        from diffusers.utils import export_to_video

        num_frames = normalize_frame_count(
            request.num_frames, self._settings.safety.max_frames_per_clip
        )
        generator = None
        if request.seed is not None:
            device = f"cuda:{self._settings.safety.cuda_device_index}"
            generator = torch.Generator(device=device).manual_seed(request.seed)

        request.output_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info(
            "Generating LTX clip for scene %d (%dx%d, %d frames @ %d fps, steps=%d)",
            request.scene.index,
            request.width,
            request.height,
            num_frames,
            request.fps,
            request.num_inference_steps,
        )
        result = self._pipe(
            prompt=request.scene.visual_prompt,
            negative_prompt=request.negative_prompt or self._cfg.negative_prompt,
            width=request.width,
            height=request.height,
            num_frames=num_frames,
            num_inference_steps=request.num_inference_steps,
            guidance_scale=request.guidance_scale,
            generator=generator,
        )
        frames = result.frames[0]
        export_to_video(frames, str(request.output_path), fps=request.fps)

        return ClipArtifact(
            scene_index=request.scene.index,
            path=request.output_path,
            width=request.width,
            height=request.height,
            fps=request.fps,
            num_frames=len(frames),
            has_native_audio=self.supports_native_audio,
        )

    def unload(self) -> None:
        """Unload LTX pipeline and reclaim VRAM/RAM."""
        if self._pipe is not None:
            logger.info("Unloading LTX-Video model and releasing memory.")
            self._pipe = None
        cleanup_memory()
