"""End-to-end pipeline orchestrator for script2video.

Key guarantees:
- Preflight checks run before any model loads.
- Strictly ONE model is loaded in memory at a time (TTS -> unload -> Video -> unload).
- Thermal protection checks GPU temperature via `nvidia-smi` between scenes.
- CUDA OOM errors trigger a single retry at reduced resolution and frame count.
- Resumable: existing audio, clip, and merged files are skipped on re-run.
- `--dry-run` validates everything and prints the execution plan without loading models.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from rich.table import Table

from script2video.media.ffmpeg import concat_videos, merge_clip_and_audio
from script2video.preflight import assert_preflight
from script2video.schemas.models import (
    AudioArtifact,
    ClipArtifact,
    GenerationRequest,
    Scene,
    SceneResult,
)
from script2video.script_parser import parse_script_file
from script2video.settings import AppSettings
from script2video.tts.kokoro import create_tts_engine
from script2video.utils.logging import get_console, get_logger
from script2video.utils.monitor import (
    cleanup_memory,
    log_resource_metrics,
    wait_for_thermal_cooldown,
)
from script2video.utils.retries import is_cuda_oom_error, run_with_retries
from script2video.video_gen.base import normalize_frame_count
from script2video.video_gen.wan import create_video_generator

logger = get_logger("pipeline")


@dataclass(frozen=True)
class OutputLayout:
    """Resolved output subdirectories for a pipeline run."""

    root: Path
    audio_dir: Path
    clips_dir: Path
    merged_dir: Path
    final_dir: Path
    temp_dir: Path
    logs_dir: Path

    @classmethod
    def from_settings(cls, settings: AppSettings, out_dir: Path) -> OutputLayout:
        p = settings.paths
        return cls(
            root=out_dir,
            audio_dir=out_dir / p.audio_subdir,
            clips_dir=out_dir / p.clips_subdir,
            merged_dir=out_dir / p.merged_subdir,
            final_dir=out_dir / p.final_subdir,
            temp_dir=out_dir / p.temp_subdir,
            logs_dir=out_dir / p.logs_subdir,
        )

    def ensure_dirs(self) -> None:
        for directory in (
            self.audio_dir,
            self.clips_dir,
            self.merged_dir,
            self.final_dir,
            self.temp_dir,
            self.logs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def _compute_scene_frames(scene: Scene, settings: AppSettings) -> int:
    requested_seconds = scene.duration_seconds or settings.video.default_clip_seconds
    capped_seconds = min(requested_seconds, settings.safety.max_clip_seconds)
    raw_frames = int(round(capped_seconds * settings.video.fps)) + 1
    return normalize_frame_count(raw_frames, settings.safety.max_frames_per_clip)


def _print_plan(
    scenes: list[Scene],
    settings: AppSettings,
    layout: OutputLayout,
    final_path: Path,
) -> None:
    console = get_console()
    table = Table(title="script2video Execution Plan", show_lines=True)
    table.add_column("#", justify="right", style="cyan", no_wrap=True)
    table.add_column("Title", style="bold")
    table.add_column("Duration", justify="right")
    table.add_column("Frames", justify="right")
    table.add_column("Narration")
    table.add_column("Visual Prompt")

    for scene in scenes:
        seconds = min(
            scene.duration_seconds or settings.video.default_clip_seconds,
            settings.safety.max_clip_seconds,
        )
        frames = _compute_scene_frames(scene, settings)
        narration_preview = (
            scene.narration if len(scene.narration) <= 60 else scene.narration[:57] + "..."
        )
        visual_preview = (
            scene.visual_prompt
            if len(scene.visual_prompt) <= 60
            else scene.visual_prompt[:57] + "..."
        )
        table.add_row(
            str(scene.index),
            scene.title or scene.slug,
            f"{seconds:.1f}s",
            str(frames),
            narration_preview,
            visual_preview,
        )

    console.print(table)
    console.print(f"[bold]TTS model:[/bold] {settings.models.active_tts.repo_id}")
    console.print(f"[bold]Video model:[/bold] {settings.models.active_video.repo_id}")
    console.print(
        f"[bold]Resolution:[/bold] {settings.video.width}x{settings.video.height} @ "
        f"{settings.video.fps} fps"
    )
    console.print(f"[bold]Model cache (HF_HOME):[/bold] {settings.models_cache_path}")
    console.print(f"[bold]Output directory:[/bold] {layout.root}")
    console.print(f"[bold]Final video:[/bold] {final_path}")


def _generate_clip_with_oom_fallback(
    generator,
    scene: Scene,
    clip_path: Path,
    settings: AppSettings,
) -> ClipArtifact:
    """Generate a clip, retrying once at lower resolution/frames on CUDA OOM."""
    video_cfg = settings.video
    model_cfg = settings.models.active_video
    primary_request = GenerationRequest(
        scene=scene,
        output_path=clip_path,
        width=video_cfg.width,
        height=video_cfg.height,
        fps=video_cfg.fps,
        num_frames=_compute_scene_frames(scene, settings),
        seed=(video_cfg.seed + scene.index) if video_cfg.seed is not None else None,
        negative_prompt=model_cfg.negative_prompt,
        num_inference_steps=model_cfg.num_inference_steps,
        guidance_scale=model_cfg.guidance_scale,
    )

    try:
        return run_with_retries(
            operation=lambda: generator.generate(primary_request),
            max_retries=settings.safety.max_clip_retries,
            delay_seconds=3.0,
            description=f"video generation for scene {scene.index}",
            non_retryable=is_cuda_oom_error,
        )
    except Exception as exc:
        if not is_cuda_oom_error(exc):
            raise

        logger.warning(
            "CUDA OOM on scene %d at %dx%d (%d frames). Cleaning cache and retrying ONCE at "
            "fallback %dx%d (%ds @ %d fps)...",
            scene.index,
            primary_request.width,
            primary_request.height,
            primary_request.num_frames,
            video_cfg.oom_fallback_width,
            video_cfg.oom_fallback_height,
            video_cfg.oom_fallback_seconds,
            video_cfg.oom_fallback_fps,
        )
        cleanup_memory()

        fallback_frames = normalize_frame_count(
            int(round(video_cfg.oom_fallback_seconds * video_cfg.oom_fallback_fps)) + 1,
            settings.safety.max_frames_per_clip,
        )
        fallback_request = GenerationRequest(
            scene=scene,
            output_path=clip_path,
            width=video_cfg.oom_fallback_width,
            height=video_cfg.oom_fallback_height,
            fps=video_cfg.oom_fallback_fps,
            num_frames=fallback_frames,
            seed=primary_request.seed,
            negative_prompt=primary_request.negative_prompt,
            num_inference_steps=max(12, model_cfg.num_inference_steps - 4),
            guidance_scale=primary_request.guidance_scale,
        )
        try:
            artifact = generator.generate(fallback_request)
            return artifact.model_copy(update={"used_oom_fallback": True})
        except Exception as fallback_exc:
            cleanup_memory()
            raise RuntimeError(
                f"Scene {scene.index} failed even after CUDA OOM fallback "
                f"({fallback_request.width}x{fallback_request.height}, {fallback_frames} frames). "
                "Close other GPU apps or lower config/video.yaml settings and re-run to resume."
            ) from fallback_exc


def run_pipeline(
    script_path: Path,
    out_dir: Path,
    settings: AppSettings,
    dry_run: bool = False,
) -> Path | None:
    """Execute the full script2video pipeline.

    Returns the path to the final concatenated `.mp4`, or `None` in `--dry-run` mode.
    """
    scenes = parse_script_file(script_path)
    layout = OutputLayout.from_settings(settings, out_dir.resolve())
    final_path = layout.final_dir / f"{script_path.stem}_final.mp4"

    logger.info("Parsed %d scene(s) from %s", len(scenes), script_path)
    assert_preflight(settings=settings, output_dir=layout.root, scene_count=len(scenes))
    logger.info("All critical preflight checks PASSED.")

    _print_plan(scenes=scenes, settings=settings, layout=layout, final_path=final_path)
    if dry_run:
        logger.info("Dry run complete. No models were loaded and no media was generated.")
        return None

    layout.ensure_dirs()
    settings.configure_hf_environment()
    results: dict[int, SceneResult] = {scene.index: SceneResult(scene=scene) for scene in scenes}

    # ------------------------------------------------------------------
    # Phase 1: Generate TTS narration audio (unload before video model)
    # ------------------------------------------------------------------
    use_native_audio = (
        settings.models.active_video.supports_native_audio
        and (settings.models.active_video.use_native_audio or settings.video.prefer_native_audio)
    )
    if not use_native_audio:
        pending_audio: list[tuple[Scene, Path]] = []
        for scene in scenes:
            audio_path = layout.audio_dir / f"{scene.slug}.{settings.audio.output_format}"
            if settings.safety.resume_enabled and audio_path.is_file() and audio_path.stat().st_size > 0:
                logger.info("Resume: skipping existing narration for scene %d (%s)", scene.index, audio_path.name)
                results[scene.index].audio = AudioArtifact(
                    scene_index=scene.index,
                    path=audio_path,
                    sample_rate=settings.audio.sample_rate,
                    duration_seconds=0.0,
                    skipped=True,
                )
            else:
                pending_audio.append((scene, audio_path))

        if pending_audio:
            tts = create_tts_engine(settings)
            try:
                tts.load()
                log_resource_metrics("TTS loaded", layout.root, settings.safety.cuda_device_index)
                for scene, audio_path in pending_audio:
                    artifact = run_with_retries(
                        operation=lambda s=scene, p=audio_path: tts.synthesize(s, p),
                        max_retries=settings.safety.max_clip_retries,
                        delay_seconds=2.0,
                        description=f"TTS synthesis for scene {scene.index}",
                    )
                    results[scene.index].audio = artifact
            finally:
                tts.unload()
                log_resource_metrics("TTS unloaded", layout.root, settings.safety.cuda_device_index)
    else:
        logger.info("Native audio mode enabled; skipping separate TTS synthesis phase.")

    # ------------------------------------------------------------------
    # Phase 2: Generate video clips one at a time with thermal checks
    # ------------------------------------------------------------------
    pending_clips: list[tuple[Scene, Path]] = []
    for scene in scenes:
        clip_path = layout.clips_dir / f"{scene.slug}.mp4"
        if settings.safety.resume_enabled and clip_path.is_file() and clip_path.stat().st_size > 0:
            logger.info("Resume: skipping existing clip for scene %d (%s)", scene.index, clip_path.name)
            results[scene.index].clip = ClipArtifact(
                scene_index=scene.index,
                path=clip_path,
                width=settings.video.width,
                height=settings.video.height,
                fps=settings.video.fps,
                num_frames=_compute_scene_frames(scene, settings),
                has_native_audio=use_native_audio,
                skipped=True,
            )
        else:
            pending_clips.append((scene, clip_path))

    if pending_clips:
        video_gen = create_video_generator(settings)
        try:
            video_gen.load()
            log_resource_metrics("Video model loaded", layout.root, settings.safety.cuda_device_index)
            for idx, (scene, clip_path) in enumerate(pending_clips):
                wait_for_thermal_cooldown(settings.safety)
                artifact = _generate_clip_with_oom_fallback(
                    generator=video_gen,
                    scene=scene,
                    clip_path=clip_path,
                    settings=settings,
                )
                snap = log_resource_metrics(
                    f"Scene {scene.index} done",
                    layout.root,
                    settings.safety.cuda_device_index,
                )
                results[scene.index].clip = artifact
                results[scene.index].gpu_temp_c = snap.gpu_temp_c
                results[scene.index].vram_used_mb = snap.vram_used_mb
                results[scene.index].ram_used_gb = snap.ram_used_gb

                if idx < len(pending_clips) - 1 and settings.safety.scene_cooldown_seconds > 0:
                    logger.info(
                        "Cooldown pause: sleeping %.1fs before next scene...",
                        settings.safety.scene_cooldown_seconds,
                    )
                    time.sleep(settings.safety.scene_cooldown_seconds)
        finally:
            video_gen.unload()
            log_resource_metrics("Video model unloaded", layout.root, settings.safety.cuda_device_index)

    # ------------------------------------------------------------------
    # Phase 3: Merge per-scene audio + clip, then concatenate final MP4
    # ------------------------------------------------------------------
    merged_paths: list[Path] = []
    for scene in scenes:
        merged_path = layout.merged_dir / f"{scene.slug}_merged.mp4"
        if settings.safety.resume_enabled and merged_path.is_file() and merged_path.stat().st_size > 0:
            logger.info("Resume: skipping existing merged scene %d (%s)", scene.index, merged_path.name)
        else:
            clip_artifact = results[scene.index].clip
            audio_artifact = results[scene.index].audio
            if clip_artifact is None:
                raise RuntimeError(f"Missing generated clip for scene {scene.index}.")
            merge_clip_and_audio(
                clip_path=clip_artifact.path,
                audio_path=audio_artifact.path if audio_artifact else None,
                output_path=merged_path,
                video_cfg=settings.video,
                audio_cfg=settings.audio,
                keep_native_audio=use_native_audio and clip_artifact.has_native_audio,
            )
        results[scene.index].merged_path = merged_path
        merged_paths.append(merged_path)

    concat_videos(
        clip_paths=merged_paths,
        output_path=final_path,
        temp_dir=layout.temp_dir,
        video_cfg=settings.video,
    )
    logger.info("Finished! Final video saved to: %s", final_path)
    return final_path
