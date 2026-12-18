# script2video

Turn a structured text script into a finished `.mp4` with AI-generated video clips and a voiceover — engineered to run safely on a **Windows 11 laptop with an NVIDIA GeForce RTX 5060 (8 GB VRAM, Blackwell) and 16 GB RAM**.

## Highlights

- **Single-GPU CUDA isolation**: Explicitly uses the NVIDIA GPU (`cuda:0`), ignoring the AMD Radeon 780M iGPU and NPU.
- **8 GB VRAM safe**: Loads **one model at a time** (TTS -> unload + `gc.collect()` + `torch.cuda.empty_cache()` -> Video model), uses `bfloat16`/`float16`, CPU offload, VAE tiling/slicing, and attention slicing.
- **Swappable engines**: Strategy pattern ABCs for TTS (`kokoro`) and video generation (`wan`, `ltx`) controlled via YAML config. Optional native-audio video mode is supported.
- **Hardware & thermal safety**: Preflight checks (RAM, VRAM, disk, CUDA), hard limits (480p max, ~4s max clip, scene cap), OOM retry at lower resolution/frames, per-scene cooldown, and `nvidia-smi` thermal throttling (default 83 °C).
- **Supply-chain safety**: `.safetensors` only (no pickle), `trust_remote_code=False`, allow-listed Hugging Face repo IDs, pinned revisions, `huggingface.co` only.
- **Strict secret separation**: Secrets (`HF_TOKEN`) live only in `.env`; all non-secret settings live in `config/*.yaml`.
- **Resumable & inspectable**: Skips completed scenes on re-run and supports `--dry-run`.

## Project Layout

```text
script2video/
├── .env.example
├── .gitignore
├── README.md
├── pyproject.toml
├── requirements.txt
├── tasks.ps1
├── config/
│   ├── models.yaml
│   ├── video.yaml
│   ├── audio.yaml
│   ├── paths.yaml
│   └── safety.yaml
├── src/script2video/
│   ├── cli.py
│   ├── settings.py
│   ├── pipeline.py
│   ├── preflight.py
│   ├── script_parser.py
│   ├── schemas/
│   ├── tts/
│   ├── video_gen/
│   ├── media/
│   └── utils/
├── scripts/
│   ├── setup.ps1
│   └── check_system.py
├── tests/
├── data/
│   ├── scripts/sample.md
│   └── outputs/
└── models_cache/
```

---

## Windows 11 Setup

### 1. Install Python (3.11 or 3.12 recommended)

Download Python 3.12 (64-bit) from [python.org](https://www.python.org/downloads/windows/) or install via winget:

```powershell
winget install Python.Python.3.12
```

Verify in a new PowerShell window:

```powershell
python --version
```

### 2. Install ffmpeg

```powershell
winget install ffmpeg
```

Restart PowerShell so `ffmpeg` and `ffprobe` are on your `PATH`, then verify:

```powershell
ffmpeg -version
```

### 3. Run the automated setup script

This creates `.venv`, upgrades `pip`, installs **PyTorch with CUDA 12.8+** (required for RTX 50-series Blackwell GPUs), and installs all pinned dependencies into `.venv`:

```powershell
cd script2video
powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1
```

Or using the task runner:

```powershell
.\tasks.ps1 setup
```

### 4. Configure secrets (`.env`)

Copy `.env.example` to `.env` and add your read-only Hugging Face token (never commit `.env`):

```powershell
Copy-Item .env.example .env
notepad .env
```

Set:

```env
HF_TOKEN=hf_your_read_only_token_here
```

### 5. Run the system check

```powershell
.\.venv\Scripts\Activate.ps1
python scripts/check_system.py
```

Or:

```powershell
.\tasks.ps1 check
```

Every check should print `[PASS]`. If you have less than 6 GB free RAM, close browsers/Electron apps before running generation.

---

## First-Run Walkthrough

1. **Validate with `--dry-run`** (runs preflight checks and prints the scene plan without loading any model):

   ```powershell
   .\.venv\Scripts\Activate.ps1
   python -m script2video.cli run data/scripts/sample.md --out data/outputs --dry-run
   ```

2. **Generate the video**:

   ```powershell
   python -m script2video.cli run data/scripts/sample.md --out data/outputs
   ```

   What happens under the hood:
   - Preflight checks verify CUDA, free VRAM, free RAM, free disk, and ffmpeg.
   - `script_parser.py` parses scenes from `data/scripts/sample.md`.
   - Phase 1 (TTS): Loads Kokoro, synthesizes `data/outputs/audio/scene_001.wav`, etc., then unloads Kokoro and clears CUDA cache.
   - Phase 2 (Video): Loads the configured video model (`wan` or `ltx`), generates `data/outputs/clips/scene_001.mp4` one scene at a time with thermal checks and cooldown pauses, then unloads the video model.
   - Phase 3 (Media): Merges each clip with its narration via `ffmpeg` and concatenates all scenes into `data/outputs/final/<script_name>_final.mp4`.

3. **Resume after a crash or interruption**: Re-run the exact same command. Existing scene audio and video clips are automatically skipped.

4. **Swap models via config**: Edit `config/models.yaml` (`active_video_model: wan_1_3b` or `ltx_video_2b`, and `active_tts_model: kokoro`). Only repo IDs listed in `allowed_repo_ids` can be loaded.

---

## Development Tasks

```powershell
.\tasks.ps1 lint     # ruff + black check
.\tasks.ps1 format   # auto-format
.\tasks.ps1 test     # run pytest unit tests
```

---

## Troubleshooting

### CUDA not detected (`torch.cuda.is_available()` is `False`)
- RTX 5060 (Blackwell, `sm_120`) requires **PyTorch built with CUDA 12.8 or newer** and a recent NVIDIA Game Ready / Studio driver.
- Confirm your driver works: run `nvidia-smi` in PowerShell.
- Confirm you installed from the `cu128` index (not CPU-only PyTorch). Re-run `.\scripts\setup.ps1` after deleting `.venv`.
- Make sure your `.venv` is active (`where.exe python` should point inside `.venv\Scripts\python.exe`).

### Out-of-memory (CUDA OOM) or low RAM warnings
- Close Chrome, Discord, Docker, and other VRAM/RAM-heavy apps so at least 6 GB RAM and 6 GB VRAM are free.
- Keep `use_cpu_offload: true`, `enable_vae_tiling: true`, and `enable_vae_slicing: true` in `config/video.yaml`.
- Lower `resolution` (e.g., `640x360` or `512x320`) or `duration_seconds` (e.g., `3.0`) in `config/video.yaml`.
- Note: On a CUDA OOM, `script2video` automatically retries the scene once at a reduced resolution and frame count before failing cleanly.

### Overheating / thermal throttling
- `script2video` monitors GPU temperature via `nvidia-smi` before each scene.
- If the GPU exceeds `max_gpu_temp_c` (default `83` °C in `config/safety.yaml`), generation pauses until it cools below `resume_gpu_temp_c` (default `72` °C).
- Raise the laptop rear slightly for airflow, use a cooling pad, or increase `scene_cooldown_seconds` in `config/safety.yaml`.

### Slow downloads or gated model errors
- Verify `HF_TOKEN` is set in `.env` (no quotes or trailing spaces).
- All weights are cached under `models_cache/` via `HF_HOME`. Deleting `models_cache/` frees disk space safely without touching system folders.

### `ffmpeg` not found
- Run `winget install ffmpeg` and open a **new** PowerShell window so `PATH` refreshes.

---

## First-Time Run Guide

1. `winget install ffmpeg` (then reopen PowerShell).
2. `powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1`
3. `Copy-Item .env.example .env` and add your read-only `HF_TOKEN`.
4. `.\tasks.ps1 check` — confirm all items show `[PASS]`.
5. `.\tasks.ps1 run -Script data/scripts/sample.md -DryRun` — inspect the plan.
6. `.\tasks.ps1 run -Script data/scripts/sample.md` — generate your first video in `data/outputs/final/`.
