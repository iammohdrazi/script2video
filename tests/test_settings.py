"""Unit tests for script2video.settings and supply-chain security policy."""

from __future__ import annotations

from pathlib import Path

import pytest

from script2video.settings import load_settings
from script2video.utils.security import SupplyChainError, validate_hf_endpoint, validate_model_policy


def test_load_settings_defaults(project_root: Path) -> None:
    settings = load_settings(project_root=project_root)
    assert settings.models.active_tts.engine in {"kokoro", "edge"}
    assert settings.models.active_video.engine in {"wan", "ltx"}
    assert settings.safety.min_free_ram_gb >= 6.0
    assert settings.safety.min_free_vram_gb >= 6.0
    assert settings.safety.min_free_disk_gb >= 30.0
    assert settings.safety.trust_remote_code is False
    assert settings.safety.safetensors_only is True
    assert settings.models_cache_path == (project_root / "models_cache").resolve()


def test_placeholder_hf_token_is_ignored(project_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_your_read_only_token_here")
    settings = load_settings(project_root=project_root)
    assert settings.hf_token is None


def test_validate_model_policy_allows_default_models(project_root: Path) -> None:
    settings = load_settings(project_root=project_root)
    validate_model_policy(settings.models.active_tts, settings)
    validate_model_policy(settings.models.active_video, settings)


def test_validate_model_policy_blocks_unlisted_repo(project_root: Path) -> None:
    settings = load_settings(project_root=project_root)
    bad_video = settings.models.active_video.model_copy(update={"repo_id": "evil/untrusted-model"})
    with pytest.raises(SupplyChainError, match="not in config/models.yaml allowed_repo_ids"):
        validate_model_policy(bad_video, settings)


def test_validate_model_policy_blocks_trust_remote_code(project_root: Path) -> None:
    settings = load_settings(project_root=project_root)
    bad_video = settings.models.active_video.model_copy(update={"trust_remote_code": True})
    with pytest.raises(SupplyChainError, match="trust_remote_code"):
        validate_model_policy(bad_video, settings)


def test_validate_hf_endpoint_blocks_foreign_host() -> None:
    validate_hf_endpoint("https://huggingface.co", "huggingface.co")
    validate_hf_endpoint(None, "huggingface.co")
    with pytest.raises(SupplyChainError, match="Blocked non-allowlisted download host"):
        validate_hf_endpoint("https://evil-mirror.example.com", "huggingface.co")
