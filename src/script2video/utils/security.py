"""Supply-chain safety checks for Hugging Face model loading."""

from __future__ import annotations

import re
from urllib.parse import urlparse

from script2video.settings import AppSettings, TTSModelConfig, VideoModelConfig

_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


class SupplyChainError(RuntimeError):
    """Raised when a model configuration violates supply-chain safety policies."""


def validate_hf_endpoint(endpoint: str | None, allowed_host: str) -> None:
    """Ensure any configured Hugging Face endpoint points only to `allowed_host`."""
    if not endpoint:
        return
    parsed = urlparse(endpoint)
    host = (parsed.hostname or "").lower()
    expected = allowed_host.lower()
    if host != expected and not host.endswith(f".{expected}"):
        raise SupplyChainError(
            f"Blocked non-allowlisted download host '{host}'. "
            f"Only '{expected}' is permitted by config/models.yaml."
        )


def validate_model_policy(
    model_cfg: TTSModelConfig | VideoModelConfig,
    settings: AppSettings,
) -> None:
    """Verify allow-list, safetensors-only, trust_remote_code, and revision pinning."""
    safety = settings.safety
    models = settings.models

    if safety.enforce_huggingface_host:
        validate_hf_endpoint(settings.hf_endpoint, models.allowed_download_host)

    if safety.require_allowlisted_repo and model_cfg.repo_id not in models.allowed_repo_ids:
        raise SupplyChainError(
            f"Model repo '{model_cfg.repo_id}' is not in config/models.yaml allowed_repo_ids."
        )

    if model_cfg.trust_remote_code and not safety.trust_remote_code:
        raise SupplyChainError(
            f"Model '{model_cfg.repo_id}' requests trust_remote_code=True, "
            "which is forbidden by config/safety.yaml."
        )

    if safety.safetensors_only and not model_cfg.safetensors_only:
        raise SupplyChainError(
            f"Model '{model_cfg.repo_id}' disables safetensors_only, "
            "which is forbidden by config/safety.yaml."
        )

    if safety.require_pinned_revision and not _COMMIT_SHA_RE.match(model_cfg.revision):
        raise SupplyChainError(
            f"Model '{model_cfg.repo_id}' revision '{model_cfg.revision}' is not a pinned "
            "40-character commit SHA (required by config/safety.yaml)."
        )
