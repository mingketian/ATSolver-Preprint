from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

LIVE_API_ENV_VAR = "ATSOLVER_ALLOW_LIVE_API"
LIVE_API_TRUE_VALUES = {"1", "true", "yes", "on"}
API_KEY_ENV = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
}


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    data_dir: Path
    outputs_dir: Path


def find_project_root(start: Path | None = None) -> Path:
    current = (start or Path.cwd()).resolve()
    for candidate in [current, *current.parents]:
        if (candidate / "pyproject.toml").exists() and (candidate / "src" / "atsolver").exists():
            return candidate
    return Path(__file__).resolve().parents[2]


def get_project_paths(root: Path | None = None) -> ProjectPaths:
    project_root = (root or find_project_root()).resolve()
    return ProjectPaths(
        root=project_root,
        data_dir=project_root / "data",
        outputs_dir=project_root / "outputs",
    )


@dataclass(frozen=True)
class LiveProviderAuthorization:
    provider: str
    api_key_present: bool
    live_api_enabled: bool
    authorized: bool
    skip_status: str | None = None
    skip_error_type: str | None = None
    skip_message: str | None = None


def is_live_api_enabled() -> bool:
    return os.getenv(LIVE_API_ENV_VAR, "").strip().lower() in LIVE_API_TRUE_VALUES


def enable_live_api_for_process() -> None:
    os.environ[LIVE_API_ENV_VAR] = "1"


def api_key(provider: str) -> str | None:
    if provider not in API_KEY_ENV:
        raise ValueError(f"unsupported provider: {provider}")
    return os.getenv(API_KEY_ENV[provider]) or None


def openai_api_key() -> str | None:
    return api_key("openai")


def anthropic_api_key() -> str | None:
    return api_key("anthropic")


def gemini_api_key() -> str | None:
    return api_key("gemini")


def live_provider_authorization(provider: str) -> LiveProviderAuthorization:
    present = bool(api_key(provider))
    enabled = is_live_api_enabled()
    if not present:
        return LiveProviderAuthorization(
            provider=provider,
            api_key_present=False,
            live_api_enabled=enabled,
            authorized=False,
            skip_status="skipped_missing_api_key",
            skip_error_type="MissingEnvironmentVariable",
            skip_message=f"{API_KEY_ENV[provider]} is not set",
        )
    if not enabled:
        return LiveProviderAuthorization(
            provider=provider,
            api_key_present=True,
            live_api_enabled=False,
            authorized=False,
            skip_status="skipped_live_api_disabled",
            skip_error_type="LiveApiDisabled",
            skip_message=f"live API calls are disabled; pass --allow-live-api or set {LIVE_API_ENV_VAR}=1",
        )
    return LiveProviderAuthorization(
        provider=provider, api_key_present=True, live_api_enabled=True, authorized=True
    )
