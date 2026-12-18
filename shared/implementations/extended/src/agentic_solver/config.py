from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

LIVE_API_ENV_VAR = "AGENTIC_SOLVER_ALLOW_LIVE_API"
LIVE_API_TRUE_VALUES = {"1", "true", "yes", "y", "on", "allow", "enabled"}


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    data_dir: Path
    outputs_dir: Path
    traces_dir: Path
    reports_dir: Path


def find_project_root(start: Path | None = None) -> Path:
    current = (start or Path.cwd()).resolve()
    for candidate in [current, *current.parents]:
        if (candidate / "pyproject.toml").exists() and (candidate / "src" / "agentic_solver").exists():
            return candidate
    return current


def get_project_paths(root: Path | None = None) -> ProjectPaths:
    project_root = (root or find_project_root()).resolve()
    return ProjectPaths(
        root=project_root,
        data_dir=project_root / "data",
        outputs_dir=project_root / "outputs",
        traces_dir=project_root / "outputs" / "traces",
        reports_dir=project_root / "outputs" / "reports",
    )


@dataclass(frozen=True)
class ProviderSettings:
    provider: str
    model: str
    api_key_present: bool
    base_url: str | None = None
    live_api_enabled: bool = False
    live_api_authorized: bool = False


@dataclass(frozen=True)
class LiveProviderAuthorization:
    """Process-local authorization state for token-consuming provider calls."""

    provider: str
    api_key_present: bool
    live_api_enabled: bool
    authorized: bool
    skip_status: str | None = None
    skip_error_type: str | None = None
    skip_message: str | None = None


def is_live_api_enabled() -> bool:
    """Return whether this process is explicitly allowed to spend live API tokens."""
    raw_value = os.getenv(LIVE_API_ENV_VAR, "")
    return raw_value.strip().lower() in LIVE_API_TRUE_VALUES


def enable_live_api_for_process() -> None:
    """Enable live provider calls for the current process after explicit user approval."""
    os.environ[LIVE_API_ENV_VAR] = "1"


def minimax_api_key() -> str | None:
    """Return the teacher/ATSolver MiniMax key, with legacy alias support."""
    return os.getenv("MINIMAX_IO_API_KEY") or os.getenv("MINIMAX_API_KEY")


def anthropic_api_key() -> str | None:
    """The Anthropic key, read from the process environment and never persisted."""

    return os.getenv("ANTHROPIC_API_KEY")


def openai_api_key() -> str | None:
    """The OpenAI key, read from the process environment and never persisted."""

    return os.getenv("OPENAI_API_KEY")


def gemini_api_key() -> str | None:
    """The Gemini key, read from the process environment and never persisted."""

    return os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")


def _key_based_authorization(
    *, provider: str, api_key: str | None, env_name: str
) -> LiveProviderAuthorization:
    """Shared two-gate authorization: a process-level key plus an explicit opt-in.

    Neither gate is ever satisfied from disk. A key must be exported into the
    running process and the live-API flag must be set for that run, so no
    campaign can spend provider budget by accident.
    """

    api_key_present = bool(api_key)
    live_api_enabled = is_live_api_enabled()
    if not api_key_present:
        return LiveProviderAuthorization(
            provider=provider,
            api_key_present=False,
            live_api_enabled=live_api_enabled,
            authorized=False,
            skip_status="skipped_missing_api_key",
            skip_error_type="MissingEnvironmentVariable",
            skip_message=f"{env_name} is not set",
        )
    if not live_api_enabled:
        return LiveProviderAuthorization(
            provider=provider,
            api_key_present=True,
            live_api_enabled=False,
            authorized=False,
            skip_status="skipped_live_api_disabled",
            skip_error_type="LiveApiDisabled",
            skip_message=(
                "Live API calls are disabled. Get explicit user approval, then pass "
                "--allow-live-api or set AGENTIC_SOLVER_ALLOW_LIVE_API=1 for that run."
            ),
        )
    return LiveProviderAuthorization(
        provider=provider,
        api_key_present=True,
        live_api_enabled=True,
        authorized=True,
    )


def live_provider_authorization(provider: str) -> LiveProviderAuthorization:
    """Return whether a provider may make network calls in this process."""
    if provider == "anthropic":
        return _key_based_authorization(
            provider="anthropic",
            api_key=anthropic_api_key(),
            env_name="ANTHROPIC_API_KEY",
        )
    if provider == "openai":
        return _key_based_authorization(
            provider="openai",
            api_key=openai_api_key(),
            env_name="OPENAI_API_KEY",
        )
    if provider == "fake":
        return LiveProviderAuthorization(
            provider="fake",
            api_key_present=True,
            live_api_enabled=True,
            authorized=True,
        )
    if provider == "nvidia":
        api_key_present = bool(os.getenv("NVIDIA_API_KEY"))
        live_api_enabled = is_live_api_enabled()
        if not api_key_present:
            return LiveProviderAuthorization(
                provider="nvidia",
                api_key_present=False,
                live_api_enabled=live_api_enabled,
                authorized=False,
                skip_status="skipped_missing_api_key",
                skip_error_type="MissingEnvironmentVariable",
                skip_message="NVIDIA_API_KEY is not set",
            )
        if not live_api_enabled:
            return LiveProviderAuthorization(
                provider="nvidia",
                api_key_present=True,
                live_api_enabled=False,
                authorized=False,
                skip_status="skipped_live_api_disabled",
                skip_error_type="LiveApiDisabled",
                skip_message=(
                    "Live API calls are disabled. Get explicit user approval, then pass "
                    "--allow-live-api or set AGENTIC_SOLVER_ALLOW_LIVE_API=1 for that run."
                ),
            )
        return LiveProviderAuthorization(
            provider="nvidia",
            api_key_present=True,
            live_api_enabled=True,
            authorized=True,
        )
    if provider == "gemini":
        # Contribution C2 sends rendered matrix panels, so the study needs a
        # provider that accepts image parts. The authorization shape is the same
        # as every other provider: a key in the environment and an explicit
        # live-API opt-in, neither of which is ever written to disk.
        api_key_present = bool(gemini_api_key())
        live_api_enabled = is_live_api_enabled()
        if not api_key_present:
            return LiveProviderAuthorization(
                provider="gemini",
                api_key_present=False,
                live_api_enabled=live_api_enabled,
                authorized=False,
                skip_status="skipped_missing_api_key",
                skip_error_type="MissingEnvironmentVariable",
                skip_message="GEMINI_API_KEY is not set",
            )
        if not live_api_enabled:
            return LiveProviderAuthorization(
                provider="gemini",
                api_key_present=True,
                live_api_enabled=False,
                authorized=False,
                skip_status="skipped_live_api_disabled",
                skip_error_type="LiveApiDisabled",
                skip_message=(
                    "Live API calls are disabled. Get explicit user approval, then pass "
                    "--allow-live-api or set AGENTIC_SOLVER_ALLOW_LIVE_API=1 for that run."
                ),
            )
        return LiveProviderAuthorization(
            provider="gemini",
            api_key_present=True,
            live_api_enabled=True,
            authorized=True,
        )
    if provider == "minimax":
        api_key_present = bool(minimax_api_key())
        live_api_enabled = is_live_api_enabled()
        if not api_key_present:
            return LiveProviderAuthorization(
                provider="minimax",
                api_key_present=False,
                live_api_enabled=live_api_enabled,
                authorized=False,
                skip_status="skipped_missing_api_key",
                skip_error_type="MissingEnvironmentVariable",
                skip_message="MINIMAX_IO_API_KEY is not set",
            )
        if not live_api_enabled:
            return LiveProviderAuthorization(
                provider="minimax",
                api_key_present=True,
                live_api_enabled=False,
                authorized=False,
                skip_status="skipped_live_api_disabled",
                skip_error_type="LiveApiDisabled",
                skip_message=(
                    "Live API calls are disabled. Get explicit user approval, then pass "
                    "--allow-live-api or set AGENTIC_SOLVER_ALLOW_LIVE_API=1 for that run."
                ),
            )
        return LiveProviderAuthorization(
            provider="minimax",
            api_key_present=True,
            live_api_enabled=True,
            authorized=True,
        )
    return LiveProviderAuthorization(
        provider=provider,
        api_key_present=False,
        live_api_enabled=is_live_api_enabled(),
        authorized=False,
        skip_status="provider_error",
        skip_error_type="UnsupportedProvider",
        skip_message=f"Unsupported live provider: {provider}",
    )


def load_provider_settings(provider: str | None = None) -> ProviderSettings:
    selected = provider or os.getenv("AGENTIC_SOLVER_PROVIDER", "fake")
    if selected == "fake":
        return ProviderSettings(
            provider="fake",
            model=os.getenv("AGENTIC_SOLVER_MODEL", "fake-stage0"),
            api_key_present=True,
            live_api_enabled=True,
            live_api_authorized=True,
        )
    if selected == "nvidia":
        auth = live_provider_authorization("nvidia")
        return ProviderSettings(
            provider="nvidia",
            model=os.getenv("AGENTIC_SOLVER_MODEL", "nvidia/nemotron-3-ultra-550b-a55b"),
            api_key_present=auth.api_key_present,
            base_url=os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"),
            live_api_enabled=auth.live_api_enabled,
            live_api_authorized=auth.authorized,
        )
    if selected == "minimax":
        auth = live_provider_authorization("minimax")
        return ProviderSettings(
            provider="minimax",
            model=os.getenv("MINIMAX_MODEL", os.getenv("AGENTIC_SOLVER_MODEL", "MiniMax-M2.7")),
            api_key_present=auth.api_key_present,
            base_url=os.getenv("MINIMAX_BASE_URL", "https://api.minimax.io/v1"),
            live_api_enabled=auth.live_api_enabled,
            live_api_authorized=auth.authorized,
        )
    if selected == "gemini":
        auth = live_provider_authorization("gemini")
        return ProviderSettings(
            provider="gemini",
            model=os.getenv(
                "GEMINI_MODEL",
                os.getenv("AGENTIC_SOLVER_MODEL", "gemini-3.8-flash"),
            ),
            api_key_present=auth.api_key_present,
            base_url=os.getenv(
                "GEMINI_BASE_URL",
                "https://generativelanguage.googleapis.com/v1beta",
            ),
            live_api_enabled=auth.live_api_enabled,
            live_api_authorized=auth.authorized,
        )
    return ProviderSettings(
        provider=selected,
        model=os.getenv("AGENTIC_SOLVER_MODEL", "unknown"),
        api_key_present=False,
        live_api_enabled=is_live_api_enabled(),
        live_api_authorized=False,
    )
