import json
from pathlib import Path

import pytest

from atsolver import config
from atsolver.experiment import provider_client
from atsolver.protocol.schemas import FormalProviderPlan
from atsolver.providers.anthropic_chat import AnthropicChatClient
from atsolver.providers.gemini import GeminiChatClient
from atsolver.providers.openai_chat import OpenAIChatClient

ROOT = Path(__file__).resolve().parents[1]
ENDPOINTS = {
    "openai": "https://api.openai.com/v1/chat/completions",
    "anthropic": "https://api.anthropic.com/v1/messages",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent",
}


@pytest.mark.parametrize("name", sorted(ENDPOINTS))
def test_provider_configs_use_official_endpoints(name):
    provider = json.loads((ROOT / f"configs/providers/{name}.json").read_text())
    assert provider["provider"] == name
    assert provider_client(provider).endpoint == ENDPOINTS[name]


@pytest.mark.parametrize("client", [OpenAIChatClient, AnthropicChatClient, GeminiChatClient])
def test_endpoint_cannot_be_overridden(client):
    assert "root_url" not in client.__dataclass_fields__


def test_only_three_providers_are_accepted():
    provider = json.loads((ROOT / "configs/providers/openai.json").read_text())
    for other in ("scripted", "local", "other"):
        with pytest.raises(ValueError):
            FormalProviderPlan.model_validate(dict(provider, provider=other))
    assert set(config.API_KEY_ENV) == {"openai", "anthropic", "gemini"}


def test_live_calls_need_key_and_explicit_opt_in(monkeypatch):
    monkeypatch.delenv(config.LIVE_API_ENV_VAR, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-value")
    assert not config.live_provider_authorization("anthropic").authorized
    monkeypatch.setenv(config.LIVE_API_ENV_VAR, "1")
    assert config.live_provider_authorization("anthropic").authorized
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    assert not config.live_provider_authorization("anthropic").authorized
