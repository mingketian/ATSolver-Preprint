from agentic_solver.providers.anthropic_chat import (
    AnthropicChatClient,
    AnthropicProviderError,
)
from agentic_solver.providers.fake import FakeProvider
from agentic_solver.providers.gemini import GeminiChatClient, GeminiProviderError, ImagePart
from agentic_solver.providers.minimax_m3 import (
    MiniMaxChatClient,
    MiniMaxM3Client,
    MiniMaxM3ProviderError,
    MiniMaxProviderError,
)
from agentic_solver.providers.openai_chat import OpenAIChatClient, OpenAIProviderError
from agentic_solver.providers.schemas import ChatMessage, ProviderCallTrace, ProviderChatCompletion

# Every live provider a frozen plan may bind, with the environment variable its
# key is read from and the transport the plan must declare. Adding a provider
# means adding one row here plus the matching `FormalProviderPlan` literal --
# the campaign factory dispatches off this table rather than an if/else chain.
LIVE_PROVIDER_REGISTRY: dict[str, dict[str, object]] = {
    "anthropic": {
        "client": AnthropicChatClient,
        "error": AnthropicProviderError,
        "api_key_env": "ANTHROPIC_API_KEY",
        "transport": "anthropic_messages",
        "supports_vision": True,
    },
    "openai": {
        "client": OpenAIChatClient,
        "error": OpenAIProviderError,
        "api_key_env": "OPENAI_API_KEY",
        "transport": "openai_chat",
        "supports_vision": True,
    },
    "gemini": {
        "client": GeminiChatClient,
        "error": GeminiProviderError,
        "api_key_env": "GEMINI_API_KEY",
        "transport": "gemini_generate_content",
        "supports_vision": True,
    },
    "minimax": {
        "client": MiniMaxChatClient,
        "error": MiniMaxProviderError,
        "api_key_env": "MINIMAX_IO_API_KEY",
        "transport": "openai_chat",
        "supports_vision": False,
    },
}

LIVE_PROVIDERS: tuple[str, ...] = tuple(sorted(LIVE_PROVIDER_REGISTRY))

__all__ = [
    "LIVE_PROVIDERS",
    "LIVE_PROVIDER_REGISTRY",
    "AnthropicChatClient",
    "AnthropicProviderError",
    "ChatMessage",
    "FakeProvider",
    "GeminiChatClient",
    "GeminiProviderError",
    "ImagePart",
    "MiniMaxChatClient",
    "MiniMaxProviderError",
    "MiniMaxM3Client",
    "MiniMaxM3ProviderError",
    "OpenAIChatClient",
    "OpenAIProviderError",
    "ProviderCallTrace",
    "ProviderChatCompletion",
]
