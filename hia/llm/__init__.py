"""LLM provider registry.

Add a provider in three steps:
  1. Write `hia/llm/my_provider.py` with a subclass of `LLMClient` that
     implements `_request` (validation, never-raise and fail-fast come from
     the base class — see hia/llm/base.py).
  2. Add a factory below and register it in PROVIDERS.
  3. Put its key/model variables in `.env` and set LLM_PROVIDER=my_provider.
"""

from __future__ import annotations

import os
from typing import Callable

from .base import FALLBACK_LABEL, FatalLLMError, LLMClient, validated
from .offline import OfflineLLM


def _claude() -> LLMClient:
    if not (os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN")):
        raise RuntimeError("ANTHROPIC_API_KEY is empty in .env")
    from .claude import ClaudeLLM

    return ClaudeLLM()


def _openai() -> LLMClient:
    if not (os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_BASE_URL")):
        raise RuntimeError("set OPENAI_API_KEY (or OPENAI_BASE_URL for a local server) in .env")
    from .openai_compat import OpenAICompatLLM

    return OpenAICompatLLM()


PROVIDERS: dict[str, Callable[[], LLMClient]] = {
    "offline": OfflineLLM,
    "claude": _claude,
    "openai": _openai,
    # "my_provider": _my_provider,   # <- register new providers here
}


def get_llm(provider: str) -> LLMClient:
    factory = PROVIDERS.get(provider)
    if factory is None:
        LLMClient.warn(f"unknown LLM_PROVIDER '{provider}'; choices: {', '.join(PROVIDERS)}. Using offline.")
        return OfflineLLM()
    try:
        client = factory()
    except Exception as exc:  # missing SDK, missing key, bad config: never crash the run
        LLMClient.warn(f"cannot start '{provider}' ({type(exc).__name__}: {exc}); using offline rules.")
        return OfflineLLM()
    client.max_failures = _max_failures()
    return client


def _max_failures() -> int:
    """LLM_MAX_FAILURES from .env: failed calls in a row before the provider is switched off (default 3)."""
    raw = os.getenv("LLM_MAX_FAILURES", "3").strip()
    return max(1, int(raw)) if raw.isdigit() else 3


__all__ = ["FALLBACK_LABEL", "FatalLLMError", "LLMClient", "OfflineLLM", "PROVIDERS", "get_llm", "validated"]
