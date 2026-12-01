"""Claude adapter (Anthropic Python SDK).

Enable with LLM_PROVIDER=claude and ANTHROPIC_API_KEY in `.env`.
Model is set by CLAUDE_MODEL (default: claude-opus-5-5), effort by CLAUDE_EFFORT,
and the per-call timeout by CLAUDE_TIMEOUT_S (default 60 s).

This file only talks to the SDK. Schema validation, "never raise" and the
fail-fast switch live in `LLMClient.complete_json` (hia/llm/base.py).
"""

from __future__ import annotations

import json
import os
from typing import Any

from .base import FatalLLMError, LLMClient

EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")

# Models that accept the server-side refusal fallback parameter.
_FALLBACK_MODELS = {
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-sonnet-5-5",
    "claude-fable-5-2",
    "claude-fable-5-1",
}


class ClaudeLLM(LLMClient):
    name = "claude"

    def __init__(self) -> None:
        import anthropic  # imported lazily so offline mode needs no SDK

        self._anthropic = anthropic
        self.model = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")
        self.effort = os.getenv("CLAUDE_EFFORT", "medium").strip().lower()
        if self.effort not in EFFORT_LEVELS:  # a typo would make every call a 400 and fall back
            self.warn(f"Claude: CLAUDE_EFFORT={self.effort!r} is not one of {', '.join(EFFORT_LEVELS)}; "
                      "using 'medium'.")
            self.effort = "medium"
        # Reads ANTHROPIC_API_KEY (or ANTHROPIC_AUTH_TOKEN) from the environment.
        # A short timeout and one SDK retry: a dead network costs a minute, not ten.
        self.client = anthropic.Anthropic(timeout=_seconds("CLAUDE_TIMEOUT_S", 60.0), max_retries=1)

    def _request(self, system: str, user: str, schema: dict[str, Any]) -> Any:
        anthropic = self._anthropic
        request: dict[str, Any] = {
            "model": self.model,
            "max_tokens": 16000,
            "system": system,
            "messages": [{"role": "user", "content": user}],
            "output_config": {
                "effort": self.effort,
                "format": {"type": "json_schema", "schema": schema},
            },
        }
        try:
            if self.model in _FALLBACK_MODELS:
                # If a safety classifier declines, the API retries on a fallback model.
                response = self.client.beta.messages.create(
                    **request,
                    betas=["server-side-fallback-2026-07-01"],
                    fallbacks="default",
                )
            else:
                response = self.client.messages.create(**request)
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as exc:
            raise FatalLLMError(f"Claude rejected the API key ({exc.status_code})") from exc
        except (anthropic.NotFoundError, anthropic.BadRequestError) as exc:
            raise FatalLLMError(f"Claude refused the request ({exc.status_code}: {exc.message}); "
                                f"check CLAUDE_MODEL='{self.model}'") from exc
        except TypeError as exc:  # an SDK too old for output_config / fallbacks
            raise FatalLLMError(f"installed anthropic SDK does not support this call ({exc}); "
                                "see requirements.txt for the tested version") from exc
        except anthropic.RateLimitError:
            self.warn("Claude: rate limited; using offline rules for this step.")
            return None
        except anthropic.APIStatusError as exc:
            self.warn(f"Claude: API error {exc.status_code}; using offline rules for this step.")
            return None
        except anthropic.APIConnectionError:  # includes timeouts
            self.warn("Claude: network error or timeout; using offline rules for this step.")
            return None
        # Any other exception (e.g. APIResponseValidationError from a proxy page)
        # is caught by LLMClient.complete_json.

        if response.stop_reason == "refusal":
            self.warn("Claude declined this request; using offline rules for this step.")
            return None
        if response.stop_reason == "max_tokens":
            self.warn("Claude's reply was cut off (max_tokens); using offline rules for this step.")
            return None
        text = next((b.text for b in response.content if getattr(b, "type", "") == "text"), "")
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            self.warn("Claude returned non-JSON output; using offline rules for this step.")
            return None


def _seconds(var: str, default: float) -> float:
    try:
        return float(os.getenv(var, default))
    except ValueError:
        return default
