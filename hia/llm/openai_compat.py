"""Adapter for OpenAI and any OpenAI-compatible endpoint.

Covers OpenAI itself plus servers that speak the same API (Groq, Together,
OpenRouter, a local Ollama or vLLM server, ...): set OPENAI_BASE_URL to the
server's URL, OPENAI_MODEL to its model name, and OPENAI_API_KEY if it needs one.

Requires `pip install openai` (not installed by default).

Structured output: we ask for `json_schema` with `strict: true` (our schemas
already list every property as required and forbid extra keys, as strict mode
demands). A server that does not support it answers 400 once; we then switch
to plain `json_object` mode for the rest of the run. Schema validation,
"never raise" and fail-fast live in `LLMClient.complete_json` (hia/llm/base.py).
"""

from __future__ import annotations

import json
import os
from typing import Any

from .base import FatalLLMError, LLMClient


class OpenAICompatLLM(LLMClient):
    name = "openai"

    def __init__(self, client: Any = None) -> None:
        """client: an already-built OpenAI client (tests pass a fake one)."""
        self.model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
        self.strict_schema = True
        if client is None:
            import openai  # lazy import: optional dependency

            client = openai.OpenAI(
                api_key=os.getenv("OPENAI_API_KEY") or "not-needed",
                base_url=os.getenv("OPENAI_BASE_URL") or None,
                timeout=60.0,
                max_retries=1,
            )
        self.client = client

    def _response_format(self, schema: dict[str, Any]) -> dict[str, Any]:
        if self.strict_schema:
            return {"type": "json_schema", "json_schema": {"name": "reply", "schema": schema, "strict": True}}
        return {"type": "json_object"}

    def _request(self, system: str, user: str, schema: dict[str, Any]) -> Any:
        # json_object mode needs the schema spelled out in the prompt; strict mode does not, but it does no harm.
        instructions = (
            f"{system}\n\nReply with a single JSON object that matches this JSON schema:\n"
            f"{json.dumps(schema, ensure_ascii=False)}"
        )
        messages = [{"role": "system", "content": instructions}, {"role": "user", "content": user}]
        try:
            response = self.client.chat.completions.create(
                model=self.model, messages=messages, response_format=self._response_format(schema))
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            if status == 400 and self.strict_schema:
                self.warn(f"{self.model}: strict json_schema not supported here; switching to json_object mode.")
                self.strict_schema = False
                return self._request(system, user, schema)
            if status in (400, 401, 403, 404):
                raise FatalLLMError(f"{self.model}: HTTP {status}: {exc}") from exc
            raise  # transient (network, 429, 5xx): LLMClient.complete_json logs it and falls back

        choice = response.choices[0]
        message = choice.message
        if getattr(message, "refusal", None):
            self.warn(f"{self.model} declined this request ({message.refusal}); using offline rules for this step.")
            return None
        if choice.finish_reason == "length":
            self.warn(f"{self.model}: reply was cut off (finish_reason=length); using offline rules for this step.")
            return None
        try:
            return json.loads(message.content or "")
        except json.JSONDecodeError:
            self.warn(f"{self.model} returned non-JSON output; using offline rules for this step.")
            return None
