"""Offline 'LLM': no network, no key. Agents run on deterministic rules."""

from __future__ import annotations

from typing import Any

from .base import LLMClient


class OfflineLLM(LLMClient):
    name = "offline"

    @property
    def enabled(self) -> bool:
        return False

    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any] | None:
        return None
