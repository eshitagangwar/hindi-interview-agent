"""Provider-neutral LLM interface, with the safety rails every provider shares.

Agents talk to an LLM only through `complete_json(system, user, schema)`.
The base class wraps every call in three guards, so no adapter has to repeat
them and no agent ever sees a crash or a half-formed answer:

1. **never raise** — any exception from the provider becomes `None`, and the
   agent falls back to its deterministic offline rules for that step;
2. **validate** — the reply must match the JSON schema (required keys present,
   right JSON types); anything else becomes `None` too;
3. **fail fast** — after `max_failures` failed calls in a row (or one fatal
   error such as a bad API key) the client turns itself off for the rest of
   the run and says so once, instead of paying a timeout on every later step.

To add a provider, subclass `LLMClient`, implement `_request` (call the SDK,
return the parsed JSON dict, raise `FatalLLMError` for errors a retry cannot
fix), and register it in `hia/llm/__init__.py::PROVIDERS`.
"""

from __future__ import annotations

import sys
from typing import Any

FALLBACK_LABEL = "offline (fallback)"   # a provider was configured but did not produce this decision
RULES_LABEL = "rules"                   # decided by deterministic rules by design (no LLM needed)


class FatalLLMError(Exception):
    """An error that will not go away on retry (bad key, unknown model, bad request)."""


# ---- schema check -------------------------------------------------------------------

_JSON_TYPES = {
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "array": lambda v: isinstance(v, list),
    "object": lambda v: isinstance(v, dict),
}


def _conforms(value: Any, schema: dict[str, Any]) -> bool:
    """True if `value` has the JSON type the schema asks for, checked recursively."""
    kind = schema.get("type")
    if kind and not _JSON_TYPES[kind](value):
        return False
    if kind == "object":
        props = schema.get("properties", {})
        if any(key not in value for key in schema.get("required", [])):
            return False
        return all(_conforms(value[k], sub) for k, sub in props.items() if k in value)
    if kind == "array" and "items" in schema:
        return all(_conforms(v, schema["items"]) for v in value)
    if "enum" in schema:
        return value in schema["enum"]
    return True


def validated(out: Any, schema: dict[str, Any]) -> dict[str, Any] | None:
    """`out` if it matches the schema, else None.

    A small, dependency-free check of what our schemas use: object, required
    keys, property types, arrays of typed items. Keys the schema does not
    list are dropped (models sometimes add a chatty extra field).
    """
    if not isinstance(out, dict) or not _conforms(out, schema):
        return None
    props = schema.get("properties")
    return {k: v for k, v in out.items() if k in props} if props else out


# ---- the client -------------------------------------------------------------------

class LLMClient:
    name: str = "base"
    max_failures: int = 3   # get_llm() reads LLM_MAX_FAILURES from .env

    # Circuit-breaker state (class defaults, so subclasses need no super().__init__()).
    _failures_in_a_row: int = 0
    _disabled_reason: str = ""

    @property
    def enabled(self) -> bool:
        """False means agents use their deterministic offline rules instead."""
        return not self._disabled_reason

    @property
    def disabled_reason(self) -> str:
        """Why the client turned itself off ('' while it is on)."""
        return self._disabled_reason

    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any] | None:
        """Return a dict matching `schema`, or None on any failure. Never raises."""
        if not self.enabled:
            return None
        try:
            out = validated(self._request(system, user, schema), schema)
        except FatalLLMError as exc:
            self.disable(str(exc))
            return None
        except Exception as exc:  # network, SDK bug, parse error: this step falls back
            self.warn(f"{self.name}: {type(exc).__name__}: {exc}; using offline rules for this step.")
            out = None
        if out is None:
            self._failures_in_a_row += 1
            if self._failures_in_a_row >= self.max_failures:
                self.disable(f"{self._failures_in_a_row} failed calls in a row")
        else:
            self._failures_in_a_row = 0
        return out

    def _request(self, system: str, user: str, schema: dict[str, Any]) -> Any:
        """Call the provider and return its parsed JSON reply (or None). May raise."""
        raise NotImplementedError

    def disable(self, reason: str) -> None:
        """Turn the client off for the rest of the run; warn only the first time."""
        if not self._disabled_reason:
            self._disabled_reason = reason
            self.warn(f"{self.name} disabled for the rest of this run ({reason}); "
                      "all later steps use offline rules.")

    # ---- provenance: who produced a decision? --------------------------------------
    def label(self, answered: bool) -> str:
        """'claude' if the model's reply was used, else 'offline (fallback)' (or 'offline' in offline mode)."""
        if answered:
            return self.name
        return "offline" if self.name == "offline" else FALLBACK_LABEL

    def tag(self, decided_by: str) -> str:
        """' [by claude]' for trace lines; empty in offline mode so the offline trace stays short."""
        return "" if self.name == "offline" or not decided_by else f" [by {decided_by}]"

    @staticmethod
    def warn(message: str) -> None:
        print(f"[llm] {message}", file=sys.stderr)

    validated = staticmethod(validated)
