"""Shared run context handed to every agent.

The fact bank inside it is role-checked: `ctx.bank` (the controllers' view) and
`ctx.bank_for(role)` (an agent's view) are read-only, and only
`ctx.bank_writer("research_controller")` returns the real, writable FactBank.
This catches accidental writes and logs them; it does not stop code that
passes a false role (see hia/permissions.py for what it does and does not guarantee).
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..bus import MessageBus
from ..config import DATA_DIR, STORE_DIR, Settings
from ..llm import LLMClient, validated
from ..permissions import FactBankReader, allowed, deny
from ..tools.corpus import load_json
from ..tools.factbank import FactBank


@dataclass
class Glossary:
    topics: list[dict]
    schemes: dict[str, dict]
    jurisdictions: dict[str, list[str]] = field(default_factory=dict)  # English name → other spellings

    @classmethod
    def load(cls, path: Path) -> "Glossary":
        data = load_json(path)
        return cls(topics=data["topics"], schemes=data["schemes"], jurisdictions=data.get("jurisdictions", {}))

    def jurisdiction(self, name: str) -> str:
        """The one spelling facts are filed under ("काल्पनिक प्रदेश" → "Kalpanik Pradesh"), so a newer
        circular can supersede an older one whichever language its metadata was written in."""
        clean = " ".join((name or "").split())
        for canonical, aliases in self.jurisdictions.items():
            if clean.lower() in (canonical.lower(), *(a.lower() for a in aliases)):
                return canonical
        return clean

    def spec(self, topic: str) -> dict:
        return next(t for t in self.topics if t["topic"] == topic)

    def scheme_name(self, scheme: str, lang: str) -> str:
        return self.schemes.get(scheme, {}).get(lang, scheme)


class ObservedLLM(LLMClient):
    """Wraps the real LLM client and posts one `llm_call` message per call.

    The message says which agent called, whether the model answered (ok) or
    the agent fell back to its offline rules, and how long it took. The
    coordination summary counts these, so a run where every call fell back
    can no longer pass for an "LLM run". If the provider switches itself off
    (fail-fast, see hia/llm/base.py), one `llm_disabled` message records it.
    """

    def __init__(self, inner: LLMClient, bus: MessageBus) -> None:
        self.inner, self.bus, self.name = inner, bus, inner.name

    @property
    def enabled(self) -> bool:
        return self.inner.enabled

    @property
    def disabled_reason(self) -> str:
        return self.inner.disabled_reason

    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any] | None:
        # Agents call self.ctx.llm.complete_json(...); the caller's `self` tells us which agent it was.
        caller = getattr(sys._getframe(1).f_locals.get("self"), "name", "agent")
        was_enabled = self.inner.enabled
        start = time.monotonic()
        try:
            out = validated(self.inner.complete_json(system, user, schema), schema)
        except Exception as exc:  # a third-party client that breaks the "never raise" contract
            self.warn(f"{self.name}: {type(exc).__name__}: {exc}; using offline rules for this step.")
            out = None
        latency = time.monotonic() - start
        status = "ok" if out is not None else "fell back to rules"
        self.bus.send("llm", caller, "llm_call", f"{self.name}: {status} ({latency:.1f}s)",
                      task=f"llm:{caller}", ok=out is not None, fell_back=out is None,
                      latency_s=round(latency, 3), provider=self.name)
        if was_enabled and not self.inner.enabled:
            self.bus.send("llm", "controller", "llm_disabled",
                          f"{self.name} switched off: {self.inner.disabled_reason}; later steps use offline rules",
                          task="llm", provider=self.name, reason=self.inner.disabled_reason)
        return out


@dataclass
class RunContext:
    settings: Settings
    llm: LLMClient
    bus: MessageBus
    glossary: Glossary
    templates: dict
    _factbank: FactBank = field(repr=False)  # private: reach it only through bank_writer()
    data_dir: Path = DATA_DIR
    store_dir: Path = STORE_DIR
    extras: dict = field(default_factory=dict)

    # ---- fact bank access, checked against hia/permissions.PERMISSIONS ---------
    @property
    def bank(self) -> FactBankReader:
        """Read-only view for the CLI, the report and the workflow controllers."""
        return FactBankReader(self._factbank, role="controller", bus=self.bus)

    def bank_for(self, role: str) -> FactBankReader:
        """Read-only view for one agent. Raises PermissionDenied if the role may not read."""
        if not allowed(role, "read"):
            raise deny(self.bus, role, "read", "asked for a fact bank view")
        return FactBankReader(self._factbank, role=role, bus=self.bus)

    def bank_writer(self, role: str) -> FactBank:
        """The writable FactBank. Only research_controller may have it."""
        if not allowed(role, "write"):
            raise deny(self.bus, role, "write", "asked for the fact bank writer")
        return self._factbank

    @classmethod
    def create(cls, settings: Settings, llm: LLMClient, bus: MessageBus,
               data_dir: Path = DATA_DIR, store_dir: Path = STORE_DIR) -> "RunContext":
        return cls(
            settings=settings,
            llm=ObservedLLM(llm, bus) if llm.enabled else llm,
            bus=bus,
            glossary=Glossary.load(data_dir / "glossary.json"),
            templates=load_json(data_dir / "question_templates.json"),
            _factbank=FactBank(store_dir / "factbank.json"),
            data_dir=data_dir,
            store_dir=store_dir,
        )
