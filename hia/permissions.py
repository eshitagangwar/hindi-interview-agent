"""Agent permissions: role-checked fact-bank access, with an audit trail.

The fact bank is the system's long-term memory, so who may change it matters.
Only the research workflow's controller (the `publish` node, after the
Verifier approved a fact) may write. The other agents get a read-only view;
the Researcher reads passages, never the bank.

    ctx.bank                     → FactBankReader (read-only; for controllers, reports and the CLI)
    ctx.bank_for("curator")      → FactBankReader, if the table allows "read"
    ctx.bank_writer("research_controller") → the real FactBank

Any other write raises PermissionDenied and posts a `denied` message on the
bus, so a blocked write is visible in the trace and in the JSONL file.

What this does and does not guarantee: the check trusts the role string the
caller passes, and every agent is ordinary Python holding the same RunContext.
So this is an explicit, auditable *convention* that catches accidental writes
(an agent calling `add()` on its view, or asking for the writer under its own
name, as `demo --tamper` shows). It is not isolation against code that lies
about its role; that would need each agent in its own process with no access
to the writer. Outside the eval harness (which builds throw-away banks) and
the `--tamper` demo (which is denied), only hia/graphs/research.py asks for
the writer; tests/test_protocol.py checks that.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .bus import MessageBus
    from .models import Fact
    from .tools.factbank import FactBank

# role → what it may do with the fact bank. Roles match the names on the bus.
PERMISSIONS: dict[str, set[str]] = {
    "research_controller": {"read", "write"},  # publish node of workflow 1, after Verifier approval
    "controller": {"read"},                    # prepare / interview controllers: pin and check versions
    "verifier": {"read"},
    "critic": {"read"},
    "curator": {"read"},
    "interviewer": {"read"},
    "reader": {"read"},                        # knows the document names, to check the LLM's reading
    "planner": set(),                          # orders approved questions; needs no facts
    "report": {"read"},
    "researcher": set(),                       # proposes facts; never touches the bank
    "candidate": set(),
}


class PermissionDenied(PermissionError):
    """A role tried to do something the PERMISSIONS table does not allow."""


def allowed(role: str, action: str) -> bool:
    return action in PERMISSIONS.get(role, set())


def deny(bus: "MessageBus | None", role: str, action: str, what: str) -> PermissionDenied:
    """Post a `denied` message and return the exception for the caller to raise."""
    msg = f"{role} may not {action} the fact bank ({what}); only research_controller may write"
    if bus is not None:
        bus.send(role, "factbank", "denied", msg, task="permissions", action=action, attempted=what)
    return PermissionDenied(msg)


class FactBankReader:
    """Read-only view of a FactBank.

    Reads return copies, so editing a returned Fact cannot change the bank.
    Any write method (add, save, ...) raises PermissionDenied.
    """

    READS = ("current", "history", "blocked", "get", "all", "pin", "stale_reason", "open_reviews")

    def __init__(self, bank: "FactBank", role: str = "reader", bus: "MessageBus | None" = None) -> None:
        self._bank, self._role, self._bus = bank, role, bus

    @property
    def path(self):
        return self._bank.path

    @property
    def review_path(self):
        return self._bank.review_path

    def current(self, scheme: str, topic: str, jurisdiction: str | None = None) -> "Fact | None":
        return copy.deepcopy(self._bank.current(scheme, topic, jurisdiction))

    def history(self, scheme: str, topic: str, jurisdiction: str | None = None) -> list["Fact"]:
        return copy.deepcopy(self._bank.history(scheme, topic, jurisdiction))

    def blocked(self, scheme: str, topic: str, jurisdiction: str | None = None) -> bool:
        return self._bank.blocked(scheme, topic, jurisdiction)

    def get(self, fact_id: str | None) -> "Fact | None":
        return copy.deepcopy(self._bank.get(fact_id))

    def all(self) -> list["Fact"]:
        return copy.deepcopy(self._bank.all())

    def pin(self, fact: "Fact") -> dict:
        return self._bank.pin(fact)

    def stale_reason(self, fact_id: str | None, pin: dict | None = None) -> str | None:
        return self._bank.stale_reason(fact_id, pin)

    def open_reviews(self) -> list[dict]:
        return copy.deepcopy(self._bank.open_reviews())

    def __getattr__(self, name: str):
        # Only reached for names not defined above: add, save, facts, review_queue, _remove, ...
        if name.startswith("__"):  # Python internals (copy, pickle) probing for hooks
            raise AttributeError(name)
        raise deny(self._bus, self._role, "write", f"called FactBank.{name} through a read-only view")
