"""Message bus: every agent-to-agent handoff goes through here.

The bus is both the channel and the audit log:

* **channel** — a node reads its latest message with `latest(receiver, task_id)`.
  The Verifier reads the Researcher's proposal from the bus, the Researcher reads
  the Verifier's rejection (reason + strategy hint) from the bus, and the
  Candidate reads the Interviewer's question from the bus.
* **protocol** — each message has a `msg_id` ("#027"), a `task_id`
  ("research:GAY24-p1", "prepare:income_limit", "interview:Q-income_limit-…"),
  an `attempt` number and `reply_to` (the msg_id it answers), so every
  request → reply pair can be followed in the trace and in the JSONL file.
* **audit log** — `--trace` prints every message live, `dump()` writes JSONL
  for evaluation, and `summary()` reduces the whole run to who talked to whom,
  which loops ran and how much of each cap was used.

Parties are tagged by role so a viewer never counts a tool as an agent:
agents are shown plain, others as `factbank[tool]`, `controller[ctl]`,
`reviewer[human]`.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from .models import AgentMessage

# Who is who on the bus. Anything not listed is treated as an agent.
ROLES = {
    "researcher": "agent",
    "verifier": "agent",
    "critic": "agent",
    "curator": "agent",
    "interviewer": "agent",
    "candidate": "human",      # a person (scripted in the demo)
    "reviewer": "human",       # the human who settles conflicts in the review queue
    "controller": "controller",  # the LangGraph workflow itself (routing, caps, writes)
    "factbank": "tool",
    "question_set": "tool",
    "report": "tool",
    "llm": "tool",
}
_ROLE_TAG = {"agent": "", "tool": "[tool]", "controller": "[ctl]", "human": "[human]"}

_KIND_MARK = {
    "approve": "✔",
    "publish": "✔",
    "commit": "✔",
    "reject": "✘",
    "drop": "✘",
    "rank": "↓",       # a draft that passed review but lost to a better one
    "uncovered": "∅",
    "escalate": "!",
    "denied": "⊘",     # a write blocked by the permission table
    "llm_disabled": "!",  # the LLM provider switched itself off (fail-fast)
}


TRACE_DISCLAIMER = ("Main demo data is fictional (made-up circulars, figures and candidate answers); data/benchmark/ "
                    "and data/repository/real/ are real public documents; "
                    "see data/DISCLAIMER.md.")


def load_trace(path: Path) -> list[dict]:
    """Read a trace written by ``MessageBus.dump`` (the disclaimer line is skipped)."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r for r in rows if "_disclaimer" not in r]


def role_of(party: str) -> str:
    return ROLES.get(party, "agent")


def label(party: str) -> str:
    """'factbank' → 'factbank[tool]'; agents are shown without a tag."""
    return party + _ROLE_TAG[role_of(party)]


class MessageBus:
    def __init__(self, trace: bool = False) -> None:
        self.trace = trace
        self.messages: list[AgentMessage] = []
        self._legend_shown = False

    def send(self, sender: str, receiver: str, kind: str, summary: str, *,
             task: str | None = None, reply_to: AgentMessage | None = None, attempt: int = 0,
             **payload) -> AgentMessage:
        """Post one message. A reply inherits the task_id of the message it answers."""
        step = len(self.messages) + 1
        msg = AgentMessage(
            step=step,
            sender=sender,
            receiver=receiver,
            kind=kind,
            summary=summary,
            payload=payload,
            msg_id=f"#{step:03}",
            task_id=task or (reply_to.task_id if reply_to else ""),
            reply_to=reply_to.msg_id if reply_to else None,
            attempt=attempt,
            sender_role=role_of(sender),
            receiver_role=role_of(receiver),
        )
        self.messages.append(msg)
        if self.trace:
            mark = _KIND_MARK.get(kind, " ")
            re = f"  ↳ re {msg.reply_to}" if msg.reply_to else ""
            print(f"[{step:03}] {label(sender):>17} → {label(receiver):<17} {mark} {kind:<9} {summary}{re}")
        return msg

    # ---- reading: the bus as the channel ---------------------------------------
    def latest(self, receiver: str, task_id: str, kinds: tuple[str, ...] | None = None) -> AgentMessage | None:
        """The newest message addressed to `receiver` for this task (optionally of these kinds)."""
        for m in reversed(self.messages):
            if m.receiver == receiver and m.task_id == task_id and (kinds is None or m.kind in kinds):
                return m
        return None

    def section(self, title: str, pattern: str = "") -> None:
        """Print a workflow header; `pattern` is one line naming who checks whom in this workflow."""
        if self.trace:
            if not self._legend_shown:
                print("agents: librarian, researcher, verifier, curator, critic, planner, interviewer, reader (LLM mode) "
                      "(main demo data is fictional; real data in data/benchmark, data/repository/real)")
                print("parties: plain = agent · [tool] = deterministic tool · [ctl] = workflow controller · "
                      "[human] = person;  ↳ re #N = reply to message N")
                self._legend_shown = True
            print(f"\n=== {title} ===")
            if pattern:
                print(f"    pattern: {pattern}")

    def dump(self, path: Path) -> None:
        """Write the trace as JSONL. The first line is a disclaimer record, not a message
        (``load_trace`` skips it), so the file never travels without it."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            fh.write(json.dumps({"_disclaimer": TRACE_DISCLAIMER}, ensure_ascii=False) + "\n")
            for m in self.messages:
                fh.write(json.dumps(asdict(m), ensure_ascii=False, default=str) + "\n")

    # ---- the end-of-run coordination summary ------------------------------------
    def stats(self) -> dict:
        """Counts behind summary(); also handy in tests."""
        ms = self.messages
        per_task: dict[str, Counter] = defaultdict(Counter)
        for m in ms:
            per_task[m.task_id][m.kind] += 1
            if m.kind == "ask":
                per_task[m.task_id]["mode:" + m.payload.get("mode", "question")] += 1

        def loop(*keys: str, first_is_free: bool = False, workflow: str = "") -> tuple[int, int]:
            """(total rounds, the most any single task used). first_is_free: count only re-tries.
            workflow: only tasks whose id starts with it ("research:"), as `propose` is used in two workflows."""
            per = [sum(c[k] for k in keys) for t, c in per_task.items() if t.startswith(workflow)]
            if first_is_free:
                per = [max(0, n - 1) for n in per]
            return sum(per), max(per, default=0)

        return {
            "messages": len(ms),
            "by_role": Counter(m.sender_role for m in ms),
            "pairs": Counter((m.sender, m.receiver) for m in ms),
            "kinds": Counter(m.kind for m in ms),
            "replies": sum(1 for m in ms if m.reply_to),
            "tasks": len({m.task_id for m in ms if m.task_id}),
            "research_rereads": loop("propose", first_is_free=True, workflow="research:"),
            "query_rewrites": loop("hit", "miss", first_is_free=True),
            "draft_revisions": loop("revise"),
            "followups": loop("mode:followup"),
            "confirms": loop("mode:confirm"),
            "repeats": loop("mode:repeat"),
            "clarifications": loop("mode:clarify"),
            "llm_ok": sum(1 for m in ms if m.kind == "llm_call" and m.payload.get("ok")),
            "llm_fell_back": sum(1 for m in ms if m.kind == "llm_call" and not m.payload.get("ok")),
        }

    def summary(self, caps: dict[str, int] | None = None) -> str:
        """A short, readable digest of the coordination in this run."""
        if not self.messages:
            return "Coordination summary: no messages."
        s, caps = self.stats(), caps or {}
        roles = ", ".join(f"{n} from {r}s" for r, n in s["by_role"].most_common())
        lines = ["=== Coordination summary ===",
                 f"{s['messages']} messages in {s['tasks']} tasks ({roles}); "
                 f"{s['replies']} are replies linked to a request"]
        lines.append("Who talked to whom:")
        width = max(len(f"{label(a)} → {label(b)}") for a, b in s["pairs"])
        for (a, b), n in sorted(s["pairs"].items(), key=lambda kv: (-kv[1], kv[0])):
            kinds = Counter(m.kind for m in self.messages if m.sender == a and m.receiver == b)
            detail = ", ".join(f"{k} {c}" for k, c in kinds.most_common())
            lines.append(f"  {f'{label(a)} → {label(b)}':<{width}}  {n:>3}   ({detail})")

        k = s["kinds"]
        lines.append("Loops (total · most used by one task / cap):")
        rows = [
            ("research re-reads per passage", s["research_rereads"], _minus_one(caps.get("max_research_attempts"))),
            ("query rewrites per topic", s["query_rewrites"], _minus_one(caps.get("max_retrieval_queries"))),
            ("draft revisions per topic", s["draft_revisions"], caps.get("max_draft_revisions")),
            ("follow-ups per question", s["followups"], caps.get("max_followups")),
            ("confirmations per question", s["confirms"], 1),
            ("repeat requests per question", s["repeats"], caps.get("max_repeats")),
            ("clarifications per question", s["clarifications"], caps.get("max_clarifications")),
        ]
        for name, (total, most), cap in rows:
            cap_text = f" / {cap}" if cap is not None else ""
            lines.append(f"  {name:<31} {total:>3} · {most}{cap_text}")
        lines.append(f"Outcomes: {k['reject']} rejections, {k['rank']} ranked out of the beam, "
                     f"{k['drop']} dropped, {k['escalate']} escalated to a human, "
                     f"{k['denied']} permission denials, {k['stale']} stale references")
        if s["llm_ok"] or s["llm_fell_back"]:
            lines.append(f"LLM calls: {s['llm_ok']} answered, {s['llm_fell_back']} fell back to rules")
            for m in self.messages:
                if m.kind == "llm_disabled":
                    lines.append(f"LLM switched off at {m.msg_id}: {m.payload.get('reason', '')}")
        else:
            lines.append("LLM calls: none (offline rules)")
        return "\n".join(lines)


def _minus_one(attempt_cap: int | None) -> int | None:
    """An 'attempts' cap of N allows N - 1 re-tries after the first try."""
    return None if attempt_cap is None else attempt_cap - 1
