"""Planner agent: picks the next interview question from the approved set.

The question set is fixed at prepare time (every question cited, every one
reviewed by the Critic). The Planner only decides the ORDER, and whether a
question is worth asking at all, from what the candidate has shown so far
(the session's short-term memory: the findings recorded so far). It can
never invent a question or change one.

Rules (deterministic, always on; checked in this order after each answer):

  deepen     strong answer to a main question          → ask its scenario probe next
  basics     weak answer to a main question            → skip its probe (basics first)
  fall back  weak answer to a probe that replaced a    → ask the skipped recall question
             recall question (see "streak")
  related    outdated / wrong answer on topic T        → ask T's related topics next
             (someone holding an old income limit may hold other old figures)
  streak     two strong answers in a row, and the next → skip the recall question,
             question is a recall question with a probe   ask its scenario instead
  agenda     otherwise                                  → next question in agenda order

"Strong" = correct on the first answer, without a follow-up or confirmation.

With an LLM configured, the model may pick a different next question from the
same allowed list (and must give a reason). Skipping stays with the rules, and
an answer outside the allowed list is ignored.
"""

from __future__ import annotations

from ..llm.base import RULES_LABEL, validated
from ..models import Finding, Question
from . import prompts
from .context import RunContext

WEAK = ("outdated", "wrong", "ambiguous", "missing", "unverified", "partial")


def strong(f: Finding | None) -> bool:
    """Correct on the first answer, unprompted (a 'please repeat' for bad audio does not count against it)."""
    return (f is not None and f.kind == "factual" and f.verdict == "matched"
            and f.first_verdict == "matched" and f.followups == 0 and f.confirms == 0)


class PlannerAgent:
    name = "planner"

    def __init__(self, ctx: RunContext) -> None:
        self.ctx = ctx

    def _related(self, topic: str) -> list[str]:
        spec = next((t for t in self.ctx.glossary.topics if t["topic"] == topic), {})
        return spec.get("related", [])

    def decide(self, questions: list[Question], remaining: list[int], findings: list[Finding],
               skipped: list[dict]) -> dict:
        """Return {"pick": index | None, "skips": [{"idx", "qid", "rule", "reason"}],
        "unskip": index | None, "rule": str, "reason": str, "decided_by": str}."""
        by_qid = {q.qid: i for i, q in enumerate(questions)}
        rest = list(remaining)
        skips: list[dict] = []
        last = findings[-1] if findings else None
        last_q = questions[by_qid[last.qid]] if last and last.qid in by_qid else None

        def probe_of(main: Question) -> int | None:
            return next((i for i in rest if questions[i].probe_of == main.qid), None)

        def skip(i: int, rule: str, reason: str) -> None:
            rest.remove(i)
            skips.append({"idx": i, "qid": questions[i].qid, "rule": rule, "reason": reason})

        def mains() -> list[int]:
            return [i for i in rest if questions[i].role == "main"]

        def result(pick: int | None, rule: str, reason: str, unskip: int | None = None) -> dict:
            return {"pick": pick, "skips": skips, "unskip": unskip, "rule": rule, "reason": reason,
                    "decided_by": RULES_LABEL}

        if last_q is not None and last_q.role == "main" and last_q.kind == "factual":
            p = probe_of(last_q)
            if p is not None and strong(last):
                return result(p, "deepen", f"strong answer on {last.topic} → ask its scenario "
                                           f"{questions[p].qid} to check the candidate can apply it")
            if p is not None:
                skip(p, "basics", f"answer on {last.topic} was {last.verdict}: basics first, "
                                  "so its scenario probe is not needed")

        if last_q is not None and last_q.role == "probe" and not strong(last):
            replaced = next((s for s in skipped if s["rule"] == "streak" and s["qid"] == last_q.probe_of), None)
            if replaced is not None:
                return result(replaced["idx"], "fall back",
                              f"scenario {last_q.qid} was {last.verdict}: ask the recall question "
                              f"{replaced['qid']} it had replaced", unskip=replaced["idx"])

        if last is not None and last.verdict in ("outdated", "wrong"):
            related = self._related(last.topic)
            hit = next((i for i in mains() if questions[i].topic in related), None)
            if hit is not None and hit != (mains() or [None])[0]:
                return result(hit, "related", f"{last.verdict} answer on {last.topic} → check "
                                              f"{questions[hit].topic} next (a related figure the "
                                              "circulars also set)")

        if not mains():
            for i in [i for i in rest if questions[i].role == "probe"]:
                skip(i, "not needed", "its main question's answer did not call for the scenario")
            return result(None, "done", "every main question has been asked")

        nxt = mains()[0]
        recent = [f for f in findings if f.kind == "factual"][-2:]
        p = probe_of(questions[nxt])
        if len(recent) == 2 and all(strong(f) for f in recent) and questions[nxt].level == "recall" and p is not None:
            skip(nxt, "streak", "two strong answers in a row: the recall question is too easy now")
            return result(p, "streak", f"two strong answers in a row → ask the scenario {questions[p].qid} "
                                       f"instead of the recall question {questions[nxt].qid}")
        if last is None:
            return result(nxt, "agenda", "start with the highest-ranked duty")
        return result(nxt, "agenda", "next duty in agenda order")

    def plan(self, questions: list[Question], remaining: list[int], findings: list[Finding],
             skipped: list[dict]) -> dict:
        """Rules first; then, with an LLM, let the model re-pick from the allowed list."""
        decision = self.decide(questions, remaining, findings, skipped)
        if decision["pick"] is None or not self.ctx.llm.enabled:
            return decision
        skipped_now = {s["idx"] for s in decision["skips"]}
        allowed = [i for i in remaining if i not in skipped_now
                   and (questions[i].role == "main" or i == decision["pick"])]
        if len(allowed) < 2:
            return decision
        history = "\n".join(f"- {f.qid} [{f.topic}]: {f.verdict} (first answer {f.first_verdict or '—'}, "
                            f"{f.followups} follow-ups)" for f in findings) or "- (nothing asked yet)"
        options = "\n".join(f"- {questions[i].qid} [{questions[i].topic}, {questions[i].level or 'behavioural'}]: "
                            f"{questions[i].text_en}" for i in allowed)
        out = validated(self.ctx.llm.complete_json(
            prompts.PLANNER_SYSTEM,
            f"Answers so far:\n{history}\n\nAllowed next questions:\n{options}\n\n"
            f"The rule-based planner would ask {questions[decision['pick']].qid} ({decision['reason']}).",
            prompts.PLANNER_SCHEMA), prompts.PLANNER_SCHEMA)
        chosen = next((i for i in allowed if out and questions[i].qid == out["qid"]), None)
        if chosen is None:  # no usable reply, or a question outside the allowed list
            decision["decided_by"] = self.ctx.llm.label(False)
            return decision
        if chosen != decision["pick"]:
            decision.update(pick=chosen, rule="llm", reason=out["reason"].strip() or "chosen by the LLM",
                            unskip=None)
        decision["decided_by"] = self.ctx.llm.label(True)
        return decision
