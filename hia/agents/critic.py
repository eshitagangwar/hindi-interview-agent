"""Critic: the question-review face of the Verifier/Critic role.

Every draft is scored on a 4-category rubric, 0-2 each (Assignment 4):

    grounded      cites an approved, current fact
    specific      asks for a checkable answer (कितनी / कौन-कौन ...)
    hides_answer  does not reveal the reference figure or a required item
    depth         2 = applies the rule to a case (scenario), 1 = direct recall

A draft passes only with a total of at least 6/8 and no category at 0. The
first three are hard checks in Python; an LLM (if configured) can only *lower*
the depth score or veto a draft, never rescue one that failed a hard check.
The reasons for a 0 are sent back to the Curator, which uses them to revise.
"""

from __future__ import annotations

from ..llm.base import RULES_LABEL, validated
from ..models import Fact, Question
from ..tools.numbers import values
from . import prompts
from .context import RunContext
from .verifier import expected_conclusion

_ASK_CUES = {
    "number": ("कितनी", "कितना", "कितने"),
    "list": ("कौन-कौन", "कौन से", "किन"),
}

RUBRIC = ("grounded", "specific", "hides_answer", "depth")
PASS_TOTAL = 6  # out of 8, and no category may be 0

# Reasons the Curator can act on by redrafting (see CuratorAgent.revise).
TOO_GENERIC = "too generic: does not ask for a checkable answer"
REVEALS_FIGURE = "reveals the reference figure"
REVEALS_ITEM = "reveals a required item"


class CriticAgent:
    name = "critic"

    def __init__(self, ctx: RunContext) -> None:
        self.ctx = ctx

    def review(self, q: Question, fact: Fact) -> dict:
        rubric = {name: 2 for name in RUBRIC}
        reasons: list[str] = []

        if not q.fact_id or q.fact_id != fact.fact_id:
            rubric["grounded"] = 0
            reasons.append("no citation to an approved fact")
        if fact.status != "current":
            rubric["grounded"] = 0
            reasons.append(f"cited fact is {fact.status}, not current")

        cues = _ASK_CUES.get(fact.kind, ())
        if cues and not any(c in q.text_hi for c in cues):
            rubric["specific"] = 0
            reasons.append(TOO_GENERIC)

        if fact.kind == "number" and fact.value in values(q.text_hi):
            rubric["hides_answer"] = 0
            reasons.append(REVEALS_FIGURE)
        if fact.kind == "list" and any(item in q.text_hi for item in fact.items):
            rubric["hides_answer"] = 0
            reasons.append(REVEALS_ITEM)

        # Structural evidence, not the drafter's label: the question states a case
        # and asks for an eligibility conclusion that can be graded.
        rule = self.ctx.glossary.spec(fact.topic).get("eligible_if")
        applies = fact.kind == "number" and expected_conclusion(q.text_hi, fact.value, rule) is not None
        rubric["depth"] = 2 if applies else 1

        decided_by = RULES_LABEL if reasons else self.ctx.llm.label(False)
        if not reasons and self.ctx.llm.enabled:
            out = validated(self.ctx.llm.complete_json(
                prompts.CRITIC_SYSTEM,
                f"Question: {q.text_hi}\nCited fact: {fact.quote_hi}",
                prompts.CRITIC_SCHEMA,
            ), prompts.CRITIC_SCHEMA)  # e.g. {"ok": "false"} or a missing score → ignored, rules stand
            if out is not None:
                decided_by = self.ctx.llm.label(True)
                why = out["reason"].strip()
                if out["ok"] is False:
                    rubric["depth"] = 0
                    reasons.append(f"LLM review: {why or 'flagged'}")
                else:  # the model may lower depth (unclear, unfair), never raise it
                    rubric["depth"] = max(0, min(rubric["depth"], out["score"]))
                    if rubric["depth"] == 0:
                        reasons.append(f"LLM review: {why or 'unclear'}")

        total = sum(rubric.values())
        passed = total >= PASS_TOTAL and min(rubric.values()) > 0
        if passed:
            reasons = ["passes hard checks"]
        elif not reasons:
            reasons = [f"rubric total {total}/8 is below {PASS_TOTAL}"]
        return {"passed": passed, "score": total, "rubric": rubric, "reasons": reasons, "decided_by": decided_by}


def rubric_text(rubric: dict) -> str:
    """'grounded 2 · specific 2 · hides_answer 2 · depth 1' for the trace."""
    return " · ".join(f"{k} {rubric[k]}" for k in RUBRIC if k in rubric)
