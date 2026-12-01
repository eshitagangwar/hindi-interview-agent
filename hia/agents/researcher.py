"""Research agent: proposes facts from passages. It never publishes them itself.

The Researcher only *proposes*; the Verifier decides. To make its proposals
worth checking, the offline path is careful in two places:

* topic — every glossary topic is scored, not just the first match, and a
  number topic only counts if the passage states a figure in that topic's
  unit (₹ for amounts, दिन for windows, वर्ष for ages);
* value — the figure nearest the topic term with the right unit is chosen,
  so "₹1,20,000 ... 15 दिन के भीतर" gives assistance = ₹1,20,000, not ₹15.

Reflection loop: when the Verifier rejects a proposal it sends a reason and,
if a re-read could help, a *strategy hint*. The retry really reads the
passage differently instead of repeating itself:

* ``isolate_clause`` — cite only the clause that names the topic, so a second
  figure elsewhere in the passage ("report in 15 days; apply within 45 days")
  no longer blocks the fact;
* ``list_sentence``  — take list items from the marker sentence only;
* ``glossary_topic`` — ignore the LLM's topic label and use the glossary's.

In LLM mode the rejection reason is also put into the prompt.
"""

from __future__ import annotations

import re

from ..llm.base import RULES_LABEL, validated
from ..models import Passage
from ..tools.numbers import FIGURE_KINDS, ParsedNumber, clause_at, normalise, parse_numbers
from . import prompts
from .context import RunContext

# Split list items on commas, ';', 'और' and 'तथा' — but never on a comma
# inside Indian digit grouping such as 2,00,000.
_ITEM_SPLIT = re.compile(r",(?!\d)|،|;|\sऔर\s|\sतथा\s")


def unit_fits(figure: ParsedNumber, want_unit: str | None) -> bool:
    """A figure fits a topic if its unit matches, or if it states no unit at all."""
    return want_unit is None or figure.unit in (want_unit, "")


def topic_scores(topics: list[dict], text_hi: str) -> dict[str, int]:
    """Score every glossary topic: strong Hindi term = 2, weak term = 1, 0 if the unit cannot fit.

    Shared by the Researcher (to pick a topic) and the Verifier (to re-check it).
    """
    text = normalise(text_hi)
    figures = parse_numbers(text, FIGURE_KINDS)
    low = text.lower()  # English source terms ("Getting work within") match in any case
    scores: dict[str, int] = {}
    for spec in topics:
        score = 2 * sum(normalise(t).lower() in low for t in spec["hi"])
        score += sum(normalise(t).lower() in low for t in spec.get("weak_hi", []))
        if spec["kind"] == "number" and not any(unit_fits(f, spec.get("value_unit")) for f in figures):
            score = 0  # e.g. an INR topic on a passage that only states "15 दिन"
        if score:
            scores[spec["topic"]] = score
    return scores


def tied_top(scores: dict[str, int]) -> list[str]:
    """Topics sharing the top score. More than one means the passage is ambiguous."""
    if not scores:
        return []
    top = max(scores.values())
    return [t for t, s in scores.items() if s == top]


class ResearcherAgent:
    name = "researcher"

    def __init__(self, ctx: RunContext) -> None:
        self.ctx = ctx

    # ---- topic -------------------------------------------------------------
    def topic_scores(self, passage: Passage) -> dict[str, int]:
        return topic_scores(self.ctx.glossary.topics, passage.text_hi)

    def classify(self, passage: Passage) -> str | None:
        """Best-scoring glossary topic, or None. Ties are reported via `tied_topics`."""
        scores = self.topic_scores(passage)
        if not scores:
            return None
        return max(scores, key=lambda t: (scores[t], -self._order(t)))

    def tied_topics(self, passage: Passage) -> list[str]:
        return tied_top(self.topic_scores(passage))

    def _order(self, topic: str) -> int:
        return [t["topic"] for t in self.ctx.glossary.topics].index(topic)

    # ---- proposal ----------------------------------------------------------
    def propose(self, passage: Passage, attempt: int, feedback: str = "",
                strategy: str = "whole_passage") -> dict | None:
        """Propose one fact. On a retry, `feedback` is the Verifier's reason and
        `strategy` the re-reading it suggested (see the module docstring)."""
        use_llm = self.ctx.llm.enabled and strategy != "glossary_topic"
        llm_topic, value_text, items, evidence = (
            self._llm_extract(passage, feedback) if use_llm else (None, "", [], ""))
        topic = llm_topic or self.classify(passage)
        if topic is None:
            return None
        spec = self.ctx.glossary.spec(topic)

        proposal = {
            "pid": passage.pid,
            "topic": topic,
            "topic_source": "llm" if llm_topic else "glossary",
            # who actually produced this proposal: 'claude', 'offline (fallback)', 'offline' or 'rules'
            "decided_by": RULES_LABEL if self.ctx.llm.enabled and not use_llm
            else self.ctx.llm.label(llm_topic is not None),
            "kind": spec["kind"],
            "unit": spec["unit"],
            "attempt": attempt,
            "strategy": strategy,
            "feedback_seen": feedback,
            "evidence_hi": "",
            "value": None,
            "items": [],
        }
        if spec["kind"] == "number":
            text = value_text or passage.text_hi
            if strategy == "isolate_clause":
                evidence = evidence or self.topic_clause(passage.text_hi, spec)
                text = evidence or text
            figure = self.pick_figure(text, spec)
            proposal["value"] = figure.value if figure else None
            proposal["raw"] = figure.raw if figure else ""
            proposal["evidence_hi"] = evidence if strategy == "isolate_clause" else ""
        elif strategy == "list_sentence":
            proposal["items"] = self.split_items(passage.text_hi, spec, first_sentence=True)
        else:
            proposal["items"] = items or self.split_items(passage.text_hi, spec)
        return proposal

    @staticmethod
    def topic_clause(text: str, spec: dict) -> str:
        """The clause that holds the topic's strongest term and a figure in its unit.

        Used on a retry after "figures disagree": the clause becomes the cited
        evidence, so the Verifier checks that clause instead of the whole passage.
        """
        t = normalise(text)
        want = spec.get("value_unit")
        for term in [*spec["hi"], *spec.get("weak_hi", [])]:
            for m in re.finditer(re.escape(normalise(term)), t):
                clause = clause_at(t, m.start()).strip()
                if any(unit_fits(f, want) and not f.retracted for f in parse_numbers(clause, FIGURE_KINDS)):
                    return clause
        return ""

    @staticmethod
    def pick_figure(text: str, spec: dict) -> ParsedNumber | None:
        """The figure nearest the topic's Hindi term whose unit fits the topic."""
        t = normalise(text)
        want = spec.get("value_unit")
        figures = [f for f in parse_numbers(t, FIGURE_KINDS) if unit_fits(f, want) and not f.retracted]
        if not figures:
            return None
        anchors = [m.start() for term in spec["hi"] for m in re.finditer(re.escape(normalise(term)), t)]
        if not anchors:
            return figures[0]
        return min(figures, key=lambda f: min(abs(f.start - a) for a in anchors))

    @staticmethod
    def split_items(text: str, spec: dict | None = None, first_sentence: bool = False) -> list[str]:
        """Items after the list marker ':' (the colon after e.g. 'आवश्यक दस्तावेज').

        first_sentence: stop at the first '।', so a note after the list
        ("। मूल प्रति साथ लाएँ") is not read as another item.
        """
        if ":" not in text:
            return []
        tail = text.split(":", 1)[1]
        tail = tail.split("।", 1)[0] if first_sentence else tail.replace("।", "")
        return [p.strip() for p in _ITEM_SPLIT.split(tail) if p.strip()]

    def _llm_extract(self, passage: Passage, feedback: str = "") -> tuple[str | None, str, list[str], str]:
        known = [t["topic"] for t in self.ctx.glossary.topics]
        schema = prompts.researcher_schema(known)
        user = f"Passage ({passage.circular_id}, page {passage.page}):\n{passage.text_hi}"
        if feedback:  # the reflection loop: tell the model why the last proposal failed
            user += prompts.RESEARCHER_RETRY.format(feedback=feedback)
        # validated(): a reply with a missing or mistyped field counts as no reply (offline fallback).
        out = validated(self.ctx.llm.complete_json(
            prompts.RESEARCHER_SYSTEM.format(topics=", ".join(known)), user, schema), schema)
        if out is None or out["topic"] == "none":
            return None, "", [], ""
        items = [i.strip() for i in out["items"] if i.strip()]
        return out["topic"], out["value_text"], items, out["evidence_hi"]
