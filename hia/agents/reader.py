"""Reader agent: turns a free-form answer into the candidate's claim (LLM mode only).

People answer in mixed Hindi and English, with number words, asides and
corrections ("two and a half lakh, not two"). The rule-based parser reads
most of that, but not all. The Reader asks the LLM what the candidate
claimed: each figure (and whether it is the answer, a retraction, the old
rule or an echo of the question), each document, the eligibility
conclusion, and whether they hedged.

The rules stay in charge of that reading:

  * every figure, document, conclusion and hedge must come with a quote, and
    the quote must appear word for word in the answer (no invented claims);
  * if the number parser can read a quote, its value must equal the LLM's;
    if it cannot (e.g. English number words), the LLM's value is kept and
    marked as read by the LLM;
  * a document must be one of the names the Verifier knows.

The checked claim is rewritten as a short canonical Hindi answer
("सीमा ₹2,50,000 है। परिवार पात्र है।") that the Verifier then grades with
exactly the same rules as any typed answer. Offline, the Reader does nothing
and the Verifier reads the raw answer directly.
"""

from __future__ import annotations

from ..llm.base import validated
from ..models import Fact, Question
from ..tools.numbers import normalise, values
from . import prompts
from .context import RunContext
from .verifier import CONCLUSION_TEXT


def _indian(v: float) -> str:
    n = f"{int(round(v))}"
    if len(n) <= 3:
        return n
    head, tail, groups = n[:-3], n[-3:], []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    return ",".join([head, *groups, tail]) if head else ",".join([*groups, tail])


def _in(quote: str, answer: str) -> bool:
    q = " ".join(normalise(quote).split())
    return bool(q) and q in " ".join(normalise(answer).split())


class ReaderAgent:
    name = "reader"

    def __init__(self, ctx: RunContext) -> None:
        self.ctx = ctx

    @property
    def active(self) -> bool:
        return self.ctx.llm.enabled

    def _spec(self, topic: str) -> dict:
        return next((t for t in self.ctx.glossary.topics if t["topic"] == topic), {})

    def vocabulary(self, fact: Fact) -> list[str]:
        spec = self._spec(fact.topic)
        listed = [i for f in self.ctx.bank_for(self.name).all() if f.kind == "list" for i in f.items]
        return list(dict.fromkeys([*fact.items, *spec.get("known_items_hi", []), *listed]))

    def read(self, q: Question, fact: Fact, answer: str) -> dict | None:
        """The checked claim, or None (no LLM, no usable reply, or nothing survived the checks)."""
        if not self.active or not answer.strip():
            return None
        vocab = self.vocabulary(fact) if fact.kind == "list" else []
        out = validated(self.ctx.llm.complete_json(
            prompts.READER_SYSTEM,
            f"Question (Hindi): {q.text_hi}\nWhat is being asked: {self._spec(fact.topic).get('label_en', fact.topic)}"
            f" ({fact.kind}, unit: {fact.unit})\n"
            + (f"Allowed document names: {vocab}\n" if vocab else "")
            + f"Candidate's answer: {answer}",
            prompts.READER_SCHEMA), prompts.READER_SCHEMA)
        if out is None:
            return None
        return self.check(out, fact, answer, vocab)

    def check(self, out: dict, fact: Fact, answer: str, vocab: list[str]) -> dict | None:
        """Keep only what the answer itself supports; say why anything was dropped."""
        dropped: list[str] = []
        figures = []
        for f in out["figures"]:
            if not _in(f["quote"], answer):
                dropped.append(f"figure {f['value']:g}: quote '{f['quote']}' is not in the answer")
                continue
            parsed = values(f["quote"])
            if parsed and not any(abs(p - f["value"]) < 0.5 for p in parsed):
                dropped.append(f"figure {f['value']:g}: the parser reads '{f['quote']}' as {parsed[0]:g}")
                continue
            figures.append({**f, "read_by": "rules" if parsed else "llm"})
        items = []
        for it in out["items"]:
            if it["item"] not in vocab:
                dropped.append(f"document '{it['item']}' is not a known document name")
            elif not _in(it["quote"], answer):
                dropped.append(f"document '{it['item']}': quote '{it['quote']}' is not in the answer")
            elif it["item"] not in items:
                items.append(it["item"])
        conclusion = {"eligible": True, "not_eligible": False}.get(out["conclusion"])
        if conclusion is not None and not _in(out["conclusion_quote"], answer):
            dropped.append(f"conclusion: quote '{out['conclusion_quote']}' is not in the answer")
            conclusion = None
        hedged = out["hedged"] and _in(out["hedge_quote"], answer)
        if out["hedged"] and not hedged:
            dropped.append(f"hedge: quote '{out['hedge_quote']}' is not in the answer")
        claim = {"figures": figures, "items": items, "conclusion": conclusion, "hedged": hedged,
                 "dont_know": out["dont_know"], "dropped": dropped}
        if not (figures or items or conclusion is not None or claim["dont_know"]):
            return None if not dropped else {**claim, "text": ""}
        claim["text"] = self.canonical(claim, fact)
        return claim

    def canonical(self, claim: dict, fact: Fact) -> str:
        """A short Hindi answer the Verifier's rules read exactly as the Reader understood it."""
        unit = self._spec(fact.topic).get("value_unit")

        def fmt(v: float) -> str:
            if unit == "INR":
                return f"₹{_indian(v)}"
            return f"{_indian(v)}" + {"days": " दिन", "years": " वर्ष", "months": " महीने"}.get(unit, "")

        parts = []
        hedge = "शायद " if claim["hedged"] else ""
        for f in claim["figures"]:
            if f["role"] == "asserted":
                parts.append(f"{hedge}सीमा {fmt(f['value'])} है")
            elif f["role"] == "retracted":
                parts.append(f"{fmt(f['value'])} नहीं")
            elif f["role"] == "past":
                parts.append(f"पहले {fmt(f['value'])} थी")
        if claim["items"]:
            parts.append(", ".join(claim["items"]) + " आवश्यक हैं")
        if claim["conclusion"] is not None:
            parts.append(CONCLUSION_TEXT[claim["conclusion"]])
        if claim["dont_know"] and not parts:
            parts.append("पता नहीं")
        return "। ".join(parts) + ("।" if parts else "")
