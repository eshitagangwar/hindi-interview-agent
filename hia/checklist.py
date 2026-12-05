"""Checklists for behavioural questions: which points the candidate mentioned. Never a score.

A behavioural question ("a worker asked for work 20 days ago and has none: what would you do?") has
no single right answer, so it is not graded. A checklist gives the human interviewer something concrete
instead: 3-4 points a good answer would usually touch, each marked mentioned or not, with the words
that showed it. The report says "covered 3 of 4 points" and never turns that into a verdict.

A point is checked in one of two ways (either is enough):

* **linked to a rule** (`topic`): when the questions are prepared, the point is pinned to the current
  fact for that topic, and the candidate must state its figure ("15 दिन", "pandrah din") — the same
  number reading the Verifier uses for factual questions. The point's text may say "{value}".
* **key phrases** (`keywords`): Devanagari, English or romanised phrases, any of which shows the point
  ("बेरोज़गारी भत्ता", "unemployment allowance", "berozgari bhatta").

Point format (in a posting's `behavioral[].checklist`, or `+` lines under a behavioural question in an
ingested job file — see data/repository/README.md):

    {"point": "Says work must be given within {value} days", "topic": "work_provision_days",
     "keywords": ["15 दिन", "पंद्रह दिन", "15 din"]}
"""

from __future__ import annotations

import re

from .tools.numbers import clause_at, normalise, parse_numbers
from .tools.romanised import to_devanagari


def pin(points: list[dict], bank, scheme: str, jurisdiction: str | None = None) -> list[dict]:
    """At prepare time: attach the current fact's figure to each rule-linked point."""
    out = []
    for p in points:
        p = dict(p)
        if p.get("topic"):
            fact = bank.current(scheme, p["topic"], jurisdiction) if jurisdiction else None
            fact = fact or bank.current(scheme, p["topic"])
            if fact is not None and fact.value is not None:
                p.update(fact_id=fact.fact_id, value=fact.value, unit=fact.unit)
        p["point"] = text(p)
        out.append(p)
    return out


def text(point: dict) -> str:
    value = point.get("value")
    shown = f"{value:,.0f}" if isinstance(value, (int, float)) else "the figure in the rule"
    return str(point.get("point", "")).replace("{value}", shown)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", normalise(to_devanagari(s)).lower()).strip()


def check(points: list[dict], answers: list[str], question: str = "") -> list[dict]:
    """[{"point", "covered", "evidence", "how"}] for every point, over all of the candidate's answers.

    A key phrase that is already in the question is ignored, so repeating the question earns nothing."""
    said = " ".join(a for a in answers if a)
    low, asked = _norm(said), _norm(question)
    shown = re.sub(r"\s+", " ", normalise(to_devanagari(said))).strip()  # same offsets as low, original case
    figures = parse_numbers(normalise(to_devanagari(said)))
    out = []
    for p in points:
        evidence, how = "", ""
        value = p.get("value")
        if value is not None:
            hit = next((f for f in figures if not f.retracted and abs(f.value - value) < 0.5), None)
            if hit is not None:
                evidence, how = clause_at(normalise(to_devanagari(said)), hit.start).strip(), "states the rule's figure"
        if not evidence:
            for k in p.get("keywords", []):
                if k and _norm(k) in low and _norm(k) not in asked:
                    evidence, how = clause_at(shown, low.index(_norm(k))).strip(), f"mentions “{k}”"
                    break
        out.append({"point": text(p), "covered": bool(evidence), "evidence": evidence, "how": how,
                    "fact_id": p.get("fact_id")})
    return out


def covered(results: list[dict]) -> tuple[int, int]:
    return sum(r["covered"] for r in results), len(results)
