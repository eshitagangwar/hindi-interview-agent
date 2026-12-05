"""Verifier / critic agent.

Two jobs, both deterministic first:
  * research time  — check each proposed fact against its source passage
    (right topic? right unit? one firm, un-hedged figure? a real list?);
  * interview time — compare the candidate's answer with the approved fact.

The Verifier never trusts the Researcher's (or an LLM's) say-so: it re-reads
the passage with the same deterministic tools and rejects anything it cannot
confirm. Each rejection also says whether a re-read could help (see
`retry_hint`): a problem in the Researcher's *reading* is sent back with a
hint for a different strategy; a problem in the *source* (a hedge, a range,
missing metadata) is terminal and the passage is dropped at once. At interview time it refuses to call an answer correct unless the
candidate committed to exactly one figure; otherwise the verdict is
"ambiguous" and the Interviewer asks the candidate to confirm.
"""

from __future__ import annotations

import re

from ..llm.base import RULES_LABEL, validated
from ..models import Fact, Passage
from ..tools.numbers import FIGURE_KINDS, clause_at, is_hedged, normalise, parse_numbers, values
from ..tools.romanised import to_devanagari
from . import prompts
from .context import RunContext
from .researcher import tied_top, topic_scores, unit_fits

_MAX_ITEM_WORDS = 5  # a list item is a short name ("आय प्रमाण पत्र"), not a sentence
_DEV = r"[\wऀ-ॿ]"   # a letter, including Devanagari vowel signs (for whole-word matching)

# Scenario questions grade the eligibility conclusion as a second item.
CONCLUSION_ITEM = "पात्रता का निष्कर्ष"  # "the eligibility conclusion" (never reveals which way)
CONCLUSION_TEXT = {True: "परिवार पात्र है", False: "परिवार पात्र नहीं है"}
_NOT_ELIGIBLE = re.compile(rf"(?<!{_DEV})(?:अपात्र|पात्र\s+नहीं|not\s+eligible|ineligible)(?!{_DEV})", re.I)
_ELIGIBLE = re.compile(rf"(?<!{_DEV})(?:पात्र|eligible)(?!{_DEV})", re.I)  # not पात्रता / अपात्र

# Marks a figure as the old rule: "पहले 2 लाख थी", "पुराने परिपत्र में", "earlier it was".
_PAST = re.compile(rf"(?<!{_DEV})(?:पहले|पुराने|पुरानी|पुराना|थी|था|थे|earlier|previously|before|was|used to)(?!{_DEV})",
                   re.I)
# Marks a figure as the limit itself, even if the scenario question gave the same number.
_LIMIT_WORD = re.compile(rf"(?<!{_DEV})(?:सीमा|limit)(?!{_DEV})", re.I)

# Phrases that mean "I don't know" — such a turn is a non-answer, not a wrong answer.
_DONT_KNOW = ("पता नहीं", "नहीं पता", "मालूम नहीं", "नहीं मालूम", "याद नहीं", "don't know", "do not know")


# ---- research feedback: retryable or terminal? --------------------------------------
# Rejection reasons the Researcher can fix by reading the passage differently,
# mapped to the strategy it should try next. Every other reason is terminal:
# the source itself is unclear, so asking again would only repeat the proposal.
RETRY_STRATEGIES = {
    "figures in the passage disagree": "isolate_clause",   # cite the clause that names the topic
    "proposed value": "isolate_clause",                    # value not stated → re-read the clause
    "topic '": "glossary_topic",                           # an LLM's topic label was not backed
    "items not found": "list_sentence",                    # read only the sentence after the marker
    "items are not short names": "list_sentence",
}

STRATEGY_TEXT = {
    "whole_passage": "whole passage, figure nearest the topic term",
    "isolate_clause": "clause isolation: only the clause that names the topic",
    "glossary_topic": "glossary topic instead of the model's label",
    "list_sentence": "list items from the marker sentence only",
}


def retry_hint(reason: str) -> str | None:
    """The strategy a re-read should use, or None if the rejection is terminal."""
    return next((hint for prefix, hint in RETRY_STRATEGIES.items() if reason.startswith(prefix)), None)


def eligibility_conclusion(answer: str) -> bool | None:
    """True for "पात्र है", False for "पात्र नहीं" / "अपात्र", None if the answer draws no conclusion."""
    text = normalise(answer)
    if _NOT_ELIGIBLE.search(text):
        return False
    if _ELIGIBLE.search(text):
        return True
    return None


def expected_conclusion(question_hi: str, limit: float | None, rule: str | None) -> bool | None:
    """Reference conclusion for a scenario question, or None if it is not one.

    A scenario question states a figure (the family's income) and asks पात्र?
    The glossary's eligible_if rule says how that figure compares with the limit.
    """
    if limit is None or rule not in ("at_most", "at_least") or not _ELIGIBLE.search(normalise(question_hi)):
        return None
    given = [v for v in values(question_hi, unit="INR" if rule == "at_most" else None) if not _same(v, limit)]
    if not given:
        return None
    return given[0] <= limit if rule == "at_most" else given[0] >= limit


def is_non_answer(answer: str) -> bool:
    text = normalise(to_devanagari(answer)).lower()
    return not text.strip(" ।.") or any(p in text for p in _DONT_KNOW)


def _norm(text: str) -> str:
    return " ".join(normalise(text).replace("।", " ").split())


def names(said: str, item: str) -> bool:
    """True if the (normalised) answer names `item` as a whole word and does not reject it.

    "आधार कार्ड नहीं चाहिए" names आधार कार्ड only to say it is *not* needed,
    so it neither earns credit for a required item nor counts as a wrong claim.
    """
    n = re.escape(_norm(item))
    return bool(re.search(rf"(?<!{_DEV}){n}(?!{_DEV})", said)) and not re.search(rf"{n}\s+नहीं", said)


def _same(a: float | None, b: float | None) -> bool:
    """Values are whole rupees / days after parsing; allow for float noise only."""
    return a is not None and b is not None and abs(a - b) < 0.5


def _fmt(v: float | None) -> str:
    if v is None:  # the Researcher picked a number topic but found no figure; the Verifier rejects it
        return "(no figure found)"
    return f"{v:,.0f}" if float(v).is_integer() else str(v)


class VerifierAgent:
    name = "verifier"

    def __init__(self, ctx: RunContext) -> None:
        self.ctx = ctx

    def _spec(self, topic: str) -> dict:
        return next((t for t in self.ctx.glossary.topics if t["topic"] == topic), {})

    # ---- research workflow -------------------------------------------------
    def check_fact(self, proposal: dict, passage: Passage) -> tuple[bool, str]:
        text = normalise(passage.text_hi)
        missing = [name for name, v in (("page", passage.page), ("effective_date", passage.effective_date),
                                        ("jurisdiction", passage.jurisdiction)) if not v]
        if missing:  # without these a fact cannot be cited or versioned
            return False, f"source metadata missing: {', '.join(missing)}"
        ok, reason = self._check_topic(proposal, passage)
        if not ok:
            return ok, reason
        if proposal["kind"] == "number":
            return self._check_number(proposal, text)
        return self._check_list(proposal, text)

    def _check_topic(self, proposal: dict, passage: Passage) -> tuple[bool, str]:
        """The topic label must be backed by the passage itself, not just by the proposer."""
        topic = proposal["topic"]
        spec = self._spec(topic)
        scores = topic_scores(self.ctx.glossary.topics, passage.text_hi)
        terms = [*spec.get("hi", []), *spec.get("weak_hi", [])]
        has_term = any(normalise(t).lower() in normalise(passage.text_hi).lower() for t in terms)
        best = max(scores, key=scores.get) if scores else None
        if not has_term and topic != best:
            return False, f"topic '{topic}' not supported by passage terms (glossary suggests {best or 'none'})"
        tied = tied_top(scores)
        if len(tied) > 1 and topic in tied:
            return False, f"needs human review: passage matches several topics equally {sorted(tied)}"
        return True, ""

    def _check_number(self, proposal: dict, text: str) -> tuple[bool, str]:
        spec = self._spec(proposal["topic"])
        want = spec.get("value_unit")
        if proposal.get("evidence_hi"):
            return self._check_clause(proposal, text, spec)
        figures = [f for f in parse_numbers(text, FIGURE_KINDS) if not f.retracted]
        if not figures:
            return False, "no figure could be parsed from the passage"
        fitting = [f for f in figures if unit_fits(f, want)]
        if not fitting:
            units = sorted({f.unit or "no unit" for f in figures})
            return False, f"unit mismatch: topic '{proposal['topic']}' needs {want}, passage states {units}"
        if any(f.kind == "range" for f in fitting):
            return False, "passage gives a range, not one figure"
        if any(is_hedged(text, f.start) for f in fitting):
            return False, "passage hedges the figure (e.g. लगभग / जा सकती है) — not an assertion"
        found = sorted({f.value for f in fitting})
        if len(found) > 1:
            return False, f"figures in the passage disagree: {[_fmt(v) for v in found]}"
        if not _same(proposal.get("value"), found[0]):
            return False, f"proposed value {proposal.get('value')} is not stated in the passage"
        return True, f"value {_fmt(found[0])} ({want or 'number'}) matches the passage"

    def _check_clause(self, proposal: dict, text: str, spec: dict) -> tuple[bool, str]:
        """Check a proposal that cites one clause as its evidence (a Researcher retry).

        The clause must be in the passage, name the topic, and state exactly one
        firm figure equal to the proposal. Any other figure in the passage is
        allowed only if its own clause does not name the topic — otherwise the
        passage really does give two answers and a human must decide.
        """
        want = spec.get("value_unit")
        terms = [normalise(t) for t in (*spec.get("hi", []), *spec.get("weak_hi", []))]
        clause = normalise(proposal["evidence_hi"]).strip(" ।")
        at = text.find(clause)
        if not clause or at < 0:
            return False, "evidence clause is not part of the passage"
        if not any(t in clause for t in terms):
            return False, "evidence clause does not name the topic"
        figures = [f for f in parse_numbers(text, FIGURE_KINDS) if unit_fits(f, want) and not f.retracted]
        inside = [f for f in figures if at <= f.start < at + len(clause)]
        outside = [f for f in figures if f not in inside]
        if not inside:
            return False, "no figure in the evidence clause"
        if any(f.kind == "range" for f in inside):
            return False, "passage gives a range, not one figure"
        if any(is_hedged(text, f.start) for f in inside):
            return False, "passage hedges the figure (e.g. लगभग / जा सकती है) — not an assertion"
        found = sorted({f.value for f in inside})
        if len(found) > 1:
            return False, f"evidence clause states several figures: {[_fmt(v) for v in found]}"
        rivals = [f for f in outside if not _same(f.value, found[0])
                  and any(t in clause_at(text, f.start) for t in terms)]
        if rivals:
            return False, (f"needs human review: another clause naming the topic states "
                           f"{[_fmt(f.value) for f in rivals]}")
        if not _same(proposal.get("value"), found[0]):
            return False, f"evidence clause states {_fmt(found[0])}, not {proposal.get('value')}"
        others = sorted({_fmt(f.value) for f in outside if not _same(f.value, found[0])})
        tail = f"; other figures {others} sit in clauses that do not name the topic" if others else ""
        return True, f"value {_fmt(found[0])} ({want or 'number'}) stated in the clause naming the topic{tail}"

    def _check_list(self, proposal: dict, text: str) -> tuple[bool, str]:
        """A list fact needs a list marker and ≥2 short item names, each found after the marker."""
        items = proposal.get("items") or []
        if ":" not in text:
            return False, "no list marker (':') in the passage — not a list of items"
        if len(items) < 2:
            return False, f"a list needs at least 2 items, got {len(items)}"
        bad = [i for i in items if re.search(r"\d", normalise(i)) or len(i.split()) > _MAX_ITEM_WORDS]
        if bad:
            return False, f"items are not short names (digits or too long): {bad}"
        tail = _norm(text.split(":", 1)[1])
        absent = [i for i in items if _norm(i) not in tail]
        if absent:
            return False, f"items not found in the passage's list: {absent}"
        return True, f"{len(items)} items match the passage"

    # ---- interview workflow ------------------------------------------------
    def grade(self, fact: Fact, superseded: list[Fact], answer: str, matched_so_far: list[str],
              question_hi: str = "", earlier: dict | None = None,
              expected_eligible: bool | None = None) -> dict:
        """Grade one answer, using the interview's short-term memory.

        question_hi: the question as asked. Figures the question itself gave
            (e.g. a scenario's "₹2,40,000 income") are not the candidate's claim.
        earlier: the last reliable grade for this question (the graph's
            `last_judged`). A turn that adds no new figure — "हाँ, पक्का" after a
            confirmation request — keeps the earlier figure and its verdict.
        expected_eligible: for scenario questions, the reference conclusion.
            The candidate's पात्र / पात्र नहीं is graded as a second item.
        """
        earlier = earlier or {}
        typed, answer = answer, to_devanagari(answer)  # "dhai lakh rupaye" → "ढाई लाख रुपये"
        result = self._grade(fact, superseded, answer, matched_so_far, question_hi, earlier, expected_eligible)
        if answer != typed:
            result["read_as"] = answer  # shown in the trace and report: how a romanised answer was read
        return result

    def _grade(self, fact: Fact, superseded: list[Fact], answer: str, matched_so_far: list[str],
               question_hi: str, earlier: dict, expected_eligible: bool | None) -> dict:
        if fact.kind == "list":
            return self._grade_list(fact, answer, matched_so_far, earlier)
        figure = self._grade_number(fact, superseded, answer, question_hi, earlier.get("figure"))
        result = {k: v for k, v in figure.items() if k != "carried"}
        result["figure"] = figure
        if figure.get("carried"):
            result["reason"] = "no new figure this turn; earlier answer stands — " + figure["reason"]
        if expected_eligible is not None:
            result = self._grade_conclusion(fact, result, answer, question_hi, expected_eligible,
                                            earlier.get("conclusion"))
        result.setdefault("decided_by", RULES_LABEL)  # figures are always parsed by rules, never by the LLM
        return result

    def _grade_list(self, fact: Fact, answer: str, matched_so_far: list[str], earlier: dict) -> dict:
        mentioned = set(matched_so_far)
        said = _norm(answer)
        mentioned.update(i for i in fact.items if names(said, i))
        decided_by = RULES_LABEL  # string matching found everything: no LLM needed
        if len(mentioned) < len(fact.items):
            llm_found = self._llm_items(fact, answer) if self.ctx.llm.enabled else None
            mentioned.update(llm_found or [])
            decided_by = self.ctx.llm.label(llm_found is not None)
        missing = [i for i in fact.items if i not in mentioned]
        matched = [i for i in fact.items if i in mentioned]
        wrong = list(dict.fromkeys([*earlier.get("wrong_items", []), *self.extra_items(fact, answer)]))
        if not missing:
            verdict = "matched"
        elif matched:
            verdict = "partial"
        elif wrong:
            verdict = "wrong"  # named documents, but none the circular requires
        else:
            verdict = "missing"
        reason = f"{len(matched)}/{len(fact.items)} items named"
        if wrong:
            reason += f"; also named {', '.join(wrong)} — not in the circular"
        return {"verdict": verdict, "matched": matched, "missing": missing, "wrong_items": wrong, "reason": reason,
                "decided_by": decided_by}

    def extra_items(self, fact: Fact, answer: str) -> list[str]:
        """Documents the candidate named that the circular does not require.

        Offline, "named" means: found in a small vocabulary of document names
        (the glossary's known_items_hi plus every list item in the fact bank).
        A name directly followed by नहीं ("पैन कार्ड नहीं") is a rejection, not a claim.
        """
        spec = self._spec(fact.topic)
        vocab = [*spec.get("known_items_hi", []),
                 *(i for f in self.ctx.bank_for(self.name).all() if f.kind == "list" for i in f.items)]
        required = {_norm(i) for i in fact.items}
        said = _norm(answer)
        return [name for name in dict.fromkeys(vocab) if _norm(name) not in required and names(said, name)]

    def _grade_number(self, fact: Fact, superseded: list[Fact], answer: str, question_hi: str,
                      earlier_figure: dict | None = None) -> dict:
        want = self._spec(fact.topic).get("value_unit")
        figures = self._own_figures(answer, question_hi, want)
        if not figures:
            if earlier_figure and earlier_figure.get("stated"):
                return {**earlier_figure, "carried": True}  # e.g. "हाँ" after a confirmation request
            return {"verdict": "missing", "stated": [], "reason": "no figure given"}

        asserted = list(dict.fromkeys(f.value for f in figures if not f.retracted))
        retracted = list(dict.fromkeys(f.value for f in figures if f.retracted))
        old_known = self._knows_old_figure(fact, superseded, answer, figures, asserted)
        problems = []
        if any(f.kind == "range" for f in figures):
            problems.append("gives a range, not one figure")
        if len(asserted) > 1 and old_known is None:
            problems.append(f"gives several figures {[_fmt(v) for v in asserted]}")
        if not asserted:
            problems.append(f"only says which figure it is not ({', '.join(_fmt(v) for v in retracted)})")
        if any(_same(a, r) for a in asserted for r in retracted):
            problems.append("both states and rejects the same figure")
        if any(is_hedged(answer, f.start, scope="sentence") for f in figures if not f.retracted):
            problems.append("hedges the figure (e.g. शायद / लगभग)")
        if problems:
            return {"verdict": "ambiguous", "stated": asserted, "retracted": retracted,
                    "reason": "candidate did not commit to one figure: " + "; ".join(problems)}

        if old_known is not None:
            return {"verdict": "matched", "stated": asserted, "knew_superseded": [o.fact_id for o in old_known],
                    "reason": "matches the rule in force; also knew the superseded figure "
                              + ", ".join(f"{o.display_value()} ({o.circular_id})" for o in old_known)}
        value = asserted[0]
        if _same(value, fact.value):
            return {"verdict": "matched", "stated": asserted, "reason": "matches the rule in force"}
        old = next((f for f in superseded if _same(f.value, value)), None)
        if old:
            return {
                "verdict": "outdated",
                "stated": asserted,
                "superseded_fact_id": old.fact_id,
                "reason": f"matches a superseded version of this rule ({old.circular_id})",
            }
        return {"verdict": "wrong", "stated": asserted, "reason": "figure not found in any circular"}

    def _own_figures(self, answer: str, question_hi: str, want: str | None) -> list:
        """The figures in the answer that are the candidate's own claim.

        A figure the question gave (a scenario's "₹2,40,000 income") is usually
        just repeated back, so it is set aside: unless it is the only figure and
        its clause calls it the limit ("सीमा 2.4 लाख है"), in which case the
        candidate really is claiming it as the answer.
        """
        figures = [f for f in parse_numbers(answer, FIGURE_KINDS) if unit_fits(f, want)]
        echoed = values(question_hi) if question_hi else []
        own = [f for f in figures if not any(_same(f.value, e) for e in echoed)]
        if own:
            return own
        return [f for f in figures if _LIMIT_WORD.search(clause_at(answer, f.start))]

    @staticmethod
    def _knows_old_figure(fact: Fact, superseded: list[Fact], answer: str, figures: list,
                          asserted: list[float]) -> list[Fact] | None:
        """The superseded facts the candidate *also* named, if the answer is "now X, before Y".

        Exactly one asserted figure must be the current value; every other one
        must equal a superseded value and sit in a clause that marks it as past
        (पहले / पुराने / थी ...). Otherwise None ("2 लाख या ढाई लाख" stays ambiguous).
        """
        if len(asserted) < 2 or sum(_same(v, fact.value) for v in asserted) != 1:
            return None
        found = []
        for f in figures:
            if f.retracted or _same(f.value, fact.value):
                continue
            old = next((o for o in superseded if _same(o.value, f.value)), None)
            if old is None or not _PAST.search(clause_at(answer, f.start)):
                return None
            if old not in found:
                found.append(old)
        return found or None

    def _grade_conclusion(self, fact: Fact, result: dict, answer: str, question_hi: str,
                          expected: bool, earlier: bool | None) -> dict:
        """Add the scenario's eligibility conclusion to a figure grade.

        The figure verdict stays as it is (an outdated figure is still outdated).
        A missing conclusion is a missing item (→ follow-up); a wrong one is a
        wrong item (→ confirmation request). A correct figure with a missing or
        wrong conclusion is only partly correct.
        """
        stated = eligibility_conclusion(answer)
        if stated is None:
            stated = earlier  # said in an earlier turn of this question
        out = {**result, "conclusion": stated, "missing": [], "wrong_items": []}
        if stated is None:
            out["missing"] = [CONCLUSION_ITEM]
            note = "no eligibility conclusion given"
        elif stated != expected:
            out["wrong_items"] = [CONCLUSION_TEXT[stated]]
            note = (f"conclusion '{CONCLUSION_TEXT[stated]}' is wrong under the current circular "
                    f"(expected '{CONCLUSION_TEXT[expected]}')")
            own = result.get("stated") or []
            rule = self._spec(fact.topic).get("eligible_if")
            if len(own) == 1 and expected_conclusion(question_hi, own[0], rule) == stated:
                note += "; it is consistent with the candidate's own figure, so the reasoning is sound"
        else:
            note = f"conclusion '{CONCLUSION_TEXT[stated]}' is correct"
        if result["verdict"] == "matched" and (out["missing"] or out["wrong_items"]):
            out["verdict"] = "partial"
        out["reason"] = f"{result['reason']}; {note}"
        return out

    def _llm_items(self, fact: Fact, answer: str) -> list[str] | None:
        """Required items the LLM says the answer mentions; None if it gave no usable reply."""
        out = validated(self.ctx.llm.complete_json(
            prompts.GRADER_SYSTEM,
            f"Required items: {fact.items}\nCandidate answer: {answer}",
            prompts.GRADER_SCHEMA,
        ), prompts.GRADER_SCHEMA)
        if out is None:
            return None
        return [i for i in out["mentioned"] if i in fact.items]  # never trust an item outside the list
