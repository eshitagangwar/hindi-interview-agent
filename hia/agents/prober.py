"""Prober: one deeper follow-up for a behavioural answer, chosen by a small Tree-of-Thoughts search.

A real interviewer does not just record "I'll talk to the panchayat"; they ask "and if there is still
no work a week later?". The Prober picks that question by searching, in two levels:

    level 1  WHAT to probe   one option per checklist point the candidate has not mentioned, plus
                             "dig into" a vague step they did promise (a phrase that must really be in
                             their answer). Options are scored by rules; the best `probe_beam` are kept.
    level 2  HOW to word it  `probe_breadth` wordings for the best option (LLM, or templates offline).
                             Each wording must pass hard checks, all rules:
                               * gives no answer away (no key phrase or figure of an unmentioned point);
                               * does not repeat the original question;
                               * is open, not yes/no;
                               * is short, spoken Hindi.
                             Survivors are ranked (LLM 1-5, or rules offline) and the best is asked.
    backtrack                if every wording of an option fails the checks, go back to level 1 and
                             try the next option.
    safety net               if every option fails, ask the fixed follow-up. The candidate always gets
                             a sensible question.

Every option, score, rejected wording (with its reason) and backtrack is posted on the bus, so the
live feed and the trace show the tree. At most 4 LLM calls per follow-up: the vague phrase, up to two
sets of wordings, and the ranking. The result is never a score: the answer to the probe only updates
the behavioural checklist, and points first mentioned after it are marked as prompted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..checklist import _norm
from ..llm.base import validated
from ..models import Question
from ..tools.numbers import normalise, parse_numbers
from ..tools.romanised import to_devanagari
from . import prompts
from .context import RunContext

FALLBACK = ("आप और कौन-कौन से कदम उठाएँगे? थोड़ा विस्तार से बताइए।",
            "What other steps would you take? Please explain in a little more detail.")

# Offline wordings. A checklist point may carry its own author-written "probe" (checked like any other).
RULE_TEMPLATES = [
    ("ऐसी स्थिति में नियम उस व्यक्ति को क्या अधिकार देते हैं?",
     "In this situation, what do the rules entitle that person to?"),
    ("इस बारे में योजना के नियम क्या कहते हैं, और आप उन्हें कैसे लागू करेंगे?",
     "What do the scheme's rules say about this, and how would you apply them?"),
]
STEP_TEMPLATES = [
    ("अगर उसके बाद भी बात न बने, तो आप आगे क्या करेंगे?", "If that still does not resolve it, what would you do next?"),
    ("आप यह कैसे पक्का करेंगे कि मामला सही तरीके से दर्ज हो और आगे बढ़े?",
     "How would you make sure the case is properly recorded and moves forward?"),
    ("इसमें आप और किस-किस की मदद लेंगे?", "Whose help would you take for this?"),
]
DIG_TEMPLATE = ("आपने कहा “{phrase}” — इसमें आप ठीक-ठीक क्या करेंगे, और किससे बात करेंगे?",
                "You said “{phrase}” — what exactly would you do there, and whom would you speak to?")
# A vague step worth digging into, if the LLM is not available.
# Most vague first: "I'll talk to…" says less than "I'll check…".
_VAGUE = [re.compile(p, re.IGNORECASE) for p in (
    r"बात\s+कर|talk", r"कार्रवाई|take\s+action", r"कोशिश\s+कर|try", r"मदद\s+कर|help", r"पता\s+कर|find\s+out",
    r"देख(?:ूँ|ूं|)ग|look\s+into")]
_WH = ("कौन", "कैसे", "कहाँ", "कहां", "कब", "क्यों", "किस", "कितन", "क्या कर", "क्या कदम", "क्या अधिकार", "क्या कह")
_YES_NO_EN = re.compile(r"^\s*(would|do|does|did|is|are|will|can|could|should|have|has)\b", re.IGNORECASE)
_DEVANAGARI = re.compile(r"[ऀ-ॿ]")


@dataclass
class Option:
    kind: str                     # "point" | "dig"
    label: str                    # what is probed, for the trace and the report
    score: float
    point: dict = field(default_factory=dict)
    phrase: str = ""


def _words(s: str) -> set[str]:
    return set(re.findall(r"[\wऀ-ॿ]+", _norm(s)))


class ProberAgent:
    name = "prober"

    def __init__(self, ctx: RunContext) -> None:
        self.ctx = ctx

    def fixed(self, task: str = "") -> dict:
        """The default follow-up: one open question, no search (probe_strategy "fixed")."""
        self.ctx.bus.send(self.name, "interviewer", "probe_choice", f"ask the fixed follow-up “{FALLBACK[0]}”",
                          task=task, option="", decided_by="fixed")
        return {"text_hi": FALLBACK[0], "text_en": FALLBACK[1], "target": "", "decided_by": "fixed",
                "strategy": "fixed", "options": [], "rejected": [], "backtracks": 0}

    # ---- the search ----------------------------------------------------------------------------
    def search(self, q: Question, answers: list[str], results: list[dict], task: str = "") -> dict:
        """Returns {"text_hi", "text_en", "target", "decided_by", "options", "rejected", "backtracks"}."""
        s, bus = self.ctx.settings, self.ctx.bus
        said = " ".join(a for a in answers if a)
        uncovered = [p for p, r in zip(q.checklist, results) if not r["covered"]]
        options = self.options(q, said, uncovered)
        for o in options:
            bus.send(self.name, "interviewer", "probe_option", f"{q.qid}: option “{o.label}” · score {o.score:.1f}",
                     task=task, option=o.label, score=o.score, level=1)
        beam = options[:max(1, s.probe_beam)]
        rejected, backtracks = [], 0
        for i, opt in enumerate(beam):
            wordings, by = self.wordings(q, said, opt)
            survivors = []
            for w in wordings:
                why = self.problems(w, q, uncovered)
                if why:
                    rejected.append({"option": opt.label, "text_hi": w[0], "reasons": why})
                    bus.send(self.name, "interviewer", "probe_prune", f"{q.qid}: ✗ “{w[0]}” — {'; '.join(why)}",
                             task=task, option=opt.label, reasons=why, level=2)
                else:
                    survivors.append(w)
            if survivors:
                best, rank_by = self.rank(q, said, survivors, opt)
                decided = by if rank_by in ("", by) else f"{by}, ranked by {rank_by}"
                bus.send(self.name, "interviewer", "probe_choice", f"{q.qid}: ask “{best[0]}” (probes “{opt.label}”)"
                         + self.ctx.llm.tag(by), task=task, option=opt.label, decided_by=decided)
                return {"text_hi": best[0], "text_en": best[1], "target": opt.label, "decided_by": decided,
                        "strategy": "tree",
                        "options": [(o.label, o.score) for o in options], "rejected": rejected,
                        "backtracks": backtracks}
            if i + 1 < len(beam):
                backtracks += 1
                bus.send(self.name, "interviewer", "probe_backtrack",
                         f"{q.qid}: every wording of “{opt.label}” failed the checks; back to “{beam[i + 1].label}”",
                         task=task, option=opt.label)
        bus.send(self.name, "interviewer", "probe_choice", f"{q.qid}: no wording passed; fixed follow-up",
                 task=task, option="", decided_by="fixed")
        return {"text_hi": FALLBACK[0], "text_en": FALLBACK[1], "target": "", "decided_by": "fixed (no wording passed)",
                "strategy": "tree",
                "options": [(o.label, o.score) for o in options], "rejected": rejected, "backtracks": backtracks}

    # ---- level 1: what to probe ----------------------------------------------------------------
    def options(self, q: Question, said: str, uncovered: list[dict]) -> list[Option]:
        n = len(q.checklist) or 1
        out = []
        for p in uncovered:
            order = (n - q.checklist.index(p)) / n * 0.5        # earlier points first, as the author listed them
            rule = 1.0 if p.get("value") is not None else 0.0   # a point backed by a rule ranks higher
            out.append(Option("point", p["point"], round(1.0 + rule + order, 2), point=p))
        covered = [p for p in q.checklist if p not in uncovered]
        phrase = self.vague_phrase(said, covered)
        if phrase:
            out.append(Option("dig", f"dig into “{phrase}”", 1.6, phrase=phrase))
        return sorted(out, key=lambda o: -o.score)

    def vague_phrase(self, said: str, covered: list[dict] | None = None) -> str:
        """A vague step the candidate promised, copied from their answer (never invented), that does not
        already count as a checklist point."""
        if not said.strip():
            return ""

        def counts(text: str) -> bool:
            return any(_norm(k) in _norm(text) for p in covered or [] for k in p.get("keywords", []) if k)

        if self.ctx.llm.enabled:
            out = validated(self.ctx.llm.complete_json(prompts.PROBE_FOCUS_SYSTEM, said, prompts.PROBE_FOCUS_SCHEMA),
                            prompts.PROBE_FOCUS_SCHEMA)
            phrase = (out or {}).get("phrase", "").strip(" .।\"“”")
            if phrase and len(phrase.split()) >= 2 and _norm(phrase) in _norm(said) and not counts(phrase):
                return phrase
            if out is not None:
                return ""   # the model saw no vague step (or invented one): no dig-in option
        clauses = [c.strip() for c in re.split(r"[,।.;]| और | and ", said) if 2 <= len(c.split()) <= 10]
        for pattern in _VAGUE:
            hit = next((c for c in clauses if pattern.search(c) and not counts(c)), None)
            if hit:
                return hit
        return ""

    # ---- level 2: how to word it -----------------------------------------------------------------
    def wordings(self, q: Question, said: str, opt: Option) -> tuple[list[tuple[str, str]], str]:
        n = max(1, self.ctx.settings.probe_breadth)
        if self.ctx.llm.enabled:
            target = (f"the candidate should explain this step more fully: “{opt.phrase}”" if opt.kind == "dig"
                      else f"whether the candidate knows: {opt.point.get('point', '')}")
            system = prompts.PROBE_WORDINGS_SYSTEM.format(n=n, banned=", ".join(self.banned(opt)) or "(none)")
            user = (f"Original question: {q.text_hi} ({q.text_en})\nCandidate's answer: {said}\n"
                    f"Point to find out: {target}")
            out = validated(self.ctx.llm.complete_json(system, user, prompts.PROBE_WORDINGS_SCHEMA),
                            prompts.PROBE_WORDINGS_SCHEMA)
            got = [(w["text_hi"].strip(), w["text_en"].strip()) for w in (out or {}).get("wordings", [])][:n]
            if got:
                return got, self.ctx.llm.label(True)
        if opt.kind == "dig":
            return [(DIG_TEMPLATE[0].format(phrase=opt.phrase), DIG_TEMPLATE[1].format(phrase=opt.phrase))], \
                self.ctx.llm.label(False)
        own = [(opt.point["probe"], opt.point.get("probe_en", ""))] if opt.point.get("probe") else []
        pool = RULE_TEMPLATES if opt.point.get("value") is not None else STEP_TEMPLATES
        return (own + pool)[:n], self.ctx.llm.label(False)

    @staticmethod
    def banned(opt: Option) -> list[str]:
        p = opt.point
        out = list(p.get("keywords", []))
        if p.get("value") is not None:
            out.append(f"{p['value']:,.0f}")
        return out

    def problems(self, w: tuple[str, str], q: Question, uncovered: list[dict]) -> list[str]:
        """Hard checks, all rules. [] means the wording may be asked."""
        hi, en = w
        why = []
        text, asked = _norm(f"{hi} {en}"), _norm(f"{q.text_hi} {q.text_en}")
        for p in uncovered:
            leak = next((k for k in p.get("keywords", []) if k and _norm(k) in text and _norm(k) not in asked), None)
            if leak:
                why.append(f"gives the answer away (“{leak}”)")
                break
            value = p.get("value")
            if value is not None and any(abs(f.value - value) < 0.5
                                         for f in parse_numbers(normalise(to_devanagari(f"{hi} {en}")))):
                why.append(f"gives the answer away (the figure {value:,.0f})")
                break
        qw, ww = _words(q.text_hi), _words(hi)
        if ww and len(qw & ww) / len(ww | qw) > 0.6:
            why.append("repeats the original question")
        head = hi.strip().lstrip("“\"(")
        if (head.startswith("क्या ") and not any(x in hi for x in _WH)) or _YES_NO_EN.match(en or ""):
            why.append("yes/no question")
        n = len(hi.split())
        if not _DEVANAGARI.search(hi):
            why.append("not in Hindi")
        elif n > 30 or n < 4:
            why.append(f"{'too long' if n > 30 else 'too short'} ({n} words)")
        return why

    def rank(self, q: Question, said: str, survivors: list[tuple[str, str]], opt: Option) -> tuple[tuple[str, str], str]:
        if len(survivors) == 1:
            return survivors[0], ""
        if self.ctx.llm.enabled:
            listed = "\n".join(f"{i + 1}. {hi} ({en})" for i, (hi, en) in enumerate(survivors))
            out = validated(self.ctx.llm.complete_json(
                prompts.PROBE_RANK_SYSTEM, f"Question: {q.text_hi}\nAnswer: {said}\nFollow-ups:\n{listed}",
                prompts.PROBE_RANK_SCHEMA), prompts.PROBE_RANK_SCHEMA)
            scores = (out or {}).get("scores", [])
            if len(scores) == len(survivors):
                return survivors[max(range(len(scores)), key=lambda i: (scores[i], -i))], self.ctx.llm.label(True)
        # Offline: an author-written probe first, then the wording that reuses most of the candidate's words.
        own = opt.point.get("probe")
        if own and any(hi == own for hi, _ in survivors):
            return next(w for w in survivors if w[0] == own), self.ctx.llm.label(False)
        sw = _words(said)
        return max(survivors, key=lambda w: len(_words(w[0]) & sw)), self.ctx.llm.label(False)
