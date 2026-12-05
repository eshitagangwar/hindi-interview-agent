"""Question curator agent: turns a job posting into a ranked, cited question set.

Drafting is beam-pruned template drafting: several drafting strategies are
proposed as branches, the Critic scores each on its rubric, and the best
passing branches are kept. When *no* branch passes, the Critic's reasons come
back and `revise` redrafts with a different strategy for each reason:

    "too generic"            → direct: a cue-bearing question (… कितनी है?)
    "reveals the figure"     → masked: the figure is replaced by a question word
    "reveals a required item"→ direct (asks कौन-कौन से …, names no item)

A reason that redrafting cannot fix (no citation, fact not current) is not
revised; the topic is discarded instead.
"""

from __future__ import annotations

import re
from collections import Counter

from .. import checklist
from ..llm.base import validated
from ..models import Fact, Question
from ..tools.numbers import normalise, parse_numbers
from ..tools.retrieval import search
from . import prompts
from .context import RunContext
from .critic import REVEALS_FIGURE, REVEALS_ITEM, TOO_GENERIC
from .verifier import expected_conclusion

REPAIRABLE = (TOO_GENERIC, REVEALS_FIGURE, REVEALS_ITEM)
_COUNT_UNITS = {"days", "years", "months"}  # कितने दिन / वर्ष; amounts take कितनी (राशि, सीमा)


class CuratorAgent:
    name = "curator"

    def __init__(self, ctx: RunContext) -> None:
        self.ctx = ctx

    # ---- planning ------------------------------------------------------------
    def duty_topic(self, duty_text: str) -> str | None:
        return self.match_duty(duty_text)[0]

    def match_duty(self, duty_text: str) -> tuple[str | None, str]:
        """(topic, how): which glossary topic a duty needs, and how that was decided.

        1. keywords: an English or Hindi glossary term appears in the duty (offline, exact);
        2. llm: no keyword matched, so the LLM picks one of the EXISTING topics or "none"
           (it cannot invent a topic; a wrong pick still has to pass retrieval and the Critic).
        Answers are cached per run, so a duty is never sent twice."""
        lowered = duty_text.lower()
        hits = [(len(term), spec["topic"]) for spec in self.ctx.glossary.topics
                for term in spec["en"] + spec.get("hi", []) if term.lower() in lowered]
        if hits:  # the most specific (longest) term wins: "जॉब कार्ड जारी" over "दिन के भीतर"
            return max(hits, key=lambda h: h[0])[1], "keywords"
        cache = self.ctx.extras.setdefault("duty_topics", {})
        if duty_text not in cache:
            cache[duty_text] = self._llm_topic(duty_text)
        return cache[duty_text]

    def _llm_topic(self, duty_text: str) -> tuple[str | None, str]:
        topics = self.ctx.glossary.topics
        if not self.ctx.llm.enabled or not duty_text.strip():
            return None, "no keyword match"
        names = [t["topic"] for t in topics]
        listing = "\n".join(f"- {t['topic']}: {t['label_en']} ({t.get('unit', '')})" for t in topics)
        schema = prompts.duty_topic_schema(names)
        out = validated(self.ctx.llm.complete_json(prompts.DUTY_TOPIC_SYSTEM,
                                                   f"Topics:\n{listing}\n\nJob duty: {duty_text}", schema),
                        schema)  # checked here too, as every agent does (the provider may skip the base class)
        if not out or out["topic"] not in names:
            self.ctx.bus.send(self.name, "controller", "map", f"duty not mapped: {duty_text}",
                              duty=duty_text, topic=None, decided_by="llm")
            return None, "llm: none"
        self.ctx.bus.send(self.name, "controller", "map", f"duty → {out['topic']} (LLM): {duty_text} — "
                          f"{out['reason']}", duty=duty_text, topic=out["topic"], decided_by="llm")
        return out["topic"], "llm"

    def plan_agenda(self, posting: dict, all_postings: list[dict]) -> list[dict]:
        """Rank this posting's duties by how often their topic recurs across postings."""
        freq = Counter(
            self.duty_topic(d["text_en"]) for p in all_postings for d in p["duties"]
        )
        agenda, seen = [], set()
        for order, duty in enumerate(posting["duties"]):
            topic = self.duty_topic(duty["text_en"])
            key = topic or f"unmapped:{order}"
            if key in seen:
                continue
            seen.add(key)
            agenda.append({"duty": duty["text_en"], "topic": topic,
                           "matched_by": self.match_duty(duty["text_en"])[1],
                           "frequency": freq.get(topic, 1) if topic else 1, "order": order})
        agenda.sort(key=lambda a: (-a["frequency"], a["order"]))
        return agenda

    # ---- retrieval -------------------------------------------------------------
    def query_terms(self, item: dict, attempt: int) -> tuple[list[str], str]:
        """Attempt 0: the posting's own words. 1: Hindi glossary terms. 2: Hindi label."""
        words = [w for w in re.findall(r"[a-zA-Z']+", item["duty"].lower()) if len(w) > 3]
        if attempt == 0:
            return words, "posting wording"
        if item["topic"] is None:
            stems = [w.rstrip("s") for w in words]
            return stems, "stemmed wording (no glossary entry for this duty)"
        spec = self.ctx.glossary.spec(item["topic"])
        if attempt == 1:
            return spec["hi"], "glossary Hindi terms"
        return [spec["label_hi"], *spec["label_hi"].split()], "Hindi label, split"

    def retrieve(self, scheme: str, item: dict, attempt: int,
                 jurisdiction: str | None = None) -> tuple[Fact | None, list[str], str]:
        terms, how = self.query_terms(item, attempt)
        hits = search(self.ctx.bank_for(self.name), scheme, terms, jurisdiction=jurisdiction)
        # Keep the best hit on the agenda topic (retrieval may surface neighbours). A duty
        # with no glossary topic gets no fact: a keyword hit cannot show the fact answers
        # that duty, and it would duplicate the question of the duty that owns the topic.
        if item["topic"] is None:
            return None, terms, how
        for fact, _score in hits:
            if fact.topic == item["topic"]:
                return fact, terms, how
        return None, terms, how

    # ---- drafting (beam of branches) ---------------------------------------------
    def draft(self, fact: Fact, scheme: str, feedback: str = "") -> list[Question]:
        """Draft several question branches, then store each scenario's reference conclusion."""
        return self._with_conclusions(fact, self._drafts(fact, scheme, feedback))

    def _with_conclusions(self, fact: Fact, drafts: list[Question]) -> list[Question]:
        rule = self.ctx.glossary.spec(fact.topic).get("eligible_if")
        for q in drafts:
            q.drafted_by = q.drafted_by or self.ctx.llm.label(False)  # template drafts: offline / fallback
            q.expected_eligible = expected_conclusion(q.text_hi, fact.value, rule) if fact.kind == "number" else None
        return drafts

    # ---- revision (acts on the critic's reasons) ----------------------------------
    @staticmethod
    def can_revise(failed: list[dict]) -> bool:
        """True if at least one pruned draft failed only for reasons a redraft can fix."""
        return any(f["reasons"] and all(r in REPAIRABLE for r in f["reasons"]) for f in failed)

    def revise(self, fact: Fact, scheme: str, failed: list[dict]) -> list[tuple[Question, str]]:
        """Redraft pruned drafts using the critic's reasons.

        failed: [{"question": Question, "reasons": [str, ...]}] from the last review.
        Returns (new draft, what changed) pairs, for the trace.
        """
        if self.ctx.llm.enabled:
            feedback = " | ".join(f"{f['question'].strategy}: {'; '.join(f['reasons'])}" for f in failed)
            drafts = self._llm_drafts(fact, scheme, feedback)
            if drafts:
                return [(q, "LLM redraft with the critic's feedback") for q in self._with_conclusions(fact, drafts)]
        out: list[tuple[Question, str]] = []
        for f in failed:
            old, reasons = f["question"], f["reasons"]
            if not reasons or not all(r in REPAIRABLE for r in reasons):
                continue  # e.g. no citation: rewording cannot fix that
            # The masked question word (कितनी) also fixes "too generic", so try masking first.
            new = self._masked(old, fact) if REVEALS_FIGURE in reasons else None
            if new is None:  # too generic, reveals an item, or masking did not work
                new = self.direct_question(fact, scheme)
                change = f"{'; '.join(reasons)} → asked directly with a question word"
            else:
                change = f"{'; '.join(reasons)} → figure replaced by a question word"
            new.strategy, new.qid = f"{old.strategy}→{new.strategy}", f"{old.qid}-r"
            if all(new.text_hi != q.text_hi for q, _ in out):  # two pruned drafts can converge
                out.append((new, change))
        return [(q, c) for q, c in zip(self._with_conclusions(fact, [q for q, _ in out]), [c for _, c in out])]

    def _cue(self, fact: Fact) -> str:
        spec = self.ctx.glossary.spec(fact.topic)
        return "कितने" if spec.get("value_unit") in _COUNT_UNITS else "कितनी"

    def direct_question(self, fact: Fact, scheme: str) -> Question:
        """A plain question that asks for exactly the cited fact, built from the glossary label."""
        spec = self.ctx.glossary.spec(fact.topic)
        s_hi, s_en = self.ctx.glossary.scheme_name(scheme, "hi"), self.ctx.glossary.scheme_name(scheme, "en")
        if fact.kind == "list":
            hi = f"{s_hi} में कौन-कौन से {spec['label_hi']} चाहिए?"
            en = f"Which {spec['label_en']} are needed under the {s_en}?"
        else:
            hi = f"{s_hi} में {spec['label_hi']} कितनी है?"
            en = f"In the {s_en}, what is the {spec['label_en']}?"
        return Question(qid=f"Q-{fact.topic}-direct", kind="factual", topic=fact.topic, text_hi=hi, text_en=en,
                        answer_type=fact.kind, fact_id=fact.fact_id, strategy="direct")

    def _masked(self, old: Question, fact: Fact) -> Question | None:
        """Replace the revealed figure with a question word: "₹1,20,000 की राशि" → "कितनी राशि"."""
        def mask(text: str, word: str) -> str:
            t = normalise(text)
            for f in sorted(parse_numbers(t), key=lambda f: f.start, reverse=True):
                if f.value == fact.value:
                    rest = re.sub(r"^\s+(की|का|के)(?=\s)", "", t[f.end:])  # "₹1,20,000 की राशि" → "कितनी राशि"
                    t = t[:f.start] + word + rest
            return re.sub(r"^क्या\s+", "", t)  # a yes/no "क्या …?" becomes an open question

        hi = mask(old.text_hi, self._cue(fact))
        if hi == normalise(old.text_hi):
            return None
        en = mask(old.text_en, "how much" if self._cue(fact) == "कितनी" else "how many")
        return Question(qid=f"Q-{fact.topic}-masked", kind="factual", topic=fact.topic, text_hi=hi, text_en=en,
                        answer_type=fact.kind, fact_id=fact.fact_id, strategy="masked")

    def _drafts(self, fact: Fact, scheme: str, feedback: str) -> list[Question]:
        if self.ctx.llm.enabled:
            drafts = self._llm_drafts(fact, scheme, feedback)
            if drafts:
                return drafts
        spec = self.ctx.glossary.spec(fact.topic)
        fill = {
            "scheme_hi": self.ctx.glossary.scheme_name(scheme, "hi"),
            "scheme_en": self.ctx.glossary.scheme_name(scheme, "en"),
            "label_hi": spec["label_hi"],
            "label_en": spec["label_en"],
            # The cited value itself, for drafts that state it (the critic rejects those).
            "figure": ("₹" if spec.get("value_unit") == "INR" else "") + fact.display_value(),
        }
        topic_templates = self.ctx.templates["topics"].get(fact.topic, {})
        strategies = {"open": self.ctx.templates["open"], **topic_templates}
        return [
            Question(
                qid=f"Q-{fact.topic}-{name}",
                kind="factual",
                topic=fact.topic,
                text_hi=tpl["hi"].format(**fill),
                text_en=tpl["en"].format(**fill),
                answer_type=fact.kind,
                fact_id=fact.fact_id,
                strategy=name,
            )
            for name, tpl in strategies.items()
        ]

    def _llm_drafts(self, fact: Fact, scheme: str, feedback: str) -> list[Question]:
        """Drafts from the LLM, or [] (→ templates) if the reply is missing, malformed or empty."""
        out = validated(self.ctx.llm.complete_json(
            prompts.CURATOR_SYSTEM.format(n=self.ctx.settings.beam_width + 1),
            f"Scheme: {self.ctx.glossary.scheme_name(scheme, 'en')}\n"
            f"Fact ({fact.circular_id}, p.{fact.page}): {fact.quote_hi}\n"
            f"Critic feedback on the last drafts: {feedback or 'none'}",
            prompts.CURATOR_SCHEMA,
        ), prompts.CURATOR_SCHEMA)
        drafts = out["drafts"] if out else []
        return [
            Question(qid=f"Q-{fact.topic}-llm{i}", kind="factual", topic=fact.topic,
                     text_hi=d["text_hi"].strip(), text_en=d["text_en"].strip(), answer_type=fact.kind,
                     fact_id=fact.fact_id, strategy=d["strategy"].strip() or f"llm{i}",
                     drafted_by=self.ctx.llm.label(True))
            for i, d in enumerate(drafts)
            if d["text_hi"].strip()
        ]

    def behavioral(self, posting: dict) -> list[Question]:
        """Behavioural questions as written in the posting; each checklist point that names a rule is pinned
        to the current fact's figure now, so the interview checks against the same version as everything else."""
        bank = self.ctx.bank_for(self.name)
        return [
            Question(qid=b["qid"], kind="behavioral", topic=b["qid"], text_hi=b["text_hi"],
                     text_en=b["text_en"], answer_type="free", strategy="behavioral",
                     checklist=checklist.pin(b.get("checklist", []), bank, posting.get("scheme", ""),
                                             posting.get("jurisdiction")))
            for b in posting.get("behavioral", [])
        ]
