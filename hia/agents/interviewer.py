"""Interview agent: asks, listens, follows up, and writes the English report.

Follow-ups use the interview's short-term memory (the last grade): they point
at what is still missing — "one more document, about identity, is required" —
without ever naming the missing fact itself.
"""

from __future__ import annotations

from ..llm.base import FALLBACK_LABEL, validated
from ..models import Question
from ..tools.numbers import normalise
from . import prompts
from .clarifier import Clarifier
from .context import RunContext
from .verifier import CONCLUSION_ITEM

FOLLOWUP = {  # fallbacks when memory has nothing more specific to point at
    "number": ("क्या आप इसकी सटीक संख्या या राशि बता सकते हैं?",
               "Can you give the exact number or amount?"),
    "list": ("क्या इसके अलावा कुछ और भी आवश्यक है?",
             "Is anything else required as well?"),
}
BEHAVIOURAL_FOLLOWUP = ("कृपया एक ठोस उदाहरण देकर बताइए कि आप क्या-क्या कदम उठाएँगे।",
                        "Please give a concrete example of the steps you would take.")
CONCLUSION_FOLLOWUP = ("इस परिवार के बारे में आपका निष्कर्ष क्या है — क्या यह परिवार पात्र है या नहीं?",
                       "What is your conclusion about this family — is it eligible or not?")
CONFIRM = ("क्या आप अपने इस उत्तर की पुष्टि करते हैं? आप चाहें तो इसे बदल सकते हैं।",
           "Do you confirm this answer? You may change it if you wish.")
REPEAT = ("माफ़ कीजिए, उत्तर साफ़ सुनाई नहीं दिया। कृपया दोहराएँ या टाइप करें।",
          "Sorry, the answer was not clear. Please repeat or type it.")

# How to ask for one exact figure, by the unit the topic is measured in.
_UNIT_ASK = {
    "INR": ("रुपये में एक निश्चित राशि", "one exact amount in rupees"),
    "days": ("दिनों की एक निश्चित संख्या", "one exact number of days"),
    "years": ("वर्षों में एक निश्चित संख्या", "one exact number of years"),
}


def _indian(v: float) -> str:
    """2,40,000-style grouping, as the candidate would write it."""
    n = f"{int(round(v))}"
    if len(n) <= 3:
        return n
    head, tail = n[:-3], n[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    return ",".join([head, *groups, tail]) if head else ",".join([*groups, tail])



# Offline mode cannot translate; the report shows this note once instead of on every answer.
NO_TRANSLATION_OFFLINE = "(English translation needs an LLM — set LLM_PROVIDER in .env)"

class InterviewerAgent:
    name = "interviewer"

    def __init__(self, ctx: RunContext) -> None:
        self.ctx = ctx

    def prompt(self, q: Question, mode: str, memory: dict | None = None) -> tuple[str, str]:
        """Hindi + English text for the next turn. Follow-ups never name the missing fact.

        memory: {"grade": last grade, "matched": items credited so far}.
        """
        memory = memory or {}
        if mode == "question":
            return q.text_hi, q.text_en
        if mode == "followup":
            return self.followup(q, memory.get("grade") or {}, memory.get("matched") or [])
        if mode == "confirm":
            return self.confirm(q, memory.get("grade") or {})
        if mode == "probe":  # chosen by the Prober's search (agents/prober.py)
            probe = memory.get("probe") or {}
            return probe.get("text_hi", ""), probe.get("text_en", "")
        return REPEAT

    # ---- follow-ups that use memory ----------------------------------------
    def followup(self, q: Question, grade: dict, matched: list[str]) -> tuple[str, str]:
        if q.kind == "behavioral":
            return BEHAVIOURAL_FOLLOWUP
        missing = grade.get("missing") or []
        if q.answer_type == "number":
            if grade.get("stated") and missing[:1] == [CONCLUSION_ITEM]:
                return CONCLUSION_FOLLOWUP  # figure given, conclusion still owed
            return self._ask_for_figure(q)
        if q.answer_type == "list" and missing:
            return self._hint_for_item(missing[0], len(matched))
        return FOLLOWUP.get(q.answer_type, FOLLOWUP["list"])

    def _ask_for_figure(self, q: Question) -> tuple[str, str]:
        spec = self._spec(q.topic)
        unit_hi, unit_en = _UNIT_ASK.get(spec.get("value_unit"), ("एक निश्चित संख्या", "one exact number"))
        label_hi, label_en = spec.get("label_hi", "इस"), spec.get("label_en", "this")
        return (f"आपने अभी कोई संख्या नहीं बताई। क्या आप {label_hi} के लिए {unit_hi} बता सकते हैं?",
                f"You have not given a figure yet. Can you give {unit_en} for the {label_en}?")

    def _hint_for_item(self, item: str, named: int) -> tuple[str, str]:
        hints = next((t.get("item_hints", {}) for t in self.ctx.glossary.topics if item in t.get("item_hints", {})), {})
        hint = hints.get(item)
        if not hint or normalise(item) in normalise(hint["hi"]):  # a hint must never reveal the item
            hint = {"hi": "एक और दस्तावेज", "en": "one more document"}
        if named:
            return (f"आपने {named} दस्तावेज बताए। {hint['hi']} भी आवश्यक है — क्या आप उसका नाम बता सकते हैं?",
                    f"You named {named} document(s). {hint['en'].capitalize()} is also required — can you name it?")
        return (f"आवश्यक दस्तावेजों में {hint['hi']} भी है — क्या आप उसका नाम बता सकते हैं?",
                f"The required documents include {hint['en']} — can you name it?")

    def _spec(self, topic: str) -> dict:
        return next((t for t in self.ctx.glossary.topics if t["topic"] == topic), {})

    def confirm(self, q: Question, grade: dict) -> tuple[str, str]:
        """Read back the candidate's own claim (never the reference answer) and ask them to confirm."""
        unit = self._spec(q.topic).get("value_unit")
        suffix = {"days": " दिन", "years": " वर्ष", "months": " महीने"}.get(unit, "")
        said = [f"₹{_indian(v)}" if unit == "INR" else f"{_indian(v)}{suffix}" for v in grade.get("stated") or []]
        said += grade.get("wrong_items") or []
        if not said:
            return CONFIRM
        claim = "; ".join(said)
        return (f"आपने कहा: {claim}। {CONFIRM[0]}", f"You said: {claim}. {CONFIRM[1]}")

    # ---- clarification turns ------------------------------------------------
    def clarify(self, q: Question, mode: str, message: str, asked_hi: str, asked_en: str) -> dict | None:
        """The candidate's message, if it asks for clarification instead of answering:
        {'reply_hi', 'reply_en', 'decided_by', 'request'}; else None (grade it as an answer).

        The LLM never sees the reference answer, and any reply that states one of the
        cited fact's figures or items is withheld (see agents/clarifier.py)."""
        fact = self.ctx.bank.get(q.fact_id) if q.fact_id else None
        numbers = [fact.value] if fact is not None and fact.value is not None else []
        phrases = list(fact.items) if fact is not None else []
        context = (f"job interview for a government field officer post (scheme: "
                   f"{self.ctx.glossary.scheme_name(fact.scheme, 'en') if fact else 'a welfare scheme'})")
        return Clarifier(self.ctx.llm, context, self.name).respond(
            message, asked_hi, asked_en, self.simpler(q, mode, asked_hi, asked_en), numbers, phrases)

    def simpler(self, q: Question, mode: str, asked_hi: str, asked_en: str) -> tuple[str, str]:
        """A rule-based, simpler wording of what was just asked. Names the topic and the
        kind of answer wanted; never the answer itself."""
        if mode == "confirm":
            return ("कोई बात नहीं। मैं बस यह पूछ रहा हूँ: क्या आपका उत्तर यही है, या आप उसे बदलना चाहते हैं?",
                    "No problem. I am only asking: is that your answer, or would you like to change it?")
        if mode != "question":  # a follow-up or repeat request: say it again, plainly
            return f"कोई बात नहीं। मेरा सवाल था: {asked_hi}", f"No problem. My question was: {asked_en}"
        if q.kind == "behavioral":
            return (f"कोई बात नहीं। मान लीजिए यह स्थिति सच में आपके सामने है: {q.text_hi} "
                    "एक-एक करके बताइए कि आप क्या करेंगे।",
                    f"No problem. Imagine this situation is really in front of you: {q.text_en} "
                    "Tell me step by step what you would do.")
        spec = self._spec(q.topic)
        fact = self.ctx.bank.get(q.fact_id) if q.fact_id else None
        scheme_hi = self.ctx.glossary.scheme_name(fact.scheme, "hi") if fact else "इस योजना"
        scheme_en = self.ctx.glossary.scheme_name(fact.scheme, "en") if fact else "this scheme"
        label_hi, label_en = spec.get("label_hi", ""), spec.get("label_en", "")
        if q.expected_eligible is not None or not label_hi:  # a scenario: its details matter, keep them
            return (f"कोई बात नहीं, सवाल फिर से ध्यान से सुनिए: {q.text_hi}",
                    f"No problem, please listen to the question again: {q.text_en}")
        lead_hi, lead_en = "कोई बात नहीं, मैं सवाल आसान शब्दों में पूछता हूँ:", "No problem, let me ask it more simply:"
        if q.answer_type == "number":
            unit_hi, unit_en = _UNIT_ASK.get(spec.get("value_unit"), ("एक संख्या", "a number"))
            return (f"{lead_hi} {scheme_hi} में {label_hi} कितनी है? बस {unit_hi} बताइए।",
                    f"{lead_en} In the {scheme_en}, what is the {label_en}? Just give {unit_en}.")
        if q.answer_type == "list":
            return (f"{lead_hi} {scheme_hi} में {label_hi} कौन-कौन से हैं? बस उनके नाम बताइए।",
                    f"{lead_en} In the {scheme_en}, which {label_en} are needed? Just name them.")
        return (f"कोई बात नहीं, सवाल फिर से ध्यान से सुनिए: {q.text_hi}",
                f"No problem, please listen to the question again: {q.text_en}")

    def translate(self, text_hi: str) -> str:
        if self.ctx.llm.name == "offline":
            return NO_TRANSLATION_OFFLINE
        if not self.ctx.llm.enabled:  # the provider was switched off earlier in the run
            return f"(no translation — {FALLBACK_LABEL})"
        out = validated(self.ctx.llm.complete_json(prompts.TRANSLATOR_SYSTEM, text_hi, prompts.TRANSLATOR_SCHEMA),
                        prompts.TRANSLATOR_SCHEMA)
        if out is None or not out["english"].strip():
            return f"(no translation — {FALLBACK_LABEL})"
        return out["english"].strip()
