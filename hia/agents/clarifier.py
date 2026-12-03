"""Clarification turns: when the candidate asks instead of answering.

"समझ नहीं आया", "फिर से पूछिए", "ग्राम सभा का मतलब क्या है?" are not answers,
so they must not be graded. The Clarifier spots them, replies (rephrase the
question in simpler words, or briefly answer a basic question such as the
meaning of a term) and hands the turn back, so the same question is asked
again. Both the job interview (graphs/interview.py) and the general-awareness
practice round (hia/awareness.py) use it.

Two guarantees, whoever writes the reply:

  * **it never gives away the answer**: the LLM is told not to, and is never
    shown the reference answer; every reply is then checked against the
    answer's figures and names, and a reply that contains one is withheld and
    replaced by the rule-based rephrasing;
  * **it is bounded**: callers allow at most `max_clarifications` per question;
    after that, whatever the candidate says is graded as their answer.

Detection: rules catch clear phrases ("समझ नहीं", "दोबारा", "का मतलब"...). A
message that only *ends with a question mark* may be an unsure answer
("100 दिन?"), so only the LLM may decide it is a clarification request;
offline it is graded as an answer.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from ..llm.base import validated

_PHRASES = (
    # did not understand / please repeat
    "समझ नहीं", "समझा नहीं", "समझी नहीं", "समझ में नहीं", "नहीं समझ", "समझ ना", "समझ न आ",
    "फिर से", "फिरसे", "दोबारा", "दुबारा", "दोहरा", "एक बार और", "पुनः", "साफ नहीं", "स्पष्ट नहीं",
    "आसान शब्दों", "सरल शब्दों", "आसान भाषा", "सरल भाषा", "समझाइए", "समझाइये", "समझाओ", "समझा दीजिए",
    "सवाल क्या", "प्रश्न क्या", "कौन सा सवाल", "क्या पूछ रहे", "क्या पूछा",
    # what does X mean / what kind of answer
    "का मतलब", "मतलब क्या", "क्या मतलब", "मतलब?", "का अर्थ", "अर्थ क्या", "किसे कहते",
    "don't understand", "dont understand", "didn't understand", "didnt understand", "do not understand",
    "not understand", "not clear", "unclear", "repeat", "say again", "once more", "again please",
    "what do you mean", "what does", "what is meant", "meaning of", "explain", "pardon", "simpler",
)
_MAX_WORDS = 15   # a long message that contains a phrase is usually an answer with a preamble


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower().replace("ँ", "ं").replace("़", "")
    return text.replace("’", "'")


def detect(text: str) -> str | None:
    """'clear' (a clarification request by the rules), 'maybe' (ends with '?': only an LLM
    may call it a request), or None (an answer)."""
    t = _norm(text).strip()
    if not t:
        return None
    words = len(t.split())
    if any(p in t for p in _PHRASES) and words <= _MAX_WORDS and not re.search(r"\d", t):
        return "clear"
    if t.rstrip(" ।.").endswith("?"):
        return "maybe"
    return None


def _words(text: str) -> list[str]:
    """Whole words, normalised like the rest of the project (digits, ँ/ं, nukta)."""
    t = _norm(text).translate(str.maketrans("०१२३४५६७८९", "0123456789"))
    return "".join(c if unicodedata.category(c)[0] in "LMN" else " " for c in t).split()


def leaks(reply: str, numbers: list[float] | None = None, phrases: list[str] | None = None,
          groups: list[set[str]] | None = None) -> bool:
    """True if `reply` gives the answer away. Whole words only, so "पंचायती" does not match "पंच".

    numbers: figures of the answer (₹2,50,000 also matches "2.5 लाख");
    phrases: names that count on their own (a required document: "राशन कार्ड");
    groups:  one set of distinctive words per option; naming half or more of one set counts
             (one word like "गाँव" in an explanation does not, "कलेक्टर" for "ज़िलाधिकारी (कलेक्टर)" does).
    """
    said = _words(reply)
    text, joined = _norm(reply), f" {' '.join(said)} "
    digits = {re.sub(r"[,\s]", "", d) for d in re.findall(r"\d[\d,]*", text.translate(
        str.maketrans("०१२३४५६७८९", "0123456789")))}
    for v in numbers or []:
        whole = str(int(v)) if float(v).is_integer() else str(v)
        if whole in digits:
            return True
        if v >= 100000 and (f"{v / 100000:g} लाख" in text or f"{v / 100000:g} lakh" in text):
            return True
    if any(p.strip() and f" {' '.join(_words(p))} " in joined for p in phrases or []):
        return True
    have = set(said)
    return any(g and len(g & have) / len(g) >= 0.5 for g in groups or [])


SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": ["clarification", "answer", "dont_know"]},
        "reply_hi": {"type": "string"},
        "reply_en": {"type": "string"},
    },
    "required": ["intent", "reply_hi", "reply_en"],
    "additionalProperties": False,
}

SYSTEM = (
    "You support the interviewer in a spoken Hindi {context}. The interviewer asked a question and the "
    "candidate replied. Decide what the reply is: 'clarification' = they did not understand, want the "
    "question repeated or in simpler words, or ask what a word means or what kind of answer is wanted; "
    "'answer' = any attempt to answer, even unsure or ending with '?'; 'dont_know' = they say they do not "
    "know. For 'clarification', write reply_hi in simple, polite Hindi: if they asked a basic question "
    "(e.g. the meaning of a term), answer it in one short sentence, then ask the same question again in "
    "simpler words. Never give, hint at, or narrow down the answer: no figures, names, options, examples or "
    "eliminations that could be the answer. At most 60 words. reply_en: the same in English. For 'answer' "
    "or 'dont_know', leave both replies empty."
)


class Clarifier:
    """Decides whether a reply is a clarification request, and writes the response.

    `name` is the agent the call is attributed to on the message bus (the Interviewer
    in a job interview), so the coordination summary credits the right party."""

    def __init__(self, llm: Any, context: str, name: str = "interviewer") -> None:
        self.llm, self.context, self.name = llm, context, name

    def respond(self, message: str, asked_hi: str, asked_en: str, simple: tuple[str, str],
                numbers: list[float] | None = None, phrases: list[str] | None = None,
                groups: list[set[str]] | None = None) -> dict | None:
        """{'reply_hi', 'reply_en', 'decided_by', 'request'} for a clarification request, else None.

        simple: the rule-based reply (Hindi, English) used offline, or when the LLM
        reply is unusable or would give the answer away; it is sent exactly as given."""
        found = detect(message)
        if found is None:
            return None
        fallback = {"reply_hi": simple[0], "reply_en": simple[1],
                    "decided_by": "rules", "request": message.strip()}
        if self.llm is not None and self.llm.enabled:
            user = (f"Question as asked (Hindi): {asked_hi}\n"
                    + (f"(English: {asked_en})\n" if asked_en else "")
                    + f"Candidate's reply: {message.strip()}")
            out = validated(self.llm.complete_json(SYSTEM.format(context=self.context), user, SCHEMA), SCHEMA)
            if out is not None:
                if out["intent"] != "clarification":
                    return None  # the model read it as an answer (or "I don't know"): grade it
                reply = f"{out['reply_hi']} {out['reply_en']}"
                if out["reply_hi"].strip() and not leaks(reply, numbers, phrases, groups):
                    return {"reply_hi": out["reply_hi"].strip(), "reply_en": out["reply_en"].strip(),
                            "decided_by": self.llm.name, "request": message.strip()}
                if out["reply_hi"].strip():
                    fallback["decided_by"] = f"rules ({self.llm.name} reply withheld: it gave away the answer)"
                return fallback
            fallback["decided_by"] = f"rules ({self.llm.name} unavailable)"
        return fallback if found == "clear" else None
