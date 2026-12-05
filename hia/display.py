"""Which language the candidate sees the questions in. Asked once, before the interview starts.

    hi     हिंदी only
    hi+en  हिंदी first, English below (default)
    en     English only

This changes only what is shown. The candidate may answer in any form (Devanagari, romanised Hindi or
English figures), grading is the same, and the report records the choice. When a question has no English
version (a Part 2 question offline), English mode shows the Hindi with a short note rather than nothing.
"""

from __future__ import annotations

LANGUAGES = {"hi": "हिंदी (Hindi only)", "hi+en": "हिंदी + English", "en": "English"}
DEFAULT = "hi+en"
ASK = ("आप इंटरव्यू के प्रश्न किस भाषा में देखना चाहेंगे?", "In which language would you like to see the questions?")
CHOICES = {"1": "hi", "2": "hi+en", "3": "en"}
NO_ENGLISH = "(No English version of this question; shown in Hindi.)"
REPORT_LABEL = {"hi": "Hindi only", "hi+en": "Hindi + English", "en": "English only"}


def has_english(text_en: str | None) -> bool:
    """False for an empty or placeholder translation ("(… no English translation offline)")."""
    t = (text_en or "").strip()
    return bool(t) and not t.startswith("(") and "no English translation" not in t


def parts(text_hi: str, text_en: str | None, language: str) -> list[tuple[str, str]]:
    """What to show, in order: [("hi" | "en" | "note", text)]."""
    if language == "hi":
        return [("hi", text_hi)]
    if language == "en":
        return [("en", text_en)] if has_english(text_en) else [("hi", text_hi), ("note", NO_ENGLISH)]
    return [("hi", text_hi)] + ([("en", text_en)] if has_english(text_en) else [])


def choose(reply: str) -> str:
    """'1' / '2' / '3' (or hi, hindi, en, english, both) → a language code; anything else → the default."""
    r = (reply or "").strip().lower()
    if r in CHOICES:
        return CHOICES[r]
    if r in ("hi", "hindi", "हिंदी", "हिन्दी"):
        return "hi"
    if r in ("en", "english", "अंग्रेज़ी", "अंग्रेजी"):
        return "en"
    return DEFAULT
