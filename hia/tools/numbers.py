"""Indian number and amount parser (deterministic tool).

The Verifier trusts a figure only if this parser can read it, so the parser is
strict about *what kind* of number it found:

* amounts   — ₹2,00,000 · Rs.2.5 lakh · 2.5लाख · दो लाख रुपये · सवा लाख ·
              2 लाख 50 हज़ार · दो लाख पचास हज़ार (compound amounts are merged)
* counts    — 30 दिन · साठ वर्ष · तीन किस्तों (number words 1-99 are read only
              when a unit or counting noun follows, so "एक परिवार" is not a figure)
* dates     — 01/04/2025 · 1 अप्रैल 2025 · वित्तीय वर्ष 2024-25 · bare years
* clauses   — धारा 4, पृष्ठ 2 (references, never values)
* ranges    — 2-3 लाख · दो से तीन लाख

Each figure is returned as a typed ``ParsedNumber`` so callers can compare
only like with like (rupees with rupees, days with days) and ignore dates,
clause numbers and instalment counts. Values are computed with ``Decimal`` and
rounded to whole rupees, so "2.3 लाख" equals "₹2,30,000" exactly.

A figure directly followed by "नहीं" ("ढाई लाख नहीं") is marked ``retracted``.
Hedges (लगभग, शायद, "बढ़ाई जा सकती है", "मुझे लगता है", ...) are checked
separately, and only in the clause that holds the figure, so the Verifier can
refuse approximations. A plain permissive modal is *not* a hedge: "₹3 लाख तक
आय वाले परिवार आवेदन कर सकते हैं" ("families ... can apply") is a firm rule.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def _alt(words) -> str:
    """Regex alternation, longest first so 'लाखों' style prefixes do not win."""
    return "|".join(sorted({re.escape(_nfc(w)) for w in words}, key=len, reverse=True))


# A "letter" for word boundaries. Python's \w misses Devanagari vowel signs and
# the virama, so "दस" would match inside "दस्तावेज" without this class.
# (The danda । and ॥, U+0964/0965, are punctuation and stay outside.)
_L = r"[\wऀ-ॣ०-ॿ]"

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

_MULTIPLIERS = {
    "करोड़": 10**7, "करोड": 10**7, "crore": 10**7, "crores": 10**7, "cr": 10**7,
    "लाख": 10**5, "lakh": 10**5, "lakhs": 10**5, "lac": 10**5, "lacs": 10**5,
    "हज़ार": 10**3, "हजार": 10**3, "thousand": 10**3,
    "सौ": 100, "hundred": 100,
}
_MULTIPLIERS = {_nfc(k): v for k, v in _MULTIPLIERS.items()}

# Hindi number words 1-99 plus the fractional words डेढ़ (1.5) and ढाई (2.5).
_WORDS = {
    "एक": 1, "दो": 2, "तीन": 3, "चार": 4, "पांच": 5, "पाँच": 5, "छह": 6, "छः": 6, "सात": 7,
    "आठ": 8, "नौ": 9, "दस": 10, "ग्यारह": 11, "बारह": 12, "तेरह": 13, "चौदह": 14,
    "पंद्रह": 15, "पन्द्रह": 15, "सोलह": 16, "सत्रह": 17, "अठारह": 18, "उन्नीस": 19,
    "बीस": 20, "इक्कीस": 21, "बाईस": 22, "तेईस": 23, "चौबीस": 24, "पच्चीस": 25,
    "छब्बीस": 26, "सत्ताईस": 27, "अट्ठाईस": 28, "उनतीस": 29, "तीस": 30, "इकतीस": 31,
    "बत्तीस": 32, "तैंतीस": 33, "चौंतीस": 34, "पैंतीस": 35, "छत्तीस": 36, "सैंतीस": 37,
    "अड़तीस": 38, "उनतालीस": 39, "चालीस": 40, "इकतालीस": 41, "बयालीस": 42,
    "तैंतालीस": 43, "चवालीस": 44, "पैंतालीस": 45, "छियालीस": 46, "सैंतालीस": 47,
    "अड़तालीस": 48, "उनचास": 49, "पचास": 50, "इक्यावन": 51, "बावन": 52, "तिरपन": 53,
    "चौवन": 54, "पचपन": 55, "छप्पन": 56, "सत्तावन": 57, "अट्ठावन": 58, "उनसठ": 59,
    "साठ": 60, "इकसठ": 61, "बासठ": 62, "तिरसठ": 63, "चौंसठ": 64, "पैंसठ": 65,
    "छियासठ": 66, "सड़सठ": 67, "अड़सठ": 68, "उनहत्तर": 69, "सत्तर": 70, "इकहत्तर": 71,
    "बहत्तर": 72, "तिहत्तर": 73, "चौहत्तर": 74, "पचहत्तर": 75, "छिहत्तर": 76,
    "सतहत्तर": 77, "अठहत्तर": 78, "उन्यासी": 79, "अस्सी": 80, "इक्यासी": 81,
    "बयासी": 82, "तिरासी": 83, "चौरासी": 84, "पचासी": 85, "छियासी": 86, "सत्तासी": 87,
    "अट्ठासी": 88, "नवासी": 89, "नब्बे": 90, "इक्यानवे": 91, "बानवे": 92,
    "तिरानवे": 93, "चौरानवे": 94, "पचानवे": 95, "छियानवे": 96, "सत्तानवे": 97,
    "अट्ठानवे": 98, "निन्यानवे": 99,
    "डेढ़": Decimal("1.5"), "ढाई": Decimal("2.5"), "अढ़ाई": Decimal("2.5"),
    # A bare hundred ("सौ दिन", "hundred days"); "पांच सौ" still reads as 5 × 100.
    "सौ": 100, "hundred": 100,
    # English number words, for official guidelines written in English
    # ("within fifteen days", "fourteen days of continuous work").
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90,
}
_WORDS = {_nfc(k): Decimal(v) for k, v in _WORDS.items()}

# सवा दो = 2.25, साढ़े तीन = 3.5, पौने दो = 1.75; "सवा लाख" alone = 1.25 lakh.
_MODIFIERS = {_nfc("सवा"): Decimal("0.25"), _nfc("साढ़े"): Decimal("0.5"), _nfc("पौने"): Decimal("-0.25")}

# Words right after a figure that tell us its unit.
_UNIT_AFTER = {
    "INR": ("रुपये", "रुपए", "रूपये", "रुपया", "रु", "rupees", "rs"),
    "days": ("दिन", "दिनों", "days", "day"),
    "years": ("वर्ष", "वर्षों", "साल", "years", "year"),
    "months": ("माह", "महीने", "महीना", "महीनों", "months", "month"),
    "percent": ("प्रतिशत", "percent", "%"),
}
_COUNT_AFTER = ("किस्त", "किस्तों", "क़िस्त", "क़िस्तों", "किश्त", "किश्तों", "instalments", "installments", "बार", "चरण", "चरणों")
_PARA_NUMBER = re.compile(r"\d+(?:\.\d+)+\s")  # "1.1 " / "3.1.5 " at the very start of a passage
_CLAUSE_BEFORE = ("धारा", "खंड", "खण्ड", "अनुच्छेद", "बिंदु", "पृष्ठ", "पैरा", "क्रमांक", "section", "clause", "para", "page")
_MONTHS = ("जनवरी", "फरवरी", "फ़रवरी", "मार्च", "अप्रैल", "अप्रेल", "मई", "जून", "जुलाई", "अगस्त",
           "सितंबर", "सितम्बर", "अक्टूबर", "अक्तूबर", "नवंबर", "नवम्बर", "दिसंबर", "दिसम्बर",
           "january", "february", "march", "april", "may", "june", "july", "august",
           "september", "october", "november", "december")

# Words that make a figure approximate or uncertain.
HEDGES = (
    "लगभग", "करीब", "क़रीब", "तकरीबन", "तक़रीबन", "संभवतः", "संभवत", "शायद",
    "ख्याल से", "ख़्याल से", "अंदाज़न", "अंदाजन",
    "पक्का नहीं", "approximately", "roughly", "around", "maybe", "perhaps", "i think", "could be",
)
# Phrases that hedge only in this form. The bare modal "कर सकते हैं" ("can apply")
# and "लगता है" ("is needed": "राशन कार्ड भी लगता है") are normal circular wording.
HEDGE_PHRASES = (
    r"जा\s+सक(?:ती|ता|ते)\s+हैं?",   # passive "may be": "बढ़ाई जा सकती है" ("could be raised")
    r"मुझे\s+लगता\s+है",             # "I think"
    r"लगता\s+है\s+कि",               # "it seems that"
)

FIGURE_KINDS = ("number", "range")  # kinds that carry a comparable value

_MULT_ALT = _alt(_MULTIPLIERS)
_WORD_ALT = _alt(_WORDS)
_MOD_ALT = _alt(_MODIFIERS)

# One "atom": an optional ₹, then digits or Hindi number words, then an optional
# multiplier (the space before it is optional: "2.5लाख"). Digits glued to letters,
# hyphens, dots or slashes on the left are part of an identifier and are skipped.
_ATOM_RE = re.compile(
    rf"(?P<cur>₹\s*)?"
    rf"(?:(?<!{_L})(?<![./])(?P<num>\d[\d,]*(?:\.\d+)?)(?!\.\d|,\d)"
    rf"|(?<!{_L})(?P<mod>{_MOD_ALT})(?:\s+(?P<mword>{_WORD_ALT}))?(?!{_L})"
    rf"|(?<!{_L})(?P<word>{_WORD_ALT})(?!{_L}))"
    rf"(?:\s*(?P<mult>{_MULT_ALT})(?!{_L}))?"
    rf"(?!{_L})",
    re.IGNORECASE,
)

_DATE_RES = [
    re.compile(r"(?<!\d)\d{1,2}[/.\-]\d{1,2}[/.\-](?:19|20)\d{2}(?!\d)"),          # 01/04/2025
    re.compile(r"(?<!\d)(?:19|20)\d{2}-\d{1,2}-\d{1,2}(?!\d)"),                    # 2025-04-01
    re.compile(r"(?<![\d\-])(?:19|20)\d{2}-(?:0?[1-9]|1[0-2])(?![\d\-])"),             # 2024-07
    re.compile(rf"(?<!\d)\d{{1,2}}\s*(?:{_alt(_MONTHS)})(?:,)?\s*(?:19|20)\d{{2}}(?!\d)", re.IGNORECASE),
    re.compile(rf"(?:{_alt(_MONTHS)})\s*(?:19|20)\d{{2}}(?!\d)", re.IGNORECASE),     # अप्रैल 2025
]
_YEAR_RES = [
    re.compile(r"(?<![\d\-])(?:19|20)\d{2}\s*[-–]\s*\d{2}(?!\d)"),                  # 2024-25 (financial year)
    re.compile(rf"(?<!{_L})(?:वित्तीय\s+वर्ष|सन्|सन|वर्ष)\s*(?:19|20)\d{{2}}(?!\d)"),
]
_RANGE_GAP = re.compile(rf"^\s*(?:{_alt(w for ws in _UNIT_AFTER.values() for w in ws)})?\.?\s*(?:-|–|से|to)\s*$",
                        re.IGNORECASE)
# Identifiers such as "KP-GAY-2024-07" or "A/12/3": their digits are never figures.
_ID_RE = re.compile(rf"(?<!{_L})[A-Za-z]+(?:[-/][A-Za-z0-9]+)+")
_CLAUSE_SPLIT = re.compile(r"[।॥;!?\n]|,(?!\d)")
_SENTENCE_SPLIT = re.compile(r"[।॥!?\n]")
_HEDGE_RE = re.compile(rf"(?<!{_L})(?:{_alt(HEDGES)}|{'|'.join(_nfc(p) for p in HEDGE_PHRASES)})(?!{_L})",
                       re.IGNORECASE)
_CURRENCY_PREFIX = re.compile(r"(?<![A-Za-z])(?:Rs\.?|INR)\s*(?=\d)", re.IGNORECASE)


@dataclass(frozen=True)
class ParsedNumber:
    """One figure found in a text.

    kind: number | range | date | year | count | clause
    unit: INR | days | years | months | percent | "" (not stated)
    start/end are offsets into ``normalise(text)``.
    """

    value: float
    raw: str
    kind: str = "number"
    unit: str = ""
    start: int = 0
    end: int = 0
    retracted: bool = False


def normalise_digits(text: str) -> str:
    return text.translate(_DEVANAGARI_DIGITS)


# "within a fortnight" = 15 days (official MGNREGA wording). Same length is not kept,
# so callers that need positions use the normalised text throughout.
_FORTNIGHT = re.compile(r"\b(?:a|one)?\s*fortnight\b", re.IGNORECASE)


def normalise(text: str) -> str:
    """Unicode NFC, Devanagari digits → ASCII, 'Rs.'/'INR' before a number → '₹', 'a fortnight' → '15 days'."""
    return _FORTNIGHT.sub(" 15 days", _CURRENCY_PREFIX.sub("₹", normalise_digits(_nfc(text))))


def _word_after(text: str, pos: int) -> str:
    m = re.match(rf"\s*(%|{_L}+)", text[pos:])
    return m.group(1).lower() if m else ""


def _word_before(text: str, pos: int) -> str:
    m = re.search(rf"({_L}+)\s*$", text[:pos])
    return m.group(1).lower() if m else ""


def _round(value: Decimal) -> float:
    """Whole units for amounts (2.3 लाख → 230000 exactly); two decimals for small fractions."""
    step = Decimal(1) if abs(value) >= 100 or value == value.to_integral() else Decimal("0.01")
    return float(value.quantize(step, rounding=ROUND_HALF_UP))


def _overlaps(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    return any(a < end and start < b for a, b in spans)


def _atoms(text: str, masked: list[tuple[int, int]]) -> list[dict]:
    out = []
    for m in _ATOM_RE.finditer(text):
        if _overlaps(m.start(), m.end(), masked):
            continue
        if m.group("num"):
            base = Decimal(m.group("num").rstrip(",").replace(",", ""))
        elif m.group("mod"):
            word = m.group("mword")
            if word is None and _nfc(m.group("mod")) != _nfc("सवा"):
                continue  # "साढ़े" / "पौने" need a number after them
            base = (_WORDS[_nfc(word.lower())] if word else Decimal(1)) + _MODIFIERS[_nfc(m.group("mod"))]
        else:
            base = _WORDS[_nfc(m.group("word").lower())]
        mult = m.group("mult")
        after = _word_after(text, m.end())
        unit = next((u for u, words in _UNIT_AFTER.items() if after in words), "")
        if m.group("cur"):
            unit = "INR"
        kind = "number"
        if after in _COUNT_AFTER:
            kind = "count"
        elif _word_before(text, m.start()) in _CLAUSE_BEFORE:
            kind = "clause"
        elif _PARA_NUMBER.match(text, m.start()) and not text[:m.start()].strip(" \t(") and not unit and not mult:
            kind = "clause"  # a paragraph number opening the passage: "1.1 MANDATE ...", "3.5 ..."
        out.append({
            "start": m.start(), "end": m.end(), "base": base,
            "mult": _MULTIPLIERS[mult.lower()] if mult else None,
            "unit": unit, "kind": kind, "is_word": not m.group("num"), "cur": bool(m.group("cur")),
        })
    return out


def parse_numbers(text: str, kinds: tuple[str, ...] | None = None) -> list[ParsedNumber]:
    """Return every figure in `text`, in order of appearance.

    Pass ``kinds=FIGURE_KINDS`` to keep only comparable values (no dates,
    years, instalment counts or clause numbers).
    """
    t = normalise(text)
    found: list[ParsedNumber] = []
    masked: list[tuple[int, int]] = [m.span() for m in _ID_RE.finditer(t)]
    for kind, patterns in (("date", _DATE_RES), ("year", _YEAR_RES)):
        for rx in patterns:
            for m in rx.finditer(t):
                if _overlaps(m.start(), m.end(), masked):
                    continue
                masked.append((m.start(), m.end()))
                year = re.search(r"(?:19|20)\d{2}", m.group(0))
                found.append(ParsedNumber(float(year.group(0)) if year else 0.0, m.group(0).strip(),
                                          kind, "", m.start(), m.end()))

    atoms = _atoms(t, masked)

    # Merge compound amounts with falling multipliers: 2 लाख 50 हज़ार → 2,50,000.
    # The second part must carry its own, smaller multiplier and the same (or no)
    # unit, so "2 लाख 2024 में" (a year), "ढाई लाख और 30 दिन" (a day count) and
    # "2 लाख 50" (a bare number) stay separate figures.
    # A Hindi number word right after "सौ" ends the figure: तीन सौ पचहत्तर → 375,
    # दो हज़ार सात सौ पचास → 2,750 (words only, so "500 50" stays two figures).
    groups: list[list[dict]] = []
    for a in atoms:
        prev = groups[-1][-1] if groups else None
        group_unit = next((g["unit"] for g in groups[-1] if g["unit"]), "") if groups else ""
        smaller = (a["mult"] and prev and prev["mult"] and a["mult"] < prev["mult"]) or (
            not a["mult"] and prev and prev["mult"] == 100 and prev["is_word"] and a["is_word"]
            and a["base"] < 100 and not prev["unit"])
        word_after_sau = not a["mult"] and prev is not None and prev["mult"] == 100
        if (smaller
                and t[prev["end"]:a["start"]].strip() in ("", "और")
                and not a["cur"] and a["kind"] == "number"
                and a["unit"] in ("", group_unit or a["unit"])
                and (a["unit"] in ("", "INR") or word_after_sau)):  # "एक सौ पच्चीस दिन" = 125 days
            groups[-1].append(a)
        else:
            groups.append([a])

    merged = []
    for grp in groups:
        value = sum(((g["base"] * g["mult"]) if g["mult"] else g["base"]) for g in grp)
        unit = next((g["unit"] for g in reversed(grp) if g["unit"]), "")
        has_mult = any(g["mult"] for g in grp)
        merged.append({
            "start": grp[0]["start"], "end": grp[-1]["end"], "value": value, "unit": unit,
            "kind": grp[-1]["kind"], "has_mult": has_mult, "big_mult": any((g["mult"] or 0) >= 1000 for g in grp),
            "is_word": all(g["is_word"] for g in grp), "base": grp[0]["base"],
            "cur": grp[0]["cur"],
        })

    # Ranges: "2-3 लाख", "दो से तीन लाख", "₹2 लाख से ₹3 लाख". The left end borrows
    # the right end's multiplier and unit when it has none of its own.
    range_ids: set[int] = set()
    for i in range(len(merged) - 1):
        left, right = merged[i], merged[i + 1]
        if _RANGE_GAP.match(t[left["end"]:right["start"]]) and left["kind"] == right["kind"] == "number":
            if not left["has_mult"] and right["has_mult"]:
                right_mult = right["value"] / right["base"] if right["base"] else 1
                left["value"] = left["base"] * right_mult
                left["has_mult"] = left["big_mult"] = True
            left["unit"] = left["unit"] or right["unit"]
            right["unit"] = right["unit"] or left["unit"]
            range_ids.update((i, i + 1))

    for i, f in enumerate(merged):
        unit, kind = f["unit"], f["kind"]
        if f["big_mult"] and not unit:
            unit = "INR"  # in circulars, "N लाख / करोड़ / हज़ार" is money
        if f["is_word"] and not f["has_mult"] and not unit and kind == "number" and i not in range_ids:
            continue  # bare "एक" / "दो" is an article or a count, not a stated figure
        if kind == "number" and not unit and not f["has_mult"] and not f["cur"] \
                and f["value"] == f["value"].to_integral() and 1900 <= f["value"] <= 2099:
            kind = "year"
        if i in range_ids and kind == "number":
            kind = "range"
        tail = t[f["end"]:]
        head = t[:f["start"]]
        retracted = bool(re.match(rf"\s*(?:{_alt(_UNIT_AFTER['INR'])})?\.?\s*(?:ही\s+)?(?:नहीं|not)(?!{_L})", tail,
                                  re.IGNORECASE)) or bool(re.search(rf"(?<!{_L})न\s+कि\s*$", head))
        found.append(ParsedNumber(_round(f["value"]), t[f["start"]:f["end"]].strip(), kind, unit,
                                  f["start"], f["end"], retracted))

    found.sort(key=lambda p: p.start)
    if kinds is not None:
        found = [p for p in found if p.kind in kinds]
    return found


def values(text: str, unit: str | None = None, include_retracted: bool = True) -> list[float]:
    """Comparable figures in `text` (dates, years, counts and clause numbers left out).

    unit: keep only figures in this unit (or with no stated unit), e.g. "INR".
    """
    return [p.value for p in parse_numbers(text, FIGURE_KINDS)
            if (unit is None or p.unit in (unit, "")) and (include_retracted or not p.retracted)]


def clause_at(text: str, pos: int, scope: str = "clause") -> str:
    """The clause (or sentence) of normalise(text) that contains offset `pos`.

    scope="clause" splits on । ; ! ? and commas that are not digit grouping;
    scope="sentence" splits only on । ! ? (used for short spoken answers such
    as "पक्का नहीं, ढाई लाख", where the hedge sits before a comma).
    """
    t = normalise(text)
    splitter = _CLAUSE_SPLIT if scope == "clause" else _SENTENCE_SPLIT
    start = 0
    for m in splitter.finditer(t):
        if m.end() <= pos:
            start = m.end()
        else:
            return t[start:m.start()]
    return t[start:]


def is_hedged(text: str, at: int | None = None, scope: str = "clause") -> bool:
    """True if `text` hedges (whole-word match).

    at: an offset from ``ParsedNumber.start``; only the clause (or sentence,
    see ``clause_at``) holding that figure is checked, so a permissive phrase
    elsewhere does not count.
    """
    region = clause_at(text, at, scope) if at is not None else normalise(text)
    return bool(_HEDGE_RE.search(region))
