"""Metadata read from a circular's own text by rules (no LLM).

* dates in Hindi or English ("15 मार्च 2026", "15/03/2026", "१५.०३.२०२६", "2026-03-15"), told
  apart by what they mean: the date the circular was **issued** ("दिनांक: 15 मार्च 2026",
  "Dated ...") and the date it **takes effect** ("1 अप्रैल 2026 से प्रभावी", "w.e.f. ...");
* the earlier circular it **amends or replaces** ("परिपत्र KP-VP-2024-02 में संशोधन करते हुए",
  "... के स्थान पर", "supersedes ...").

Rules over an LLM here because these are exact strings in the text: the Librarian
uses them to fill what the LLM missed, and they win over the LLM when the text
states the date or the amended circular explicitly. Front matter written by a
person still wins over both.
"""

from __future__ import annotations

import re
from datetime import date

_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
MONTHS = {
    **dict.fromkeys(("जनवरी", "january", "jan"), 1), **dict.fromkeys(("फरवरी", "फ़रवरी", "february", "feb"), 2),
    **dict.fromkeys(("मार्च", "march", "mar"), 3), **dict.fromkeys(("अप्रैल", "अप्रेल", "april", "apr"), 4),
    **dict.fromkeys(("मई", "may"), 5), **dict.fromkeys(("जून", "june", "jun"), 6),
    **dict.fromkeys(("जुलाई", "july", "jul"), 7), **dict.fromkeys(("अगस्त", "august", "aug"), 8),
    **dict.fromkeys(("सितंबर", "सितम्बर", "september", "sep", "sept"), 9),
    **dict.fromkeys(("अक्टूबर", "अक्तूबर", "october", "oct"), 10),
    **dict.fromkeys(("नवंबर", "नवम्बर", "november", "nov"), 11),
    **dict.fromkeys(("दिसंबर", "दिसम्बर", "december", "dec"), 12),
}
_MONTH = "|".join(sorted(map(re.escape, MONTHS), key=len, reverse=True))
# Each alternative captures day, month, year (named groups so the order can differ).
_DATE = re.compile(
    r"(?<![\w/\-.])(?:"   # not inside a file number such as J-11011/2/2013
    rf"(?P<d1>\d{{1,2}})\s*(?:st|nd|rd|th)?\s+(?P<m1>{_MONTH})\.?,?\s+(?P<y1>\d{{4}})"   # 15 मार्च 2026
    r"|(?P<d2>\d{1,2})[/.\-](?P<m2>\d{1,2})[/.\-](?P<y2>\d{4})"                         # 15/03/2026
    r"|(?P<y3>\d{4})-(?P<m3>\d{1,2})-(?P<d3>\d{1,2})"                                  # 2026-03-15
    r")(?![\w/\-])",
    re.I)
_ISSUED_BEFORE = re.compile(r"(?:दिनांक|दि\.|dated|date)\s*[:ः\-]?\s*$", re.I)
_EFFECTIVE_BEFORE = re.compile(r"(?:w\.?\s?e\.?\s?f\.?|with effect from|effective from|effective|प्रभावी तिथि|"
                               r"लागू होने की तिथि)\s*[:ः\-]?\s*$", re.I)
_EFFECTIVE_AFTER = re.compile(r"^\s*(?:से|तक)?\s*(?:प्रभावी|लागू|प्रवृत्त)", re.I)

# A circular number: letters, digits and - or /, with at least one digit (KP-VP-2024-02, MGNREGA-OG-2013).
_CIRCULAR_ID = re.compile(r"\b[A-Z][A-Za-z0-9]*(?:[-/][A-Za-z0-9]+)+\b")
_AMENDS = re.compile(r"संशोधन|संशोधित|के स्थान पर|अधिक्रमण|अधिक्रमित|निरस्त|प्रतिस्थापित|"
                     r"supersed|supersess|amend|in place of|replac|rescind", re.I)


def _iso(m: re.Match) -> str | None:
    g = m.groupdict()
    if g["d1"]:
        d, mo, y = int(g["d1"]), MONTHS[g["m1"].lower()], int(g["y1"])
    elif g["d2"]:
        d, mo, y = int(g["d2"]), int(g["m2"]), int(g["y2"])
    else:
        d, mo, y = int(g["d3"]), int(g["m3"]), int(g["y3"])
    try:
        return date(y, mo, d).isoformat()
    except ValueError:
        return None


def dates(text: str) -> list[dict]:
    """Every date in the text: {"iso", "role": issued | effective | other}."""
    t = text.translate(_DIGITS)
    out = []
    for m in _DATE.finditer(t):
        iso = _iso(m)
        if iso is None:
            continue
        before, after = t[max(0, m.start() - 30):m.start()], t[m.end():m.end() + 25]
        role = ("effective" if _EFFECTIVE_BEFORE.search(before) or _EFFECTIVE_AFTER.search(after)
                else "issued" if _ISSUED_BEFORE.search(before) else "other")
        out.append({"iso": iso, "role": role})
    return out


def issued_date(text: str) -> str | None:
    return next((d["iso"] for d in dates(text) if d["role"] == "issued"), None)


def effective_date(text: str) -> str | None:
    return next((d["iso"] for d in dates(text) if d["role"] == "effective"), None)


def amended_circulars(text: str, own_id: str = "") -> list[str]:
    """Circular numbers the text says it amends or replaces, in order (never its own number).

    Looks around each amendment word, within its line: up to 120 characters before ("परिपत्र
    KP-VP-2024-02 में संशोधन") and 120 after ("in supersession of No. MoRD/J-11011/2/2013"),
    stopping at a Hindi full stop (।) so a number from the next sentence is not taken."""
    found: list[str] = []
    for line in text.splitlines():
        for m in _AMENDS.finditer(line):
            before = line[max(0, m.start() - 120):m.start()].rsplit("।", 1)[-1]
            after = line[m.end():m.end() + 120].split("।", 1)[0]
            for cid in [*_CIRCULAR_ID.findall(before)[-1:], *_CIRCULAR_ID.findall(after)[:1]]:
                if cid != own_id and re.search(r"\d", cid) and cid not in found:
                    found.append(cid)
    return found
