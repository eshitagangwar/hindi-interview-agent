"""Conservative normalization for the synthetic fixtures and numeric claims.

The deterministic path recognizes explicit amounts in a limited grammar.
Unrecognized or qualified wording is sent for clarification or semantic review.
"""

import re
import unicodedata

DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
WORDS = {
    "एक": 1, "दो": 2, "तीन": 3, "चार": 4, "पांच": 5, "पाँच": 5,
    "छह": 6, "छः": 6, "सात": 7, "आठ": 8, "नौ": 9, "दस": 10,
    "बीस": 20, "तीस": 30, "चालीस": 40, "पचास": 50,
    "साठ": 60, "सत्तर": 70, "अस्सी": 80, "नब्बे": 90,
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
}
SCALES = {"हजार": 1000, "हज़ार": 1000, "thousand": 1000,
          "लाख": 100000, "lakh": 100000, "लाखों": 100000}
NUMBER = re.compile(r"(?<![\w.,-])(?:\d{1,3}(?:,\d{2})*,\d{3}|\d+)(?![\w.,])")
AMBIGUOUS = re.compile(r"नहीं|नही|शायद|लगभग|से ज्यादा|से अधिक|से कम|से ऊपर|से नीचे|"
                       r"\b(?:not|maybe|about|above|below|over|under|more|less|or)\b|या", re.I)


def normalize(text):
    return unicodedata.normalize("NFC", text).translate(DIGITS).casefold().strip()


def amounts(text):
    text = normalize(text)
    found = [int(m.group().replace(",", "")) for m in NUMBER.finditer(text)]
    # Hindi vowel marks require whitespace tokenization instead of word boundaries.
    words = [w.strip("₹.,।?!") for w in text.split()]
    current = 0
    total = 0
    active = False
    for word in words + ["END"]:
        if word in WORDS:
            current += WORDS[word]
            active = True
        elif word in ("सौ", "hundred"):
            current = max(1, current) * 100
            active = True
        elif word in SCALES:
            total += max(1, current) * SCALES[word]
            current = 0
            active = True
        elif word in ("डेढ़",):
            current = 1.5
            active = True
        else:
            if active:
                found.append(int(total + current))
            total = 0
            current = 0
            active = False
    return set(found)


COMPARISONS = (
    ("से अधिक नहीं", "<="), ("या उससे कम", "<="), ("or less", "<="), ("at most", "<="),
    ("कम से कम", ">="), ("या उससे अधिक", ">="), ("at least", ">="), ("or more", ">="),
    ("से कम", "<"), ("less than", "<"), ("below", "<"),
    ("से अधिक", ">"), ("more than", ">"), ("above", ">"),
)


def comparison(text):
    remaining = normalize(text)
    operators = set()
    for phrase, operator in COMPARISONS:
        if phrase in remaining:
            remaining = remaining.replace(phrase, " ")
            operators.add(operator)
    return (next(iter(operators)) if len(operators) == 1 else None), remaining


def numeric_claim(text):
    values = amounts(text)
    operator, remainder = comparison(text)
    if len(values) != 1 or AMBIGUOUS.search(remainder):
        return None
    residual = NUMBER.sub(" ", remainder)
    numeric_tokens = set(WORDS) | set(SCALES) | {"सौ", "hundred", "डेढ़"}
    units = {"₹", "रुपये", "रुपया", "वर्ष", "साल", "दिन", "years", "year", "days", "day", "inr", "rupees"}
    tokens = [word.strip("₹.,।?!") for word in residual.split()]
    remaining = " ".join(word for word in tokens if word and word not in numeric_tokens and word not in units)
    permitted = {"", "है", "वार्षिक आय सीमा है", "आय सीमा है", "वार्षिक आय सीमा",
                 "आयु है", "न्यूनतम आयु है", "न्यूनतम आयु", "income limit is",
                 "annual income limit is", "minimum age is", "the limit is",
                 "परिवार की वार्षिक आय होनी चाहिए", "मुख्य आवेदक की आयु होनी चाहिए"}
    if remaining not in permitted:
        return None
    return next(iter(values))


def exact_alias(text, aliases):
    clean = normalize(text).strip(" ।.!?")
    return any(clean == normalize(alias).strip(" ।.!?") for alias in aliases)


def rupees(value):
    digits = str(value)
    prefix, tail = digits[:-3], digits[-3:]
    groups = []
    while prefix:
        groups.insert(0, prefix[-2:])
        prefix = prefix[:-2]
    return "₹" + ",".join(groups + [tail])


def declared_unit(text):
    text = normalize(text)
    found = set()
    groups = {
        "INR": ("₹", "रुपये", "रुपया", "rupees", "inr"),
        "years": ("वर्ष", "साल", "years", "year"),
        "days": ("दिन", "days", "day"),
    }
    tokens = {token.strip(".,।?!") for token in text.split()}
    for unit, aliases in groups.items():
        if any(alias in tokens or (alias == "₹" and "₹" in text) for alias in aliases):
            found.add(unit)
    if len(found) > 1:
        return "mixed"
    return next(iter(found)) if found else None
