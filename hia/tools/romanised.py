"""Romanised Hindi → Devanagari, for the words that grading depends on (deterministic tool).

Many candidates type Hindi in English letters: "dhai lakh rupaye", "pandrah din", "shayad 30 din",
"pata nahi". The number parser and the Verifier read Devanagari (and English), so before grading,
`to_devanagari` rewrites only the words that carry a figure or change its meaning:

  * number words 1-99, डेढ़ / ढाई, सवा / साढ़े / पौने, सौ / हज़ार / करोड़ (lakh is already read);
  * units: din, saal, varsh, mahine, rupaye, kisht;
  * hedges: shayad, lagbhag, kareeb, takreeban, "mujhe lagta hai", "pakka nahi";
  * nahi (so "dhai lakh nahi, do lakh" is a retraction), aur, se, tak (compounds and ranges);
  * "don't know" phrases (pata nahi, yaad nahi, maloom nahi) and patra / apatra (eligibility).

Everything else is left exactly as typed, so English and Devanagari answers are unchanged.
Words that are also common English or Hindi words ("do", "sat", "das", "saath" = "with") are
converted only when a unit, multiplier or another number word follows ("do lakh", "saath saal").
The interview keeps the candidate's original text for the report; the converted text is used only
to grade, and the grade says how the answer was read.
"""

from __future__ import annotations

import re

_NUMBERS = {
    "ek": "एक", "do": "दो", "teen": "तीन", "tin": "तीन", "char": "चार", "chaar": "चार",
    "paanch": "पांच", "panch": "पांच", "paach": "पांच", "chhah": "छह", "chhe": "छह", "chah": "छह", "che": "छह",
    "saat": "सात", "sat": "सात", "aath": "आठ", "ath": "आठ", "nau": "नौ", "das": "दस",
    "gyarah": "ग्यारह", "gyaarah": "ग्यारह", "barah": "बारह", "baarah": "बारह", "terah": "तेरह",
    "chaudah": "चौदह", "chaudha": "चौदह", "pandrah": "पंद्रह", "pandhrah": "पंद्रह", "pandra": "पंद्रह",
    "solah": "सोलह", "sola": "सोलह", "satrah": "सत्रह", "satra": "सत्रह", "atharah": "अठारह",
    "athaarah": "अठारह", "athara": "अठारह", "unnis": "उन्नीस", "unnees": "उन्नीस", "bees": "बीस", "bis": "बीस",
    "ikkis": "इक्कीस", "ikkees": "इक्कीस", "bais": "बाईस", "baees": "बाईस", "baaees": "बाईस",
    "teis": "तेईस", "tees": "तीस", "tis": "तीस", "chaubis": "चौबीस", "chaubees": "चौबीस",
    "pachchis": "पच्चीस", "pachis": "पच्चीस", "pachees": "पच्चीस", "pacchis": "पच्चीस",
    "chhabbis": "छब्बीस", "chhabbees": "छब्बीस", "sattais": "सत्ताईस", "sattaees": "सत्ताईस",
    "atthais": "अट्ठाईस", "athais": "अट्ठाईस", "untis": "उनतीस", "unatees": "उनतीस",
    "iktis": "इकतीस", "ikattees": "इकतीस", "battis": "बत्तीस", "battees": "बत्तीस",
    "taintis": "तैंतीस", "tetees": "तैंतीस", "chauntis": "चौंतीस", "chautees": "चौंतीस",
    "paintis": "पैंतीस", "paintees": "पैंतीस", "chhattis": "छत्तीस", "chhattees": "छत्तीस",
    "saintis": "सैंतीस", "saintees": "सैंतीस", "adtis": "अड़तीस", "artees": "अड़तीस",
    "untalis": "उनतालीस", "untaalees": "उनतालीस", "chalis": "चालीस", "chaalis": "चालीस",
    "chaalees": "चालीस", "iktalis": "इकतालीस", "bayalis": "बयालीस", "bayaalees": "बयालीस",
    "taintalis": "तैंतालीस", "chavalis": "चवालीस", "chawalis": "चवालीस", "paintalis": "पैंतालीस",
    "paintaalees": "पैंतालीस", "chhiyalis": "छियालीस", "saintalis": "सैंतालीस", "adtalis": "अड़तालीस",
    "unchas": "उनचास", "unchaas": "उनचास", "pachas": "पचास", "pachaas": "पचास", "ikyavan": "इक्यावन",
    "bavan": "बावन", "baavan": "बावन", "tirpan": "तिरपन", "chauvan": "चौवन", "chauwan": "चौवन",
    "pachpan": "पचपन", "chhappan": "छप्पन", "sattavan": "सत्तावन", "atthavan": "अट्ठावन",
    "unsath": "उनसठ", "saath": "साठ", "sath": "साठ", "iksath": "इकसठ", "basath": "बासठ",
    "tirsath": "तिरसठ", "chaunsath": "चौंसठ", "painsath": "पैंसठ", "chhiyasath": "छियासठ",
    "sadsath": "सड़सठ", "adsath": "अड़सठ", "unhattar": "उनहत्तर", "sattar": "सत्तर",
    "ikhattar": "इकहत्तर", "bahattar": "बहत्तर", "tihattar": "तिहत्तर", "chauhattar": "चौहत्तर",
    "pachhattar": "पचहत्तर", "pachattar": "पचहत्तर", "chhihattar": "छिहत्तर", "sathattar": "सतहत्तर",
    "athhattar": "अठहत्तर", "unyasi": "उन्यासी", "unaasi": "उन्यासी", "assi": "अस्सी",
    "ikyasi": "इक्यासी", "bayasi": "बयासी", "tirasi": "तिरासी", "chaurasi": "चौरासी",
    "pachasi": "पचासी", "chhiyasi": "छियासी", "sattasi": "सत्तासी", "atthasi": "अट्ठासी",
    "athasi": "अट्ठासी", "navasi": "नवासी", "nawasi": "नवासी", "nabbe": "नब्बे",
    "ikyanave": "इक्यानवे", "banave": "बानवे", "tiranave": "तिरानवे", "chauranave": "चौरानवे",
    "pachanave": "पचानवे", "chhiyanave": "छियानवे", "sattanave": "सत्तानवे", "atthanave": "अट्ठानवे",
    "ninyanave": "निन्यानवे",
    "dedh": "डेढ़", "dhai": "ढाई", "dhaai": "ढाई", "adhai": "ढाई", "dhaayi": "ढाई",
}
_MODIFIERS = {"sawa": "सवा", "savaa": "सवा", "sava": "सवा", "sadhe": "साढ़े", "saadhe": "साढ़े",
              "saade": "साढ़े", "sade": "साढ़े", "paune": "पौने", "pone": "पौने"}
_MULTIPLIERS = {"sau": "सौ", "so": "सौ", "hazaar": "हज़ार", "hazar": "हज़ार", "hajar": "हज़ार",
                "hajaar": "हज़ार", "hazzar": "हज़ार", "laakh": "लाख", "karod": "करोड़", "karor": "करोड़",
                "crore": "करोड़"}
_UNITS = {"din": "दिन", "dino": "दिनों", "dinon": "दिनों", "divas": "दिन", "saal": "साल", "sal": "साल",
          "varsh": "वर्ष", "varsha": "वर्ष", "baras": "वर्ष", "mahina": "महीना", "mahine": "महीने",
          "mahino": "महीनों", "mahinon": "महीनों", "maah": "माह", "rupaye": "रुपये", "rupaiye": "रुपये",
          "rupay": "रुपये", "rupiye": "रुपये", "rupiya": "रुपया", "rupya": "रुपया",
          "kisht": "किस्त", "kist": "किस्त", "kishton": "किस्तों", "kiston": "किस्तों"}
_WORDS = {"shayad": "शायद", "shaayad": "शायद", "sayad": "शायद", "shayed": "शायद", "saayad": "शायद",
          "lagbhag": "लगभग", "lagbag": "लगभग", "approx": "लगभग", "approximate": "लगभग", "karib": "करीब", "kareeb": "करीब",
          "takriban": "तकरीबन", "takreeban": "तकरीबन", "sambhavtah": "संभवतः", "andazan": "अंदाज़न",
          "nahi": "नहीं", "nahin": "नहीं", "nahee": "नहीं", "aur": "और", "se": "से", "tak": "तक",
          "patra": "पात्र", "paatra": "पात्र", "apatra": "अपात्र", "apaatra": "अपात्र", "hai": "है",
          "har": "हर", "pratimah": "प्रति माह"}
_PHRASES = [  # longest first; matched before single words
    (r"mujhe\s+lagta\s+hai", "मुझे लगता है"), (r"pakka\s+nahi?n?", "पक्का नहीं"),
    (r"pata\s+nahi?n?", "पता नहीं"), (r"nahi?n?\s+pata", "नहीं पता"), (r"yaad\s+nahi?n?", "याद नहीं"),
    (r"maloom\s+nahi?n?", "मालूम नहीं"), (r"malum\s+nahi?n?", "मालूम नहीं"), (r"nahi?n?\s+maloom", "नहीं मालूम"),
    (r"prati\s+mah", "प्रति माह"),
]
# Also ordinary English or Hindi words: converted only before a unit, multiplier or number word.
_AMBIGUOUS = {"do", "sat", "tin", "das", "bees", "bis", "che", "chhe", "ath", "tis", "tees", "sath", "saath",
              "bais", "so", "se", "hai", "har", "sal", "nau", "char", "chah", "aur", "tak"}
_TABLE = {**_NUMBERS, **_MODIFIERS, **_MULTIPLIERS, **_UNITS, **_WORDS}
_NEXT_OK = set(_MULTIPLIERS) | set(_UNITS) | set(_NUMBERS) | set(_MODIFIERS) | {"lakh", "lac", "lakhs", "rs",
                                                                               "rupees", "days", "years"}
_TOKEN = re.compile(r"[A-Za-z]+|\d[\d,.]*|[^\sA-Za-z\d]+|\s+")


def _contextual(word: str, nxt: str, prev: str) -> bool:
    """Should an ambiguous word be converted here?"""
    if word in ("aur", "se", "tak"):  # joins figures: "do lakh aur pachas hazaar", "do se teen lakh"
        return (prev in _NEXT_OK or prev[:1].isdigit()) and (nxt in _NEXT_OK or nxt[:1].isdigit())
    if word == "hai":
        return prev in ("patra", "paatra", "apatra", "apaatra")
    if word == "har":
        return nxt in ("mahine", "mahina", "saal", "sal", "varsh", "din")
    if word in _UNITS:  # "sal" after a number
        return prev in _NUMBERS or prev in _MULTIPLIERS or prev[:1].isdigit() or prev in ("lakh", "lac")
    if word in _MULTIPLIERS and (prev in _NUMBERS or prev in _MODIFIERS):  # "panch so" at the end
        return True
    if word in _NUMBERS and nxt in ("se", "aur"):  # "do se teen lakh" (a range), "do aur ..."
        return True
    return nxt in _NEXT_OK or nxt[:1].isdigit()


def to_devanagari(text: str) -> str:
    """Rewrite the romanised Hindi words grading depends on; leave everything else as typed."""
    if not text or not re.search(r"[A-Za-z]", text):
        return text
    out = text
    for pattern, repl in _PHRASES:
        out = re.sub(rf"(?<![A-Za-z]){pattern}(?![A-Za-z])", repl, out, flags=re.I)
    tokens = _TOKEN.findall(out)
    words = [t.lower() if t[:1].isalpha() and t.isascii() else ("" if t.isspace() else t) for t in tokens]
    result = []
    for i, tok in enumerate(tokens):
        low = words[i]
        if low not in _TABLE:
            result.append(tok)
            continue
        nxt = next((w for w in words[i + 1:] if w), "")
        prev = next((w for w in reversed(words[:i]) if w), "")
        if low in _AMBIGUOUS and not _contextual(low, nxt, prev):
            result.append(tok)
            continue
        result.append(_TABLE[low])
    return "".join(result)
