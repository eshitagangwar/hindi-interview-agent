"""Librarian agent: turns raw repository documents into the system's catalogue.

For each document it decides what it is (circular, press note, job posting,
or irrelevant), then extracts a structured record:

  * a circular or press note → the same JSON shape as data/circulars/*.json
    (metadata + passages), which the research workflow then reads; every fact
    still has to pass the Researcher → Verifier → fact bank pipeline;
  * a job posting → the same JSON shape as data/postings/*.json (duties,
    behavioural questions), so it becomes a job the user can be interviewed on.

Metadata comes from the document's front matter. Without front matter, an LLM
(if configured) classifies the document and reads its metadata, and the rules
check what it says: an ID or jurisdiction must appear in the text, a date must
be a real YYYY-MM-DD date, a scheme must be one the glossary knows. Offline,
a document without front matter is classified by keywords and, if metadata is
missing, rejected with a clear reason instead of guessed.
"""

from __future__ import annotations

import re
from datetime import date

from ..llm.base import validated
from ..tools import doc_meta
from ..tools.sources import RawDocument
from .context import RunContext

POSTING_WORDS = ("duties", "कर्तव्य", "भर्ती", "vacancy", "job posting", "रिक्ति", "पद")
CIRCULAR_WORDS = ("परिपत्र", "योजना", "circular", "आदेश", "दिशानिर्देश", "अधिसूचना")
PRESS_WORDS = ("प्रेस विज्ञप्ति", "press note", "press release")
_PAGE = re.compile(r"^\[page\s+(\d+)\]$", re.I)
# A converted PDF/Word file breaks lines where the layout did, mid-sentence. Its lines are
# rejoined per page and split into sentences, so a figure and its topic stay in one passage.
# Split after । ! ? always; after "." only before a capital, Devanagari letter or "(" — so
# "Rs. 1,20,000", "2.5 लाख" and "No. 5" stay whole.
_SENTENCE = re.compile(r"(?<=[।!?])\s+|(?<=\.)\s+(?=[A-Z\u0900-\u097F(])")
# Research reads every passage (one LLM call each in LLM mode). A long converted document
# keeps only the passages that mention one of the glossary's topics.
MAX_CONVERTED_PASSAGES = 60
_SLUG = re.compile(r"[^a-z0-9]+")


def _slug(text: str) -> str:
    return _SLUG.sub("_", text.lower()).strip("_") or "doc"


def _valid_date(text: str) -> bool:
    try:
        date.fromisoformat(text)
        return True
    except (TypeError, ValueError):
        return False


def librarian_schema(schemes: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "type": {"type": "string", "enum": ["circular", "press_note", "posting", "irrelevant"]},
            "id": {"type": "string", "description": "circular number, or '' for a posting"},
            "scheme": {"type": "string", "enum": [*schemes, "unknown"]},
            "jurisdiction": {"type": "string"},
            "effective_date": {"type": "string", "description": "YYYY-MM-DD, or ''"},
            "supersedes": {"type": "string"},
            "title_en": {"type": "string"},
            "duties_en": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["type", "id", "scheme", "jurisdiction", "effective_date", "supersedes", "title_en",
                     "duties_en"],
        "additionalProperties": False,
    }


LIBRARIAN_SYSTEM = (
    "You catalogue one document for a research system about Indian welfare schemes. Say what it is "
    "(circular, press_note, posting = a job listing, or irrelevant), and copy its metadata exactly as "
    "written: circular number, scheme, jurisdiction (state), effective date as YYYY-MM-DD, and the "
    "circular it supersedes if it says so. For a job posting give its title and each duty as a short "
    "English sentence. Use '' for anything the document does not state. Never guess."
)


class LibrarianAgent:
    name = "librarian"

    def __init__(self, ctx: RunContext) -> None:
        self.ctx = ctx

    @property
    def schemes(self) -> list[str]:
        return sorted(self.ctx.glossary.schemes)

    # ---- what is it? --------------------------------------------------------------
    def read(self, doc: RawDocument) -> dict:
        """{"type", "meta", "read_by"}: front matter first, then the LLM, then keywords."""
        meta = dict(doc.meta)
        read_by = "front matter" if meta.get("type") else ""
        if not meta.get("type") or self._missing(meta):
            llm = self._llm_read(doc) if self.ctx.llm.enabled else None
            if llm is not None:
                for key, value in llm.items():
                    if value and not meta.get(key):
                        meta[key] = value
                read_by = read_by or self.ctx.llm.name
        if not meta.get("type"):
            meta["type"] = self.classify_by_keywords(doc.body)
            read_by = "keywords"
        return {"type": meta["type"], "meta": meta, "read_by": read_by}

    @staticmethod
    def classify_by_keywords(body: str) -> str:
        low = body.lower()
        if any(w in low for w in PRESS_WORDS):
            return "press_note"
        if any(w in low for w in POSTING_WORDS):
            return "posting"
        if any(w in low for w in CIRCULAR_WORDS):
            return "circular"
        return "irrelevant"

    @staticmethod
    def _missing(meta: dict) -> bool:
        need = ("posting_id", "scheme") if meta.get("type") == "posting" else ("circular_id", "scheme",
                                                                               "jurisdiction", "effective_date")
        return any(not meta.get(k) for k in need)

    def _llm_read(self, doc: RawDocument) -> dict | None:
        schema = librarian_schema(self.schemes)
        out = validated(self.ctx.llm.complete_json(LIBRARIAN_SYSTEM, doc.body[:6000], schema), schema)
        if out is None:
            return None
        meta = {"type": out["type"], "scheme": "" if out["scheme"] == "unknown" else out["scheme"],
                "jurisdiction": self.ctx.glossary.jurisdiction(out["jurisdiction"]),
                "effective_date": out["effective_date"],
                "supersedes": out["supersedes"], "title_en": out["title_en"]}
        if out["type"] == "posting":
            meta["duties_en"] = out["duties_en"]
            meta["posting_id"] = _slug(out["title_en"]) if out["title_en"] else ""
        else:
            meta["circular_id"] = out["id"]
        return meta

    # ---- extract a record ---------------------------------------------------------
    @staticmethod
    def sentences(body: str) -> str:
        """Lines of a converted file → one sentence per line, "[page N]" markers kept.

        Consecutive lines are joined (a PDF breaks lines where the layout did); a blank
        line (a Word paragraph boundary) or a list item ends the run."""
        out, buf = [], []

        def flush():
            text = " ".join(" ".join(buf).split())
            for s in (s.strip() for s in _SENTENCE.split(text) if s.strip()):
                if s.startswith("|") and out and not _PAGE.match(out[-1]):
                    out[-1] = f"{out[-1]} {s}"  # "Hindi। | English": keep a translation with its sentence
                else:
                    out.append(s)
            buf.clear()

        for line in body.splitlines():
            line = line.strip()
            if _PAGE.match(line):
                flush()
                out.append(line)
            elif not line:
                flush()
            elif line.startswith("- "):  # a list item is its own passage
                flush()
                out.append(line[2:].strip())
            elif line:
                buf.append(line)
        flush()
        return "\n".join(out)

    def on_topic(self, text: str) -> bool:
        low = text.lower()
        for spec in self.ctx.glossary.topics:
            terms = [*spec.get("hi", []), *spec.get("weak_hi", []), *spec.get("en", []),
                     spec.get("label_hi", ""), spec.get("label_en", "")]
            if any(t and t.lower() in low for t in terms):
                return True
        return False

    def circular(self, doc: RawDocument, meta: dict) -> tuple[dict | None, list[str]]:
        pages: list[dict] = []
        page = {"page": 1, "passages": []}
        cid = meta.get("circular_id", "")
        converted = doc.meta.get("_format") in ("pdf", "docx")
        body = self.sentences(doc.body) if converted else doc.body
        for line in (ln.strip() for ln in body.splitlines()):
            if not line:
                continue
            if m := _PAGE.match(line):
                if page["passages"]:
                    pages.append(page)
                page = {"page": int(m.group(1)), "passages": []}
                continue
            hi, _, en = line.partition(" | ")
            n = sum(len(p["passages"]) for p in pages) + len(page["passages"]) + 1
            page["passages"].append({"pid": f"{_slug(cid or doc.doc_id).upper()}-p{n}",
                                     "text_hi": hi.strip(), "text_en": en.strip()})
        if page["passages"]:
            pages.append(page)
        total = sum(len(p["passages"]) for p in pages)
        kept_note = ""
        if converted and total > MAX_CONVERTED_PASSAGES:
            for p in pages:
                p["passages"] = [x for x in p["passages"] if self.on_topic(f"{x['text_hi']} {x['text_en']}")]
            pages = [p for p in pages if p["passages"]]
            kept = sum(len(p["passages"]) for p in pages)
            kept_note = f"; kept {kept} of {total} passages that mention a known topic"
        record = {
            "circular_id": cid, "source": f"INGESTED from {doc.source}"
                      + (f" (converted from {doc.meta['_format'].upper()}{kept_note})" if converted else ""),
            "doc_type": "press_note" if meta["type"] == "press_note" else "circular",
            "scheme": meta.get("scheme", ""), "jurisdiction": self.ctx.glossary.jurisdiction(meta.get("jurisdiction", "")),
            "title_hi": meta.get("title_hi", ""), "title_en": meta.get("title_en", ""),
            "pages": pages,
            **self.dates_and_supersedes(doc, meta, cid),
        }
        return record, self.check_circular(record, doc)

    @staticmethod
    def dates_and_supersedes(doc: RawDocument, meta: dict, cid: str) -> dict:
        """publication_date, effective_date, supersedes and where each came from.

        Precedence: front matter a person wrote (doc.meta) > what the text states explicitly
        ("दिनांक: 15 मार्च 2026", "1 अप्रैल 2026 से प्रभावी", "KP-VP-2024-02 में संशोधन") > the
        LLM's reading > for the publication date only, the effective date."""
        typed = {k: v for k, v in doc.meta.items() if not k.startswith("_")}
        text = {"publication_date": doc_meta.issued_date(doc.body),
                "effective_date": doc_meta.effective_date(doc.body),
                "supersedes": next(iter(doc_meta.amended_circulars(doc.body, cid)), None)}
        out, source = {}, {}
        for key in ("publication_date", "effective_date", "supersedes"):
            for origin, value in (("front matter", typed.get(key)), ("text", text[key]),
                                  ("llm", meta.get(key) if key not in typed else None)):
                if value:
                    out[key], source[key] = value, origin
                    break
        if not out.get("publication_date") and out.get("effective_date"):
            out["publication_date"], source["publication_date"] = out["effective_date"], "effective date"
        return {"publication_date": out.get("publication_date", ""), "effective_date": out.get("effective_date", ""),
                "supersedes": out.get("supersedes"), "metadata_from": source}

    def check_circular(self, rec: dict, doc: RawDocument) -> list[str]:
        problems = []
        if not rec["circular_id"]:
            problems.append("no circular number")
        elif rec["circular_id"] not in doc.body and doc.meta.get("circular_id") != rec["circular_id"]:
            problems.append(f"circular number '{rec['circular_id']}' does not appear in the document")
        if rec["scheme"] not in self.ctx.glossary.schemes:
            problems.append(f"unknown scheme '{rec['scheme']}' (known: {', '.join(self.schemes)})")
        if not rec["jurisdiction"]:
            problems.append("no jurisdiction")
        if not _valid_date(rec["effective_date"]):
            problems.append(f"effective date '{rec['effective_date']}' is not a YYYY-MM-DD date")
        if not rec["pages"]:
            problems.append("no text passages")
        return problems

    def posting(self, doc: RawDocument, meta: dict) -> tuple[dict | None, list[str]]:
        """A job file: Duties, then Behavioural questions ("- हिंदी | English"); a "+" line under a
        behavioural question adds a checklist point: "+ point | keywords: a; b; c | rule: topic"."""
        duties, behavioural, section = [], [], ""
        converted = doc.meta.get("_format") in ("pdf", "docx")  # bullets may have been pictures, not text
        for line in (ln.strip() for ln in doc.body.splitlines()):
            low = line.lower().rstrip(":")
            if low in ("duties", "कर्तव्य", "responsibilities"):
                section = "duties"
                continue
            if low in ("behavioural", "behavioral", "situational", "परिस्थिति"):
                section = "behavioural"
                continue
            if line.startswith("+") and section == "behavioural" and behavioural:
                behavioural[-1].setdefault("checklist", []).append(_checklist_point(line[1:]))
                continue
            if not line.startswith(("-", "*", "•")):
                if converted and section and line and not line.endswith(":") and not _PAGE.match(line):
                    line = f"- {line}"  # a line under a list heading in a converted file is an item
                else:
                    if converted and line.endswith(":"):
                        section = ""  # another heading ends the list
                    continue
            item = line.lstrip("-*• ").strip()
            if section == "behavioural":
                hi, _, en = item.partition(" | ")
                behavioural.append({"qid": f"B{len(behavioural) + 1}", "text_hi": hi.strip(), "text_en": en.strip()})
            else:
                duties.append({"text_en": item})
        if not duties and meta.get("duties_en"):
            duties = [{"text_en": d} for d in meta["duties_en"] if d.strip()]
        record = {
            "posting_id": meta.get("posting_id") or _slug(meta.get("title_en", doc.doc_id)),
            "source": f"INGESTED from {doc.source}",
            "title_en": meta.get("title_en", doc.doc_id), "title_hi": meta.get("title_hi", ""),
            "scheme": meta.get("scheme", ""), "jurisdiction": self.ctx.glossary.jurisdiction(meta.get("jurisdiction", "")),
            "duties": duties, "behavioral": behavioural,
        }
        problems = []
        if record["scheme"] not in self.ctx.glossary.schemes:
            problems.append(f"unknown scheme '{record['scheme']}' (known: {', '.join(self.schemes)})")
        if not duties:
            problems.append("no duties found (list them as '- ...' lines under 'Duties:')")
        return record, problems


def _checklist_point(text: str) -> dict:
    """"Says the worker gets an allowance | keywords: भत्ता; allowance | rule: guaranteed_days" → a point."""
    head, *rest = [p.strip() for p in text.split("|")]
    point: dict = {"point": head}
    for part in rest:
        key, _, val = part.partition(":")
        key = key.strip().lower()
        if key in ("keywords", "keyword", "शब्द"):
            point["keywords"] = [k.strip() for k in val.split(";") if k.strip()]
        elif key in ("rule", "topic"):
            point["topic"] = val.strip()
    return point
