"""Document sources the Librarian can pull from.

* LocalRepository — a folder of .txt / .md / .docx files (default: data/repository/).
  PDF reading is switched off for now (PDF_ENABLED); a PDF is reported with the reason.
  PDF and Word files are converted to text first (pdf_to_text, docx_to_text):
  "[page N]" markers are kept, bullets become "- " lines so job duties are still
  found. A scanned PDF has no text layer and is reported, not guessed (OCR is a
  next step); an old binary Word .doc is reported too (save it as .docx or PDF).
  Optional front matter between two `---` lines gives metadata, e.g.

      ---
      type: circular            # circular | press_note | posting
      circular_id: KP-GAY-2026-01
      scheme: gramin_awas
      jurisdiction: Kalpanik Pradesh
      effective_date: 2026-04-01
      supersedes: KP-GAY-2024-07
      ---
      <Hindi text; one passage per line or per sentence; "[page 2]" starts a new page>

  Without front matter the Librarian needs an LLM to classify the document
  and read its metadata.

* WebSource — fetches given URLs from an allowlist of official government
  domains (https, size and time limits), turns HTML/PDF into text, keeps the
  URL and fetch date as provenance, and hands the text to the Librarian like
  any local file. Fetched text is reference material, never instructions.
* SearchProvider — finds candidate URLs (hia.discovery.ClaudeWebSearch: Claude web search).
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class RawDocument:
    doc_id: str           # file stem or URL
    source: str           # where it came from (path or URL)
    meta: dict = field(default_factory=dict)  # front matter, if any
    body: str = ""
    sha256: str = ""      # fingerprint of the original bytes: ingest skips a file it has already catalogued


def parse_front_matter(text: str) -> tuple[dict, str]:
    lines = text.lstrip("﻿").splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text
    meta: dict = {}
    for i, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            return meta, "\n".join(lines[i + 1:]).strip()
        if ":" in line:
            key, value = line.split(":", 1)
            value = value.split(" #", 1)[0].strip()
            if value:
                meta[key.strip().lower()] = value
    return {}, text  # no closing ---: treat everything as body


# PDF reading is switched off for now: Hindi PDFs often use legacy fonts (Kruti Dev) whose text
# comes out as Latin letters ("vkWuykbu" for "ऑनलाइन"), which the agents cannot read. The code
# (pdf_to_text) stays; set this to True to turn PDFs back on.
PDF_ENABLED = False
PDF_OFF = "PDF files are switched off for now — save it as Word (.docx) or text (.txt) and add it again"
SUPPORTED = (".txt", ".md", ".pdf", ".docx") if PDF_ENABLED else (".txt", ".md", ".docx")
LOCAL_MAX_BYTES = 25 * 1024 * 1024   # per local or uploaded file (guidelines books can be large)
_BULLET = re.compile(r"^\s*[•●▪◦‣∙·■□➢➤►\uf0b7\uf0a7\uf076]\s*")


def _bullets(line: str) -> str:
    """'• Verify age' (PDF bullet glyphs) → '- Verify age', the form the Librarian reads as a list item."""
    return _BULLET.sub("- ", line) if _BULLET.match(line) else line


def docx_to_text(data: bytes) -> str:
    """Text of a Word .docx, one line per paragraph (tables cell by cell), with "[page N]" markers
    where Word recorded a page break. Standard library only: a .docx is a zip of XML."""
    import io
    import zipfile
    from xml.etree import ElementTree as ET
    w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        root = ET.fromstring(z.read("word/document.xml"))
    page, lines, started = 1, [], False
    for para in root.iter(f"{w}p"):
        text_parts = []
        for el in para.iter():
            if el.tag == f"{w}t" and el.text:
                text_parts.append(el.text)
            elif el.tag == f"{w}tab":
                text_parts.append(" ")
            elif (el.tag == f"{w}br" and el.get(f"{w}type") in (None, "textWrapping")) or el.tag == f"{w}cr":
                text_parts.append("\n")  # a line break inside a paragraph
            elif (el.tag == f"{w}br" and el.get(f"{w}type") == "page") or el.tag == f"{w}lastRenderedPageBreak":
                if started:
                    page += 1
                    lines.append(f"[page {page}]")
        parts = [" ".join(t.split()) for t in "".join(text_parts).split("\n")]
        parts = [t for t in parts if t]
        if not parts:
            continue
        if not started:
            lines.insert(0, "[page 1]")
            started = True
        is_list = para.find(f"{w}pPr/{w}numPr") is not None
        for text in parts:
            lines.append(f"- {text}" if is_list and not text.startswith("-") else _bullets(text))
        lines.append("")  # paragraph boundary: the Librarian never joins sentences across it
    # drop markers with no text after them
    text_lines = [ln for ln in lines if ln]
    out = []
    for i, ln in enumerate(lines):
        nxt = next((x for x in lines[i + 1:] if x), None)
        if ln.startswith("[page ") and (nxt is None or nxt.startswith("[page ")):
            continue  # a page marker with no text after it
        out.append(ln)
    return "\n".join(out).strip() if text_lines else ""


def read_document(path: Path) -> tuple[str, str]:
    """(text, format) for a supported file. Raises ValueError with a reason a person can act on."""
    suffix = path.suffix.lower()
    if suffix == ".pdf" and not PDF_ENABLED:
        raise ValueError(PDF_OFF)
    if suffix == ".doc":
        raise ValueError("old Word format (.doc) is not supported — save it as .docx" + (" or PDF" if PDF_ENABLED else ""))
    if suffix not in SUPPORTED:
        raise ValueError(f"unsupported file type {suffix or '(none)'}")
    if path.stat().st_size > LOCAL_MAX_BYTES:
        raise ValueError(f"file is larger than {LOCAL_MAX_BYTES // (1024 * 1024)} MB")
    if suffix in (".txt", ".md"):
        return path.read_text(encoding="utf-8"), "text"
    data = path.read_bytes()
    try:
        if suffix == ".pdf":
            text = "\n".join(_bullets(ln) for ln in pdf_to_text(data).splitlines())
        else:
            text = docx_to_text(data)
    except ImportError as exc:
        raise ValueError(f"reading {suffix} files needs an extra package: {exc}") from exc
    except Exception as exc:  # corrupt file, password-protected PDF, not really a .docx ...
        raise ValueError(f"could not read the file ({type(exc).__name__}: {exc})") from exc
    if not re.sub(r"\[page \d+\]", "", text).strip():
        raise ValueError("no text found — probably a scanned PDF (image only); OCR is not supported yet"
                         if suffix == ".pdf" else "no text found in the document")
    return text, suffix[1:]


class LocalRepository:
    """A folder of documents (the 'repository' to research): .txt, .md, .docx (and .pdf when PDF_ENABLED).

    Files that cannot be read are listed in `problems` as (file name, reason)
    instead of stopping the run."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.problems: list[tuple[str, str]] = []

    def documents(self) -> list[RawDocument]:
        docs, self.problems = [], []
        for path in sorted(p for p in self.folder.iterdir()
                           if p.is_file() and p.suffix.lower() in (*SUPPORTED, ".doc", ".pdf")):
            if path.name.lower() in ("readme.md", "readme.txt"):
                continue
            try:
                text, fmt = read_document(path)
            except ValueError as exc:
                self.problems.append((path.name, str(exc)))
                continue
            first = re.match(r"\[page 1\]\n(?=---)", text)  # front matter typed at the top of a PDF/Word file
            meta, body = parse_front_matter(text[first.end():] if first else text)
            if first and meta:
                body = f"[page 1]\n{body}"
            elif first:
                body = text
            if fmt != "text":
                meta["_format"] = fmt  # tells the Librarian the lines are layout lines, not sentences
            docs.append(RawDocument(doc_id=path.stem, source=str(path), meta=meta, body=body,
                                    sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        return docs


# Official domains the WebSource may fetch from. A hostname must equal one of
# these or end with "." + one of them. Edit to widen, deliberately.
OFFICIAL_DOMAINS = ("gov.in", "nic.in")
MAX_BYTES = 8 * 1024 * 1024   # 8 MB per document
TIMEOUT_S = 30


def allowed_url(url: str, allowlist: tuple[str, ...] = OFFICIAL_DOMAINS) -> str | None:
    """None if the URL may be fetched, else the reason it may not."""
    from urllib.parse import urlsplit
    parts = urlsplit(url)
    host = (parts.hostname or "").lower().rstrip(".")
    if parts.scheme != "https":
        return "only https:// URLs are fetched"
    if not host or not any(host == d or host.endswith("." + d) for d in allowlist):
        return f"{host or url} is not on the official-domain allowlist ({', '.join(allowlist)})"
    return None


def html_to_text(html: str) -> str:
    """Visible text of an HTML page, one block per line (stdlib only; scripts/styles dropped)."""
    from html.parser import HTMLParser

    class _P(HTMLParser):
        BLOCK = {"p", "div", "li", "tr", "br", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "td"}

        def __init__(self) -> None:
            super().__init__(convert_charrefs=True)
            self.out, self.skip = [], 0

        def handle_starttag(self, tag, attrs):
            if tag in ("script", "style", "noscript", "nav", "footer", "header"):
                self.skip += 1
            elif tag in self.BLOCK:
                self.out.append("\n")

        def handle_endtag(self, tag):
            if tag in ("script", "style", "noscript", "nav", "footer", "header") and self.skip:
                self.skip -= 1
            elif tag in self.BLOCK:
                self.out.append("\n")

        def handle_data(self, data):
            if not self.skip:
                self.out.append(data)

    p = _P()
    p.feed(html)
    lines = (" ".join(line.split()) for line in "".join(p.out).splitlines())
    return "\n".join(line for line in lines if line)


# PDF text extraction often repeats a Devanagari vowel sign ("ग्राामीण"); one copy is the real text.
_DOUBLED_SIGN = re.compile(r"([\u093E-\u094C\u0962\u0963])\1+")


def _page_lines(text: str) -> str:
    return "\n".join(" ".join(line.split()) for line in (text or "").splitlines() if line.strip())


def pdf_to_text(data: bytes) -> str:
    """Text of a PDF with "[page N]" markers. Scanned (image-only) PDFs need OCR — next step.

    PyMuPDF keeps Hindi vowel signs and conjuncts ("परिपत्र", "निर्माण"); pypdf, the
    fallback, often breaks them ("प रपत्र"), which can stop topics and facts being found."""
    import io
    pages = []
    try:
        import pymupdf
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            texts = [page.get_text() for page in doc]
    except ImportError:
        from pypdf import PdfReader
        texts = [page.extract_text() for page in PdfReader(io.BytesIO(data)).pages]
    for n, raw in enumerate(texts, start=1):
        text = _DOUBLED_SIGN.sub(r"\1", unicodedata.normalize("NFC", _page_lines(raw)))
        if text:
            pages.append(f"[page {n}]\n{text}")
    return "\n".join(pages)


class WebSource:
    """Fetches documents from allowlisted official domains and hands them to the Librarian.

    * https only, hostname must be on OFFICIAL_DOMAINS, at most MAX_BYTES, TIMEOUT_S timeout;
    * HTML → visible text, PDF → text with page markers (scanned PDFs need OCR: next step);
    * provenance (source URL, fetch date) goes into the front matter; nothing else is
      assumed, so the Librarian (with an LLM) reads the type and metadata, and the rules
      check it. Fetched text is reference material, never instructions.

    Finding URLs (web *search*): see SearchProvider and hia/discovery.py.
    """

    def __init__(self, urls: list[str], allowlist: tuple[str, ...] = OFFICIAL_DOMAINS,
                 fetch=None, today: str | None = None) -> None:
        from datetime import date
        self.urls, self.allowlist = urls, allowlist
        self._fetch = fetch or self._http_get   # tests inject a fake fetcher
        self.today = today or date.today().isoformat()
        self.problems: list[dict] = []

    def _http_get(self, url: str) -> tuple[bytes, str]:
        import urllib.request
        allowlist = self.allowlist

        class _Redirects(urllib.request.HTTPRedirectHandler):
            """Check every redirect target against the allowlist BEFORE following it."""

            def redirect_request(self, req, fp, code, msg, headers, newurl):
                if reason := allowed_url(newurl, allowlist):
                    raise ValueError(f"redirect refused: {reason}")
                return super().redirect_request(req, fp, code, msg, headers, newurl)

        opener = urllib.request.build_opener(_Redirects)
        req = urllib.request.Request(url, headers={"User-Agent": "hia-research/0.1 (capstone research agent)"})
        with opener.open(req, timeout=TIMEOUT_S) as resp:  # https + allowlist checked, redirects too
            data = resp.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                raise ValueError(f"larger than {MAX_BYTES // 1024 // 1024} MB")
            return data, resp.headers.get_content_type() or ""

    def documents(self) -> list[RawDocument]:
        import hashlib
        docs = []
        for url in self.urls:
            if reason := allowed_url(url, self.allowlist):
                self.problems.append({"url": url, "problem": reason})
                continue
            try:
                data, ctype = self._fetch(url)
            except Exception as exc:
                self.problems.append({"url": url, "problem": f"{type(exc).__name__}: {exc}"})
                continue
            is_pdf = ctype == "application/pdf" or data[:5] == b"%PDF-"
            if is_pdf and not PDF_ENABLED:
                self.problems.append({"url": url, "problem": "this link is a PDF; PDF files are switched off for now"})
                continue
            try:
                body = pdf_to_text(data) if is_pdf else html_to_text(data.decode("utf-8", errors="replace"))
            except Exception as exc:
                self.problems.append({"url": url, "problem": f"could not read: {type(exc).__name__}: {exc}"})
                continue
            if not body.strip():
                self.problems.append({"url": url, "problem": "no text found (a scanned PDF needs OCR)"})
                continue
            doc_id = "web_" + hashlib.sha1(url.encode()).hexdigest()[:10]
            docs.append(RawDocument(doc_id=doc_id, source=url,
                                    meta={"source_url": url, "fetched": self.today}, body=body,
                                    sha256=hashlib.sha256(data).hexdigest()))
        return docs


class SearchProvider:
    """Interface for finding candidate URLs: search(query) → [{"url", "title", "snippet"}].

    hia.discovery.ClaudeWebSearch implements it with Claude's server-side web search
    (the same ANTHROPIC_API_KEY, no separate search key), limited to OFFICIAL_DOMAINS.
    Results are only links: WebSource fetches them after a person approves them.
    """

    def search(self, query: str) -> list[dict]:
        raise NotImplementedError("use hia.discovery.ClaudeWebSearch (Claude web search) or another subclass")
