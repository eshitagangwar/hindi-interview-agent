"""Document sources the Librarian can pull from.

* LocalRepository — a folder of .txt / .md files (default: data/repository/).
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
* SearchProvider — next step: finding URLs needs a search API key.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class RawDocument:
    doc_id: str           # file stem or URL
    source: str           # where it came from (path or URL)
    meta: dict = field(default_factory=dict)  # front matter, if any
    body: str = ""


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


class LocalRepository:
    """A folder of text documents (the 'repository' to research)."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def documents(self) -> list[RawDocument]:
        docs = []
        for path in sorted([*self.folder.glob("*.txt"), *self.folder.glob("*.md")]):
            if path.name.lower() in ("readme.md", "readme.txt"):
                continue
            meta, body = parse_front_matter(path.read_text(encoding="utf-8"))
            docs.append(RawDocument(doc_id=path.stem, source=str(path), meta=meta, body=body))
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


def pdf_to_text(data: bytes) -> str:
    """Text of a PDF with "[page N]" markers (needs `pip install pypdf`; scanned PDFs need OCR — next step)."""
    import io
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(data))
    pages = []
    for n, page in enumerate(reader.pages, start=1):
        text = "\n".join(" ".join(line.split()) for line in (page.extract_text() or "").splitlines() if line.strip())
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

    Finding URLs (web *search*) needs a search API and is a next step: see SearchProvider.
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
                                    meta={"source_url": url, "fetched": self.today}, body=body))
        return docs


class SearchProvider:
    """NEXT STEP: find candidate URLs for a query (job postings, scheme guidelines).

    Plug in a search API (set SEARCH_API_KEY in .env), keep only results on
    OFFICIAL_DOMAINS, and pass them to WebSource. Not built: there is no key yet.
    For now, list URLs in data/repository/web_sources.txt and run
    `python -m hia.cli ingest --url-file data/repository/web_sources.txt`.
    """

    def search(self, query: str) -> list[str]:
        raise NotImplementedError("web search needs a search API key (SEARCH_API_KEY); see docs/ROADMAP.md")
