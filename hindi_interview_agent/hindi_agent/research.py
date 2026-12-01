"""Research flow: controlled fetching, extraction, verification, publication."""

from datetime import date
import ipaddress
import socket
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener, HTTPSHandler

from .models import AgentError, clean_text, fact_from, identifier

MAX_DOCUMENT_BYTES = 2_000_000


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise AgentError("Redirected source URL requires explicit review.")


def official_url(url):
    try:
        parsed = urlsplit(url)
        host = (parsed.hostname or "").lower()
        if parsed.scheme != "https" or parsed.port not in (None, 443) or parsed.username or parsed.password:
            raise AgentError("Only direct HTTPS government sources are allowed.")
        if not any(host.endswith("." + suffix) for suffix in ("gov.in", "nic.in")):
            raise AgentError("Source host must be an approved gov.in or nic.in subdomain.")
        if parsed.fragment:
            raise AgentError("Use the source URL without a fragment.")
        return host
    except ValueError as error:
        raise AgentError("Invalid source URL.") from error


def fetch_public_text(url):
    host = official_url(url)
    addresses = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    if not addresses or any(not ipaddress.ip_address(entry[4][0]).is_global for entry in addresses):
        raise AgentError("Source hostname did not resolve exclusively to public addresses.")
    opener = build_opener(ProxyHandler({}), NoRedirect(), HTTPSHandler())
    request = Request(url, headers={"User-Agent": "HindiInterviewCapstone/0.1"})
    try:
        with opener.open(request, timeout=10) as response:
            payload = response.read(MAX_DOCUMENT_BYTES + 1)
            if len(payload) > MAX_DOCUMENT_BYTES:
                raise AgentError("Document exceeds the 2 MB import limit.")
            content_type = response.headers.get_content_type()
            if content_type == "application/pdf":
                try:
                    from io import BytesIO
                    from pypdf import PdfReader
                except ImportError as error:
                    raise AgentError("Install PDF dependencies with pip install -e '.[pdf]'.") from error
                return [(page.extract_text() or "") for page in PdfReader(BytesIO(payload)).pages]
            if content_type != "text/plain":
                raise AgentError("Import a direct text or text-extractable PDF document.")
            return [payload.decode(response.headers.get_content_charset() or "utf-8")]
    except AgentError:
        raise
    except Exception:
        raise AgentError("Source could not be downloaded or decoded.") from None


class ResearchAgent:
    def __init__(self, store, verifier, backend=None):
        self.store = store
        self.verifier = verifier
        self.backend = backend

    def ingest_bundle(self, bundle, trusted_fixture=False):
        if not isinstance(bundle, dict):
            raise AgentError("A corpus bundle must be a JSON object.")
        sources = bundle.get("sources", [])
        records = bundle.get("facts", [])
        if not isinstance(sources, list) or not all(isinstance(s, dict) for s in sources):
            raise AgentError("Sources must be an array of source objects.")
        if not isinstance(records, list) or not all(isinstance(f, dict) for f in records):
            raise AgentError("Facts must be an array of fact objects.")
        facts = [fact_from(item) for item in records]
        if not sources or not facts or len(sources) > 200 or len(facts) > 1000:
            raise AgentError("Import requires 1-200 sources and 1-1000 proposed facts.")
        by_id = {}
        for source in sources:
            identifier(source["id"])
            if source["id"] in by_id:
                raise AgentError("Duplicate source ID.")
            by_id[source["id"]] = source
            if source.get("synthetic"):
                if not trusted_fixture:
                    raise AgentError("Synthetic sources require the explicit --synthetic import option.")
            else:
                official_url(source["url"])
            if not isinstance(source.get("pages"), list) or not source["pages"]:
                raise AgentError("Each source needs original page text.")
            for page in source["pages"]:
                clean_text(page, MAX_DOCUMENT_BYTES)
        approved = []
        rejected = []
        for fact in facts:
            source = by_id.get(fact.source_id)
            reason = self.verifier.verify_fact(fact, source, trusted_fixture)
            self.store.stage(fact, reason or "Awaiting publication.")
            if reason:
                rejected.append({"id": fact.id, "reason": reason})
            else:
                approved.append(fact)
        # All verified facts and source snapshots are committed together.
        self.store.publish_bundle(sources, approved)
        self.store.audit("researcher", "import", "complete",
                         f"approved={len(approved)} pending_review={len(rejected)}")
        return {"approved": len(approved), "pending_review": rejected}

    def extract_from_source(self, url, source_id, scheme, jurisdiction, effective_date, published_date):
        if self.backend is None:
            raise AgentError("Automatic extraction requires --backend crewai.")
        for value in (source_id, scheme, jurisdiction):
            identifier(value)
        date.fromisoformat(effective_date)
        date.fromisoformat(published_date)
        pages = fetch_public_text(url)
        source = {"id": source_id, "url": url, "title": source_id, "synthetic": False,
                  "language": "hi", "pages": pages}
        response = self.backend.json(
            "researcher",
            'Return {"facts": [...]} with one atomic rule per fact. Fields must match FACT_SCHEMA. '
            "quote must be an exact substring of the stated source page, keeping conditions and exceptions. "
            "Do not infer values. Leave supersedes null unless an explicit replacement appears in the quote. "
            "Use unique version IDs and stable rule IDs. Do not set aliases for unreviewed text.",
            {"source": source, "scheme": scheme, "jurisdiction": jurisdiction,
             "effective_date": effective_date, "published_date": published_date,
             "FACT_SCHEMA": {
                 "id": "unique-rule-version", "rule": "stable_rule_id", "source_id": source_id,
                 "page": 1, "quote": "verbatim Hindi passage", "scheme": scheme,
                 "jurisdiction": jurisdiction, "effective_date": effective_date,
                 "published_date": published_date, "topic": "income",
                 "question_hi": "प्रश्न", "reference_en": "Supported English reference",
                 "value": None, "unit": "", "operator": "", "supersedes": None, "aliases": [],
             }}, timeout=30,
        )
        return self.ingest_bundle({"sources": [source], "facts": response.get("facts", [])})
