"""Workflow 0: the Librarian catalogues a repository; research and interviews then use the new documents."""

from pathlib import Path

import pytest

from hia.agents import RunContext
from hia.bus import MessageBus
from hia.config import DATA_DIR, Settings
from hia.graphs import run_prepare, run_research
from hia.graphs.ingest import corpus_dirs, run_ingest
from hia.llm import LLMClient, OfflineLLM
from hia.tools.corpus import load_json, load_passages, load_postings
from hia.tools.sources import LocalRepository, RawDocument, WebSource, parse_front_matter

REPO = DATA_DIR / "repository"
CURATED = {load_json(p)["circular_id"] for p in (DATA_DIR / "circulars").glob("*.json")}


def ctx_for(tmp_path: Path, llm=None) -> RunContext:
    return RunContext.create(Settings(), llm or OfflineLLM(), MessageBus(), store_dir=tmp_path)


def test_front_matter_is_parsed_and_comments_dropped():
    meta, body = parse_front_matter("---\ntype: circular   # a note\nscheme: gramin_awas\n---\nपाठ")
    assert meta == {"type": "circular", "scheme": "gramin_awas"} and body == "पाठ"
    assert parse_front_matter("no front matter") == ({}, "no front matter")


def test_offline_ingest_of_the_sample_repository(tmp_path):
    ctx = ctx_for(tmp_path)
    state = run_ingest(ctx, LocalRepository(REPO).documents(), CURATED)
    kinds = {c["doc"]: c["kind"] for c in state["catalogued"]}
    assert kinds == {"housing_assistance_amendment_2026": "circular", "senior_housing_field_officer": "posting"}
    assert [r["doc"] for r in state["rejected"]] == ["pension_note_untagged"]  # needs an LLM or front matter
    assert state["skipped"] == ["cricket_news"]
    reject = next(m for m in ctx.bus.messages if m.kind == "reject")
    assert "set an LLM key" in reject.summary and reject.reply_to  # linked to the classify message


def test_ingested_circular_goes_through_research_and_supersedes(tmp_path):
    ctx = ctx_for(tmp_path)
    run_ingest(ctx, LocalRepository(REPO).documents(), CURATED)
    run_research(ctx, load_passages([DATA_DIR / "circulars", corpus_dirs(tmp_path)[0]]))
    assist = ctx.bank.current("gramin_awas", "assistance_amount")
    assert assist.value == 150000 and assist.circular_id == "KP-GAY-2026-01"
    assert [f.value for f in ctx.bank.history("gramin_awas", "assistance_amount")] == [120000]


def test_ingested_posting_becomes_an_interviewable_job(tmp_path):
    ctx = ctx_for(tmp_path)
    run_ingest(ctx, LocalRepository(REPO).documents(), CURATED)
    run_research(ctx, load_passages([DATA_DIR / "circulars", corpus_dirs(tmp_path)[0]]))
    postings = load_postings([DATA_DIR / "postings", corpus_dirs(tmp_path)[1]])
    job = next(p for p in postings if p["posting_id"] == "senior_housing_field_officer")
    state = run_prepare(ctx, job, postings)
    topics = {q.topic for q in state["questions"] if q.kind == "factual"}
    assert topics == {"assistance_amount", "income_limit", "required_documents"}
    assist = next(q for q in state["questions"] if q.topic == "assistance_amount")
    assert assist.fact_version["value"] == "150,000"  # pinned to the newly ingested circular


@pytest.mark.parametrize("meta, problem", [
    ({"type": "circular", "circular_id": "KP-X-1", "scheme": "made_up", "jurisdiction": "J",
      "effective_date": "2026-01-01"}, "unknown scheme"),
    ({"type": "circular", "circular_id": "KP-X-1", "scheme": "gramin_awas", "jurisdiction": "J",
      "effective_date": "1 April 2026"}, "not a YYYY-MM-DD date"),
    ({"type": "circular", "circular_id": "KP-GAY-2024-07", "scheme": "gramin_awas", "jurisdiction": "J",
      "effective_date": "2026-01-01"}, "already in the curated"),
    ({"type": "posting", "posting_id": "p", "scheme": "gramin_awas"}, "no duties found"),
])
def test_rules_reject_bad_records(tmp_path, meta, problem):
    doc = RawDocument(doc_id="d", source="test", meta=meta, body="परिपत्र KP-X-1 KP-GAY-2024-07 पाठ")
    state = run_ingest(ctx_for(tmp_path), [doc], CURATED)
    assert state["rejected"] and any(problem in p for p in state["rejected"][0]["problems"])


class CataloguingLLM(LLMClient):
    name = "fake"
    max_failures = 10**6

    def __init__(self, out):
        self.out = out

    def _request(self, system, user, schema):
        return self.out if "duties_en" in schema["properties"] else None


def test_llm_reads_an_untagged_document_and_rules_check_it(tmp_path):
    body = (REPO / "pension_note_untagged.txt").read_text(encoding="utf-8")
    good = {"type": "circular", "id": "", "scheme": "vriddha_pension", "jurisdiction": "Kalpanik Pradesh",
            "effective_date": "2026-07-01", "supersedes": "", "title_en": "", "duties_en": []}
    state = run_ingest(ctx_for(tmp_path, CataloguingLLM(good)), [RawDocument("n", "t", {}, body)], CURATED)
    # The LLM found no circular number, so the rules still refuse to catalogue it rather than invent one.
    assert state["rejected"] and "no circular number" in state["rejected"][0]["problems"]
    invented = {**good, "id": "KP-VP-2099-99"}
    state = run_ingest(ctx_for(tmp_path / "b", CataloguingLLM(invented)), [RawDocument("n", "t", {}, body)], CURATED)
    assert any("does not appear in the document" in p for p in state["rejected"][0]["problems"])


def test_llm_extracts_a_posting_without_front_matter(tmp_path):
    out = {"type": "posting", "id": "", "scheme": "vriddha_pension", "jurisdiction": "Kalpanik Pradesh",
           "effective_date": "", "supersedes": "", "title_en": "Pension Field Assistant",
           "duties_en": ["Explain the monthly pension amount", "Verify the minimum age of applicants"]}
    doc = RawDocument("ad", "t", {}, "पेंशन सहायक की भर्ती। पेंशन राशि समझाना, आयु की जाँच करना।")
    state = run_ingest(ctx_for(tmp_path, CataloguingLLM(out)), [doc], CURATED)
    [c] = state["catalogued"]
    job = load_json(Path(c["path"]))
    assert job["posting_id"] == "pension_field_assistant" and len(job["duties"]) == 2


def test_web_search_is_a_documented_next_step():
    from hia.tools.sources import SearchProvider
    with pytest.raises(NotImplementedError, match="SEARCH_API_KEY"):
        SearchProvider().search("gram rozgar sahayak recruitment")


# ---- WebSource: allowlisted fetching (no network: a fake fetcher) ------------------------
from hia.tools.sources import allowed_url, html_to_text  # noqa: E402


@pytest.mark.parametrize("url, ok", [
    ("https://pmayg.nic.in/netiay/home.aspx", True),
    ("https://rural.gov.in/en/scheme", True),
    ("http://pmayg.nic.in/", False),             # not https
    ("https://nic.in.example.com/", False),      # suffix trick
    ("https://example.com/nic.in", False),       # path trick
    ("https://notgov.in/", False),               # not a subdomain of gov.in
])
def test_only_https_official_domains_are_allowed(url, ok):
    assert (allowed_url(url) is None) == ok


def test_html_text_keeps_content_drops_scripts():
    text = html_to_text("<html><head><script>steal()</script><style>x{}</style></head>"
                        "<body><nav>menu</nav><h1>योजना</h1><p>सहायता ₹1,20,000</p></body></html>")
    assert text.splitlines() == ["योजना", "सहायता ₹1,20,000"]


def test_web_source_fetches_records_provenance_and_reports_problems():
    pages = {"https://a.nic.in/guide": (b"<p>\xe0\xa4\xaf\xe0\xa5\x8b\xe0\xa4\x9c\xe0\xa4\xa8\xe0\xa4\xbe</p>", "text/html"),
             "https://b.gov.in/empty": (b"<script>only()</script>", "text/html")}

    def fake(url):
        if url not in pages:
            raise OSError("404")
        return pages[url]
    web = WebSource(["https://a.nic.in/guide", "https://b.gov.in/empty", "https://c.nic.in/x",
                     "https://evil.example/x"], fetch=fake, today="2026-11-29")
    [doc] = web.documents()
    assert doc.meta == {"source_url": "https://a.nic.in/guide", "fetched": "2026-11-29"} and doc.body == "योजना"
    problems = {p["url"]: p["problem"] for p in web.problems}
    assert "no text found" in problems["https://b.gov.in/empty"]
    assert "404" in problems["https://c.nic.in/x"]
    assert "allowlist" in problems["https://evil.example/x"]


def test_fetched_documents_without_metadata_are_rejected_offline(tmp_path):
    web = WebSource(["https://a.nic.in/guide"], fetch=lambda u: (b"<p>\xe0\xa4\xaf\xe0\xa5\x8b\xe0\xa4\x9c\xe0\xa4\xa8\xe0\xa4\xbe</p>", "text/html"))
    state = run_ingest(ctx_for(tmp_path), web.documents(), CURATED)
    assert state["rejected"] and "no circular number" in state["rejected"][0]["problems"]
