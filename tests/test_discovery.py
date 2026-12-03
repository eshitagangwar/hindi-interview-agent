"""New job → find related circulars on official sites. No network and no paid calls: fakes only."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from hia import discovery
from hia.agents import RunContext
from hia.bus import MessageBus
from hia.config import Settings
from hia.discovery import ClaudeWebSearch, discover, fetch_approved, gaps, queries, results_from
from hia.graphs.ingest import run_ingest
from hia.llm import OfflineLLM
from hia.tools.sources import RawDocument

MGNREGA_JOB = {
    "posting_id": "gram_rozgar_sahayak_test", "title_en": "Gram Rozgar Sahayak", "scheme": "mgnrega",
    "jurisdiction": "Jharkhand",
    "duties": [{"text_en": "Explain the guaranteed days of work in a year"},
               {"text_en": "Issue job cards within the time limit"},
               {"text_en": "Maintain muster rolls at the worksite"}],
}
CIRCULAR = """---
type: circular
circular_id: MGNREGA-TEST-2026-01
scheme: mgnrega
jurisdiction: India
effective_date: 2026-04-01
---
प्रत्येक ग्रामीण परिवार को एक वित्तीय वर्ष में 100 दिन के काम की गारंटी है।
"""


class FakeSearch:
    def __init__(self, hits=None, fail=False):
        self.hits, self.fail, self.queries = hits or [], fail, []

    def search(self, query):
        self.queries.append(query)
        if self.fail:
            raise RuntimeError("network down")
        return self.hits


HITS = [{"url": "https://nrega.nic.in/circular_100_days.pdf", "title": "Circular: 100 days", "snippet": "100 दिन"},
        {"url": "https://rural.gov.in/en/mgnrega-guidelines", "title": "Guidelines", "snippet": ""},
        {"url": "https://example.com/blog", "title": "A blog", "snippet": ""},          # not official
        {"url": "http://nrega.nic.in/old", "title": "Plain http", "snippet": ""}]         # not https


@pytest.fixture()
def ctx(tmp_path) -> RunContext:
    return RunContext.create(Settings(), OfflineLLM(), MessageBus(), store_dir=tmp_path / "store")


# ---- what is missing, and what to search for ------------------------------------------------------
def test_gaps_are_duties_without_a_current_fact(ctx):
    got = gaps(ctx, MGNREGA_JOB)
    assert [g["topic"] for g in got] == ["guaranteed_days", "job_card_issue_days", None]
    assert got[2]["why"] == "no glossary topic for this duty"


def test_queries_use_only_the_posting_and_are_capped(ctx):
    qs = queries(ctx, MGNREGA_JOB, gaps(ctx, MGNREGA_JOB))
    assert qs[0]["query"].startswith("MGNREGA") and "Jharkhand" in qs[0]["query"]
    assert qs[2]["query"].endswith("Maintain muster rolls at the worksite guidelines circular Jharkhand")
    many = [{"duty": f"d{i}", "topic": None, "why": ""} for i in range(10)]
    assert len(queries(ctx, MGNREGA_JOB, many)) == discovery.MAX_QUERIES


# ---- when it does not search ------------------------------------------------------------------------
def test_fictional_scheme_is_not_searched(ctx):
    posting = json.loads((discovery.Path(__file__).parents[1] / "data/postings/pension_field_officer.json")
                         .read_text(encoding="utf-8"))
    search = FakeSearch(HITS)
    d = discover(ctx, posting, search)
    assert "fictional scheme" in d.stopped and search.queries == []


def test_no_search_when_every_duty_is_covered(ctx):
    covered = {**MGNREGA_JOB, "duties": []}
    search = FakeSearch(HITS)
    assert "nothing to look for" in discover(ctx, covered, search).stopped and search.queries == []


def test_no_provider_offline(ctx):
    provider, why = discovery.search_provider(ctx)
    assert provider is None and "LLM_PROVIDER=claude" in why
    assert discover(ctx, MGNREGA_JOB, None).stopped == "web search is not available"


# ---- searching ---------------------------------------------------------------------------------
def test_discover_keeps_official_https_links_once_and_saves_them(ctx):
    search = FakeSearch(HITS)
    d = discover(ctx, MGNREGA_JOB, search)
    assert len(search.queries) == 3
    assert [c.url for c in d.candidates] == [HITS[0]["url"], HITS[1]["url"]]   # deduped across queries
    assert d.candidates[0].topic == "guaranteed_days"
    saved = discovery.load(ctx.store_dir, MGNREGA_JOB["posting_id"])
    assert [c.url for c in saved.candidates] == [c.url for c in d.candidates]
    kinds = [m.kind for m in ctx.bus.messages]
    assert kinds.count("search") == 3 and kinds.count("search_results") == 3


def test_a_failed_search_is_reported_not_raised(ctx):
    d = discover(ctx, MGNREGA_JOB, FakeSearch(fail=True))
    assert d.candidates == [] and len(d.problems) == 3 and "network down" in d.problems[0]


# ---- approve → fetch → ingest -------------------------------------------------------------------
def test_approved_links_are_fetched_ingested_and_not_offered_again(ctx):
    d = discover(ctx, MGNREGA_JOB, FakeSearch(HITS))
    pages = {HITS[0]["url"]: (CIRCULAR.encode(), "text/plain")}

    def fetch(url):
        if url not in pages:
            raise OSError("404")
        return pages[url]

    docs, d = fetch_approved(ctx, d, [HITS[0]["url"], HITS[1]["url"]], fetch=fetch)
    assert len(docs) == 1 and docs[0].meta["found_for_posting"] == MGNREGA_JOB["posting_id"]
    assert [c.status for c in d.candidates] == ["fetched", "not fetched: OSError: 404"]
    assert (ctx.store_dir / "corpus" / "web_cache" / f"{docs[0].doc_id}.txt").exists()
    offline = run_ingest(ctx, docs, set())  # a web page has no front matter: offline, the Librarian can't read it
    assert offline["rejected"] and not offline["catalogued"]
    docs[0].meta.update(type="circular", circular_id="MGNREGA-TEST-2026-01", scheme="mgnrega",
                        jurisdiction="India", effective_date="2026-04-01")   # what the Claude Librarian reads
    docs[0].body = CIRCULAR.split("---\n", 2)[2]
    state = run_ingest(ctx, docs, set())
    assert len(state["catalogued"]) == 1
    record = next((ctx.store_dir / "corpus" / "circulars").glob("*.json")).read_text(encoding="utf-8")
    assert HITS[0]["url"] in record
    again = discover(ctx, {**MGNREGA_JOB, "posting_id": "another_job"}, FakeSearch(HITS))
    assert again.candidates[0].status == "already ingested"


def test_unapproved_links_are_never_fetched(ctx):
    d = discover(ctx, MGNREGA_JOB, FakeSearch(HITS))
    calls = []
    docs, _ = fetch_approved(ctx, d, ["https://nrega.nic.in/not-a-candidate.pdf"],
                             fetch=lambda u: calls.append(u) or (b"", ""))
    assert docs == [] and calls == []


# ---- the new-job trigger: only NEW postings --------------------------------------------------------
def test_a_built_in_job_is_a_duplicate_not_a_new_job(ctx):
    doc = RawDocument("jd", "jd.txt", {"type": "posting", "posting_id": "housing_field_officer",
                                       "scheme": "gramin_awas", "jurisdiction": "Kalpanik Pradesh"},
                      "Duties:\n- Verify applicants' household income eligibility\n", sha256="x" * 64)
    state = run_ingest(ctx, [doc], set())
    assert state["catalogued"] == [] and "built-in jobs" in state["duplicates"][0]["reason"]
    assert discovery.new_postings(state) == []


# ---- the Claude web search adapter (fake client) -------------------------------------------------------
def response(stop="end_turn", urls=("https://nrega.nic.in/a.pdf",), cite=None, error=False):
    result = ({"type": "web_search_tool_result", "content": {"type": "web_search_tool_result_error",
                                                                "error_code": "max_uses_exceeded"}} if error else
              {"type": "web_search_tool_result",
               "content": [{"type": "web_search_result", "url": u, "title": f"T {u}"} for u in urls]})
    text = {"type": "text", "text": "x", "citations": [{"url": urls[0], "cited_text": cite}] if cite else None}
    return SimpleNamespace(stop_reason=stop, content=[{"type": "server_tool_use"}, result, text])


def test_results_from_reads_hits_and_cited_snippets_and_ignores_errors():
    got = results_from(response(urls=("https://nrega.nic.in/a.pdf", "https://evil.example.com/x"), cite="100 days"))
    assert got == [{"url": "https://nrega.nic.in/a.pdf", "title": "T https://nrega.nic.in/a.pdf",
                    "snippet": "100 days"}]
    assert results_from(response(error=True)) == []


def test_claude_search_restricts_domains_and_resumes_paused_turns():
    calls = []
    replies = iter([response(stop="pause_turn", urls=("https://nrega.nic.in/p.pdf",)), response()])

    class Messages:
        def create(self, **kw):
            calls.append(kw)
            return next(replies)

    s = ClaudeWebSearch(client=SimpleNamespace(messages=Messages()), model="claude-opus-5-5")
    hits = s.search("MGNREGA guaranteed days")
    [tool] = calls[0]["tools"]
    assert tool["type"] == "web_search_20260209" and tool["allowed_domains"] == ["gov.in", "nic.in"]
    assert len(calls) == 2 and calls[1]["messages"][1]["role"] == "assistant"   # resumed, no extra user turn
    assert [h["url"] for h in hits] == ["https://nrega.nic.in/a.pdf"]
