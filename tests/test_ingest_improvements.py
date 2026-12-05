"""Workflow 0 improvements: dates and amended circulars read from the text, and duplicate files."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from hia.agents import RunContext
from hia.agents.librarian import LibrarianAgent
from hia.bus import MessageBus
from hia.config import Settings
from hia.graphs.ingest import corpus_dirs, run_ingest
from hia.llm import OfflineLLM
from hia.tools import doc_meta
from hia.tools.sources import PDF_ENABLED, LocalRepository, RawDocument

FIX = Path(__file__).parent / "fixtures" / "documents"
TAGGED = """---
type: circular
circular_id: KP-GAY-2026-01
scheme: gramin_awas
jurisdiction: Kalpanik Pradesh
effective_date: 2026-04-01
---
परिपत्र KP-GAY-2026-01: पात्र परिवार को मकान निर्माण हेतु ₹1,50,000 की सहायता राशि दी जाएगी।
"""


# ---- dates ---------------------------------------------------------------------------------
@pytest.mark.parametrize("text,issued,effective", [
    ("परिपत्र संख्या X-1 दिनांक: 15 मार्च 2026। यह 1 अप्रैल 2026 से प्रभावी होगा।", "2026-03-15", "2026-04-01"),
    ("दिनांक १०/०२/२०२५ ... यह संशोधन १ अप्रैल २०२५ से लागू होगा।", "2025-02-10", "2025-04-01"),
    ("Dated 3rd January, 2013. With effect from 01.04.2013 the rate is revised.", "2013-01-03", "2013-04-01"),
    ("Date: 2024-06-30. Effective from 2024-07-01.", "2024-06-30", "2024-07-01"),
    ("दिनांक 5 सितम्बर 2024", "2024-09-05", None),
    ("No date here, only No. J-11011/2/2013 and ₹2,50,000.", None, None),
])
def test_issued_and_effective_dates(text, issued, effective):
    assert doc_meta.issued_date(text) == issued
    assert doc_meta.effective_date(text) == effective


def test_impossible_dates_are_ignored():
    assert doc_meta.dates("दिनांक 31/02/2026") == []


# ---- amended circulars ---------------------------------------------------------------------------
@pytest.mark.parametrize("text,own,want", [
    ("परिपत्र KP-VP-2024-02 में संशोधन करते हुए पेंशन ₹1,500 की गई।", "KP-VP-2026-02", ["KP-VP-2024-02"]),
    ("परिपत्र KP-GAY-2024-07 के स्थान पर यह परिपत्र जारी किया जाता है।", "", ["KP-GAY-2024-07"]),
    ("In supersession of No. MoRD/J-11011/2/2013 dated 3 Jan 2013, the following is ordered.", "",
     ["MoRD/J-11011/2/2013"]),
    ("This circular amends KP-GAY-2024-07 and KP-GAY-2025-03.", "", ["KP-GAY-2024-07"]),
    ("परिपत्र KP-X-2026-01 जारी। संशोधन हेतु सुझाव आमंत्रित हैं।", "KP-X-2026-01", []),  # own number only
    ("परिपत्र KP-X-2026-01 में आय सीमा ₹2.5 लाख है।", "", []),                        # no amendment word
])
def test_amended_circulars(text, own, want):
    assert doc_meta.amended_circulars(text, own) == want


def test_precedence_front_matter_then_text_then_llm():
    body = "परिपत्र KP-VP-2024-02 में संशोधन। दिनांक: 15 मार्च 2026। यह 1 अप्रैल 2026 से प्रभावी होगा।"
    llm_meta = {"effective_date": "2026-03-15", "supersedes": "KP-WRONG-1"}
    got = LibrarianAgent.dates_and_supersedes(RawDocument("d", "d.docx", {}, body), llm_meta, "KP-VP-2026-02")
    assert (got["publication_date"], got["effective_date"], got["supersedes"]) == ("2026-03-15", "2026-04-01",
                                                                                  "KP-VP-2024-02")
    assert set(got["metadata_from"].values()) == {"text"}
    typed = RawDocument("d", "d.txt", {"effective_date": "2026-05-01"}, body)
    got = LibrarianAgent.dates_and_supersedes(typed, {"effective_date": "2026-05-01"}, "KP-VP-2026-02")
    assert got["effective_date"] == "2026-05-01" and got["metadata_from"]["effective_date"] == "front matter"
    bare = RawDocument("d", "d.txt", {}, "पेंशन ₹1,500 है।")
    got = LibrarianAgent.dates_and_supersedes(bare, {"effective_date": "2026-01-01"}, "X")
    assert got["effective_date"] == got["publication_date"] == "2026-01-01" and got["supersedes"] is None
    assert got["metadata_from"] == {"effective_date": "llm", "publication_date": "effective date"}


# ---- duplicates ------------------------------------------------------------------------------------
@pytest.fixture()
def ctx(tmp_path) -> RunContext:
    return RunContext.create(Settings(), OfflineLLM(), MessageBus(), store_dir=tmp_path / "store")


def ingest(ctx, folder: Path):
    before = len(ctx.bus.messages)
    state = run_ingest(ctx, LocalRepository(folder).documents(), set())
    reads = sum(m.kind == "classify" for m in ctx.bus.messages[before:])
    return state, reads


@pytest.mark.skipif(not PDF_ENABLED, reason="PDF reading is switched off (PDF_ENABLED = False)")
def test_same_circular_as_pdf_and_word_is_catalogued_once(ctx, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    for name in ("amendment_tagged.pdf", "amendment_tagged.docx"):
        shutil.copy(FIX / name, repo / name)
    state, reads = ingest(ctx, repo)
    assert len(state["catalogued"]) == 1 and reads == 2
    [dup] = state["duplicates"]
    assert dup["doc"] == "amendment_tagged.pdf"
    assert "KP-GAY-2026-01 is already catalogued from amendment_tagged.docx" in dup["reason"]
    record = json.loads((corpus_dirs(ctx.store_dir)[0] / "KP-GAY-2026-01.json").read_text(encoding="utf-8"))
    assert len(record["sha256"]) == 64


def test_rerun_skips_known_files_without_reading_them(ctx, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    names = ("amendment_tagged.pdf", "amendment_tagged.docx") if PDF_ENABLED else ("amendment_tagged.docx",)
    for name in names:
        shutil.copy(FIX / name, repo / name)
    (repo / "copy.txt").write_text(TAGGED, encoding="utf-8")  # the same circular as text
    ingest(ctx, repo)
    state, reads = ingest(ctx, repo)
    assert reads == 0 and state["catalogued"] == []  # no Librarian (LLM) read for any file
    assert all(d["reason"].startswith("unchanged") for d in state["duplicates"])
    assert len(state["duplicates"]) == len(names) + 1


def test_deleting_a_record_lets_its_file_back_in(ctx, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.txt").write_text(TAGGED, encoding="utf-8")
    ingest(ctx, repo)
    (corpus_dirs(ctx.store_dir)[0] / "KP-GAY-2026-01.json").unlink()
    state, reads = ingest(ctx, repo)
    assert reads == 1 and len(state["catalogued"]) == 1


def test_a_changed_version_of_the_same_file_replaces_its_record(ctx, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.txt").write_text(TAGGED, encoding="utf-8")
    ingest(ctx, repo)
    (repo / "a.txt").write_text(TAGGED.replace("₹1,50,000", "₹1,60,000"), encoding="utf-8")
    state, _ = ingest(ctx, repo)
    assert len(state["catalogued"]) == 1 and state["duplicates"] == []
    replaced = [m for m in ctx.bus.messages if m.kind == "catalogue" and "replaces the earlier version" in m.summary]
    assert replaced
    record = json.loads((corpus_dirs(ctx.store_dir)[0] / "KP-GAY-2026-01.json").read_text(encoding="utf-8"))
    assert "₹1,60,000" in record["pages"][0]["passages"][0]["text_hi"]


def test_duplicate_index_is_not_read_as_a_circular(ctx, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.txt").write_text(TAGGED, encoding="utf-8")
    (repo / "b.txt").write_text(TAGGED + "\n", encoding="utf-8")  # different bytes, same circular number
    state, _ = ingest(ctx, repo)
    assert len(state["duplicates"]) == 1
    assert (ctx.store_dir / "corpus" / "duplicates.json").exists()
    assert [p.name for p in corpus_dirs(ctx.store_dir)[0].glob("*.json")] == ["KP-GAY-2026-01.json"]


# ---- research: a number topic with no figure in the passage (crashed the web app) -----------------
def test_number_topic_without_a_figure_is_rejected_not_a_crash(ctx, monkeypatch):
    from hia.agents.researcher import ResearcherAgent
    from hia.graphs import run_research
    from hia.models import Passage

    def no_figure(self, passage, attempt, feedback, strategy):
        # what the Researcher returns when the LLM picks a number topic for a passage with no figure
        return {"pid": passage.pid, "topic": "pension_amount", "topic_source": "llm", "decided_by": "claude",
                "kind": "number", "unit": "₹ per month", "attempt": attempt, "strategy": strategy,
                "feedback_seen": feedback, "evidence_hi": "", "value": None, "raw": "", "items": []}

    monkeypatch.setattr(ResearcherAgent, "propose", no_figure)
    passage = Passage(pid="X-1:p1", circular_id="X-1", scheme="vriddha_pension", jurisdiction="Kalpanik Pradesh",
                      effective_date="2026-01-01", page=1, text_hi="मासिक पेंशन राशि की जानकारी दी जाएगी।",
                      text_en="", doc_type="circular")
    state = run_research(ctx, [passage])
    assert not ctx.bank.all() and state["rejected"]
    assert any("(no figure found)" in m.summary for m in ctx.bus.messages if m.kind == "propose")
