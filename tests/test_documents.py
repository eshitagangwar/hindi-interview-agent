"""PDF and Word (.docx) documents through Workflow 0 (ingest) and Workflow 1 (research)."""

from __future__ import annotations

import io
import json
import shutil
import zipfile
from pathlib import Path

import pytest

from hia.agents import RunContext
from hia.agents.librarian import MAX_CONVERTED_PASSAGES, LibrarianAgent
from hia.bus import MessageBus
from hia.config import DATA_DIR, Settings
from hia.graphs import run_research
from hia.graphs.ingest import corpus_dirs, run_ingest
from hia.llm import OfflineLLM
from hia.tools.corpus import load_passages
from hia.tools.sources import (PDF_ENABLED, PDF_OFF, LocalRepository, RawDocument, WebSource, docx_to_text,
                               pdf_to_text, read_document)

FIX = Path(__file__).parent / "fixtures" / "documents"
# PDF reading is switched off for now (sources.PDF_ENABLED); PDF-only checks come back when it is on.
needs_pdf = pytest.mark.skipif(not PDF_ENABLED, reason="PDF reading is switched off (PDF_ENABLED = False)")
FORMATS = ("amendment_tagged.pdf", "amendment_tagged.docx") if PDF_ENABLED else ("amendment_tagged.docx",)
W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'


def make_docx(body_xml: str) -> bytes:
    """A minimal .docx: only word/document.xml matters to the reader."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("word/document.xml", f'<w:document {W}><w:body>{body_xml}</w:body></w:document>')
    return buf.getvalue()


def para(text: str, numbered: bool = False, extra: str = "") -> str:
    ppr = '<w:pPr><w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr></w:pPr>' if numbered else ""
    return f"<w:p>{ppr}<w:r>{extra}<w:t>{text}</w:t></w:r></w:p>"


@pytest.fixture()
def ctx(tmp_path) -> RunContext:
    return RunContext.create(Settings(), OfflineLLM(), MessageBus(), store_dir=tmp_path)


# ---- reading -------------------------------------------------------------------------------
@needs_pdf
def test_pdf_hindi_text_is_clean():
    text = pdf_to_text((FIX / "amendment_tagged.pdf").read_bytes())
    assert text.startswith("[page 1]")
    for word in ("परिपत्र", "ग्रामीण", "निर्माण", "में", "₹1,50,000"):
        assert word in text, word
    assert "ग्राा" not in text and "प रपत्र" not in text  # doubled / dropped vowel signs


def test_front_matter_in_pdf_and_word_is_read(tmp_path):
    for name in FORMATS:
        shutil.copy(FIX / name, tmp_path / name)
    repo = LocalRepository(tmp_path)
    docs = {d.doc_id: d for d in repo.documents()}
    assert repo.problems == []
    for d in docs.values():
        assert d.meta["circular_id"] == "KP-GAY-2026-01" and d.meta["scheme"] == "gramin_awas"
        assert d.body.startswith("[page 1]\nपरिपत्र KP-GAY-2026-01") and "---" not in d.body
    assert docs["amendment_tagged"].meta["_format"] in ("pdf", "docx")


def test_docx_paragraphs_lists_breaks_and_pages():
    xml = (para("शीर्षक") + para("पहली पंक्ति", extra="") .replace("</w:t></w:r>", "</w:t><w:br/><w:t>दूसरी पंक्ति</w:t></w:r>")
           + para("Verify the age of applicants", numbered=True)
           + '<w:p><w:r><w:br w:type="page"/><w:t>दूसरा पृष्ठ</w:t></w:r></w:p>'
           + "<w:tbl><w:tr><w:tc>" + para("तालिका का पाठ") + "</w:tc></w:tr></w:tbl>")
    text = docx_to_text(make_docx(xml))
    lines = [ln for ln in text.splitlines() if ln]
    assert lines == ["[page 1]", "शीर्षक", "पहली पंक्ति", "दूसरी पंक्ति", "- Verify the age of applicants",
                     "[page 2]", "दूसरा पृष्ठ", "तालिका का पाठ"]


def test_unreadable_files_are_reported_not_guessed(tmp_path):
    import pymupdf
    blank = pymupdf.open()
    blank.new_page()
    blank.save(tmp_path / "scanned.pdf")
    (tmp_path / "old.doc").write_bytes(b"\xd0\xcf\x11\xe0 not a docx")
    (tmp_path / "broken.docx").write_bytes(b"not a zip")
    (tmp_path / "ok.txt").write_text("---\ntype: circular\n---\nपाठ", encoding="utf-8")
    repo = LocalRepository(tmp_path)
    assert [d.doc_id for d in repo.documents()] == ["ok"]
    reasons = dict(repo.problems)
    assert ("scanned PDF" if PDF_ENABLED else PDF_OFF) in reasons["scanned.pdf"]
    assert "save it as .docx" in reasons["old.doc"]
    assert "could not read" in reasons["broken.docx"]


def test_read_document_rejects_unknown_types(tmp_path):
    (tmp_path / "x.xlsx").write_bytes(b"PK")
    with pytest.raises(ValueError, match="unsupported"):
        read_document(tmp_path / "x.xlsx")


# ---- the Librarian on converted text ----------------------------------------------------------
@needs_pdf
def test_pdf_layout_lines_are_rejoined_into_sentences():
    body = ("[page 1]\nपात्र परिवार को मकान निर्माण हेतु\n₹1,50,000 की सहायता राशि दी जाएगी। यह संशोधन\n"
            "1 अप्रैल 2026 से लागू होगा। | This applies from 1 April 2026.\nRs. 2.5 lakh is the limit. No. 5 applies.")
    out = LibrarianAgent.sentences(body).splitlines()
    assert out == ["[page 1]", "पात्र परिवार को मकान निर्माण हेतु ₹1,50,000 की सहायता राशि दी जाएगी।",
                   "यह संशोधन 1 अप्रैल 2026 से लागू होगा। | This applies from 1 April 2026.",
                   "Rs. 2.5 lakh is the limit.", "No. 5 applies."]


def test_word_paragraphs_are_not_merged(ctx):
    text = docx_to_text((FIX / "pension_circular_untagged.docx").read_bytes())
    out = LibrarianAgent.sentences(text).splitlines()
    assert "परिपत्र संख्या KP-VP-2026-02 दिनांक: 15 मार्च 2026" in out  # its own paragraph, not run on
    assert any(s.endswith("मासिक पेंशन राशि ₹1,500 कर दी गई है।") for s in out)


@needs_pdf
def test_pdf_posting_without_bullet_characters_still_has_duties(ctx):
    text = pdf_to_text((FIX / "pension_posting_untagged.pdf").read_bytes())
    doc = RawDocument("p", "p.pdf", {"_format": "pdf"}, text)
    record, problems = LibrarianAgent(ctx).posting(doc, {"type": "posting", "scheme": "vriddha_pension",
                                                         "posting_id": "p", "jurisdiction": "काल्पनिक प्रदेश"})
    assert problems == []
    assert [d["text_en"] for d in record["duties"]] == [
        "Explain the monthly pension amount to beneficiaries", "Verify the age of applicants",
        "Check required documents before forwarding applications"]
    assert record["jurisdiction"] == "Kalpanik Pradesh"  # Hindi spelling filed under the English name


def test_long_converted_document_keeps_only_on_topic_passages(ctx):
    filler = [para(f"यह अनुच्छेद {i} सामान्य प्रशासनिक जानकारी देता है।") for i in range(MAX_CONVERTED_PASSAGES + 20)]
    on_topic = para("पात्र लाभार्थी को ₹1,500 प्रति माह पेंशन दी जाएगी।")
    text = docx_to_text(make_docx("".join(filler[:30]) + on_topic + "".join(filler[30:])))
    doc = RawDocument("long", "long.docx", {"_format": "docx"}, text)
    meta = {"type": "circular", "circular_id": "KP-VP-2099-01", "scheme": "vriddha_pension",
            "jurisdiction": "Kalpanik Pradesh", "effective_date": "2099-01-01"}
    record, _ = LibrarianAgent(ctx).circular(doc, meta)
    passages = [p["text_hi"] for pg in record["pages"] for p in pg["passages"]]
    assert passages == ["पात्र लाभार्थी को ₹1,500 प्रति माह पेंशन दी जाएगी।"]
    assert f"kept 1 of {MAX_CONVERTED_PASSAGES + 21} passages" in record["source"]


# ---- end to end: ingest → research ------------------------------------------------------------
@pytest.mark.parametrize("name", list(FORMATS))
def test_pdf_and_word_circulars_reach_the_fact_bank(ctx, tmp_path, name):
    repo = tmp_path / "repo"
    repo.mkdir()
    shutil.copy(FIX / name, repo / name)
    # the curated set already holds KP-GAY-2026-01's predecessor; leave 2026-01 itself to the upload
    state = run_ingest(ctx, LocalRepository(repo).documents(), set())
    assert len(state["catalogued"]) == 1 and not state["rejected"]
    record = json.loads(next(corpus_dirs(ctx.store_dir)[0].glob("*.json")).read_text(encoding="utf-8"))
    assert f"(converted from {name.rsplit('.', 1)[1].upper()})" in record["source"]
    run_research(ctx, load_passages([DATA_DIR / "circulars", corpus_dirs(ctx.store_dir)[0]]))
    current = ctx.bank.current("gramin_awas", "assistance_amount")
    assert current.circular_id == "KP-GAY-2026-01" and current.value == 150000
    assert [f.value for f in ctx.bank.history("gramin_awas", "assistance_amount")] == [120000]



# ---- PDF switched off -------------------------------------------------------------------------
@pytest.mark.skipif(PDF_ENABLED, reason="only while PDF reading is switched off")
def test_pdf_is_reported_not_read_while_switched_off(tmp_path):
    shutil.copy(FIX / "amendment_tagged.pdf", tmp_path / "jd.pdf")
    shutil.copy(FIX / "amendment_tagged.docx", tmp_path / "jd.docx")
    repo = LocalRepository(tmp_path)
    assert [d.doc_id for d in repo.documents()] == ["jd"] and repo.documents()[0].meta["_format"] == "docx"
    assert repo.problems == [("jd.pdf", PDF_OFF)]
    with pytest.raises(ValueError, match="switched off"):
        read_document(tmp_path / "jd.pdf")
    web = WebSource(["https://nrega.nic.in/c.pdf"],
                    fetch=lambda url: ((FIX / "amendment_tagged.pdf").read_bytes(), "application/pdf"))
    assert web.documents() == [] and "PDF files are switched off" in web.problems[0]["problem"]
