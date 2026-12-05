"""Behavioural checklists: which points a candidate mentioned. A guide for the interviewer, never a score."""

from __future__ import annotations

import pytest

from hia import checklist
from hia.agents import RunContext
from hia.agents.librarian import _checklist_point
from hia.bus import MessageBus
from hia.config import DATA_DIR, Settings
from hia.graphs import run_interview, run_prepare, run_research
from hia.llm import OfflineLLM
from hia.report import render_report
from hia.tools.corpus import load_passages, load_postings

POINTS = [
    {"point": "Work within {value} days", "value": 15.0, "keywords": ["पंद्रह दिन"]},
    {"point": "Unemployment allowance", "keywords": ["बेरोज़गारी भत्ता", "भत्ता", "allowance", "bhatta"]},
    {"point": "Dated receipt", "keywords": ["रसीद", "receipt", "raseed"]},
    {"point": "Escalate", "keywords": ["शिकायत", "programme officer", "shikayat", "block"]},
]
QUESTION = "अगर कोई मज़दूर कहे कि उसने 20 दिन पहले काम माँगा था और अब तक काम नहीं मिला, तो आप क्या करेंगे?"


def covered(answer: str) -> list[str]:
    return [r["point"] for r in checklist.check(POINTS, [answer], QUESTION) if r["covered"]]


@pytest.mark.parametrize("answer, points", [
    ("काम 15 दिन में मिलना चाहिए, नहीं तो बेरोज़गारी भत्ता मिलेगा। मैं उसकी रसीद देखूँगा।",
     ["Work within 15 days", "Unemployment allowance", "Dated receipt"]),
    ("pandrah din me kaam milna chahiye warna berozgari bhatta milega, main shikayat darj karunga",
     ["Work within 15 days", "Unemployment allowance", "Escalate"]),
    ("I will check his receipt and tell the Programme Officer; he gets unemployment allowance.",
     ["Unemployment allowance", "Dated receipt", "Escalate"]),
    ("पता नहीं", []),
])
def test_points_are_found_in_hindi_romanised_and_english(answer, points):
    assert covered(answer) == points


def test_repeating_the_question_earns_nothing():
    assert covered("मज़दूर ने 20 दिन पहले काम माँगा था और अब तक काम नहीं मिला") == []
    pts = [{"point": "New law", "keywords": ["नया कानून"]}]
    assert not checklist.check(pts, ["नया कानून है"], "नए कानून में कितने दिन? नया कानून")[0]["covered"]


def test_a_wrong_figure_does_not_cover_a_rule_point():
    assert "Work within 15 days" not in covered("काम 30 दिन में मिलेगा")


def test_evidence_and_how_are_reported():
    r = checklist.check(POINTS, ["उसकी रसीद देखूँगा"], QUESTION)[2]
    assert r["covered"] and "रसीद" in r["evidence"] and r["how"] == "mentions “रसीद”"
    assert checklist.covered(checklist.check(POINTS, ["उसकी रसीद देखूँगा"], QUESTION)) == (1, 4)


def test_job_file_plus_lines_become_points():
    assert _checklist_point(" Says work comes in {value} days | rule: work_provision_days | keywords: 15 दिन; 15 days") \
        == {"point": "Says work comes in {value} days", "topic": "work_provision_days", "keywords": ["15 दिन", "15 days"]}
    assert _checklist_point("Checks the receipt") == {"point": "Checks the receipt"}


# ---- end to end: prepare pins the rule, the interview checks, the report shows it ---------------------
class Candidate:
    name = "candidate"

    def __init__(self, behavioural: str) -> None:
        self.behavioural = behavioural

    def respond(self, q, mode, prompt_hi):
        return (self.behavioural if q.kind == "behavioral" else "पता नहीं"), 1.0


def test_checklist_in_the_interview_and_report(tmp_path):
    ctx = RunContext.create(Settings(), OfflineLLM(), MessageBus(), store_dir=tmp_path)
    run_research(ctx, load_passages(DATA_DIR / "circulars"))
    postings = {p["posting_id"]: p for p in load_postings(DATA_DIR / "postings")}
    posting = postings["housing_field_officer"]
    questions = run_prepare(ctx, posting, list(postings.values()))["questions"]
    b1 = next(q for q in questions if q.kind == "behavioral")
    limit = next(p for p in b1.checklist if p.get("topic") == "income_limit")
    assert limit["value"] == 250000 and limit["fact_id"] and "₹250,000" in limit["point"]   # pinned at prepare

    answer = "प्रमाण पत्र ज़रूरी है। मैं उन्हें तहसील से आय प्रमाण पत्र बनवाने में मदद करूँगा और देखूँगा कि आय ढाई लाख से कम है।"
    state = run_interview(ctx, [b1], Candidate(answer))
    [f] = state["findings"]
    assert f.verdict == "recorded"                                     # still not scored
    assert checklist.covered(f.checklist) == (3, 4)
    text = render_report(ctx, posting, "t", [b1], state["findings"], [])
    assert "Checklist — covered 3 of 4 points** (a guide for the interviewer, not a score)" in text
    assert "⬜ Does not bypass the rule" in text and "not mentioned" in text


def test_an_ingested_job_file_keeps_its_checklist_and_pins_the_rule(tmp_path):
    """Workflow 0 → 1 → 2 on the real Ranchi job: the "+" lines survive ingest, and the 15-day point is pinned
    to the MGNREGA guideline fact found by research."""
    from hia.graphs.ingest import corpus_dirs, run_ingest
    from hia.tools.sources import LocalRepository

    ctx = RunContext.create(Settings(), OfflineLLM(), MessageBus(), store_dir=tmp_path)
    run_ingest(ctx, LocalRepository(DATA_DIR / "repository" / "real").documents(), set())
    circulars, postings_dir = corpus_dirs(tmp_path)
    run_research(ctx, load_passages(circulars))
    [posting] = load_postings(postings_dir)
    assert len(posting["behavioral"][0]["checklist"]) == 4
    b1 = next(q for q in run_prepare(ctx, posting, [posting])["questions"] if q.kind == "behavioral")
    days = next(p for p in b1.checklist if p.get("topic") == "work_provision_days")
    assert days["value"] == 15 and "within 15 days" in days["point"]
