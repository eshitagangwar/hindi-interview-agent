"""The English report: prompted answers are not reported as plain "correct", supersession is
explained per rule, paths and timestamps are right. All data is fictional (data/DISCLAIMER.md)."""

from pathlib import Path

import pytest

from hia.agents import RunContext
from hia.agents.candidate import ScriptedCandidate
from hia.bus import MessageBus
from hia.config import DATA_DIR, Settings
from hia.graphs import load_question_set, run_interview, run_prepare, run_research
from hia.llm import OfflineLLM
from hia.models import Finding
from hia.report import _VERDICT_TEXT, how_it_got_there, render_report
from hia.tools.corpus import load_passages, load_postings


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    ctx = RunContext.create(Settings(confirm_answers=True), OfflineLLM(), MessageBus(),  # demo of every turn kind
                            store_dir=tmp_path_factory.mktemp("store"))
    postings = load_postings(DATA_DIR / "postings")
    housing = next(p for p in postings if p["posting_id"] == "housing_field_officer")
    run_research(ctx, load_passages(DATA_DIR / "circulars"))
    run_prepare(ctx, housing, postings)
    questions, not_asked = load_question_set(ctx, "housing_field_officer")
    state = run_interview(ctx, questions, ScriptedCandidate(DATA_DIR / "candidates" / "candidate_a_housing.json"))
    return ctx, housing, questions, state, not_asked


def report(demo, **kw):
    ctx, housing, questions, state, not_asked = demo
    return render_report(ctx, housing, "candidate_a", questions, state["findings"], not_asked, **kw)


def test_findings_remember_the_first_answer_and_the_turns(demo):
    by_topic = {f.topic: f for f in demo[3]["findings"]}
    docs, window = by_topic["required_documents"], by_topic["application_window_days"]
    assert (docs.first_verdict, docs.verdict, docs.followups) == ("partial", "matched", 1)
    assert [v for _, v in window.trail] == ["missing", "ambiguous", "matched"] and window.confirms == 1


def test_summary_splits_first_answer_and_final(demo):
    text = report(demo)
    assert "| Outcome | First answer | Final |" in text
    assert f"| {_VERDICT_TEXT['matched']} | · | 3 |" in text  # none of the three was correct at first


def test_prompted_answers_say_how_they_got_there(demo):
    text = report(demo)
    assert "first answer partly correct → follow-up (it described the missing item) → correct" in text
    assert "confirmation request (sent only because the answer was doubted) → correct" in text


def test_supersession_is_explained_per_rule(demo):
    text = report(demo)
    assert "Supersession is per rule" in text
    assert "superseded version of this rule, amended by `KP-GAY-2025-03`" in text


def test_wrong_wording_fits_list_answers():
    assert "figure" not in _VERDICT_TEXT["wrong"].split("(")[0] and "items" in _VERDICT_TEXT["wrong"]


def test_unprompted_answer_and_behavioural_paths():
    f = Finding(qid="q", topic="t", kind="factual", verdict="matched", trail=[["question", "matched"]])
    assert "unprompted" in how_it_got_there(f)
    assert how_it_got_there(Finding(qid="b", topic="B1", kind="behavioral", verdict="recorded")) == ""


def test_timestamp_can_be_left_out_and_review_path_is_the_real_one(demo):
    assert "UTC" in report(demo) and "UTC" not in report(demo, timestamp=False)
    ctx, housing, questions, state, _ = demo
    blocked = [{"duty": "x", "topic": "income_limit", "reason": "pending_review"}]
    text = render_report(ctx, housing, "c", questions, state["findings"], blocked)
    assert str(ctx.bank.review_path) in text and "store/review_queue.json" not in text.replace(str(ctx.bank.review_path), "")


def test_sample_report_has_no_timestamp(tmp_path, monkeypatch):
    from hia import cli
    monkeypatch.setattr(cli, "SAMPLES_DIR", tmp_path / "samples")
    cli.main(["--store", str(tmp_path / "store"), "demo", "--save-samples"])
    text = (tmp_path / "samples" / "report_housing_field_officer_candidate_a.md").read_text(encoding="utf-8")
    assert "Generated" not in text and "fictional" in text
