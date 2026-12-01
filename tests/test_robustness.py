"""Small robustness guards (review rank 18): step limits, live-candidate exits, .env parsing.

All offline; the data is the fictional corpus in data/ (see data/DISCLAIMER.md).
"""

import os
from dataclasses import replace
from pathlib import Path

import pytest

from hia.agents import RunContext
from hia.agents.candidate import InteractiveCandidate
from hia.bus import MessageBus
from hia.config import DATA_DIR, Settings, load_env_file
from hia.graphs import run_interview, run_prepare, run_research
from hia.graphs.interview import interview_step_limit
from hia.graphs.prepare import prepare_step_limit
from hia.graphs.research import research_step_limit
from hia.llm import OfflineLLM
from hia.models import Question
from hia.report import render_report
from hia.tools.corpus import load_passages, load_postings


def make_ctx(path: Path, **caps) -> RunContext:
    return RunContext.create(Settings(**caps), OfflineLLM(), MessageBus(), store_dir=path)


@pytest.fixture(scope="module")
def bank_dir(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("bank")
    run_research(make_ctx(path), load_passages(DATA_DIR / "circulars"))
    return path


# ---- recursion limits come from the caps ------------------------------------------------------

def test_step_limits_grow_with_caps_and_inputs():
    small, big = Settings(), Settings(max_research_attempts=5, max_retrieval_queries=6,
                                      max_draft_revisions=3, max_followups=4, max_repeats=3)
    for limit in (research_step_limit, prepare_step_limit, interview_step_limit):
        assert limit(big, 10) > limit(small, 10)
        assert limit(small, 100) > limit(small, 10)


def test_prepare_with_many_duties_does_not_hit_the_step_limit(tmp_path, bank_dir):
    """45 duties with no glossary topic: the old fixed limit of 200 steps aborted this run."""
    ctx = make_ctx(bank_dir)
    ctx.store_dir = tmp_path  # do not overwrite the shared question set
    postings = load_postings(DATA_DIR / "postings")
    posting = {**postings[0], "posting_id": "big_posting",
               "duties": [{"text_en": f"Maintain register number {i} of office stationery"} for i in range(45)]}
    state = run_prepare(ctx, posting, postings)
    assert len(state["uncovered"]) == 45


def test_research_with_raised_caps_and_a_large_corpus(tmp_path):
    passages = load_passages(DATA_DIR / "circulars")
    many = [replace(p, pid=f"{p.pid}-copy{i}") for i in range(8) for p in passages]
    state = run_research(make_ctx(tmp_path, max_research_attempts=6), many)
    assert state["i"] == len(many)  # every passage was visited


# ---- live candidate: empty line and Ctrl-D ------------------------------------------------------

def _income_question(ctx, qid="Q-income") -> Question:
    fact = ctx.bank.current("gramin_awas", "income_limit")
    return Question(qid=qid, kind="factual", topic="income_limit", text_hi="आय सीमा कितनी है?",
                    text_en="What is the income limit?", answer_type="number", fact_id=fact.fact_id,
                    fact_version=ctx.bank.pin(fact))


def _reader(*lines):
    """Fake terminal: returns each line, then raises the given exception (or EOF)."""
    queue = list(lines)

    def read(_prompt):
        item = queue.pop(0) if queue else EOFError()
        if isinstance(item, BaseException):
            raise item
        return item
    return read


def test_empty_line_is_no_answer_and_gets_a_repeat(bank_dir, capsys):
    ctx = make_ctx(bank_dir)
    cand = InteractiveCandidate(_reader("", "₹2,50,000"))
    state = run_interview(ctx, [_income_question(ctx)], cand)
    finding = state["findings"][0]
    assert finding.verdict == "matched"
    assert finding.answers_hi[0] == ""  # nothing is put in the candidate's mouth
    modes = [m.payload["mode"] for m in ctx.bus.messages if m.kind == "ask"]
    assert modes == ["question", "repeat"]


@pytest.mark.parametrize("exc", [EOFError(), KeyboardInterrupt()])
def test_candidate_leaving_keeps_findings_so_far(bank_dir, exc, capsys):
    ctx = make_ctx(bank_dir)
    questions = [_income_question(ctx, "Q-1"), _income_question(ctx, "Q-2"), _income_question(ctx, "Q-3")]
    state = run_interview(ctx, questions, InteractiveCandidate(_reader("₹2,50,000", exc)))
    # Q-2 was asked when the candidate left: it is interrupted, not "never asked".
    assert [(f.qid, f.verdict) for f in state["findings"]] == [("Q-1", "matched"), ("Q-2", "interrupted")]
    assert [q.qid for q in state["not_asked"]] == ["Q-3"]
    assert state["stop_reason"] == "candidate ended the session"
    posting = load_postings(DATA_DIR / "postings")[0]
    report = render_report(ctx, posting, "live", questions, state["findings"], [],
                           not_asked_time=state["not_asked"], not_asked_reason=state["stop_reason"])
    assert "Not asked (candidate ended the session)" in report and "fictional" in report
    assert "Not finished" in report


def test_candidate_leaving_mid_question_keeps_the_answers_given(bank_dir, capsys):
    """EOF after a follow-up: the answers already graded are kept, not reported as 'never asked'."""
    ctx = make_ctx(bank_dir)
    docs = ctx.bank.current("gramin_awas", "required_documents")
    q = Question(qid="Q-docs", kind="factual", topic="required_documents", text_hi="कौन-कौन से दस्तावेज आवश्यक हैं?",
                 text_en="Which documents?", answer_type="list", fact_id=docs.fact_id, fact_version=ctx.bank.pin(docs))
    state = run_interview(ctx, [q, _income_question(ctx)], InteractiveCandidate(_reader("आधार कार्ड", EOFError())))
    finding = state["findings"][0]
    assert finding.qid == "Q-docs" and finding.verdict == "partial" and finding.answers_hi == ["आधार कार्ड"]
    assert finding.followups == 1 and any("ended the session" in n for n in finding.notes)
    assert [q.qid for q in state["not_asked"]] == ["Q-income"]


# ---- .env parsing -------------------------------------------------------------------------------

@pytest.mark.parametrize("line, expected", [
    ("export HIA_R1=claude", "claude"),
    ("HIA_R1=claude  # use claude", "claude"),
    ("HIA_R1=claude\t# tab before the comment", "claude"),
    ('HIA_R1="has # inside"', "has # inside"),
    ('HIA_R1="quoted"  # comment', "quoted"),
    ("HIA_R1='single'", "single"),
    ('HIA_R1="unmatched', '"unmatched'),        # only matching quotes are stripped
    ("HIA_R1=a#b", "a#b"),                        # '#' without a space before it is part of the value
    ("HIA_R1=   # only a comment", None),
])
def test_env_value_forms(tmp_path, monkeypatch, line, expected):
    monkeypatch.delenv("HIA_R1", raising=False)
    env = tmp_path / ".env"
    env.write_text(line + "\n", encoding="utf-8")
    load_env_file(env)
    assert os.environ.get("HIA_R1") == expected
    monkeypatch.delenv("HIA_R1", raising=False)


def test_env_file_with_byte_order_mark(tmp_path, monkeypatch):
    monkeypatch.delenv("HIA_R2", raising=False)
    env = tmp_path / ".env"
    env.write_text("HIA_R2=bom-ok\n", encoding="utf-8-sig")  # first key would read as '﻿HIA_R2'
    load_env_file(env)
    assert os.environ.get("HIA_R2") == "bom-ok"
    monkeypatch.delenv("HIA_R2", raising=False)


def test_empty_shell_variable_counts_as_unset(tmp_path, monkeypatch):
    monkeypatch.setenv("HIA_R3", "")
    env = tmp_path / ".env"
    env.write_text("HIA_R3=from-file\n", encoding="utf-8")
    load_env_file(env)
    assert os.environ["HIA_R3"] == "from-file"


def test_bad_claude_effort_falls_back_to_medium(monkeypatch, capsys):
    pytest.importorskip("anthropic")
    from hia.llm.claude import ClaudeLLM

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-a-real-key")
    monkeypatch.setenv("CLAUDE_EFFORT", "medium # default")  # what a shell `source .env` would leave
    llm = ClaudeLLM()  # building the client makes no network call
    assert llm.effort == "medium"
    assert "CLAUDE_EFFORT" in capsys.readouterr().err
    monkeypatch.setenv("CLAUDE_EFFORT", "HIGH")
    assert ClaudeLLM().effort == "high"
