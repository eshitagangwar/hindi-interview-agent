"""End-to-end checks of the three workflows in offline mode (no API key needed)."""

from pathlib import Path

import pytest

from hia.agents import CuratorAgent, RunContext
from hia.agents.candidate import ScriptedCandidate
from hia.bus import MessageBus
from hia.config import DATA_DIR, Settings
from hia.graphs import run_interview, run_prepare, run_research
from hia.llm import OfflineLLM
from hia.tools.corpus import load_passages, load_postings


@pytest.fixture()
def ctx(tmp_path: Path) -> RunContext:
    return RunContext.create(Settings(), OfflineLLM(), MessageBus(), store_dir=tmp_path)


@pytest.fixture()
def postings():
    return {p["posting_id"]: p for p in load_postings(DATA_DIR / "postings")}


def test_research_supersedes_and_rejects(ctx):
    state = run_research(ctx, load_passages(DATA_DIR / "circulars"))
    income = ctx.bank.current("gramin_awas", "income_limit")
    assert income.value == 250000
    assert [f.value for f in ctx.bank.history("gramin_awas", "income_limit")] == [200000]
    assert [r["pid"] for r in state["rejected"]] == ["PR25-p1"]  # the hedged press note
    # the hedged figure must never reach the bank
    assert ctx.bank.current("gramin_awas", "assistance_amount").value == 120000
    # The firm press note (PR25-p2) is read correctly but goes to a human, never becomes the answer.
    assert ctx.bank.current("vriddha_pension", "pension_amount").value == 1000
    [review] = ctx.bank.open_reviews()
    assert review["key"][2] == "pension_amount" and "press_note" in review["reason"]
    assert any(m.kind == "escalate" and m.receiver == "reviewer" for m in ctx.bus.messages)


def test_prepare_demo_shows_the_revise_loop(ctx, postings):
    """assistance_amount offers only failing drafts: reject → revise → redraft → approve."""
    run_research(ctx, load_passages(DATA_DIR / "circulars"))
    state = run_prepare(ctx, postings["housing_field_officer"], list(postings.values()))
    kinds = [m.kind for m in ctx.bus.messages if m.task_id == "prepare:assistance_amount"]
    assert kinds.index("reject") < kinds.index("revise") < kinds.index("approve") < kinds.index("commit")
    [q] = [q for q in state["questions"] if q.topic == "assistance_amount"]
    assert "→" in q.strategy and "120" not in q.text_hi  # a revised draft that hides the figure


def test_prepare_covers_cited_topics_only(ctx, postings):
    run_research(ctx, load_passages(DATA_DIR / "circulars"))
    state = run_prepare(ctx, postings["housing_field_officer"], list(postings.values()))
    topics = [q.topic for q in state["questions"] if q.kind == "factual"]
    assert topics[0] == "income_limit"  # most frequent duty first
    assert set(topics) == {"income_limit", "required_documents", "assistance_amount", "application_window_days"}
    assert all(q.strategy != "open" for q in state["questions"])  # critic pruned generic drafts
    unmapped = [d["text_en"] for d in postings["housing_field_officer"]["duties"]
                if CuratorAgent(ctx).duty_topic(d["text_en"]) is None]  # duties with no glossary topic
    assert unmapped and [u["duty"] for u in state["uncovered"]] == unmapped


def test_interview_verdicts(ctx, postings):
    run_research(ctx, load_passages(DATA_DIR / "circulars"))
    prep = run_prepare(ctx, postings["housing_field_officer"], list(postings.values()))
    candidate = ScriptedCandidate(DATA_DIR / "candidates" / "candidate_a_housing.json")
    ctx.settings.confirm_answers = True  # this candidate's script includes a reply to a confirmation request
    state = run_interview(ctx, prep["questions"], candidate)
    verdicts = {f.topic: f.verdict for f in state["findings"]}
    assert verdicts == {
        "income_limit": "outdated",
        "required_documents": "matched",
        "assistance_amount": "matched",
        "application_window_days": "matched",
        "B1": "recorded",
    }
    window = next(f for f in state["findings"] if f.topic == "application_window_days")
    assert len(window.answers_hi) == 3  # question, follow-up, confirmation
