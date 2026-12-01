"""Gaps left from review rank 9: the bus contract, the prepare discard route, and .env loading.

The bus contract says which agent may send which kind of message. A
multi-agent design only means something if the roles hold, for example if
only the Verifier ever sends a grade.
"""

import copy
import os

import pytest

from hia.agents import CuratorAgent, RunContext
from hia.agents.candidate import ScriptedCandidate
from hia.bus import MessageBus
from hia.config import DATA_DIR, Settings, load_env_file
from hia.graphs import run_interview, run_prepare, run_research
from hia.llm import OfflineLLM
from hia.tools.corpus import load_passages, load_postings

# kind → the only parties allowed to send it (in the offline demo run).
SENDERS = {
    "grade": {"verifier"},
    "ask": {"interviewer"},
    "answer": {"candidate"},
    "record": {"interviewer"},
    "stale": {"verifier"},
    "approve": {"verifier", "critic"},   # research approvals and the winning draft
    "reject": {"verifier", "critic"},
    "rank": {"critic"},
    "revise": {"controller"},
    "commit": {"controller"},
    "hit": {"factbank"},
    "miss": {"factbank"},
}


@pytest.fixture(scope="module")
def postings():
    return {p["posting_id"]: p for p in load_postings(DATA_DIR / "postings")}


@pytest.fixture(scope="module")
def demo_bus(tmp_path_factory, postings):
    ctx = RunContext.create(Settings(), OfflineLLM(), MessageBus(), store_dir=tmp_path_factory.mktemp("demo"))
    run_research(ctx, load_passages(DATA_DIR / "circulars"))
    posting = postings["housing_field_officer"]
    prep = run_prepare(ctx, posting, list(postings.values()))
    run_interview(ctx, prep["questions"], ScriptedCandidate(DATA_DIR / "candidates" / "candidate_a_housing.json"))
    return ctx.bus


@pytest.mark.parametrize("kind", sorted(SENDERS))
def test_only_the_owner_sends_each_kind(demo_bus, kind):
    senders = {m.sender for m in demo_bus.messages if m.kind == kind}
    assert senders <= SENDERS[kind], f"{kind} sent by {senders - SENDERS[kind]}"


def test_each_owner_actually_used_its_channel(demo_bus):
    kinds = {m.kind for m in demo_bus.messages}
    assert {"grade", "ask", "answer", "record", "approve", "reject", "commit", "hit", "miss"} <= kinds


def test_research_proposals_go_only_from_researcher_to_verifier(demo_bus):
    research = [m for m in demo_bus.messages if m.task_id.startswith("research:") and m.kind == "propose"]
    assert research and {(m.sender, m.receiver) for m in research} == {("researcher", "verifier")}


def test_prepare_proposals_go_only_from_curator_to_critic(demo_bus):
    prepare = [m for m in demo_bus.messages if m.task_id.startswith("prepare:") and m.kind == "propose"]
    assert prepare and {(m.sender, m.receiver) for m in prepare} == {("curator", "critic")}


def test_the_candidate_only_talks_to_the_interviewer(demo_bus):
    assert {m.receiver for m in demo_bus.messages if m.sender == "candidate"} == {"interviewer"}


# ---- prepare: the discard route ---------------------------------------------------------------

def test_topic_with_no_template_and_no_revision_left_is_discarded(tmp_path, postings):
    """Only the generic draft exists and no revision is allowed, so the topic is dropped, not invented."""
    ctx = RunContext.create(Settings(max_draft_revisions=0), OfflineLLM(), MessageBus(), store_dir=tmp_path)
    run_research(ctx, load_passages(DATA_DIR / "circulars"))
    ctx.templates = copy.deepcopy(ctx.templates)
    ctx.templates["topics"]["assistance_amount"] = {}
    state = run_prepare(ctx, postings["housing_field_officer"], list(postings.values()))
    assert state["discarded"] == ["assistance_amount"]
    assert "assistance_amount" not in {q.topic for q in state["questions"]}
    drops = [m for m in ctx.bus.messages if m.kind == "drop" and m.task_id == "prepare:assistance_amount"]
    assert len(drops) == 1 and "discarded" in drops[0].summary
    assert not [m for m in ctx.bus.messages if m.kind == "revise"]


def test_every_mapped_duty_is_either_asked_discarded_or_reported(tmp_path, postings):
    """Duty coverage: nothing on the agenda silently disappears."""
    ctx = RunContext.create(Settings(), OfflineLLM(), MessageBus(), store_dir=tmp_path)
    run_research(ctx, load_passages(DATA_DIR / "circulars"))
    posting = postings["housing_field_officer"]
    state = run_prepare(ctx, posting, list(postings.values()))
    agenda = CuratorAgent(ctx).plan_agenda(posting, list(postings.values()))
    accounted = ({q.topic for q in state["questions"]} | set(state["discarded"])
                 | {u["topic"] for u in state["uncovered"]} | {u["topic"] for u in state["pending_review"]})
    assert {a["topic"] for a in agenda} <= accounted


# ---- .env loading -------------------------------------------------------------------------------

@pytest.mark.parametrize("line, key, expected", [
    ("HIA_T1=abc", "HIA_T1", "abc"),
    ('HIA_T2="quoted value"', "HIA_T2", "quoted value"),
    ("HIA_T3='single'", "HIA_T3", "single"),
    ("  HIA_T4 = spaced  ", "HIA_T4", "spaced"),
    ("HIA_T5=a=b=c", "HIA_T5", "a=b=c"),       # only the first '=' splits
    ("# HIA_T6=commented", "HIA_T6", None),
    ("HIA_T7=", "HIA_T7", None),               # empty values are ignored
    ("not a pair", "HIA_T8", None),
])
def test_load_env_file(tmp_path, monkeypatch, line, key, expected):
    monkeypatch.delenv(key, raising=False)
    env = tmp_path / ".env"
    env.write_text(line + "\n", encoding="utf-8")
    load_env_file(env)
    assert os.environ.get(key) == expected
    monkeypatch.delenv(key, raising=False)  # do not leak into other tests


def test_real_environment_wins_over_env_file(tmp_path, monkeypatch):
    monkeypatch.setenv("HIA_T9", "from-shell")
    env = tmp_path / ".env"
    env.write_text("HIA_T9=from-file\n", encoding="utf-8")
    load_env_file(env)
    assert os.environ["HIA_T9"] == "from-shell"


def test_missing_env_file_is_fine(tmp_path):
    load_env_file(tmp_path / "does-not-exist")
