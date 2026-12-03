"""Coordination protocol, permissions and diagrams.

* the bus links every reply to its request (msg_id / task_id / reply_to);
* agents read their inbox on the bus (the Researcher's retry follows the reject message);
* only the research controller can write the fact bank; a blocked write is logged;
* the end-of-run summary and the Mermaid diagrams show who does what.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hia import cli
from hia.agents import RunContext
from hia.agents.candidate import ScriptedCandidate
from hia.bus import MessageBus, label
from hia.config import DATA_DIR, PROJECT_ROOT, Settings
from hia.diagrams import BEGIN, END, render_all
from hia.graphs import load_question_set, run_interview, run_prepare, run_research
from hia.llm import OfflineLLM
from hia.llm.base import LLMClient
from hia.permissions import FactBankReader, PermissionDenied
from hia.report import render_report
from hia.tools.corpus import load_passages, load_postings


def make_ctx(tmp_path: Path, llm: LLMClient | None = None) -> RunContext:
    return RunContext.create(Settings(), llm or OfflineLLM(), MessageBus(), store_dir=tmp_path)


@pytest.fixture(scope="module")
def full_run(tmp_path_factory):
    """research → prepare → interview once; the tests below read its bus."""
    ctx = make_ctx(tmp_path_factory.mktemp("store"))
    postings = load_postings(DATA_DIR / "postings")
    housing = next(p for p in postings if p["posting_id"] == "housing_field_officer")
    run_research(ctx, load_passages(DATA_DIR / "circulars"))
    run_prepare(ctx, housing, postings)
    questions, _ = load_question_set(ctx, "housing_field_officer")
    run_interview(ctx, questions, ScriptedCandidate(DATA_DIR / "candidates" / "candidate_a_housing.json"))
    return ctx


def by_id(ctx):
    return {m.msg_id: m for m in ctx.bus.messages}


# ---- protocol: ids, tasks, reply links ---------------------------------------------

def test_every_message_has_an_id_and_a_task(full_run):
    msgs = full_run.bus.messages
    assert [m.msg_id for m in msgs] == [f"#{i:03}" for i in range(1, len(msgs) + 1)]
    assert all(m.task_id for m in msgs)


def test_replies_point_back_to_an_earlier_message_in_the_same_task(full_run):
    ids = by_id(full_run)
    replies = [m for m in full_run.bus.messages if m.reply_to]
    assert replies
    for m in replies:
        request = ids[m.reply_to]
        assert request.step < m.step and request.task_id == m.task_id


@pytest.mark.parametrize("reply, asked", [
    ("reject", "propose"), ("approve", "propose"), ("publish", "approve"),     # research
    ("answer", "ask"), ("grade_request", "answer"), ("grade", "grade_request"),  # interview
    ("record", "grade"),
    ("commit", "approve"),                                                   # prepare
])
def test_request_reply_pairs(full_run, reply, asked):
    ids = by_id(full_run)
    linked = [ids[m.reply_to].kind for m in full_run.bus.messages if m.kind == reply and m.reply_to]
    assert linked and set(linked) == {asked}


def test_grade_payload_carries_the_full_grade(full_run):
    grades = [m for m in full_run.bus.messages if m.kind == "grade"]
    assert all("verdict" in m.payload["grade"] for m in grades)
    request = by_id(full_run)[grades[0].reply_to]
    assert request.payload["answer_hi"] and request.task_id.startswith("interview:")


def test_a_reply_is_sent_by_the_party_the_request_was_addressed_to(full_run):
    """'↳ re #N' in the trace always means: N's receiver answering N."""
    ids = by_id(full_run)
    for m in full_run.bus.messages:
        if m.reply_to:
            assert m.sender == ids[m.reply_to].receiver, (m.msg_id, m.kind, ids[m.reply_to].kind)


def test_interviewer_hands_each_answer_to_the_verifier(full_run):
    pairs = {(m.sender, m.receiver) for m in full_run.bus.messages if m.kind == "grade_request"}
    assert pairs == {("interviewer", "verifier")}


def test_parties_are_tagged_by_role(full_run):
    roles = {(m.sender, m.sender_role) for m in full_run.bus.messages}
    assert ("factbank", "tool") in roles and ("controller", "controller") in roles
    assert ("candidate", "human") in roles and ("researcher", "agent") in roles
    assert label("factbank") == "factbank[tool]" and label("verifier") == "verifier"


def test_beam_loser_is_ranked_not_rejected(full_run):
    ranked = [m for m in full_run.bus.messages if m.kind == "rank"]
    assert ranked and all("lost to" in m.summary or "outside beam" in m.summary for m in ranked)
    assert not any(m.kind == "prune" for m in full_run.bus.messages)


# ---- the bus is the channel ------------------------------------------------------------

def test_researcher_retry_reads_the_rejection_from_the_bus(tmp_path):
    ctx = make_ctx(tmp_path)
    run_research(ctx, [p for p in load_passages(DATA_DIR / "circulars") if p.pid == "VP24-p4"])
    first, reject, second = [m for m in ctx.bus.messages if m.kind in ("propose", "reject")][:3]
    assert (first.kind, reject.kind, second.kind) == ("propose", "reject", "propose")
    assert second.reply_to == reject.msg_id and second.attempt == 2
    assert second.payload["strategy"] == reject.payload["hint"]


def test_latest_reads_only_the_receivers_inbox():
    bus = MessageBus()
    bus.send("a", "b", "propose", "x", task="t1")
    bus.send("a", "c", "propose", "y", task="t1")
    bus.send("a", "b", "propose", "z", task="t2")
    assert bus.latest("b", "t1").summary == "x"
    assert bus.latest("b", "t1", kinds=("reject",)) is None


# ---- permissions ------------------------------------------------------------------------

def test_blocked_write_raises_and_is_logged(tmp_path):
    ctx = make_ctx(tmp_path)
    run_research(ctx, load_passages(DATA_DIR / "circulars"))
    fact = ctx.bank.current("gramin_awas", "income_limit")
    with pytest.raises(PermissionDenied, match="only research_controller may write"):
        ctx.bank.add(fact)                       # the shared view is read-only
    with pytest.raises(PermissionDenied):
        ctx.bank_for("curator").save()           # so is every agent's view
    with pytest.raises(PermissionDenied):
        ctx.bank_writer("curator")               # and the writer is not handed out
    denied = [m for m in ctx.bus.messages if m.kind == "denied"]
    assert len(denied) == 3 and {m.sender for m in denied} == {"controller", "curator"}
    assert isinstance(ctx.bank_writer("research_controller").add(fact)[0], str)  # the controller may


def test_researcher_has_no_bank_access(tmp_path):
    ctx = make_ctx(tmp_path)
    with pytest.raises(PermissionDenied):
        ctx.bank_for("researcher")
    assert isinstance(ctx.bank_for("verifier"), FactBankReader)


def test_reader_returns_copies(tmp_path):
    ctx = make_ctx(tmp_path)
    run_research(ctx, load_passages(DATA_DIR / "circulars"))
    fact = ctx.bank_for("curator").current("gramin_awas", "income_limit")
    fact.value = 1
    assert ctx.bank.current("gramin_awas", "income_limit").value == 250000


# ---- summary, LLM accounting, CLI ---------------------------------------------------------

def test_summary_shows_pairs_loops_and_caps(full_run):
    text = full_run.bus.summary({"max_research_attempts": 2, "max_followups": 2})
    assert "researcher → verifier" in text and "candidate[human] → interviewer" in text
    assert "research re-reads per passage" in text and "/ 1" in text
    stats = full_run.bus.stats()
    assert stats["research_rereads"] == (1, 1)    # VP24-p4 is re-read once
    assert stats["followups"][1] <= 2             # never more than the cap on one question


class FailingLLM(LLMClient):
    name = "fake"

    def complete_json(self, system, user, schema):
        return None  # every call falls back to rules


def test_llm_calls_are_on_the_bus_and_in_the_report(tmp_path):
    ctx = make_ctx(tmp_path, FailingLLM())
    run_research(ctx, load_passages(DATA_DIR / "circulars")[:2])
    calls = [m for m in ctx.bus.messages if m.kind == "llm_call"]
    assert calls and all(m.payload["fell_back"] for m in calls)
    assert {m.receiver for m in calls} == {"researcher"}
    posting = load_postings(DATA_DIR / "postings")[0]
    header = render_report(ctx, posting, "x", [], [], [])
    assert f"0 calls answered, {len(calls)} fell back to rules" in header


def test_cli_demo_prints_summary_and_tamper_denial(tmp_path, capsys):
    cli.main(["--store", str(tmp_path), "demo", "--tamper"])
    out = capsys.readouterr().out
    assert "blocked as expected" in out and "=== Coordination summary ===" in out
    assert "1 permission denials" in out


def test_trace_header_names_the_agents_and_each_workflow_pattern(tmp_path, capsys):
    """A reader should see who coordinates with whom before the first message line."""
    cli.main(["--trace", "--store", str(tmp_path), "demo", "--out", str(tmp_path / "out")])
    out = capsys.readouterr().out
    head = out.split("[001]", 1)[0]
    assert "agents: librarian, researcher, verifier, curator, critic, planner, interviewer" in head
    assert "pattern: researcher proposes a fact → verifier checks it" in head
    assert out.count("    pattern: ") == 4  # one per workflow, plus session Part 2 (general awareness)
    # proposals show a readable figure with its unit, not a raw float
    assert "[income_limit] = 200,000 INR per year (attempt 1)" in out
    assert "200000.0" not in out


# ---- diagrams -------------------------------------------------------------------------------

def test_diagrams_label_nodes_by_owner():
    blocks = render_all()
    assert set(blocks) == {"ingest", "research", "prepare", "interview"}
    assert 'propose("Researcher · propose"):::researcher' in blocks["research"]
    assert 'answer("Candidate · answer"):::candidate' in blocks["interview"]
    assert 'critic("Critic · critic"):::critic' in blocks["prepare"]
    assert all("```mermaid" in b and "classDef" in b for b in blocks.values())


def test_every_conditional_edge_is_labelled():
    """A reader must see which outcome takes which branch (grade → confirm, critic → revise, ...)."""
    import re
    for name, body in render_all().items():
        unlabelled = re.findall(r"^\s+\w+ -\.-> \w+;$", body, flags=re.M)
        assert unlabelled == [], (name, unlabelled)
    assert "wrong / outdated / ambiguous" in render_all()["interview"]


def test_readme_diagrams_are_up_to_date():
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    inner = readme.split(BEGIN, 1)[1].split(END, 1)[0]
    for body in render_all().values():
        assert body.replace("### ", "#### ", 1) in inner, "run `python -m hia.cli diagrams`"


def test_dumped_trace_starts_with_the_disclaimer(full_run, tmp_path):
    from hia.bus import load_trace
    path = tmp_path / "trace.jsonl"
    full_run.bus.dump(path)
    first = path.read_text(encoding="utf-8").splitlines()[0]
    assert "fictional" in first and "DISCLAIMER.md" in first
    assert len(load_trace(path)) == len(full_run.bus.messages)


def test_writer_is_only_requested_by_the_research_graph():
    """The permission check trusts the caller's role string, so the code itself must only
    ask for the writer where facts are published (and in the eval harness, which builds
    its own throw-away banks). The Researcher must not touch the fact bank at all."""
    import ast
    callers = set()
    for path in (PROJECT_ROOT / "hia").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        if any(isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "bank_writer" for n in ast.walk(tree)):
            callers.add(path.relative_to(PROJECT_ROOT).as_posix())
    assert callers == {"hia/graphs/research.py", "hia/eval.py", "hia/cli.py"}  # cli: the --tamper demo (denied)
    researcher = (PROJECT_ROOT / "hia" / "agents" / "researcher.py").read_text(encoding="utf-8")
    assert "bank" not in researcher
