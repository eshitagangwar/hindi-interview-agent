"""FactBank events, conflict blocking, review queue, version pins and the demo CLI.

All circulars and figures here are fictional, like everything in data/ (see data/DISCLAIMER.md).
"""

import json
from pathlib import Path

import pytest

from hia.agents import RunContext
from hia.agents.candidate import ScriptedCandidate
from hia.agents.verifier import VerifierAgent
from hia.bus import MessageBus
from hia.config import DATA_DIR, Settings
from hia.graphs import load_question_set, run_interview, run_prepare, run_research
from hia.llm import OfflineLLM
from hia.models import Fact, Passage
from hia.tools.corpus import load_passages, load_postings
from hia.tools.factbank import FactBank

KP = "Kalpanik Pradesh"


def fact(circ: str, date: str, value=None, items=(), topic="income_limit", jurisdiction=KP,
         doc_type="circular", supersedes=None, pid="p1") -> Fact:
    return Fact(fact_id=f"{circ}:{pid}", scheme="gramin_awas", topic=topic,
                kind="list" if items else "number", unit="INR", circular_id=circ, page=1, pid=pid,
                effective_date=date, quote_hi=f"{circ} उद्धरण", quote_en="", value=value, items=list(items),
                jurisdiction=jurisdiction, doc_type=doc_type, supersedes=supersedes)


@pytest.fixture()
def bank(tmp_path: Path) -> FactBank:
    return FactBank(tmp_path / "factbank.json")


@pytest.fixture()
def ctx(tmp_path: Path) -> RunContext:
    return RunContext.create(Settings(), OfflineLLM(), MessageBus(), store_dir=tmp_path)


@pytest.fixture()
def postings():
    return {p["posting_id"]: p for p in load_postings(DATA_DIR / "postings")}


# ---- one test per event -----------------------------------------------------------

def test_new(bank):
    assert bank.add(fact("A", "2024-04-01", 200000)) == ("new", None)
    assert bank.current("gramin_awas", "income_limit").value == 200000


def test_already_stored_on_rerun(bank):
    bank.add(fact("A", "2024-04-01", 200000))
    event, other = bank.add(fact("A", "2024-04-01", 200000))
    assert event == "already_stored" and other.fact_id == "A:p1"
    assert len(bank.all()) == 1


def test_updated_replaces_in_place_instead_of_self_conflict(bank):
    bank.add(fact("A", "2024-04-01", 200000))
    event, old = bank.add(fact("A", "2024-04-01", 210000))
    assert event == "updated" and old.value == 200000
    assert bank.current("gramin_awas", "income_limit").value == 210000
    assert bank.open_reviews() == [] and len(bank.all()) == 1


def test_corroborates(bank):
    bank.add(fact("A", "2025-01-01", 200000))
    event, other = bank.add(fact("B", "2024-04-01", 200000))  # an older (or same-date) document restates it
    assert event == "corroborates" and other.fact_id == "A:p1"
    assert bank.current("gramin_awas", "income_limit").corroborated_by == ["B:p1"]


def test_newer_circular_with_the_same_value_reissues_it(bank):
    bank.add(fact("A", "2024-04-01", 200000))
    event, other = bank.add(fact("B", "2025-01-01", 200000))
    assert event == "reissues" and other.fact_id == "A:p1"
    current = bank.current("gramin_awas", "income_limit")
    assert current.fact_id == "B:p1" and current.corroborated_by == ["A:p1"]
    assert bank.get("A:p1").status == "superseded"


def test_list_corroboration_ignores_spacing_and_hyphens(bank):
    bank.add(fact("A", "2024-04-01", items=["आधार कार्ड", "आय-प्रमाण पत्र"], topic="required_documents"))
    event, _ = bank.add(fact("B", "2024-04-01", items=["आय‐प्रमाण  पत्र", " आधार कार्ड"], topic="required_documents"))
    assert event == "corroborates"


def test_supersedes_explicit_and_date_inferred(bank):
    bank.add(fact("A", "2024-04-01", 200000))
    event, old = bank.add(fact("B", "2025-04-01", 250000, supersedes="A"))
    assert event == "supersedes" and old.fact_id == "A:p1"
    assert bank.get("B:p1").supersession_basis == "explicit"
    assert bank.get("A:p1").superseded_by == "B:p1"
    bank.add(fact("C", "2026-04-01", 300000))
    assert bank.get("C:p1").supersession_basis == "date-inferred"
    assert [f.value for f in bank.history("gramin_awas", "income_limit")] == [250000, 200000]


def test_superseded_on_arrival_links_to_next_newer(bank):
    bank.add(fact("C", "2026-04-01", 300000))
    bank.add(fact("A", "2024-04-01", 200000))
    event, newer = bank.add(fact("B", "2025-04-01", 250000))
    assert event == "superseded_on_arrival" and newer.fact_id == "C:p1"
    assert bank.get("A:p1").superseded_by == "C:p1"  # A arrived when only C existed
    assert bank.current("gramin_awas", "income_limit").value == 300000


def test_conflict_blocks_topic_and_is_queued(bank):
    bank.add(fact("A", "2025-04-01", 250000))
    event, other = bank.add(fact("B", "2025-04-01", 260000))
    assert event == "conflict" and other.fact_id == "A:p1"
    assert bank.current("gramin_awas", "income_limit") is None
    assert bank.blocked("gramin_awas", "income_limit")
    [item] = bank.open_reviews()
    assert item["fact_ids"] == ["A:p1", "B:p1"] and len(item["passages"]) == 2


def test_resolves_conflict(bank):
    bank.add(fact("A", "2025-04-01", 250000))
    bank.add(fact("B", "2025-04-01", 260000))
    event, _ = bank.add(fact("C", "2025-10-01", 270000))
    assert event == "resolves_conflict"
    assert bank.current("gramin_awas", "income_limit").value == 270000
    assert {bank.get(i).superseded_by for i in ("A:p1", "B:p1")} == {"C:p1"}
    assert bank.open_reviews() == [] and bank.review_queue[0]["resolved_by"] == "C:p1"


def test_needs_review_for_press_note(bank):
    bank.add(fact("A", "2024-04-01", 120000, topic="assistance_amount"))
    event, other = bank.add(fact("PR", "2025-05-10", 150000, topic="assistance_amount", doc_type="press_note"))
    assert event == "needs_review" and other.fact_id == "A:p1"
    assert bank.current("gramin_awas", "assistance_amount").value == 120000  # press note never supersedes
    assert bank.get("PR:p1").status == "pending_review"
    assert bank.open_reviews()[0]["reason"].startswith("press_note")


def test_press_note_alone_is_not_published(bank):
    event, other = bank.add(fact("PR", "2025-05-10", 150000, doc_type="press_note"))
    assert (event, other) == ("needs_review", None)
    assert bank.current("gramin_awas", "income_limit") is None and bank.blocked("gramin_awas", "income_limit")


# ---- arrival orders after a conflict ------------------------------------------------

@pytest.mark.parametrize("date, value, event, current", [
    ("2024-04-01", 200000, "superseded_on_arrival", None),   # conflict, then older: still blocked
    ("2025-04-01", 270000, "conflict", None),                # conflict, then same date: joins the conflict
    ("2025-04-01", 250000, "corroborates", None),            # same date, same value as one side: still blocked
    ("2025-10-01", 270000, "resolves_conflict", 270000),     # conflict, then newer: resolved
])
def test_arrival_after_conflict(bank, date, value, event, current):
    bank.add(fact("A", "2025-04-01", 250000))
    bank.add(fact("B", "2025-04-01", 260000))
    assert bank.add(fact("C", date, value))[0] == event
    cur = bank.current("gramin_awas", "income_limit")
    assert (cur.value if cur else None) == current


def test_jurisdictions_never_supersede_each_other(bank):
    bank.add(fact("A", "2024-04-01", 200000))
    assert bank.add(fact("N", "2025-04-01", 300000, jurisdiction="Padosi Pradesh"))[0] == "new"
    assert bank.current("gramin_awas", "income_limit", KP).value == 200000
    assert bank.current("gramin_awas", "income_limit", "Padosi Pradesh").value == 300000


def test_bank_and_review_queue_persist(tmp_path):
    bank = FactBank(tmp_path / "factbank.json")
    bank.add(fact("A", "2025-04-01", 250000))
    bank.add(fact("B", "2025-04-01", 260000))
    bank.save()
    assert json.loads((tmp_path / "review_queue.json").read_text(encoding="utf-8"))["items"]
    again = FactBank(tmp_path / "factbank.json")
    assert again.blocked("gramin_awas", "income_limit") and len(again.open_reviews()) == 1
    assert again.add(fact("A", "2025-04-01", 250000))[0] == "already_stored"


def test_old_store_without_new_fields_still_loads(tmp_path):
    raw = fact("A", "2024-04-01", 200000).to_dict()
    for k in ("jurisdiction", "doc_type", "supersedes", "supersession_basis", "corroborated_by"):
        raw.pop(k)
    (tmp_path / "factbank.json").write_text(json.dumps({"facts": [raw]}), encoding="utf-8")
    assert FactBank(tmp_path / "factbank.json").current("gramin_awas", "income_limit").value == 200000


# ---- research graph on the real (fictional) corpus ------------------------------------

def test_second_research_run_is_quiet_and_keeps_supersession(ctx):
    passages = load_passages(DATA_DIR / "circulars")
    run_research(ctx, passages)
    ctx.bus.messages.clear()
    run_research(ctx, passages)
    events = [m.payload.get("event") for m in ctx.bus.messages if m.kind == "publish"]
    assert set(events) == {"already_stored"}
    assert ctx.bank.current("gramin_awas", "income_limit").value == 250000
    assert ctx.bank.get("KP-GAY-2025-03:GAY25-p1").supersession_basis == "explicit"


def test_verifier_requires_source_metadata(ctx):
    p = Passage(pid="X", circular_id="KP-X", scheme="gramin_awas", jurisdiction="", doc_type="circular",
                page=1, effective_date="", text_hi="वार्षिक आय सीमा ₹2,00,000 है।", text_en="")
    ok, reason = VerifierAgent(ctx).check_fact({"topic": "income_limit", "kind": "number", "value": 200000}, p)
    assert not ok and "effective_date" in reason and "jurisdiction" in reason


def test_prepare_marks_conflicted_topic_pending_review(ctx, postings):
    run_research(ctx, load_passages(DATA_DIR / "circulars"))
    clash = fact("KP-GAY-2025-09", "2025-04-01", 275000)  # same date as KP-GAY-2025-03, other value
    clash.quote_hi = "वार्षिक आय सीमा ₹2,75,000 होगी।"
    assert ctx.bank_writer("research_controller").add(clash)[0] == "conflict"
    state = run_prepare(ctx, postings["housing_field_officer"], list(postings.values()))
    assert [u["topic"] for u in state["pending_review"]] == ["income_limit"]
    assert "income_limit" not in [u["topic"] for u in state["uncovered"]]
    _, not_asked = load_question_set(ctx, "housing_field_officer")
    assert {"topic": "income_limit", "reason": "pending_review"}.items() <= next(
        u for u in not_asked if u["topic"] == "income_limit").items()


# ---- version pinning ---------------------------------------------------------------

def test_questions_pin_the_fact_version(ctx, postings):
    run_research(ctx, load_passages(DATA_DIR / "circulars"))
    run_prepare(ctx, postings["housing_field_officer"], list(postings.values()))
    questions, _ = load_question_set(ctx, "housing_field_officer")
    q = next(q for q in questions if q.topic == "income_limit")
    assert q.fact_version == {"fact_id": "KP-GAY-2025-03:GAY25-p1", "circular_id": "KP-GAY-2025-03",
                              "effective_date": "2025-04-01", "value": "250,000", "status": "current"}


def test_research_between_prepare_and_interview_is_not_graded_against_stale_fact(ctx, postings):
    """Regression: research → prepare → research (new circular) → interview."""
    run_research(ctx, load_passages(DATA_DIR / "circulars"))
    run_prepare(ctx, postings["housing_field_officer"], list(postings.values()))
    newer = fact("KP-GAY-2026-01", "2026-04-01", 300000)
    assert ctx.bank_writer("research_controller").add(newer)[0] == "supersedes"
    questions, _ = load_question_set(ctx, "housing_field_officer")
    candidate = ScriptedCandidate(DATA_DIR / "candidates" / "candidate_a_housing.json")
    state = run_interview(ctx, questions, candidate)
    verdicts = {f.topic: f.verdict for f in state["findings"]}
    assert verdicts["income_limit"] == "stale"
    assert verdicts["required_documents"] == "matched"  # untouched topics are still graded
    stale = next(f for f in state["findings"] if f.topic == "income_limit")
    assert stale.answers_hi == []  # the question was not even asked
    assert any(m.kind == "stale" for m in ctx.bus.messages)


# ---- CLI: repeatable demo, samples untouched -------------------------------------------

def test_demo_uses_fresh_store_and_leaves_samples_alone(tmp_path, monkeypatch, capsys):
    from hia import cli
    samples = tmp_path / "samples"
    monkeypatch.setattr(cli, "SAMPLES_DIR", samples)
    monkeypatch.setattr(cli, "DEMO_DIR", tmp_path / "hia_demo")
    monkeypatch.chdir(tmp_path)
    traces = []
    for _ in range(2):  # a second run must look exactly like the first
        cli.main(["demo"])
        assert not (tmp_path / "hia_demo" / "leftover.txt").exists()  # the previous run's folder was wiped
        (tmp_path / "hia_demo" / "leftover.txt").write_text("x")
        traces.append((tmp_path / "hia_demo" / "reports" / "trace_demo.jsonl").read_text(encoding="utf-8"))
    out = capsys.readouterr().out
    assert not samples.exists()
    stores = [line.split("Store: ")[1] for line in out.splitlines() if line.startswith("Store: ")]
    assert stores == [str(tmp_path / "hia_demo")] * 2  # one fixed folder, no pile of temp dirs
    assert traces[0] == traces[1]
    assert "supersedes KP-GAY-2024-07:GAY24-p1" in traces[1] and "already in bank" not in traces[1]


def test_demo_save_samples_flag(tmp_path, monkeypatch):
    from hia import cli
    samples = tmp_path / "samples"
    monkeypatch.setattr(cli, "SAMPLES_DIR", samples)
    cli.main(["--store", str(tmp_path / "store"), "demo", "--save-samples"])
    assert (samples / "trace_demo.jsonl").exists()
    assert (samples / "report_housing_field_officer_candidate_a.md").exists()


# ---- arrival order must not decide the current fact --------------------------------

def test_newer_circular_restating_one_side_resolves_a_same_date_conflict(bank):
    bank.add(fact("A", "2024-01-01", 200000))
    assert bank.add(fact("B", "2024-01-01", 250000))[0] == "conflict"
    event, _ = bank.add(fact("C", "2025-01-01", 250000))
    assert event == "resolves_conflict"
    assert bank.current("gramin_awas", "income_limit").fact_id == "C:p1"
    assert bank.open_reviews() == []
    assert "B:p1" in bank.get("C:p1").corroborated_by  # it re-issues B's value


@pytest.mark.parametrize("order", [("A", "B", "C"), ("A", "C", "B"), ("B", "C", "A"), ("C", "A", "B"),
                                   ("C", "B", "A"), ("B", "A", "C")])
def test_newest_circular_wins_in_any_arrival_order(tmp_path, order):
    facts = {"A": fact("A", "2024-01-01", 200000), "B": fact("B", "2025-01-01", 250000),
             "C": fact("C", "2025-06-01", 200000)}
    bank = FactBank(tmp_path / f"{''.join(order)}.json")
    for name in order:
        bank.add(facts[name])
    current = bank.current("gramin_awas", "income_limit")
    assert (current.fact_id, current.value) == ("C:p1", 200000), order
