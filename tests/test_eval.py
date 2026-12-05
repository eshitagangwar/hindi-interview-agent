"""The evaluation harness (hia/eval.py) and its labelled data (data/eval/, all fictional).

The checks compare the variants and use thresholds rather than exact counts,
so adding a case or fixing a grader gap does not break them. The one exact
check is that samples/eval_results.md is up to date.
"""

import pytest

from hia import eval as ev
from hia.agents import RunContext
from hia.bus import MessageBus
from hia.config import DATA_DIR, SAMPLES_DIR, Settings
from hia.llm import OfflineLLM
from hia.report import _VERDICT_TEXT
from hia.tools.corpus import load_passages

REQUIRED_CATEGORIES = {"correct", "outdated", "wrong", "missing", "partial", "hedged", "ambiguous",
                       "compound_amount", "hindi_number_words", "list_variant"}


@pytest.fixture(scope="module")
def result():
    return ev.run_eval()


def test_cases_are_well_formed():
    cases = ev.load_cases()
    assert 20 <= len(cases) <= 40
    assert len({c["id"] for c in cases}) == len(cases)
    assert REQUIRED_CATEGORIES <= {c["category"] for c in cases}
    gold_keys = {(g["scheme"], g["topic"]) for g in ev.load_gold()}
    for c in cases:
        assert (c["scheme"], c["topic"]) in gold_keys, c["id"]  # every case asks about a gold fact
        assert c["final"] in _VERDICT_TEXT and (c.get("grade") is None or c["grade"] in _VERDICT_TEXT)
        assert c["turns"] and all(t["text"].strip() for t in c["turns"])
        if c.get("grade") is None:  # only an unhearable first turn has no first-turn label
            assert c["turns"][0].get("confidence", 1.0) < Settings().min_transcript_confidence


def test_eval_data_keeps_the_disclaimer():
    assert "fictional" in (DATA_DIR / "eval" / "README.md").read_text(encoding="utf-8").lower()
    assert "FICTIONAL" in (DATA_DIR / "eval" / "gold_facts.json").read_text(encoding="utf-8")
    assert "eval/answers.jsonl" in (DATA_DIR / "DISCLAIMER.md").read_text(encoding="utf-8")
    first = (DATA_DIR / "eval" / "answers.jsonl").read_text(encoding="utf-8").splitlines()[0]
    assert "FICTIONAL" in first and "_disclaimer" in first  # the file itself carries the disclaimer


def test_candidate_says_it_knows_no_more_when_turns_run_out():
    cand = ev.EvalCandidate({"id": "x", "turns": [{"text": "30 दिन", "confidence": 0.9}]})
    assert cand.respond(None, "question", "") == ("30 दिन", 0.9)
    assert cand.respond(None, "followup", "") == (ev.OUT_OF_TURNS, 1.0)
    assert cand.modes == ["question", "followup"]


def test_full_system_beats_the_one_way_ablation(result):
    full, one_way = result["interview"]["full"], result["interview"]["one-way"]
    assert full["n"] == one_way["n"] == len(ev.load_cases())
    assert full["accuracy"] >= 0.8
    assert full["accuracy"] - one_way["accuracy"] >= 0.2


def test_the_optional_confirmation_turn_trades_time_for_self_corrections(result):
    """Off by default: fewer turns. On: candidates can correct a slip, so more outcomes match."""
    full, confirm = result["interview"]["full"], result["interview"]["full_confirm"]
    assert confirm["accuracy"] >= 0.9 and confirm["correct"] > full["correct"]
    assert result["turns"]["full"] < result["turns"]["full_confirm"]


def test_grader_accuracy_and_confusion_add_up(result):
    g = result["grader"]
    assert g["accuracy"] >= 0.85
    assert sum(sum(row.values()) for row in g["confusion"].values()) == g["n"]
    assert g["correct"] == sum(row.get(label, 0) for label, row in g["confusion"].items())


def test_research_full_is_order_independent_one_way_is_not(result):
    for order in ("file order", "reverse order"):
        assert result["research"][order]["full"]["wrong"] == []
    # File order: the press notes arrive last, so their figures (one hedged, one firm) win in a bank
    # without rules.
    wrong = result["research"]["file order"]["one-way"]["wrong"]
    assert {(w["doc_type"], w["topic"]) for w in wrong} == {("press_note", "assistance_amount"),
                                                            ("press_note", "pension_amount")}
    # Reverse order: the 2024 circular arrives after its 2025 amendment and overwrites it.
    [old] = result["research"]["reverse order"]["one-way"]["wrong"]
    assert old["topic"] == "income_limit" and old["got"] < old["value"]


def test_one_way_publishes_the_hedged_press_note(tmp_path):
    ctx = RunContext.create(Settings(), OfflineLLM(), MessageBus(), store_dir=tmp_path)
    passages = load_passages(DATA_DIR / "circulars")
    bank = ev.one_way_research(ctx, passages)
    press = {p.pid for p in passages if p.doc_type == "press_note"}
    assert press & {f.pid for f in bank.all()}
    assert ctx.bus.messages == []  # one-way: nobody sent anything to anybody


def test_one_way_errors_are_attributed(result):
    causes = {c for r in result["cases"] for c in r["one_way_causes"]}
    assert {ev.CAUSE_REFERENCE, ev.CAUSE_HISTORY, ev.CAUSE_TURNS} <= causes
    for r in result["cases"]:
        assert (r["one_way_causes"] == []) == (r["one_way"]["verdict"] == r["final_label"])


def test_a_cause_is_only_listed_if_restoring_it_alone_fixes_the_case(result):
    by_id = {r["id"]: r for r in result["cases"]}
    # c11 answers ₹1,00,000 and corrects itself to ₹1,20,000 only when asked to confirm, a turn that is
    # off by default: so it is put down to the confirmation question, not to the grader.
    assert by_id["c11"]["one_way_causes"] == [ev.CAUSE_CONFIRM]
    # An outdated answer is fixed by the superseded history alone.
    outdated = [r for r in result["cases"] if r["final_label"] == "outdated"]
    assert outdated and all(ev.CAUSE_HISTORY in r["one_way_causes"] for r in outdated)


def test_one_way_message_cost_is_counted_on_a_bus(result):
    assert all(r["one_way"]["messages"] == 5 for r in result["cases"])  # ask, answer, request, grade, record
    assert result["grader_one_way"]["n"] == result["grader"]["n"]


def test_outdated_needs_supersession_history(result):
    for r in result["cases"]:
        if r["final_label"] == "outdated":
            assert r["full"]["verdict"] == "outdated" and r["one_way"]["verdict"] == "wrong"


def test_prepare_critic_prunes_and_one_way_commits_failing_questions(result):
    prune, prep = result["prepare"]["prune"], result["prepare"]
    assert 0 < prune["rejected"] < prune["reviewed"]
    assert prep["full"]["failing"] == []
    assert prep["one-way"]["committed"] and prep["one-way"]["failing"]


def test_retrieval_english_misses_hindi_hits(result):
    en, hi = result["retrieval"]["English glossary terms"], result["retrieval"]["Hindi glossary terms"]
    assert en["n"] == hi["n"] > 0
    assert en["hit@3"] < hi["hit@3"] and hi["hit@1"] <= hi["hit@3"] == hi["n"]


def test_coordination_costs_messages(result):
    assert result["messages"]["full"] > result["messages"]["one-way"]


def test_markdown_keeps_disclaimer_and_has_no_timestamp(result):
    md = ev.render_markdown(result)
    assert "All data here is fictional" in md and "DISCLAIMER.md" in md
    assert "UTC" not in md and "Generated by `python -m hia.cli eval`" in md


def test_samples_eval_results_are_up_to_date(result):
    """If this fails, run `python -m hia.cli eval` to refresh samples/eval_results.md."""
    path = SAMPLES_DIR / "eval_results.md"
    assert path.read_text(encoding="utf-8") == ev.render_markdown(result)


def test_cli_eval_writes_the_file(tmp_path, capsys):
    from hia.cli import main
    out = tmp_path / "eval.md"
    main(["--llm", "offline", "eval", "--out", str(out)])
    printed = capsys.readouterr().out
    assert out.exists() and "one-way" in printed and "Grader accuracy" in printed
