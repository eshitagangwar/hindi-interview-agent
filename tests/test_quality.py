"""Question-quality audit (hia/quality.py): evidence separate from the Critic that chose the questions."""

from __future__ import annotations

import copy
import csv
from pathlib import Path

import pytest

from hia import quality
from hia.agents import RunContext
from hia.bus import MessageBus
from hia.config import DATA_DIR, Settings
from hia.graphs import run_prepare, run_research
from hia.llm import LLMClient, OfflineLLM
from hia.tools.corpus import load_passages, load_postings


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    store = tmp_path_factory.mktemp("quality")
    ctx = RunContext.create(Settings(), OfflineLLM(), MessageBus(), store_dir=store)
    run_research(ctx, load_passages(DATA_DIR / "circulars"))
    postings = {p["posting_id"]: p for p in load_postings(DATA_DIR / "postings")}
    posting = postings["housing_field_officer"]
    state = run_prepare(ctx, posting, list(postings.values()))
    return ctx, posting, state["questions"], state.get("uncovered", [])


def _by_topic(questions, topic):
    return next(q for q in questions if q.topic == topic and q.kind == "factual")


def test_prepared_set_passes_the_independent_checks(prepared):
    ctx, posting, questions, uncovered = prepared
    result = quality.audit(ctx, posting, questions, uncovered)
    h = quality.headline(result)
    for check in ("job_link", "source", "no_giveaway"):
        assert h[check][0] == h[check][1] > 0, check
    assert h["separates"][0] == h["separates"][1] > 0
    assert "judge" not in h  # offline: no judge


def test_simulated_candidates_get_the_right_verdicts(prepared):
    ctx, _, questions, _ = prepared
    d = quality.discrimination(ctx, _by_topic(questions, "income_limit"))
    verdicts = {r["who"].split(" (")[0]: r["verdict"] for r in d["rows"]}
    assert verdicts["knows the rule in force"] == "matched"
    assert verdicts["knows only the old rule"] == "outdated"
    assert verdicts["does not know"] != "matched" and verdicts["vague answer"] != "matched"
    docs = quality.discrimination(ctx, _by_topic(questions, "required_documents"))
    assert any(r["who"] == "knows part of the list" and r["verdict"] == "partial" for r in docs["rows"])


def test_behavioural_questions_skip_answer_checks(prepared):
    ctx, posting, questions, _ = prepared
    b = next(q for q in questions if q.kind == "behavioral")
    checks = quality.automatic_checks(ctx, posting, b)
    assert set(checks) == {"job_link", "one_thing"} and checks["job_link"][0]
    assert quality.discrimination(ctx, b) is None


def test_flags_a_question_that_gives_the_answer_away(prepared):
    ctx, posting, questions, _ = prepared
    q = copy.deepcopy(_by_topic(questions, "income_limit"))
    q.text_hi = "क्या आय सीमा ₹2,50,000 है?"
    ok, note = quality.automatic_checks(ctx, posting, q)["no_giveaway"]
    assert not ok and "contains the answer" in note


def test_flags_a_two_part_question_the_source_cannot_grade(prepared):
    ctx, posting, questions, _ = prepared
    q = copy.deepcopy(_by_topic(questions, "application_window_days"))
    q.text_hi = "आवेदन कितने दिनों के भीतर जमा करना होता है, और किस कार्यालय में?"
    ok, note = quality.automatic_checks(ctx, posting, q)["one_thing"]
    assert not ok and "ungraded" in note
    q.text_hi = "आवेदन कितने दिनों के भीतर जमा करना होता है?"
    assert quality.automatic_checks(ctx, posting, q)["one_thing"][0]


def test_flags_a_question_pinned_to_a_superseded_rule(prepared):
    ctx, posting, questions, _ = prepared
    q = copy.deepcopy(_by_topic(questions, "income_limit"))
    old = ctx.bank.history("gramin_awas", "income_limit")[0]
    q.fact_id, q.fact_version = old.fact_id, ctx.bank.pin(old)
    ok, note = quality.automatic_checks(ctx, posting, q)["source"]
    assert not ok and "no longer in force" in note


def test_flags_a_question_with_no_matching_duty(prepared):
    ctx, posting, questions, _ = prepared
    other = {**posting, "duties": [{"text_en": "Drive the office vehicle"}]}
    ok, _ = quality.automatic_checks(ctx, other, _by_topic(questions, "income_limit"))["job_link"]
    assert not ok


def test_uncovered_duty_is_reported(prepared):
    ctx, posting, questions, _ = prepared
    extra = {**posting, "duties": [*posting["duties"], {"text_en": "Drive the office vehicle"}]}
    result = quality.audit(ctx, extra, questions, [{"duty": "Drive the office vehicle", "reason": "uncovered"}])
    assert "Duty without a question: “Drive the office vehicle” (uncovered)" in quality.render(result)


class JudgeLLM(LLMClient):
    """Scores every question and always picks the first question shown (a position bias)."""
    name = "fake-judge"
    max_failures = 1000  # the Verifier's own LLM calls (other schemas) get no reply; keep the judge on

    def __init__(self, score: int = 4) -> None:
        self.score, self.calls = score, []

    def _request(self, system, user, schema):
        self.calls.append(user)
        if "verdict" not in schema["properties"] and "better" not in schema["properties"]:
            return None  # not a judge call
        if "better" in schema["properties"]:
            return {"better": "A", "why": "first one"}
        return {**{c: self.score for c in quality.CRITERIA}, "issues": [], "verdict": "fine"}


def test_judge_scores_and_blind_pairwise(prepared):
    ctx, posting, questions, uncovered = prepared
    judged_ctx = RunContext.create(Settings(), JudgeLLM(), MessageBus(), store_dir=ctx.store_dir)
    result = quality.audit(judged_ctx, posting, questions, uncovered, use_judge=True, seed=1)
    h = quality.headline(result)
    assert h["judged"] == len(questions)
    assert h["judge"] == {c: 4 for c in quality.CRITERIA}
    pairs = [r["judge"]["pair"] for r in result["rows"] if r["judge"]["pair"]]
    assert len(pairs) == sum(q.kind != "behavioral" for q in questions)
    # a judge that always says "A" must not always favour the prepared question: the order is randomised
    assert {p["winner"] for p in pairs} == {"prepared", "generic"}
    assert {p["order"] for p in pairs} == {"prepared first", "generic first"}


def test_judge_scores_are_clamped_and_low_scores_flagged(prepared):
    ctx, posting, questions, uncovered = prepared
    judged_ctx = RunContext.create(Settings(), JudgeLLM(score=0), MessageBus(), store_dir=ctx.store_dir)
    result = quality.audit(judged_ctx, posting, questions[:1], uncovered, use_judge=True)
    assert result["rows"][0]["judge"]["scores"]["clarity"] == 1
    assert any("judge scored clarity 1/5" in msg for _, msg in quality.flagged(result))


def test_rating_sheet_round_trip(prepared, tmp_path):
    ctx, posting, questions, uncovered = prepared
    result = quality.audit(ctx, posting, questions, uncovered)
    sheet = quality.write_rating_sheet(result, tmp_path / "sheet.csv")
    rows = list(csv.DictReader(sheet.open(encoding="utf-8-sig")))
    assert rows[0]["qid"] == "(how to score)" and len(rows) == len(questions) + 1
    filled = []
    for i, scores in enumerate([("5", "4", "", "x"), ("3", "4", "5", "2")]):
        path = tmp_path / f"rater{i}.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, quality.SHEET_FIELDS)
            w.writeheader()
            for r in rows:
                if not r["qid"].startswith("("):
                    r = {**r, **dict(zip(quality.CRITERIA, scores))}
                w.writerow(r)
        filled.append(path)
    s = quality.summarise_ratings(filled)
    assert s["raters"] == 2
    assert s["mean"]["relevance"] == 4 and s["mean"]["fairness"] == 5 and s["mean"]["meaningful"] == 2
    assert "Human ratings (2 rater(s))" in quality.render(result, s)


def test_cli_writes_report_and_sheet(prepared, tmp_path, monkeypatch, capsys):
    from hia import cli
    ctx, *_ = prepared
    cli.main(["--llm", "offline", "--store", str(ctx.store_dir), "quality", "--posting", "housing_field_officer",
              "--out", str(tmp_path)])
    out = capsys.readouterr().out
    assert "Separates prepared from unprepared" in out
    assert (tmp_path / "quality_housing_field_officer.md").exists()
    assert (tmp_path / "quality_housing_field_officer_rating_sheet.csv").exists()
