"""Two-part sessions: job policy questions (Part 1), then general awareness (Part 2)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hia import awareness as aw
from hia import session
from hia.agents import RunContext
from hia.agents.candidate import CandidateLeft, ScriptedCandidate
from hia.bus import MessageBus
from hia.config import DATA_DIR, Settings
from hia.graphs import load_question_set, run_interview, run_prepare, run_research
from hia.live import LiveInterview
from hia.llm import OfflineLLM
from hia.report import render_report
from hia.tools.corpus import load_passages, load_postings

SAMPLE = aw.SAMPLE_PATH
BANK = aw.load_bank(SAMPLE)


@pytest.fixture(scope="module")
def store(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("session")
    ctx = RunContext.create(Settings(), OfflineLLM(), MessageBus(), store_dir=path)
    run_research(ctx, load_passages(DATA_DIR / "circulars"))
    postings = {p["posting_id"]: p for p in load_postings(DATA_DIR / "postings")}
    run_prepare(ctx, postings["housing_field_officer"], list(postings.values()))
    return path


@pytest.fixture()
def ctx(store) -> RunContext:
    return RunContext.create(Settings(), OfflineLLM(), MessageBus(), store_dir=store)


@pytest.fixture()
def posting():
    return {p["posting_id"]: p for p in load_postings(DATA_DIR / "postings")}["housing_field_officer"]


class Part2Candidate:
    """Answers Part 2 from a script; each reply is a fixed string or 'KEY' (the correct answer)."""
    name = "candidate"
    candidate_id = "t"

    def __init__(self, replies, leave_after: int | None = None):
        self.replies, self.asked, self.leave_after = list(replies), [], leave_after

    def respond(self, q, mode, prompt_hi):
        self.asked.append(prompt_hi)
        if self.leave_after is not None and len(self.asked) > self.leave_after:
            raise CandidateLeft("left")
        reply = self.replies.pop(0) if self.replies else "पता नहीं"
        if reply == "KEY":
            reply = next(b.answer for b in BANK if b.question_hi in prompt_hi)
        return reply, (1.0 if reply else 0.0)


def test_default_session_is_30_minutes():
    s = Settings()
    assert (s.interview_time_budget_s, s.awareness_time_budget_s, s.awareness_questions) == (1200, 600, 3)
    assert s.session_minutes == 30
    s.awareness_questions = 0
    assert s.session_minutes == 20


def test_part2_is_asked_and_graded_silently(ctx, posting):
    cand = Part2Candidate(["KEY", "गलत उत्तर", "KEY"])
    part2 = session.run_awareness(ctx, posting, cand, n=3, bank_path=SAMPLE, seed=3)
    assert [r["verdict"] for r in part2["results"]] == ["correct", "incorrect", "correct"]
    assert session.score(part2) == (2, 3)
    assert session.INTRO[0] in cand.asked[0]  # the switch to Part 2 is announced
    assert not any(r["key"] in p for r in part2["results"] for p in cand.asked)  # answers never shown
    subjects = {r["subject"] for r in part2["results"]}
    assert subjects <= set(session.SCHEME_SUBJECTS)  # questions fit the job's area


def test_clarification_and_repeat_in_part2(ctx, posting):
    cand = Part2Candidate(["समझ नहीं आया", "", "KEY"])
    part2 = session.run_awareness(ctx, posting, cand, n=1, bank_path=SAMPLE, seed=1)
    [r] = part2["results"]
    assert r["verdict"] == "correct" and len(r["clarifications"]) == 1
    assert len(cand.asked) == 3  # question, rephrasing, "please repeat"
    assert "दोहराएँ" in cand.asked[2]


def test_part2_time_budget(ctx, posting):
    ticks = iter([0, 0, 10_000, 10_000, 10_000])
    part2 = session.run_awareness(ctx, posting, Part2Candidate(["KEY"] * 3), n=3, bank_path=SAMPLE, seed=2,
                                  clock=lambda: next(ticks))
    assert len(part2["results"]) == 1 and len(part2["not_asked"]) == 2
    assert part2["stop_reason"] == "time budget"
    assert "Not asked (time budget)" in session.render_section(part2)


def test_candidate_leaving_keeps_part2_answers(ctx, posting):
    part2 = session.run_awareness(ctx, posting, Part2Candidate(["KEY"] * 3, leave_after=1), n=3,
                                  bank_path=SAMPLE, seed=2)
    assert len(part2["results"]) == 1 and part2["stop_reason"] == "candidate ended the session"


def test_scripted_candidate_part2_needs_scripted_answers(ctx, posting, tmp_path):
    data = json.loads((DATA_DIR / "candidates" / "candidate_a_housing.json").read_text(encoding="utf-8"))
    without = {**data, "answers": {k: v for k, v in data["answers"].items() if k != "general_awareness"}}
    path = tmp_path / "c.json"
    path.write_text(json.dumps(without, ensure_ascii=False), encoding="utf-8")
    cand = ScriptedCandidate(path)
    assert not cand.takes_awareness
    part2 = session.run_awareness(ctx, posting, cand, bank_path=SAMPLE)
    assert part2["results"] == [] and session.with_part2("REPORT", part2) == "REPORT"


def test_demo_candidate_part2_is_fixed(ctx, posting):
    """candidate_a's file fixes the sample questions, so every demo run asks and grades the same."""
    runs = []
    for _ in range(2):
        cand = ScriptedCandidate(DATA_DIR / "candidates" / "candidate_a_housing.json")
        assert cand.takes_awareness and cand.awareness_qids == ["S3", "S1", "S8"]
        part2 = session.run_awareness(ctx, posting, cand)
        runs.append([(r["qid"], r["verdict"], len(r["clarifications"])) for r in part2["results"]])
    assert runs[0] == runs[1] == [("S3", "correct", 0), ("S1", "incorrect", 1), ("S8", "correct", 0)]
    assert "hand-written practice set" in session.render_section(part2)


def test_report_has_part2_summary_and_section(ctx, posting):
    questions, not_asked = load_question_set(ctx, "housing_field_officer")
    cand = ScriptedCandidate(DATA_DIR / "candidates" / "candidate_a_housing.json")
    state = run_interview(ctx, questions, cand)  # Part 1 only here; Part 2 comes from Part2Candidate below
    part1 = render_report(ctx, posting, "t", questions, state["findings"], not_asked, timestamp=False)
    part2 = session.run_awareness(ctx, posting, Part2Candidate(["KEY", "x"]), n=2, bank_path=SAMPLE, seed=5)
    report = session.with_part2(part1, part2)
    assert report.startswith(part1.split("## Summary")[0])  # Part 1 unchanged above the summary
    summary = report.split("## Summary", 1)[1].split("\n## ", 1)[0]
    assert "**Part 2 · General awareness:** 1 / 2" in summary
    assert report.rstrip().split("\n## Part 2")[0].count("## Part 2") == 0
    assert "## Part 2 · General awareness (not part of the job assessment)" in report
    assert "Correct answer:" in report


def test_live_session_runs_both_parts(ctx, posting):
    ctx.settings.awareness_questions = 2
    questions, not_asked = load_question_set(ctx, "housing_field_officer")
    live = LiveInterview(ctx, posting, questions, not_asked)
    live.start()
    turn, seen = live.wait_for_turn(), []
    while turn is not None and len(seen) < 30:
        seen.append(turn.qid)
        turn = live.answer("पता नहीं")
    assert live.finished and not live.error
    assert [q for q in seen if q.startswith("GA")][:1] == ["GA1"] and "GA2" in seen
    assert seen.index("GA1") > max(i for i, q in enumerate(seen) if not q.startswith("GA"))  # Part 2 comes last
    assert "## Part 2 · General awareness" in live.report


def test_ending_during_part1_skips_part2(ctx, posting):
    questions, not_asked = load_question_set(ctx, "housing_field_officer")
    live = LiveInterview(ctx, posting, questions, not_asked)
    live.start()
    live.wait_for_turn()
    live.end()
    live._thread.join(5)
    assert live.part2 is None and "## Part 2" not in live.report
