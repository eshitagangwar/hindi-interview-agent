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
    for r, p in zip(part2["results"], [cand.asked[0], cand.asked[1], cand.asked[2]]):
        q = next(b for b in BANK if b.question_hi == r["question_hi"])
        assert all(f"{i + 1}. {o}" in p for i, o in enumerate(q.options))  # every option shown, numbered
        shown = p.replace(aw.CHOOSE_HI.format(n=len(q.options)), "")  # the reply instruction says "सही विकल्प"
        assert "सही" not in shown and "✓" not in shown and "correct" not in shown.lower()  # none marked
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


# ---- Part 2 in both languages, with options ----------------------------------------------------
class EnglishCandidate(Part2Candidate):
    def respond(self, q, mode, prompt_hi):
        self.english = [*getattr(self, "english", []), q.text_en]
        return super().respond(q, mode, prompt_hi)


def test_part2_shows_options_and_english(ctx, posting):
    cand = EnglishCandidate(["2"])  # the option number is the answer
    part2 = session.run_awareness(ctx, posting, cand, n=1, bank_path=SAMPLE, seed=3)
    q = next(b for b in BANK if b.question_hi in cand.asked[0])
    assert q.question_en and f"\n\n{q.question_en}\n1. " in cand.english[0]
    assert all(f"{i + 1}. {o}" in cand.english[0] for i, o in enumerate(q.options_en))
    assert "सही विकल्प की संख्या लिखिए: 1 से 4" in cand.asked[0] and "option number: 1 to 4" in cand.english[0]
    want = "correct" if q.answer_index == 1 else "incorrect"
    assert part2["results"][0]["verdict"] == want


def test_milu_question_is_translated_by_the_llm_and_left_hindi_only_offline():
    q = aw.AwarenessQuestion("M1", "भारत की राजधानी क्या है?", ["मुंबई", "नई दिल्ली"], 1)

    class FakeLLM:
        enabled, name = True, "fake"

        def __init__(self, out):
            self.out, self.calls = out, 0

        def complete_json(self, system, user, schema):
            self.calls += 1
            assert "नई दिल्ली" in user and "do not add, explain or hint at the answer" in system
            return self.out

    aw.translate(q, None)
    assert q.question_en == ""                                       # offline: stays Hindi only
    aw.translate(q, FakeLLM({"question_en": "What is the capital?", "options_en": ["Mumbai"]}))
    assert q.question_en == ""                                       # wrong option count: rejected
    llm = FakeLLM({"question_en": "What is the capital of India?", "options_en": ["Mumbai", "New Delhi"]})
    aw.translate(q, llm)
    aw.translate(q, llm)                                             # already translated: no second call
    assert (q.question_en, q.options_en, llm.calls) == ("What is the capital of India?", ["Mumbai", "New Delhi"], 1)
    rnd = aw.AwarenessRound([q], show_options=True)
    assert rnd.prompt_en() == ("What is the capital of India?\n1. Mumbai\n2. New Delhi\n"
                               "(Reply with the option number: 1 to 2)")


def test_offline_milu_part2_says_there_is_no_english(ctx, posting, tmp_path):
    bank = tmp_path / "milu.jsonl"
    bank.write_text(json.dumps({"question": "भारत की राजधानी क्या है?", "option1": "मुंबई", "option2": "नई दिल्ली",
                                "target": "option2", "subject": "Politics and Governance"},
                               ensure_ascii=False) + "\n", encoding="utf-8")
    cand = EnglishCandidate(["२"])  # Devanagari digit
    part2 = session.run_awareness(ctx, posting, cand, n=1, bank_path=bank)
    assert part2["results"][0]["verdict"] == "correct"
    assert "1. मुंबई\n2. नई दिल्ली" in cand.asked[0] and "no English translation offline" in cand.english[0]


def test_options_are_on_separate_lines_in_the_web_chat():
    import importlib.util
    spec = importlib.util.spec_from_file_location("app_helpers", Path(__file__).parents[1] / "app" / "streamlit_app.py")
    src = spec.loader.get_source("app_helpers")
    ns: dict = {}
    exec(src[src.index("def _per_line"):src.index("def party")], ns)
    assert ns["bold"]("प्रश्न?\n1. एक\n2. दो") == "**प्रश्न?**  \n**1. एक**  \n**2. दो**"
    assert ns["italic"]("Q?\n1. one") == "*Q?*  \n*1. one*"


@pytest.mark.parametrize("reply, want", [("2", 1), ("२", 1), ("(2)", 1), ("2.", 1), ("option 2", 1),
                                         ("विकल्प 2", 1), ("उत्तर 3", 2), ("ख", 1), ("B", 1), ("5", None),
                                         ("0", None), ("73वाँ संशोधन", None)])
def test_option_number_replies(reply, want):
    assert aw._choice_letter(reply, 4) == want
