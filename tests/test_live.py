"""The chat-driven interview used by the UI: same graph, answers arrive one at a time."""

from pathlib import Path

from hia.agents import RunContext
from hia.bus import MessageBus
from hia.config import DATA_DIR, Settings
from hia.graphs import run_prepare, run_research
from hia.live import LiveInterview
from hia.llm import OfflineLLM
from hia.tools.corpus import load_passages, load_postings


def session(tmp_path: Path) -> LiveInterview:
    ctx = RunContext.create(Settings(), OfflineLLM(), MessageBus(), store_dir=tmp_path)
    run_research(ctx, load_passages(DATA_DIR / "circulars"))
    postings = load_postings(DATA_DIR / "postings")
    posting = next(p for p in postings if p["posting_id"] == "housing_field_officer")
    prep = run_prepare(ctx, posting, postings)
    s = LiveInterview(ctx, posting, prep["questions"])
    s.start()
    return s


def test_a_full_chat_interview_ends_with_a_report(tmp_path):
    s = session(tmp_path)
    turn = s.wait_for_turn()
    assert turn.qid == "Q-income_limit-specific" and turn.mode == "question" and turn.text_en
    turn = s.answer("सीमा ₹2.5 लाख है")                 # strong → Planner asks the scenario probe
    assert turn.qid == "Q-income_limit-scenario"
    answers = {"Q-income_limit-scenario": "सीमा ₹2.5 लाख है, इसलिए परिवार पात्र है",
               "Q-required_documents-specific": "आधार कार्ड, आय प्रमाण पत्र, राशन कार्ड",
               "Q-assistance_amount-open-r": "₹1,20,000",
               "Q-application_window_days-specific": "30 दिन",
               "B1": "मैं परिवार की मदद करूँगा और तहसील से प्रमाण पत्र बनवाऊँगा"}
    while turn is not None:
        turn = s.answer(answers.get(turn.qid, "पता नहीं"))
    assert s.finished and not s.error
    assert {f.verdict for f in s.state["findings"] if f.kind == "factual"} == {"matched"}
    assert "Why this question now (Planner)" in s.report


def test_ending_early_keeps_findings_and_lists_the_rest(tmp_path):
    s = session(tmp_path)
    s.wait_for_turn()
    s.answer("सीमा दो लाख है")      # outdated → recorded at once; the next question is asked
    s.end()
    assert s.finished and not s.error
    f = s.state["findings"][0]
    assert f.verdict == "outdated" and f.confirms == 0
    assert s.state["not_asked"] and "candidate ended the session" in s.report


def test_empty_answer_asks_again(tmp_path):
    s = session(tmp_path)
    s.wait_for_turn()
    turn = s.answer("")
    assert turn.mode == "repeat"
    s.end()
