"""Clarification turns: the candidate asks ("समझ नहीं आया", "X का मतलब?") instead of answering.

The interview (and the practice round) must reply, re-ask the same question, never
grade the request, never give the answer away, and stop clarifying after the cap.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hia import awareness as aw
from hia.agents import RunContext
from hia.agents.clarifier import Clarifier, detect, leaks
from hia.bus import MessageBus
from hia.config import DATA_DIR, Settings
from hia.graphs import run_interview, run_research
from hia.llm import LLMClient, OfflineLLM
from hia.models import Question
from hia.report import render_report
from hia.tools.corpus import load_passages


# ---- detection ----------------------------------------------------------------------

@pytest.mark.parametrize("text", ["समझ नहीं आया", "मुझे सवाल समझ में नहीं आया", "फिर से पूछिए", "दोबारा बोलिए",
                                  "ग्राम सभा का मतलब क्या है?", "आसान शब्दों में पूछिए", "sorry, I didn't understand",
                                  "Can you repeat?", "What does assistance mean?", "साफ़ नहीं सुना"])
def test_clear_requests(text):
    assert detect(text) == "clear"


@pytest.mark.parametrize("text", ["आय सीमा ढाई लाख है", "पता नहीं", "", "आधार कार्ड और राशन कार्ड",
                                  "समझ नहीं आया पर शायद 100 दिन",          # an answer with a preamble (figure)
                                  "मुझे लगता है कि मैं समझ नहीं पा रहा कि आपकी योजना में कौन से दस्तावेज और "
                                  "क्या-क्या शर्तें हैं लेकिन आधार कार्ड तो ज़रूर लगता होगा"])  # long → answer
def test_answers_are_not_requests(text):
    assert detect(text) is None


def test_question_mark_alone_is_only_maybe():
    assert detect("100 दिन?") == "maybe"


def test_leak_check():
    assert leaks("सीमा 2,50,000 रुपये है", numbers=[250000])
    assert leaks("सीमा 2.5 लाख है", numbers=[250000])
    assert leaks("यह २५०००० है", numbers=[250000])
    assert leaks("जैसे राशन कार्ड", phrases=["राशन कार्ड"])
    assert not leaks("आय सीमा कितनी है? रुपये में बताइए।", numbers=[250000], phrases=["राशन कार्ड"])
    assert not leaks("राशन की दुकान", phrases=["राशन कार्ड"])         # a whole phrase, not one word of it
    collector = {"जिलाधिकारी", "कलेक्टर"}
    assert leaks("यह कलेक्टर होता है", groups=[collector])               # half of an option's words
    assert not leaks("पंचायती राज की सभा", groups=[{"पंच"}])          # whole words: पंचायती ≠ पंच
    assert not leaks("गांव के स्तर की सभा", groups=[{"गांव", "मतदाता", "सूची", "दर्ज", "सभी", "वयस्क"}])


# ---- the Clarifier with an LLM ------------------------------------------------------

class FakeLLM(LLMClient):
    name = "fake"

    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def _request(self, system, user, schema):
        self.calls.append(user)
        return self.reply(user) if callable(self.reply) else self.reply


SIMPLE = ("सरल प्रश्न", "simple question")


def test_llm_reply_is_used():
    llm = FakeLLM({"intent": "clarification", "reply_hi": "ग्राम सभा गाँव के लोगों की सभा है। सवाल: ...",
                   "reply_en": "The Gram Sabha is the village assembly. Question: ..."})
    c = Clarifier(llm, "test").respond("ग्राम सभा का मतलब?", "प्रश्न", "question", SIMPLE)
    assert c["decided_by"] == "fake" and c["reply_hi"].startswith("ग्राम सभा")
    assert "Candidate's reply: ग्राम सभा का मतलब?" in llm.calls[0]


def test_llm_reply_that_gives_the_answer_is_withheld():
    llm = FakeLLM({"intent": "clarification", "reply_hi": "सीमा ₹2,50,000 है, अब बताइए", "reply_en": "x"})
    c = Clarifier(llm, "test").respond("समझ नहीं आया", "प्रश्न", "", SIMPLE, numbers=[250000])
    assert c["reply_hi"] == SIMPLE[0] and "withheld" in c["decided_by"]


def test_llm_can_say_it_is_an_answer():
    llm = FakeLLM({"intent": "answer", "reply_hi": "", "reply_en": ""})
    assert Clarifier(llm, "test").respond("100 दिन?", "प्रश्न", "", SIMPLE) is None


def test_llm_decides_a_question_mark_offline_does_not():
    llm = FakeLLM({"intent": "clarification", "reply_hi": "इसका अर्थ ... सवाल: ...", "reply_en": "..."})
    assert Clarifier(llm, "test").respond("ये कौन सी योजना है?", "प्रश्न", "", SIMPLE) is not None
    assert Clarifier(OfflineLLM(), "test").respond("ये कौन सी योजना है?", "प्रश्न", "", SIMPLE) is None


def test_broken_llm_falls_back_to_rules():
    c = Clarifier(FakeLLM(None), "test").respond("समझ नहीं आया", "प्रश्न", "", SIMPLE)
    assert c["reply_hi"] == SIMPLE[0] and c["decided_by"] == "rules (fake unavailable)"


def test_normal_answers_cost_no_llm_call():
    llm = FakeLLM({"intent": "clarification", "reply_hi": "x", "reply_en": "x"})
    assert Clarifier(llm, "test").respond("ढाई लाख रुपये", "प्रश्न", "", SIMPLE) is None
    assert llm.calls == []


# ---- the job interview --------------------------------------------------------------

@pytest.fixture(scope="module")
def bank_dir(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("bank")
    run_research(RunContext.create(Settings(), OfflineLLM(), MessageBus(), store_dir=path),
                 load_passages(DATA_DIR / "circulars"))
    return path


def make_ctx(bank_dir, llm=None, **settings) -> RunContext:
    return RunContext.create(Settings(**settings), llm or OfflineLLM(), MessageBus(), store_dir=bank_dir)


class Script:
    name, candidate_id = "candidate", "scripted"

    def __init__(self, *turns):
        self.turns, self.modes, self.prompts = list(turns), [], []

    def respond(self, q, mode, text_hi):
        self.modes.append(mode)
        self.prompts.append(text_hi)
        return (self.turns.pop(0), 1.0) if self.turns else ("पता नहीं।", 1.0)


def income(ctx) -> Question:
    fact = ctx.bank.current("gramin_awas", "income_limit")
    return Question(qid="Q-income", kind="factual", topic="income_limit", text_hi="आय सीमा कितनी है?",
                    text_en="What is the income limit?", answer_type="number", fact_id=fact.fact_id,
                    fact_version=ctx.bank.pin(fact))


def documents(ctx) -> Question:
    fact = ctx.bank.current("gramin_awas", "required_documents")
    return Question(qid="Q-docs", kind="factual", topic="required_documents",
                    text_hi="कौन-कौन से दस्तावेज आवश्यक हैं?", text_en="Which documents are required?",
                    answer_type="list", fact_id=fact.fact_id, fact_version=ctx.bank.pin(fact))


def test_clarify_then_correct_answer_is_unprompted(bank_dir):
    ctx = make_ctx(bank_dir)
    cand = Script("समझ नहीं आया", "ढाई लाख रुपये")
    [f] = run_interview(ctx, [income(ctx)], cand)["findings"]
    assert cand.modes == ["question", "clarify"]
    assert "आसान शब्दों" in cand.prompts[1] and "250000" not in cand.prompts[1].replace(",", "")
    assert f.verdict == "matched" and f.first_verdict == "matched"
    assert f.answers_hi == ["ढाई लाख रुपये"]                # the request is not an answer
    assert [c["request"] for c in f.clarifications] == ["समझ नहीं आया"]
    assert f.trail == [["question", "matched"]] and f.followups == 0


def test_clarification_cap_then_graded(bank_dir):
    ctx = make_ctx(bank_dir)
    cand = Script("समझ नहीं आया", "फिर से पूछिए", "समझ नहीं आया")
    [f] = run_interview(ctx, [income(ctx)], cand)["findings"]
    assert cand.modes[:3] == ["question", "clarify", "clarify"]
    assert len(f.clarifications) == ctx.settings.max_clarifications == 2
    assert f.answers_hi[0] == "समझ नहीं आया"                # the third one counted as the answer


def test_clarify_during_followup_keeps_the_followup(bank_dir):
    ctx = make_ctx(bank_dir)
    cand = Script("आधार कार्ड", "मतलब क्या?", "आय प्रमाण पत्र और राशन कार्ड")
    [f] = run_interview(ctx, [documents(ctx)], cand)["findings"]
    assert cand.modes == ["question", "followup", "clarify"]
    assert cand.prompts[2].startswith("कोई बात नहीं। मेरा सवाल था:")
    assert f.verdict == "matched" and f.answers_hi == ["आधार कार्ड", "आय प्रमाण पत्र और राशन कार्ड"]


def test_llm_clarification_in_interview_never_sees_or_leaks_the_answer(bank_dir):
    seen = []

    def reply(user):
        seen.append(user)
        if "Candidate's reply" in user:  # clarifier call: try to leak the figure
            return {"intent": "clarification", "reply_hi": "सीमा ₹2,50,000 है", "reply_en": "It is 250000"}
        return None  # every other agent falls back to rules

    ctx = make_ctx(bank_dir, llm=FakeLLM(reply))
    cand = Script("समझ नहीं आया", "ढाई लाख रुपये")
    [f] = run_interview(ctx, [income(ctx)], cand)["findings"]
    clar_call = next(u for u in seen if "Candidate's reply" in u)
    assert "250000" not in clar_call.replace(",", "") and "2,50,000" not in clar_call
    assert "2,50,000" not in cand.prompts[1] and "withheld" in f.clarifications[0]["decided_by"]


def test_report_and_summary_show_clarifications(bank_dir):
    ctx = make_ctx(bank_dir)
    q = income(ctx)
    state = run_interview(ctx, [q], Script("समझ नहीं आया", "ढाई लाख रुपये"))
    md = render_report(ctx, {"posting_id": "p", "title_en": "T", "title_hi": "T"}, "c", [q], state["findings"], [])
    assert "Asked for clarification (1×, not graded)" in md and "“समझ नहीं आया”" in md
    assert "clarifications per question" in ctx.bus.summary({"max_clarifications": 2})


def test_time_up_right_after_a_clarification(bank_dir):
    ctx = make_ctx(bank_dir, interview_time_budget_s=5)
    clock = iter([0.0, 0.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0])
    [f] = run_interview(ctx, [income(ctx)], Script("समझ नहीं आया"), clock=lambda: next(clock, 100.0))["findings"]
    assert f.verdict == "missing" and f.answers_hi == [] and len(f.clarifications) == 1


# ---- the practice round -------------------------------------------------------------

BANK = {q.qid: q for q in aw.load_bank(aw.SAMPLE_PATH)}


def test_practice_round_clarifies_then_grades():
    rnd = aw.AwarenessRound([BANK["S3"]])
    r = rnd.answer("समझ नहीं आया")
    assert r["kind"] == "clarify" and not rnd.finished and BANK["S3"].question_hi in r["reply_hi"]
    r = rnd.answer("100 दिन")
    assert r["kind"] == "graded" and r["verdict"] == "correct" and rnd.finished
    assert [c["request"] for c in r["clarifications"]] == ["समझ नहीं आया"]
    assert "You asked: “समझ नहीं आया”" in rnd.summary_md(timestamp=False)


def test_practice_round_cap_counts_as_no_answer():
    rnd = aw.AwarenessRound([BANK["S3"]])
    assert [rnd.answer("समझ नहीं आया")["kind"] for _ in range(3)] == ["clarify", "clarify", "graded"]
    assert rnd.results[0]["verdict"] == "no_answer"


def test_practice_clarification_cannot_name_any_option():
    numbers, groups = aw.answer_giveaways(BANK["S8"])
    assert {"जिलाधिकारी", "कलेक्टर"} in groups and any("प्रधान" in g for g in groups)
    llm = FakeLLM({"intent": "clarification", "reply_hi": "यह अधिकारी कलेक्टर जैसा होता है...", "reply_en": "x"})
    r = aw.AwarenessRound([BANK["S8"]], llm=llm).answer("समझ नहीं आया")
    assert "कलेक्टर" not in r["reply_hi"] and "withheld" in r["decided_by"]
    assert sorted(aw.answer_giveaways(BANK["S3"])[0]) == [50.0, 100.0, 150.0, 200.0]
