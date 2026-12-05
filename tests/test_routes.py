"""One test per interview route (graphs/interview.py), offline, with scripted candidates.

Each test drives the LangGraph interview with a tiny script of answers and
checks both the recorded Finding and the path taken (how many turns, which
modes). The fact bank is the real (fictional) research output.
"""

from pathlib import Path

import pytest

from hia.agents import RunContext
from hia.agents.interviewer import InterviewerAgent
from hia.agents.verifier import CONCLUSION_ITEM, VerifierAgent, eligibility_conclusion, expected_conclusion
from hia.bus import MessageBus
from hia.config import DATA_DIR, Settings
from hia.graphs import run_interview, run_research
from hia.llm import OfflineLLM
from hia.models import Question
from hia.report import render_report
from hia.tools.corpus import load_passages

SCENARIO_HI = "एक परिवार की वार्षिक आय ₹2,40,000 है। ग्रामीण आवास योजना की आय सीमा कितनी है, और क्या यह परिवार पात्र है?"


@pytest.fixture(scope="module")
def bank_dir(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("bank")
    run_research(RunContext.create(Settings(), OfflineLLM(), MessageBus(), store_dir=path),
                 load_passages(DATA_DIR / "circulars"))
    return path


@pytest.fixture()
def ctx(bank_dir) -> RunContext:
    # These routes include the optional confirmation turn (off by default; see test_default_* below).
    return RunContext.create(Settings(confirm_answers=True), OfflineLLM(), MessageBus(), store_dir=bank_dir)


class Script:
    """Candidate that replays (text, confidence) turns and records the modes it was asked in."""

    name = "candidate"
    candidate_id = "scripted"

    def __init__(self, *turns, clock=None, seconds_per_turn=0.0):
        self.turns = [t if isinstance(t, tuple) else (t, 1.0) for t in turns]
        self.modes: list[str] = []
        self.prompts: list[str] = []
        self.clock, self.seconds = clock, seconds_per_turn

    def respond(self, q, mode, text_hi):
        self.modes.append(mode)
        self.prompts.append(text_hi)
        if self.clock:
            self.clock.now += self.seconds
        return self.turns.pop(0) if self.turns else ("पता नहीं।", 1.0)


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def question(ctx, topic, text_hi="", answer_type="number", qid=None, **kw) -> Question:
    fact = ctx.bank.current("gramin_awas", topic)
    return Question(qid=qid or f"Q-{topic}", kind="factual", topic=topic, text_hi=text_hi or f"{topic} कितनी है?",
                    text_en=f"What is the {topic}?", answer_type=answer_type, fact_id=fact.fact_id,
                    fact_version=ctx.bank.pin(fact), **kw)


def income(ctx, text_hi="आय सीमा कितनी है?", **kw):
    return question(ctx, "income_limit", text_hi, **kw)


def documents(ctx):
    return question(ctx, "required_documents", "कौन-कौन से दस्तावेज आवश्यक हैं?", answer_type="list")


def scenario(ctx):
    fact = ctx.bank.current("gramin_awas", "income_limit")
    return income(ctx, qid="Q-scenario", text_hi=SCENARIO_HI,
                  expected_eligible=expected_conclusion(SCENARIO_HI, fact.value, "at_most"))


def interview(ctx, q, cand, clock=None):
    state = run_interview(ctx, q if isinstance(q, list) else [q], cand, **({"clock": clock} if clock else {}))
    return state, state["findings"]


# ---- select routes -------------------------------------------------------------

def test_done_with_no_questions(ctx):
    state, findings = interview(ctx, [], Script())
    assert findings == [] and not state["stopped_early"]


def test_stale_reference_is_not_asked(ctx):
    q = income(ctx)
    q.fact_version = {**q.fact_version, "value": "1"}  # prepared against a different value
    cand = Script("ढाई लाख")
    _, [f] = interview(ctx, q, cand)
    assert f.verdict == "stale" and cand.modes == []


# ---- grade → record -------------------------------------------------------------

def test_matched_records_after_one_turn(ctx):
    cand = Script("सीमा ढाई लाख है")
    _, [f] = interview(ctx, income(ctx), cand)
    assert f.verdict == "matched" and cand.modes == ["question"]


def test_behavioural_recorded(ctx):
    b = Question(qid="B1", kind="behavioral", topic="B1", text_hi="आप क्या करेंगे?", text_en="")
    cand = Script("मैं पहले पंचायत से बात करूँगा और फिर मदद करूँगा।")
    _, [f] = interview(ctx, b, cand)
    assert f.verdict == "recorded" and cand.modes == ["question"]


def test_behavioural_non_answer_is_re_asked_once(ctx):
    b = Question(qid="B1", kind="behavioral", topic="B1", text_hi="आप क्या करेंगे?", text_en="")
    cand = Script("पता नहीं।", "पता नहीं।")
    _, [f] = interview(ctx, b, cand)
    assert f.verdict == "recorded" and cand.modes == ["question", "followup"]
    assert "ठोस उदाहरण" in cand.prompts[1]


# ---- grade → followup --------------------------------------------------------------

def test_missing_then_followups_run_out_is_unverified(ctx):
    cand = Script("जल्दी से तय होती है", "सरकार तय करती है", "जो नियम में लिखा है")
    _, [f] = interview(ctx, income(ctx), cand)
    assert cand.modes == ["question", "followup", "followup"]
    assert f.verdict == "unverified"


def test_only_dont_know_stays_missing(ctx):
    _, [f] = interview(ctx, income(ctx), Script("पता नहीं", "याद नहीं", "मालूम नहीं"))
    assert f.verdict == "missing"


def test_number_followup_asks_for_a_figure_without_revealing_it(ctx):
    cand = Script("जल्दी से तय होती है", "ढाई लाख")
    _, [f] = interview(ctx, income(ctx), cand)
    assert f.verdict == "matched"
    assert "रुपये में एक निश्चित राशि" in cand.prompts[1] and "2,50,000" not in cand.prompts[1]


def test_list_followup_targets_the_missing_item_without_naming_it(ctx):
    cand = Script("आधार कार्ड और आय प्रमाण पत्र", "राशन कार्ड भी")
    _, [f] = interview(ctx, documents(ctx), cand)
    assert f.verdict == "matched" and cand.modes == ["question", "followup"]
    hint = cand.prompts[1]
    assert "सदस्यों की सूची" in hint and "राशन कार्ड" not in hint and "2 दस्तावेज" in hint


def test_hint_never_contains_the_item(ctx):
    interviewer = InterviewerAgent(ctx)
    for item in ["आधार कार्ड", "आय प्रमाण पत्र", "राशन कार्ड", "आयु प्रमाण पत्र", "बैंक पासबुक", "अनजान दस्तावेज"]:
        hi, _ = interviewer._hint_for_item(item, 1)
        assert item not in hi


# ---- grade → confirm → record (always) ------------------------------------------------

def test_wrong_then_yes_keeps_wrong(ctx):
    cand = Script("तीन लाख", "हाँ, पक्का")
    _, [f] = interview(ctx, income(ctx), cand)
    assert cand.modes == ["question", "confirm"]
    assert f.verdict == "wrong" and f.stated_values == [300000]
    assert "₹3,00,000" in cand.prompts[1]  # reads back the candidate's own claim


def test_outdated_then_yes_keeps_citation(ctx):
    _, [f] = interview(ctx, income(ctx), Script("दो लाख", "हाँ"))
    assert f.verdict == "outdated" and f.stated_values == [200000]
    assert f.superseded_fact_ids and len(f.answers_hi) == 2


def test_followup_then_wrong_then_confirm_records(ctx):
    cand = Script("याद नहीं", "तीन लाख", "जी हाँ")
    _, [f] = interview(ctx, income(ctx), cand)
    assert cand.modes == ["question", "followup", "confirm"]
    assert f.verdict == "wrong"


def test_confirm_with_a_new_correct_figure_is_matched(ctx):
    _, [f] = interview(ctx, income(ctx), Script("दो लाख", "माफ़ कीजिए, ढाई लाख"))
    assert f.verdict == "matched" and "corrected" in f.notes[0]


def test_confirm_never_leads_to_a_followup(ctx):
    cand = Script("शायद ढाई लाख", "पता नहीं")  # ambiguous, then a non-answer to the confirmation
    _, [f] = interview(ctx, income(ctx), cand)
    assert cand.modes == ["question", "confirm"] and f.verdict == "ambiguous"


def test_list_extra_items_are_wrong_items_and_confirmed(ctx):
    cand = Script("आधार कार्ड, आय प्रमाण पत्र, राशन कार्ड और पैन कार्ड", "हाँ")
    _, [f] = interview(ctx, documents(ctx), cand)
    assert cand.modes == ["question", "confirm"]
    assert f.verdict == "matched" and f.wrong_items == ["पैन कार्ड"]


def test_list_with_only_unrequired_documents_is_wrong(ctx):
    _, [f] = interview(ctx, documents(ctx), Script("पैन कार्ड और बिजली बिल", "हाँ"))
    assert f.verdict == "wrong" and set(f.wrong_items) == {"पैन कार्ड", "बिजली बिल"}


def test_rejected_document_is_not_a_wrong_item(ctx):
    fact = ctx.bank.current("gramin_awas", "required_documents")
    assert VerifierAgent(ctx).extra_items(fact, "पैन कार्ड नहीं, आधार कार्ड") == []


# ---- grade → repeat ---------------------------------------------------------------

def test_unclear_then_clear(ctx):
    cand = Script(("ढाई लाख", 0.3), "ढाई लाख")
    _, [f] = interview(ctx, income(ctx), cand)
    assert cand.modes == ["question", "repeat"] and f.verdict == "matched"


def test_unclear_twice_is_not_judged(ctx):
    _, [f] = interview(ctx, income(ctx), Script(("ढाई लाख", 0.3), ("ढाई लाख", 0.3)))
    assert f.verdict == "unclear"


def test_unclear_after_partial_keeps_earlier_credit(ctx):
    cand = Script("आधार कार्ड और आय प्रमाण पत्र", ("राशन", 0.2), ("राशन", 0.2))
    _, [f] = interview(ctx, documents(ctx), cand)
    assert cand.modes == ["question", "followup", "repeat"]
    assert f.verdict == "partial" and f.matched_items == ["आधार कार्ड", "आय प्रमाण पत्र"]
    assert any("earlier grade kept" in n for n in f.notes)


# ---- scenario conclusion ---------------------------------------------------------------

def test_scenario_expected_conclusion():
    assert expected_conclusion(SCENARIO_HI, 250000, "at_most") is True
    assert expected_conclusion(SCENARIO_HI, 200000, "at_most") is False
    assert expected_conclusion("आय सीमा कितनी है?", 250000, "at_most") is None  # not a scenario
    assert eligibility_conclusion("परिवार पात्र नहीं है") is False
    assert eligibility_conclusion("यह परिवार अपात्र है") is False
    assert eligibility_conclusion("परिवार पात्र है") is True
    assert eligibility_conclusion("पात्रता की शर्त") is None


def test_scenario_missing_conclusion_gets_a_followup(ctx):
    cand = Script("सीमा ढाई लाख है", "हाँ, यह परिवार पात्र है")
    _, [f] = interview(ctx, scenario(ctx), cand)
    assert cand.modes == ["question", "followup"] and f.verdict == "matched"
    assert "पात्र है या नहीं" in cand.prompts[1]


def test_scenario_correct_figure_wrong_conclusion_is_partial(ctx):
    cand = Script("सीमा ढाई लाख है, परिवार पात्र नहीं है", "हाँ")
    _, [f] = interview(ctx, scenario(ctx), cand)
    assert cand.modes == ["question", "confirm"]
    assert f.verdict == "partial" and f.wrong_items == ["परिवार पात्र नहीं है"]


def test_scenario_outdated_figure_consistent_conclusion(ctx):
    _, [f] = interview(ctx, scenario(ctx), Script("सीमा दो लाख है, इसलिए परिवार पात्र नहीं है", "हाँ"))
    assert f.verdict == "outdated" and f.superseded_fact_ids
    assert "consistent with the candidate's own figure" in f.notes[0]


def test_critic_bonus_needs_structural_evidence(ctx):
    from hia.agents.critic import CriticAgent
    fact = ctx.bank.current("gramin_awas", "income_limit")
    labelled = Question(qid="x", kind="factual", topic="income_limit", text_hi="आय सीमा कितनी है?", text_en="",
                        answer_type="number", fact_id=fact.fact_id, strategy="scenario")
    real = Question(qid="y", kind="factual", topic="income_limit", text_hi=SCENARIO_HI, text_en="",
                    answer_type="number", fact_id=fact.fact_id, strategy="anything")
    critic = CriticAgent(ctx)
    assert critic.review(real, fact)["score"] == critic.review(labelled, fact)["score"] + 1


# ---- time budget ----------------------------------------------------------------------

def test_time_budget_between_questions(ctx):
    clock = FakeClock()
    ctx.settings.interview_time_budget_s = 100
    qs = [income(ctx), documents(ctx)]
    cand = Script("ढाई लाख", clock=clock, seconds_per_turn=150)
    state, findings = interview(ctx, qs, cand, clock)
    assert [f.verdict for f in findings] == ["matched"]
    assert state["stopped_early"] and [q.qid for q in state["not_asked"]] == ["Q-required_documents"]


def test_time_budget_mid_question(ctx):
    clock = FakeClock()
    ctx.settings.interview_time_budget_s = 100
    cand = Script("याद नहीं", "ढाई लाख", clock=clock, seconds_per_turn=150)
    state, [f] = interview(ctx, [income(ctx), documents(ctx)], cand, clock)
    assert cand.modes == ["question"]  # no follow-up once the budget is spent
    assert state["stopped_early"] and any("time budget" in n for n in f.notes)
    report = render_report(ctx, {"title_en": "Test"}, "c", [income(ctx), documents(ctx)], state["findings"], [],
                           not_asked_time=state["not_asked"])
    assert "Not asked (time budget)" in report and "Q-required_documents" in report
    assert "fictional" in report  # the data disclaimer is always present


# ---- the default: no confirmation question -------------------------------------------------------
@pytest.mark.parametrize("answer, verdict", [("तीन लाख", "wrong"), ("दो लाख", "outdated"),
                                             ("शायद ढाई लाख", "ambiguous")])
def test_default_records_a_doubted_answer_without_asking_to_confirm(bank_dir, answer, verdict):
    ctx = RunContext.create(Settings(), OfflineLLM(), MessageBus(), store_dir=bank_dir)
    assert ctx.settings.confirm_answers is False
    cand = Script(answer, "हाँ, पक्का")
    _, [f] = interview(ctx, income(ctx), cand)
    assert cand.modes == ["question"] and f.verdict == verdict and f.confirms == 0


def test_default_still_follows_up_a_missing_answer(bank_dir):
    """Follow-ups collect new information, so they stay; only the confirmation is off."""
    ctx = RunContext.create(Settings(), OfflineLLM(), MessageBus(), store_dir=bank_dir)
    cand = Script("जल्दी", "ढाई लाख")
    _, [f] = interview(ctx, income(ctx), cand)
    assert cand.modes == ["question", "followup"] and f.verdict == "matched"
