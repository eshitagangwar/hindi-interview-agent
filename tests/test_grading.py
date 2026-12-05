"""Verifier checks, research side (check_fact) and interview side (grade).

All passages and figures here are fictional, like everything in data/ (see data/DISCLAIMER.md).
"""

from pathlib import Path

import pytest

from hia.agents import RunContext
from hia.agents.researcher import ResearcherAgent
from hia.agents.verifier import VerifierAgent
from hia.bus import MessageBus
from hia.config import Settings
from hia.llm import OfflineLLM
from hia.llm.base import LLMClient
from hia.models import Fact, Passage


@pytest.fixture()
def ctx(tmp_path: Path) -> RunContext:
    return RunContext.create(Settings(), OfflineLLM(), MessageBus(), store_dir=tmp_path)


def passage(text: str, pid: str = "T-p1") -> Passage:
    return Passage(pid=pid, circular_id="KP-TEST-1", scheme="gramin_awas", jurisdiction="Kalpanik Pradesh",
                   doc_type="circular", page=1, effective_date="2025-04-01", text_hi=text, text_en="")


def fact(topic: str, value=None, items=(), circ="KP-GAY-2025-03", kind="number") -> Fact:
    return Fact(fact_id=f"{circ}:{topic}", scheme="gramin_awas", topic=topic, kind=kind, unit="",
                circular_id=circ, page=1, pid="x", effective_date="2025-04-01", quote_hi="", quote_en="",
                value=value, items=list(items))


def research(ctx, text):
    p = passage(text)
    proposal = ResearcherAgent(ctx).propose(p, 0)
    return proposal, (VerifierAgent(ctx).check_fact(proposal, p) if proposal else (None, "skipped"))


# ---- research side: check_fact ------------------------------------------------------

def test_effective_date_in_same_sentence_is_accepted(ctx):
    proposal, (ok, reason) = research(ctx, "दिनांक 1 अप्रैल 2025 से वार्षिक आय सीमा ₹2.5 लाख होगी।")
    assert ok, reason
    assert proposal["value"] == 250000


def test_instalment_count_and_clause_number_are_ignored(ctx):
    proposal, (ok, reason) = research(ctx, "धारा 4 के अनुसार ₹1,20,000 की सहायता राशि तीन किस्तों में दी जाएगी।")
    assert ok, reason
    assert (proposal["topic"], proposal["value"]) == ("assistance_amount", 120000)


def test_compound_amount_in_passage(ctx):
    proposal, (ok, _) = research(ctx, "वार्षिक आय सीमा दो लाख पचास हज़ार रुपये है।")
    assert ok and proposal["value"] == 250000


def test_hedge_in_other_clause_does_not_reject(ctx):
    _, (ok, reason) = research(ctx, "वार्षिक आय सीमा ₹2.5 लाख है; प्रमाण पत्र बाद में भी जमा किया जा सकता है।")
    assert ok, reason


def test_hedge_in_figure_clause_rejects(ctx):
    _, (ok, reason) = research(ctx, "मंत्री जी ने कहा कि सहायता राशि लगभग डेढ़ लाख तक बढ़ाई जा सकती है।")
    assert not ok and "hedges" in reason


def test_range_in_passage_rejects(ctx):
    _, (ok, reason) = research(ctx, "सहायता राशि ₹1 लाख से ₹1.5 लाख होगी।")
    assert not ok and "range" in reason


def test_days_figure_is_never_an_assistance_amount(ctx):
    """'paid within 15 days' used to become assistance_amount = ₹15."""
    proposal, _ = research(ctx, "सहायता राशि 15 दिन के भीतर खाते में भेजी जाएगी।")
    assert proposal["topic"] == "application_window_days"  # the only topic whose unit fits


def test_two_topics_equally_matched_go_to_review(ctx):
    proposal, (ok, reason) = research(ctx, "₹1,20,000 की सहायता राशि 15 दिन के भीतर दी जाएगी।")
    assert proposal["value"] == 120000          # nearest INR figure, not the "15 days"
    assert not ok and "review" in reason


def test_unit_mismatch_rejects(ctx):
    p = passage("आवेदन ₹500 शुल्क के साथ दिन के भीतर जमा करें।")
    proposal = {"pid": p.pid, "topic": "application_window_days", "kind": "number", "value": 500.0, "items": []}
    ok, reason = VerifierAgent(ctx).check_fact(proposal, p)
    assert not ok and "unit mismatch" in reason


class TopicSwapLLM(LLMClient):
    """A fake LLM that labels an income-limit passage as the assistance amount."""

    name = "fake"

    def complete_json(self, system, user, schema):
        return {"topic": "assistance_amount", "value_text": "₹2,50,000", "items": [], "evidence_hi": ""}


def test_llm_topic_swap_is_rejected(tmp_path):
    ctx = RunContext.create(Settings(), TopicSwapLLM(), MessageBus(), store_dir=tmp_path)
    proposal, (ok, reason) = research(ctx, "वार्षिक आय सीमा ₹2,50,000 कर दी गई है।")
    assert proposal["topic"] == "assistance_amount"
    assert not ok and "not supported by passage terms" in reason


def test_list_needs_marker_and_real_items(ctx):
    # mentions documents in passing — no list marker, so no list fact
    proposal, (ok, reason) = research(ctx, "आवश्यक दस्तावेज की जाँच ग्राम पंचायत कार्यालय में होगी।")
    assert proposal is not None and not ok, reason


def test_list_items_not_split_inside_digit_grouping(ctx):
    proposal, (ok, reason) = research(ctx, "आवश्यक दस्तावेज: ₹2,00,000 तक का आय प्रमाण पत्र, आधार कार्ड।")
    assert not any(i in ("00", "000") for i in proposal["items"])
    assert not ok and "digits" in reason


def test_good_list_passes(ctx):
    proposal, (ok, reason) = research(ctx, "आवेदन के साथ आवश्यक दस्तावेज: आधार कार्ड, आय प्रमाण पत्र तथा राशन कार्ड।")
    assert ok, reason
    assert proposal["items"] == ["आधार कार्ड", "आय प्रमाण पत्र", "राशन कार्ड"]


# ---- interview side: grade ----------------------------------------------------------

CURRENT = fact("income_limit", 250000)
OLD = [fact("income_limit", 200000, circ="KP-GAY-2024-07")]


def grade(ctx, answer, question=""):
    return VerifierAgent(ctx).grade(CURRENT, OLD, answer, [], question_hi=question)


@pytest.mark.parametrize("answer", [
    "2 लाख 50 हज़ार", "दो लाख पचास हज़ार", "2,50,000", "Rs.2,50,000", "ढाई लाख रुपये", "₹2.5 लाख",
    "दो लाख नहीं, ढाई लाख",
])
def test_correct_figure_in_any_form_is_matched(ctx, answer):
    assert grade(ctx, answer)["verdict"] == "matched"


@pytest.mark.parametrize("answer", ["ढाई लाख नहीं, दो लाख", "सीमा दो लाख ही है"])
def test_outdated(ctx, answer):
    g = grade(ctx, answer)
    assert g["verdict"] == "outdated" and g["stated"] == [200000]


@pytest.mark.parametrize("answer", [
    "दो लाख या ढाई लाख",          # shotgun
    "2 से 3 लाख के बीच",            # range
    "शायद ढाई लाख",                 # hedge
    "मुझे लगता है ढाई लाख",
    "पक्का नहीं, ढाई लाख होगी",
    "ढाई लाख नहीं",                 # only a retraction
    "ढाई लाख, ढाई लाख नहीं",        # negation conflict
])
def test_uncommitted_answers_are_ambiguous(ctx, answer):
    g = grade(ctx, answer)
    assert g["verdict"] == "ambiguous", g


def test_figure_echoed_from_question_is_not_the_candidates_claim(ctx):
    q = "एक परिवार की वार्षिक आय ₹2,40,000 है। आय सीमा कितनी है?"
    assert grade(ctx, "सीमा ढाई लाख है, इसलिए ₹2,40,000 वाला परिवार पात्र है।", q)["verdict"] == "matched"


def test_dates_in_answer_do_not_count_as_figures(ctx):
    assert grade(ctx, "1 अप्रैल 2025 से ढाई लाख")["verdict"] == "matched"


def test_hedge_elsewhere_in_answer_does_not_count(ctx):
    assert grade(ctx, "सीमा ढाई लाख है। बाकी नियम बदल सकते हैं")["verdict"] == "matched"


def test_unit_filter_for_days(ctx):
    window = fact("application_window_days", 30)
    g = VerifierAgent(ctx).grade(window, [], "30 दिन के भीतर, ₹100 शुल्क के साथ", [])
    assert g["verdict"] == "matched"


def test_missing_and_wrong(ctx):
    assert grade(ctx, "मुझे याद नहीं")["verdict"] == "missing"
    assert grade(ctx, "तीन लाख")["verdict"] == "wrong"


def test_interview_graph_routes_ambiguous_to_confirm(ctx):
    """With confirm_answers on, a hedged answer gets one confirmation request, then is recorded."""
    from hia.graphs.interview import run_interview
    from hia.models import Question

    ctx.settings.confirm_answers = True

    ctx.bank_writer("research_controller").add(CURRENT)

    class Hedger:
        name = "candidate"
        candidate_id = "hedger"

        def respond(self, q, mode, text_hi):
            return "शायद ढाई लाख", 1.0

    q = Question(qid="Q1", kind="factual", topic="income_limit", text_hi="आय सीमा कितनी है?", text_en="",
                 answer_type="number", fact_id=CURRENT.fact_id)
    state = run_interview(ctx, [q], Hedger())
    f = state["findings"][0]
    assert f.verdict == "ambiguous"
    assert len(f.answers_hi) == 2  # question + one confirmation request


# ---- review fixes: permissive modals, "now X, before Y", list rejections, echoes ------

def test_permissive_modal_in_figure_clause_is_not_a_hedge(ctx):
    """'... परिवार आवेदन कर सकते हैं' ('families can apply') is a firm rule, not a hedge."""
    proposal, (ok, reason) = research(
        ctx, "ग्रामीण आवास योजना के अंतर्गत ₹3,00,000 तक वार्षिक आय वाले परिवार आवेदन कर सकते हैं।")
    assert ok, reason
    assert proposal["value"] == 300000


def test_permissive_modal_in_answer_is_still_committed(ctx):
    assert grade(ctx, "ढाई लाख तक वार्षिक आय वाले परिवार आवेदन कर सकते हैं")["verdict"] == "matched"


def test_current_and_superseded_figure_together_is_matched(ctx):
    """Knowing the old figure *and* the new one is the best answer, not a non-committal one."""
    for answer in ("पहले आय सीमा 2 लाख थी, अब नए परिपत्र से ढाई लाख है",
                   "ढाई लाख है; पुराने परिपत्र में 2 लाख थी"):
        g = grade(ctx, answer)
        assert g["verdict"] == "matched", (answer, g)
        assert g["knew_superseded"] == [OLD[0].fact_id] and "superseded" in g["reason"]


def test_two_figures_without_a_past_marker_stay_ambiguous(ctx):
    assert grade(ctx, "आय सीमा 2 लाख है, ढाई लाख है")["verdict"] == "ambiguous"


def test_year_after_an_amount_is_not_merged_into_it(ctx):
    g = grade(ctx, "2025 के परिपत्र के अनुसार आय सीमा 2.5 लाख 2025 से है")
    assert g["verdict"] == "matched" and g["stated"] == [250000]


def test_list_item_the_candidate_rejects_earns_no_credit(ctx):
    docs = fact("required_documents", items=["आधार कार्ड", "आय प्रमाण पत्र", "राशन कार्ड"], kind="list")
    g = VerifierAgent(ctx).grade(docs, [], "आधार कार्ड नहीं चाहिए, आय प्रमाण पत्र, राशन कार्ड", [])
    assert g["verdict"] == "partial" and g["missing"] == ["आधार कार्ड"]


def test_echoed_figure_called_the_limit_is_the_candidates_claim(ctx):
    q = "एक परिवार की वार्षिक आय ₹2,40,000 है। ग्रामीण आवास योजना की आय सीमा कितनी है, और क्या यह परिवार पात्र है?"
    g = grade(ctx, "सीमा 2.4 लाख है, पात्र है", q)
    assert g["verdict"] == "wrong" and g["stated"] == [240000]
    # Repeating the scenario's figure without calling it the limit is still not a claim.
    assert grade(ctx, "₹2,40,000 वाला परिवार पात्र है", q)["verdict"] == "missing"
