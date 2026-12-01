"""Reflection loops: a rejection or a pruned draft must change the next attempt.

Research:  Verifier reject → Researcher re-reads with a different strategy → approve,
           or a terminal reason → drop at once.
Prepare:   Critic prunes every draft → Curator revises using the reasons → approve.

All passages and figures here are fictional, like everything in data/ (see data/DISCLAIMER.md).
"""

import copy
from pathlib import Path

import pytest

from hia.agents import RunContext
from hia.agents.critic import REVEALS_FIGURE, TOO_GENERIC, CriticAgent
from hia.agents.curator import CuratorAgent
from hia.agents.verifier import VerifierAgent, retry_hint
from hia.bus import MessageBus
from hia.config import DATA_DIR, Settings
from hia.graphs import run_prepare, run_research
from hia.llm import OfflineLLM
from hia.llm.base import LLMClient
from hia.models import Passage, Question
from hia.tools.corpus import load_passages, load_postings

TWO_WINDOWS = ("ग्राम सचिव सत्यापन रिपोर्ट 15 दिन में तहसील को भेजेंगे। "
               "आवेदन सूचना जारी होने के 45 दिन के भीतर तहसील कार्यालय में जमा करना होगा।")


def make_ctx(tmp_path: Path, llm: LLMClient | None = None) -> RunContext:
    return RunContext.create(Settings(), llm or OfflineLLM(), MessageBus(), store_dir=tmp_path)


def passage(text: str, pid: str = "T-p1", scheme: str = "vriddha_pension") -> Passage:
    return Passage(pid=pid, circular_id="KP-TEST-9", scheme=scheme, jurisdiction="Kalpanik Pradesh",
                   doc_type="circular", page=1, effective_date="2024-07-01", text_hi=text, text_en="")


def messages(ctx, kind=None, pid=None):
    return [m for m in ctx.bus.messages if (kind is None or m.kind == kind) and (pid is None or pid in m.summary)]


# ---- verifier: which rejections are worth a retry ------------------------------------

@pytest.mark.parametrize("reason, hint", [
    ("figures in the passage disagree: ['15', '45']", "isolate_clause"),
    ("proposed value 15.0 is not stated in the passage", "isolate_clause"),
    ("items not found in the passage's list: ['x']", "list_sentence"),
    ("passage hedges the figure (e.g. लगभग / जा सकती है) — not an assertion", None),
    ("passage gives a range, not one figure", None),
    ("source metadata missing: page", None),
    ("needs human review: passage matches several topics equally", None),
])
def test_retry_hint_separates_retryable_from_terminal(reason, hint):
    assert retry_hint(reason) == hint


def test_clause_evidence_must_be_in_the_passage(tmp_path):
    ctx = make_ctx(tmp_path)
    p = passage(TWO_WINDOWS)
    proposal = {"topic": "application_window_days", "kind": "number", "value": 45.0,
                "evidence_hi": "आवेदन 45 दिन के भीतर जमा करें"}  # invented, not a quote
    ok, reason = VerifierAgent(ctx).check_fact(proposal, p)
    assert not ok and "not part of the passage" in reason


def test_rival_clause_naming_the_topic_still_goes_to_review(tmp_path):
    ctx = make_ctx(tmp_path)
    text = "आवेदन 45 दिन के भीतर जमा करना होगा। विशेष मामलों में आवेदन 60 दिन के भीतर भी लिया जाएगा।"
    p = passage(text)
    clause = "आवेदन 45 दिन के भीतर जमा करना होगा"
    proposal = {"topic": "application_window_days", "kind": "number", "value": 45.0, "evidence_hi": clause}
    ok, reason = VerifierAgent(ctx).check_fact(proposal, p)
    assert not ok and "needs human review" in reason and retry_hint(reason) is None


# ---- research loop -------------------------------------------------------------------

def test_demo_data_retry_succeeds_with_clause_isolation(tmp_path):
    """VP24-p4 (fictional) states 15 and 45 days: reject → clause isolation → approve."""
    ctx = make_ctx(tmp_path)
    state = run_research(ctx, load_passages(DATA_DIR / "circulars"))
    proposals = messages(ctx, "propose", "VP24-p4")
    assert len(proposals) == 2
    assert proposals[0].payload["strategy"] == "whole_passage" and not proposals[0].payload["evidence_hi"]
    assert proposals[1].payload["strategy"] == "isolate_clause"
    assert "45 दिन के भीतर" in proposals[1].payload["evidence_hi"]
    assert "15" not in proposals[1].payload["evidence_hi"]
    [reject] = messages(ctx, "reject", "VP24-p4")
    assert reject.payload["hint"] == "isolate_clause"
    assert messages(ctx, "approve", "VP24-p4")
    assert ctx.bank.current("vriddha_pension", "application_window_days").value == 45
    assert "VP24-p4" not in [r["pid"] for r in state["rejected"]]


def test_demo_data_hedged_press_note_is_dropped_at_once(tmp_path):
    ctx = make_ctx(tmp_path)
    state = run_research(ctx, load_passages(DATA_DIR / "circulars"))
    assert len(messages(ctx, "propose", "PR25-p1")) == 1  # terminal: no pointless second attempt
    [dropped] = [r for r in state["rejected"] if r["pid"] == "PR25-p1"]
    assert dropped["attempts"] == 1 and dropped["why_dropped"] == "terminal reason"
    assert "hedges" in dropped["reason"]


def test_list_retry_reads_only_the_marker_sentence(tmp_path):
    ctx = make_ctx(tmp_path)
    p = passage("पेंशन हेतु आवश्यक दस्तावेज: आधार कार्ड, बैंक पासबुक। मूल प्रति सत्यापन के समय साथ लाएँ।")
    run_research(ctx, [p])
    first, second = messages(ctx, "propose", "T-p1")
    assert second.payload["strategy"] == "list_sentence"
    fact = ctx.bank.current("vriddha_pension", "required_documents")
    assert fact.items == ["आधार कार्ड", "बैंक पासबुक"]


def test_retry_that_changes_nothing_is_dropped(tmp_path):
    """The digits stay in the marker sentence, so the re-read gives the same items: stop."""
    ctx = make_ctx(tmp_path)
    p = passage("आवश्यक दस्तावेज: ₹2,00,000 तक का आय प्रमाण पत्र, आधार कार्ड।")
    state = run_research(ctx, [p])
    [dropped] = state["rejected"]
    assert dropped["why_dropped"] == "the re-read gave the same proposal"
    assert len(messages(ctx, "reject", "T-p1")) == 1  # the identical proposal is not re-verified


class ReflectingLLM(LLMClient):
    """Fake LLM: first picks the wrong figure; once told why, quotes the right clause."""

    name = "fake"

    def __init__(self):
        self.prompts: list[str] = []

    def complete_json(self, system, user, schema):
        self.prompts.append(user)
        if "rejected by the verifier" not in user:
            return {"topic": "application_window_days", "value_text": "15 दिन", "items": [], "evidence_hi": ""}
        return {"topic": "application_window_days", "value_text": "45 दिन", "items": [],
                "evidence_hi": "आवेदन सूचना जारी होने के 45 दिन के भीतर तहसील कार्यालय में जमा करना होगा"}


def test_llm_retry_prompt_carries_the_verifier_reason(tmp_path):
    llm = ReflectingLLM()
    ctx = make_ctx(tmp_path, llm)
    run_research(ctx, [passage(TWO_WINDOWS)])
    assert len(llm.prompts) == 2
    assert "figures in the passage disagree" in llm.prompts[1]
    assert ctx.bank.current("vriddha_pension", "application_window_days").value == 45


# ---- critic rubric -------------------------------------------------------------------

@pytest.fixture(scope="module")
def bank_dir(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("bank")
    run_research(make_ctx(path), load_passages(DATA_DIR / "circulars"))
    return path


@pytest.fixture()
def ctx(bank_dir) -> RunContext:
    return make_ctx(bank_dir)


def q(fact, text_hi, strategy="x"):
    return Question(qid=f"Q-{strategy}", kind="factual", topic=fact.topic, text_hi=text_hi, text_en="",
                    answer_type=fact.kind, fact_id=fact.fact_id, strategy=strategy)


def test_rubric_needs_six_of_eight_and_no_zero(ctx):
    fact = ctx.bank.current("gramin_awas", "assistance_amount")
    critic = CriticAgent(ctx)
    good = critic.review(q(fact, "पात्र परिवार को कितनी सहायता राशि मिलती है?"), fact)
    assert good["passed"] and good["score"] == 7 and good["rubric"]["depth"] == 1
    generic = critic.review(q(fact, "सहायता राशि के बारे में आप क्या जानते हैं?"), fact)
    assert not generic["passed"] and generic["rubric"]["specific"] == 0 and generic["score"] == 5
    reveals = critic.review(q(fact, "क्या सहायता राशि ₹1,20,000 है, कितनी किस्तों में?"), fact)
    assert not reveals["passed"] and reveals["rubric"]["hides_answer"] == 0  # 6/8, but a zero


# ---- prepare loop: prune → revise → approve -------------------------------------------

@pytest.fixture()
def postings():
    return {p["posting_id"]: p for p in load_postings(DATA_DIR / "postings")}


def test_generic_only_beam_is_revised_into_a_direct_question(ctx, postings):
    ctx.templates = copy.deepcopy(ctx.templates)
    ctx.templates["topics"]["assistance_amount"] = {}  # only the generic 'open' draft is left
    state = run_prepare(ctx, postings["housing_field_officer"], list(postings.values()))
    [question] = [x for x in state["questions"] if x.topic == "assistance_amount"]
    assert question.strategy == "open→direct" and "कितनी" in question.text_hi
    assert question.critic_score >= 6
    kinds = [m.kind for m in ctx.bus.messages if "assistance_amount" in m.summary or "open" in m.summary]
    assert "revise" in kinds
    assert "assistance_amount" not in state["discarded"]


def test_revealing_draft_is_masked_not_rewritten(ctx):
    fact = ctx.bank.current("gramin_awas", "assistance_amount")
    bad = q(fact, "क्या ग्रामीण आवास योजना में पात्र परिवार को ₹1,20,000 की सहायता राशि मिलती है?", "confirm")
    reasons = [TOO_GENERIC, REVEALS_FIGURE]  # a yes/no question that states the answer
    [(new, change)] = CuratorAgent(ctx).revise(fact, "gramin_awas", [{"question": bad, "reasons": reasons}])
    assert new.strategy == "confirm→masked" and "figure replaced" in change
    assert new.text_hi == "ग्रामीण आवास योजना में पात्र परिवार को कितनी सहायता राशि मिलती है?"
    assert CriticAgent(ctx).review(new, fact)["passed"]


def test_unfixable_reasons_are_not_revised(ctx):
    curator = CuratorAgent(ctx)
    fact = ctx.bank.current("gramin_awas", "assistance_amount")
    uncited = [{"question": q(fact, "x"), "reasons": ["no citation to an approved fact", TOO_GENERIC]}]
    assert not curator.can_revise(uncited)
    assert curator.revise(fact, "gramin_awas", uncited) == []
