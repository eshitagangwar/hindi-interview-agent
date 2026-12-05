"""The Prober: one deeper follow-up for a behavioural answer, chosen by a Tree-of-Thoughts search."""

from __future__ import annotations

import pytest

from hia import checklist
from hia.agents import RunContext
from hia.agents.prober import FALLBACK, ProberAgent
from hia.bus import MessageBus
from hia.config import Settings
from hia.graphs import run_interview
from hia.llm import OfflineLLM
from hia.llm.base import LLMClient
from hia.models import Question

POINTS = [
    {"point": "Work within 15 days", "value": 15.0, "unit": "days", "keywords": ["पंद्रह दिन", "15 days"]},
    {"point": "Unemployment allowance", "keywords": ["बेरोज़गारी भत्ता", "भत्ता", "allowance"]},
    {"point": "Dated receipt", "keywords": ["रसीद", "receipt"]},
    {"point": "Escalate", "keywords": ["शिकायत", "कार्यक्रम अधिकारी", "complaint", "programme officer"]},
]
Q = Question(qid="B1", kind="behavioral", topic="B1", answer_type="free", checklist=POINTS,
             text_hi="अगर कोई मज़दूर कहे कि उसने 20 दिन पहले काम माँगा था और अब तक काम नहीं मिला, तो आप क्या करेंगे?",
             text_en="If a worker says they asked for work 20 days ago and still have none, what would you do?")
FIRST = "मैं उसकी रसीद देखूँगा और पंचायत से बात करूँगा।"
GOOD = {"text_hi": "अगर पंचायत से बात करने के बाद भी एक हफ़्ते तक काम न मिले, तो आप आगे क्या करेंगे?",
        "text_en": "If there is still no work a week after talking to the panchayat, what would you do next?"}
LEAKS = {"text_hi": "आप कार्यक्रम अधिकारी को कब बताएँगे?", "text_en": "When would you tell the Programme Officer?"}
YES_NO = {"text_hi": "क्या आप उसकी शिकायत लिखेंगे?", "text_en": "Would you write down his complaint?"}
ECHO = {"text_hi": Q.text_hi, "text_en": Q.text_en}


class ScriptedLLM(LLMClient):
    """Replies from a queue per request type: 'phrase', 'wordings', 'scores'."""
    name = "scripted"

    def __init__(self, **queues) -> None:
        self.queues = {k: list(v) for k, v in queues.items()}
        self.calls: list[str] = []

    def _request(self, system, user, schema):
        key = next(iter(schema["properties"]))
        self.calls.append(key)
        return self.queues[key].pop(0) if self.queues.get(key) else None


def search(tmp_path, llm, answers=(FIRST,), settings=None):
    ctx = RunContext.create(settings or Settings(), llm, MessageBus(), store_dir=tmp_path)
    results = checklist.check(POINTS, list(answers), f"{Q.text_hi} {Q.text_en}")
    return ProberAgent(ctx).search(Q, list(answers), results, task="interview:B1"), ctx


# ---- level 1 -----------------------------------------------------------------------------------
def test_options_rank_rule_points_first_and_include_a_real_vague_step(tmp_path):
    out, _ = search(tmp_path, OfflineLLM())
    labels = [label for label, _ in out["options"]]
    assert labels[0] == "Work within 15 days"                    # backed by a rule
    assert "dig into “पंचायत से बात करूँगा”" in labels             # vague, and not already a covered point
    assert "Dated receipt" not in labels                         # already mentioned


def test_an_invented_quote_is_refused(tmp_path):
    llm = ScriptedLLM(phrase=[{"phrase": "मैं कलेक्टर से मिलूँगा"}], wordings=[{"wordings": [GOOD]}])
    out, _ = search(tmp_path, llm)
    assert not any(label.startswith("dig into") for label, _ in out["options"])


# ---- level 2: hard checks ------------------------------------------------------------------------
@pytest.mark.parametrize("wording, reason", [
    (LEAKS, "gives the answer away (“कार्यक्रम अधिकारी”)"),
    ({"text_hi": "काम कितने दिन, जैसे 15 दिन, में मिलना चाहिए, बताइए?", "text_en": "Within how many days?"},
     "gives the answer away"),
    (YES_NO, "yes/no question"),
    (ECHO, "repeats the original question"),
    ({"text_hi": "What next?", "text_en": "What next?"}, "not in Hindi"),
])
def test_hard_checks(tmp_path, wording, reason):
    ctx = RunContext.create(Settings(), OfflineLLM(), MessageBus(), store_dir=tmp_path)
    uncovered = [p for p in POINTS if p["point"] != "Dated receipt"]
    why = ProberAgent(ctx).problems((wording["text_hi"], wording["text_en"]), Q, uncovered)
    assert any(w.startswith(reason) for w in why)


def test_a_good_open_wording_passes(tmp_path):
    ctx = RunContext.create(Settings(), OfflineLLM(), MessageBus(), store_dir=tmp_path)
    assert ProberAgent(ctx).problems((GOOD["text_hi"], GOOD["text_en"]), Q, POINTS[:2] + POINTS[3:]) == []


# ---- the search: prune, rank, backtrack, safety net ------------------------------------------------
def test_leaking_wordings_are_pruned_and_the_best_survivor_is_ranked_first(tmp_path):
    other = {"text_hi": "उसके बाद आप आगे क्या कदम उठाएँगे, थोड़ा बताइए?", "text_en": "What step would you take after that?"}
    llm = ScriptedLLM(phrase=[{"phrase": ""}], wordings=[{"wordings": [LEAKS, other, GOOD]}],
                      scores=[{"scores": [2, 5]}])
    out, ctx = search(tmp_path, llm)
    assert out["text_hi"] == GOOD["text_hi"] and out["decided_by"] == "scripted"
    assert [r["text_hi"] for r in out["rejected"]] == [LEAKS["text_hi"]]
    assert llm.calls == ["phrase", "wordings", "scores"]                  # ≤ 4 LLM calls
    assert any(m.kind == "probe_prune" and "gives the answer away" in m.summary for m in ctx.bus.messages)


def test_backtracks_to_the_next_option_when_every_wording_fails(tmp_path):
    llm = ScriptedLLM(phrase=[{"phrase": ""}], wordings=[{"wordings": [LEAKS, YES_NO, ECHO]}, {"wordings": [GOOD]}])
    out, ctx = search(tmp_path, llm)
    assert out["backtracks"] == 1 and out["text_hi"] == GOOD["text_hi"]
    assert out["target"] == out["options"][1][0]                          # the second option
    assert any(m.kind == "probe_backtrack" for m in ctx.bus.messages)


def test_safety_net_when_no_wording_passes(tmp_path):
    bad = {"wordings": [LEAKS, YES_NO]}
    out, _ = search(tmp_path, ScriptedLLM(phrase=[{"phrase": ""}], wordings=[bad, bad]))
    assert (out["text_hi"], out["text_en"]) == FALLBACK and out["decided_by"].startswith("fixed")


def test_offline_uses_templates_that_pass_the_same_checks(tmp_path):
    out, ctx = search(tmp_path, OfflineLLM())
    assert out["text_hi"] and out["decided_by"] == "offline" and not out["rejected"]
    uncovered = [p for p in POINTS if p["point"] != "Dated receipt"]
    assert ProberAgent(ctx).problems((out["text_hi"], out["text_en"]), Q, uncovered) == []


def test_a_failing_llm_falls_back_to_templates(tmp_path):
    out, _ = search(tmp_path, ScriptedLLM())       # every call returns nothing
    assert out["text_hi"] and out["decided_by"] == "offline (fallback)"


# ---- in the interview -----------------------------------------------------------------------------
class Candidate:
    name = "candidate"

    def __init__(self, *replies):
        self.replies, self.modes = list(replies), []

    def respond(self, q, mode, prompt_hi):
        self.modes.append(mode)
        return (self.replies.pop(0) if self.replies else "पता नहीं"), 1.0


def interview(tmp_path, cand, **settings):
    ctx = RunContext.create(Settings(**settings), OfflineLLM(), MessageBus(), store_dir=tmp_path)
    return run_interview(ctx, [Q], cand)["findings"][0]


def test_one_probe_then_the_question_ends_and_new_points_are_marked_prompted(tmp_path):
    cand = Candidate(FIRST, "फिर मैं कार्यक्रम अधिकारी को शिकायत करूँगा और बेरोज़गारी भत्ता दिलवाऊँगा।")
    f = interview(tmp_path, cand, probe_strategy="tree")
    assert cand.modes == ["question", "probe"] and f.verdict == "recorded"
    by = {c["point"]: c for c in f.checklist}
    assert by["Dated receipt"]["covered"] and not by["Dated receipt"]["prompted"]
    assert by["Escalate"]["prompted"] and by["Unemployment allowance"]["prompted"]
    assert f.probe["text_hi"] and f.probe["target"]


def test_default_follow_up_is_the_fixed_open_question_with_no_search(tmp_path):
    cand = Candidate(FIRST, "फिर मैं कार्यक्रम अधिकारी को शिकायत करूँगा।")
    ctx = RunContext.create(Settings(), OfflineLLM(), MessageBus(), store_dir=tmp_path)
    assert ctx.settings.probe_strategy == "fixed"
    f = run_interview(ctx, [Q], cand)["findings"][0]
    assert cand.modes == ["question", "probe"] and f.probe["text_hi"] == FALLBACK[0] and f.probe["strategy"] == "fixed"
    assert not any(m.kind in ("probe_option", "probe_prune", "probe_backtrack") for m in ctx.bus.messages)
    assert next(c for c in f.checklist if c["point"] == "Escalate")["prompted"]


def test_no_probe_when_every_point_is_already_covered(tmp_path):
    cand = Candidate("15 दिन में काम मिलना चाहिए, नहीं तो भत्ता मिलेगा; रसीद देखूँगा और शिकायत दर्ज करूँगा।")
    f = interview(tmp_path, cand)
    assert cand.modes == ["question"] and not f.probe


def test_a_non_answer_gets_the_plain_re_ask_not_a_probe(tmp_path):
    cand = Candidate("पता नहीं", "पता नहीं")
    f = interview(tmp_path, cand)
    assert cand.modes == ["question", "followup"] and not f.probe


def test_the_probe_can_be_switched_off(tmp_path):
    cand = Candidate(FIRST)
    interview(tmp_path, cand, probe_followups=False)
    assert cand.modes == ["question"]


# ---- the evaluation (hia/probe_eval.py) ---------------------------------------------------------------
def test_probe_eval_runs_and_the_committed_results_are_current():
    from hia.config import SAMPLES_DIR
    from hia.probe_eval import VARIANTS, load_cases, render, run_probe_eval
    r = run_probe_eval()
    assert r["n"] == len(load_cases()) and set(r["totals"]) == set(VARIANTS)
    assert r["totals"]["tree"]["gave_away"] == 0 and r["totals"]["tree"]["invalid"] == 0   # by construction
    assert all(r["totals"][v]["recovered"] <= r["available"] for v in VARIANTS)
    assert (SAMPLES_DIR / "probe_eval.md").read_text(encoding="utf-8") == render(r)
