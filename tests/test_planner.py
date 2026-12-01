"""The Planner chooses the next approved question from the session's memory; it never invents one."""

from pathlib import Path

import pytest

from hia.agents import PlannerAgent, RunContext
from hia.bus import MessageBus
from hia.config import Settings
from hia.llm import LLMClient, OfflineLLM
from hia.models import Finding, Question


def q(qid, topic, role="main", level="recall", probe_of=None, kind="factual"):
    return Question(qid=qid, kind=kind, topic=topic, text_hi=qid, text_en=qid, answer_type="number",
                    fact_id=f"F-{topic}", role=role, level=level, probe_of=probe_of)


def found(qid, topic, verdict, first=None, followups=0, confirms=0):
    return Finding(qid=qid, topic=topic, kind="factual", verdict=verdict, first_verdict=first or verdict,
                   followups=followups, confirms=confirms)


QS = [
    q("inc", "income_limit"),
    q("inc-scn", "income_limit", role="probe", level="scenario", probe_of="inc"),
    q("doc", "required_documents"),
    q("ast", "assistance_amount"),
    q("win", "application_window_days"),
    q("win-scn", "application_window_days", role="probe", level="scenario", probe_of="win"),
]
IDX = {x.qid: i for i, x in enumerate(QS)}


@pytest.fixture()
def planner(tmp_path: Path) -> PlannerAgent:
    return PlannerAgent(RunContext.create(Settings(), OfflineLLM(), MessageBus(), store_dir=tmp_path))


def remaining(*asked_or_skipped):
    gone = {IDX[x] for x in asked_or_skipped}
    return [i for i in range(len(QS)) if i not in gone]


def test_starts_with_the_first_main_question_and_never_with_a_probe(planner):
    d = planner.decide(QS, remaining(), [], [])
    assert QS[d["pick"]].qid == "inc" and d["rule"] == "agenda"


def test_strong_answer_unlocks_the_scenario_probe(planner):
    d = planner.decide(QS, remaining("inc"), [found("inc", "income_limit", "matched")], [])
    assert QS[d["pick"]].qid == "inc-scn" and d["rule"] == "deepen"


def test_a_prompted_correct_answer_is_not_strong(planner):
    f = found("inc", "income_limit", "matched", first="partial", followups=1)
    d = planner.decide(QS, remaining("inc"), [f], [])
    assert [s["qid"] for s in d["skips"]] == ["inc-scn"]
    assert QS[d["pick"]].qid == "doc"


def test_outdated_answer_skips_the_probe_and_moves_a_related_topic_forward(planner):
    d = planner.decide(QS, remaining("inc"), [found("inc", "income_limit", "outdated")], [])
    assert [(s["qid"], s["rule"]) for s in d["skips"]] == [("inc-scn", "basics")]
    assert QS[d["pick"]].qid == "ast" and d["rule"] == "related"  # jumps over 'doc'


def test_related_rule_does_not_claim_credit_for_the_normal_order(planner):
    qs = [q("inc", "income_limit"), q("ast", "assistance_amount"), q("doc", "required_documents")]
    d = planner.decide(qs, [1, 2], [found("inc", "income_limit", "wrong")], [])
    assert qs[d["pick"]].qid == "ast" and d["rule"] == "agenda"


def test_streak_replaces_an_easy_recall_question_with_its_scenario(planner):
    findings = [found("doc", "required_documents", "matched"), found("ast", "assistance_amount", "matched")]
    qs = [QS[IDX["doc"]], QS[IDX["ast"]], QS[IDX["win"]], QS[IDX["win-scn"]]]
    d = planner.decide(qs, [2, 3], findings, [])
    assert qs[d["pick"]].qid == "win-scn" and d["rule"] == "streak"
    assert [(s["qid"], s["rule"]) for s in d["skips"]] == [("win", "streak")]


def test_weak_scenario_falls_back_to_the_recall_question_it_replaced(planner):
    qs = [QS[IDX["win"]], QS[IDX["win-scn"]]]
    skipped = [{"idx": 0, "qid": "win", "rule": "streak", "reason": "too easy"}]
    d = planner.decide(qs, [], [found("win-scn", "application_window_days", "wrong")], skipped)
    assert d["pick"] == 0 and d["rule"] == "fall back" and d["unskip"] == 0


def test_unused_probes_are_skipped_at_the_end_with_a_reason(planner):
    d = planner.decide(QS, [IDX["inc-scn"]], [found("win", "application_window_days", "matched")], [])
    assert d["pick"] is None
    assert [(s["qid"], s["rule"]) for s in d["skips"]] == [("inc-scn", "not needed")]


class PickingLLM(LLMClient):
    name = "fake"

    def __init__(self, qid):
        self.qid = qid

    def _request(self, system, user, schema):
        return {"qid": self.qid, "reason": "probe the weakest area first"}


def test_llm_may_reorder_within_the_allowed_list(tmp_path):
    p = PlannerAgent(RunContext.create(Settings(), PickingLLM("win"), MessageBus(), store_dir=tmp_path))
    d = p.plan(QS, remaining("inc"), [found("inc", "income_limit", "outdated")], [])
    assert QS[d["pick"]].qid == "win" and d["rule"] == "llm" and d["decided_by"] == "fake"
    assert [s["qid"] for s in d["skips"]] == ["inc-scn"]  # skipping stays with the rules


@pytest.mark.parametrize("bad", ["Q-invented", "inc-scn"])  # unknown, or skipped by the rules
def test_llm_cannot_pick_outside_the_allowed_list(tmp_path, bad):
    p = PlannerAgent(RunContext.create(Settings(), PickingLLM(bad), MessageBus(), store_dir=tmp_path))
    d = p.plan(QS, remaining("inc"), [found("inc", "income_limit", "outdated")], [])
    assert QS[d["pick"]].qid == "ast" and d["rule"] == "related"
