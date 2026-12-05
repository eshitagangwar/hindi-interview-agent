"""Duty → topic matching: keywords first, then the LLM picks an EXISTING topic or none."""

from __future__ import annotations

import json

import pytest

from hia.agents import RunContext, prompts
from hia.agents.curator import CuratorAgent
from hia.bus import MessageBus
from hia.config import DATA_DIR, Settings
from hia.llm import LLMClient, OfflineLLM
from hia.quality import DUTY_CASES, duty_matching, render_duty_matching

CASES = json.loads(DUTY_CASES.read_text(encoding="utf-8"))["cases"]


class LabelLLM(LLMClient):
    """Answers with the labelled topic (or a scripted reply), counting calls."""
    name = "fake"

    def __init__(self, reply=None):
        self.reply, self.calls = reply, []

    def _request(self, system, user, schema):
        duty = user.rsplit("Job duty: ", 1)[1]
        self.calls.append(duty)
        if self.reply is not None:
            return self.reply
        want = next(c["topic"] for c in CASES if c["duty"] == duty)
        return {"topic": want or "none", "reason": "labelled"}


def ctx_with(llm, tmp_path) -> RunContext:
    return RunContext.create(Settings(), llm, MessageBus(), store_dir=tmp_path)


def test_keywords_match_english_and_hindi_and_prefer_the_specific_term(tmp_path):
    cur = CuratorAgent(ctx_with(OfflineLLM(), tmp_path))
    assert cur.match_duty("Verify the minimum age of applicants") == ("eligibility_age", "keywords")
    assert cur.match_duty("लाभार्थियों को मासिक पेंशन की जानकारी देना") == ("pension_amount", "keywords")
    # "दिन के भीतर" (application window) is in it too, but "जॉब कार्ड जारी" is more specific
    assert cur.duty_topic("15 दिन के भीतर जॉब कार्ड जारी करना") == "job_card_issue_days"


def test_offline_unmatched_duty_has_no_topic_and_no_llm_call(tmp_path):
    cur = CuratorAgent(ctx_with(OfflineLLM(), tmp_path))
    assert cur.match_duty("Check that applicants are old enough") == (None, "no keyword match")


def test_llm_picks_an_existing_topic_once_per_duty(tmp_path):
    llm = LabelLLM()
    ctx = ctx_with(llm, tmp_path)
    cur = CuratorAgent(ctx)
    duty = "Check that applicants are old enough to qualify for the pension"
    assert cur.match_duty(duty) == ("eligibility_age", "llm")
    assert CuratorAgent(ctx).duty_topic(duty) == "eligibility_age"   # another Curator, same run: cached
    assert llm.calls == [duty]
    [msg] = [m for m in ctx.bus.messages if m.kind == "map"]
    assert msg.payload["topic"] == "eligibility_age" and msg.payload["decided_by"] == "llm"


@pytest.mark.parametrize("reply", [{"topic": "invented_topic", "reason": "x"}, {"topic": "none", "reason": "x"},
                                   {"reason": "no topic key"}, "plain text"])
def test_llm_cannot_invent_a_topic(tmp_path, reply):
    cur = CuratorAgent(ctx_with(LabelLLM(reply), tmp_path))
    topic, how = cur.match_duty("Check that applicants are old enough to qualify for the pension")
    assert topic is None and how == "llm: none"


def test_schema_lists_only_glossary_topics_plus_none():
    names = [t["topic"] for t in json.loads((DATA_DIR / "glossary.json").read_text(encoding="utf-8"))["topics"]]
    enum = prompts.duty_topic_schema(names)["properties"]["topic"]["enum"]
    assert enum == [*names, "none"]


def test_labelled_set_is_consistent():
    names = {t["topic"] for t in json.loads((DATA_DIR / "glossary.json").read_text(encoding="utf-8"))["topics"]}
    assert len(CASES) >= 25 and all(c["topic"] is None or c["topic"] in names for c in CASES)
    assert len({c["duty"] for c in CASES}) == len(CASES)


def test_measurement_offline_vs_llm(tmp_path):
    off = duty_matching(ctx_with(OfflineLLM(), tmp_path))
    assert off["keywords"] == off["full"] and off["full"]["stretched"] == 0
    assert off["full"]["covered"] < off["full"]["with_topic"]          # keywords miss reworded duties
    on = duty_matching(ctx_with(LabelLLM(), tmp_path / "llm"))
    assert on["full"]["correct"] == on["full"]["total"]
    report = render_duty_matching(on)
    assert "| Keywords only (offline) |" in report and "| Keywords + fake |" in report
