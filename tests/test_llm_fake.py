"""The LLM layer under a fake provider: good, malformed and missing replies.

The multi-agent idea being tested: an LLM is an *optional helper* inside each
agent. Whatever it returns — a good answer, broken JSON, wrong types, nothing,
or an exception — every workflow must finish, and a bad reply must change
nothing compared with the offline rules. No network: every provider is fake.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hia.agents import RunContext, prompts
from hia.agents.candidate import ScriptedCandidate
from hia.agents.critic import CriticAgent
from hia.agents.researcher import tied_top, topic_scores
from hia.bus import MessageBus
from hia.config import DATA_DIR, Settings
from hia.graphs import run_interview, run_prepare, run_research
from hia.llm import PROVIDERS, FALLBACK_LABEL, FatalLLMError, LLMClient, OfflineLLM, get_llm, validated
from hia.models import Fact, Question
from hia.report import render_report
from hia.tools.corpus import load_json, load_passages, load_postings

GLOSSARY_TOPICS = load_json(DATA_DIR / "glossary.json")["topics"]


# ---- fake providers ------------------------------------------------------------------

def _passage_text(user: str) -> str:
    """The passage the Researcher sent (drop the header line and any retry note)."""
    return user.split("\n", 1)[-1].split("\n\nYour previous proposal", 1)[0]


def good_reply(user: str, schema: dict) -> dict:
    """A schema-valid, sensible reply for each agent's schema."""
    keys = set(schema["properties"])
    if keys == {"topic", "reason"}:  # Curator, duty → topic: "none" keeps the plan equal to the offline run
        return {"topic": "none", "reason": "no topic fits this duty"}
    if "topic" in keys:  # Researcher: pick the topic the passage terms support
        top = tied_top(topic_scores(GLOSSARY_TOPICS, _passage_text(user)))
        topic = top[0] if len(top) == 1 else "none"
        return {"topic": topic, "value_text": "", "items": [], "evidence_hi": ""}
    if "drafts" in keys:  # Curator: one direct question that asks without revealing
        return {"drafts": [{"strategy": "fake_direct", "text_en": "Under this scheme, how much / which ones?",
                            "text_hi": "इस योजना के नियम के अनुसार यह कितनी है, और कौन-कौन से चाहिए?"}]}
    if "ok" in keys:  # Critic
        return {"score": 2, "ok": True, "reason": "clear"}
    if "mentioned" in keys:  # Verifier, list grading
        return {"mentioned": []}
    if "english" in keys:  # Interviewer, translation
        return {"english": "EN: " + user[:20]}
    if "figures" in keys:  # Reader: a reading that adds nothing (so results equal the offline run)
        return {"figures": [], "items": [], "conclusion": "none", "conclusion_quote": "", "hedged": False,
                "hedge_quote": "", "dont_know": False}
    if keys == {"qid", "reason"}:  # Planner: agree with the rule-based planner
        import re
        qid = re.search(r"would ask (\S+) \(", user).group(1)
        return {"qid": qid, "reason": "agree with the rules"}
    if keys == {"phrase"}:  # Prober: no vague step to dig into
        return {"phrase": ""}
    if keys == {"wordings"}:  # Prober: one open wording and one that gives the answer away (pruned)
        return {"wordings": [{"text_hi": "उसके बाद भी काम न मिले, तो आप आगे किससे बात करेंगे?",
                              "text_en": "If there is still no work after that, whom would you speak to next?"},
                             {"text_hi": "क्या आप शिकायत दर्ज करेंगे?", "text_en": "Would you file a complaint?"}]}
    if keys == {"scores"}:  # Prober: rank the survivors
        return {"scores": [4] * user.count("\n") }
    raise AssertionError(f"unexpected schema {keys}")


MALFORMED = {
    "topic": [{"topic": 5, "value_text": "", "items": [], "evidence_hi": ""},     # wrong type
              {"topic": "invented_topic", "value_text": "", "items": [], "evidence_hi": ""},  # not in enum
              {"value_text": "₹9,99,999"}],                                    # missing keys
    "drafts": [{"drafts": [{"text_hi": "x"}]}, {"drafts": "not a list"}, {}],
    "ok": [{"ok": "false", "score": 2, "reason": "x"},                         # "false" is not a bool
           {"ok": True, "score": "2", "reason": ""}, {"ok": True}],
    "mentioned": [{"mentioned": "आधार कार्ड"}, {"mentioned": [1, 2]}, {}],
    "english": [{"english": None}, {"english": 3}, {}],
    "figures": [{"figures": "250000"}, {"figures": [{"quote": "x", "value": "2 lakh", "role": "asserted"}]},
                {"figures": [], "items": [], "conclusion": "maybe", "conclusion_quote": "", "hedged": False,
                 "hedge_quote": "", "dont_know": False}],
    # (a well-formed reply naming an unknown qid is a planner check, tested in test_planner.py)
    "qid": [{"qid": 7, "reason": ""}, {"reason": "no qid"}, {"qid": ["Q1"], "reason": "a list, not a qid"}],
    "phrase": [{"phrase": 3}, {}, {"phrase": None}],
    "wordings": [{"wordings": "x"}, {"wordings": [{"text_hi": 1}]}, {}],
    "scores": [{"scores": "5"}, {"scores": ["a"]}, {}],
}


_SEEN: dict[tuple, int] = {}


def malformed_reply(n: int, schema: dict):
    """A broken reply for this schema; every 4th one is not even a dict.

    Counted per schema (not per call), so adding LLM calls in one agent does not change
    which broken reply another agent receives."""
    sig = tuple(sorted(schema["properties"]))
    n = _SEEN[sig] = _SEEN.get(sig, -1) + 1
    if n % 4 == 3:
        return ["not", "a", "dict"] if n % 8 == 3 else "plain text"
    key = next(k for k in MALFORMED if k in schema["properties"])
    return MALFORMED[key][n % len(MALFORMED[key])]


class FakeLLM(LLMClient):
    """A provider that goes through the real base class (validation + fail-fast).

    mode: "good" | "malformed" | "none" | "raise" | "fatal"
    """

    name = "fake"

    def __init__(self, mode: str, max_failures: int = 3) -> None:
        self.mode, self.max_failures, self.calls = mode, max_failures, 0

    def _request(self, system, user, schema):
        self.calls += 1
        if self.mode == "good":
            return good_reply(user, schema)
        if self.mode == "malformed":
            return malformed_reply(self.calls, schema)
        if self.mode == "raise":
            raise ConnectionError("network down")
        if self.mode == "fatal":
            raise FatalLLMError("invalid API key")
        return None


class RawFakeLLM(LLMClient):
    """A careless provider that skips the base class and returns raw garbage.

    Used unwrapped, to prove each agent validates its own input too.
    """

    name = "raw"

    def __init__(self) -> None:
        self.calls = 0

    def complete_json(self, system, user, schema):
        self.calls += 1
        return malformed_reply(self.calls, schema)


# ---- helpers ------------------------------------------------------------------------

def run_all(ctx: RunContext) -> dict:
    """Research → prepare → interview on the demo data; returns what the tests compare."""
    postings = load_postings(DATA_DIR / "postings")
    posting = next(p for p in postings if p["posting_id"] == "housing_field_officer")
    run_research(ctx, load_passages(DATA_DIR / "circulars"))
    prep = run_prepare(ctx, posting, postings)
    candidate = ScriptedCandidate(DATA_DIR / "candidates" / "candidate_a_housing.json")
    state = run_interview(ctx, prep["questions"], candidate)
    report = render_report(ctx, posting, candidate.candidate_id, prep["questions"], state["findings"],
                           prep["uncovered"])
    return {
        "facts": sorted((f.fact_id, f.status, str(f.value), tuple(f.items)) for f in ctx.bank.all()),
        "questions": [(q.qid, q.text_hi) for q in prep["questions"]],
        "verdicts": {f.topic: f.verdict for f in state["findings"]},
        "findings": state["findings"],
        "drafted_by": {q.qid: q.drafted_by for q in prep["questions"] if q.kind == "factual"},
        "report": report,
    }


def make_ctx(tmp_path: Path, llm: LLMClient) -> RunContext:
    _SEEN.clear()  # each run starts the per-schema counters again
    return RunContext.create(Settings(), llm, MessageBus(), store_dir=tmp_path)


@pytest.fixture(scope="module")
def offline_run(tmp_path_factory) -> dict:
    return run_all(make_ctx(tmp_path_factory.mktemp("offline"), OfflineLLM()))


# ---- validated() ---------------------------------------------------------------------

def test_validated_accepts_good_and_drops_extra_keys():
    out = validated({"score": 1, "ok": False, "reason": "vague", "chatty": "hi"}, prompts.CRITIC_SCHEMA)
    assert out == {"score": 1, "ok": False, "reason": "vague"}


@pytest.mark.parametrize("bad", [
    None, "text", [], {},
    {"score": 2, "ok": "false", "reason": ""},   # string, not bool: must not read as approval
    {"score": True, "ok": True, "reason": ""},   # a bool is not an integer
    {"score": 2.5, "ok": True, "reason": ""},
    {"score": 2, "ok": True},                    # missing key
])
def test_validated_rejects_bad_critic_replies(bad):
    assert validated(bad, prompts.CRITIC_SCHEMA) is None


def test_validated_checks_nested_drafts_and_topic_enum():
    assert validated({"drafts": [{"strategy": "a", "text_hi": "x"}]}, prompts.CURATOR_SCHEMA) is None
    schema = prompts.researcher_schema(["income_limit"])
    good = {"topic": "income_limit", "value_text": "", "items": ["a"], "evidence_hi": ""}
    assert validated(good, schema) == good
    assert validated({**good, "topic": "made_up"}, schema) is None
    assert validated({**good, "items": [1]}, schema) is None


def test_schemas_meet_strict_mode_rules():
    """OpenAI strict mode: every property required, no extra keys, at every level."""
    def check(schema):
        if schema.get("type") == "object":
            assert schema.get("additionalProperties") is False
            assert set(schema["required"]) == set(schema["properties"])
            for sub in schema["properties"].values():
                check(sub)
        if schema.get("type") == "array" and "items" in schema:
            check(schema["items"])
    for s in (prompts.RESEARCHER_SCHEMA, prompts.CURATOR_SCHEMA, prompts.CRITIC_SCHEMA,
              prompts.GRADER_SCHEMA, prompts.TRANSLATOR_SCHEMA, prompts.READER_SCHEMA, prompts.PLANNER_SCHEMA,
              prompts.PROBE_FOCUS_SCHEMA, prompts.PROBE_WORDINGS_SCHEMA, prompts.PROBE_RANK_SCHEMA):
        check(s)


# ---- the whole pipeline under each fake -----------------------------------------------

def test_good_llm_runs_every_agent_and_is_credited(tmp_path, offline_run):
    llm = FakeLLM("good")
    ctx = make_ctx(tmp_path, llm)
    run = run_all(ctx)
    callers = {m.receiver for m in ctx.bus.messages if m.kind == "llm_call"}
    assert callers == {"researcher", "curator", "critic", "verifier", "interviewer", "reader", "planner"}  # the Prober's search is off by default
    assert all(m.payload["ok"] for m in ctx.bus.messages if m.kind == "llm_call")
    assert llm.enabled and not llm.disabled_reason
    assert run["facts"] == offline_run["facts"]  # the LLM picked topics; the rules still checked figures
    # provenance: the drafts and the trace lines say the fake provider produced them
    assert set(run["drafted_by"].values()) == {"fake"}
    proposals = [m for m in ctx.bus.messages if m.kind == "propose" and m.sender == "researcher"]
    assert any("[by fake]" in m.summary for m in proposals)
    assert any(m.payload["decided_by"] == "fake" for m in proposals)
    assert "*Drafted by:* fake" in run["report"]
    assert all(t.startswith("EN: ") for f in run["findings"] for t in f.translations_en)


@pytest.mark.parametrize("mode", ["malformed", "none", "raise"])
def test_bad_llm_changes_nothing(tmp_path, offline_run, mode):
    """Never-raise + validation: a broken provider gives exactly the offline result."""
    llm = FakeLLM(mode, max_failures=10**6)  # keep it on, so every call site sees bad replies
    ctx = make_ctx(tmp_path, llm)
    run = run_all(ctx)
    assert llm.calls > 10
    for key in ("facts", "questions", "verdicts"):
        assert run[key] == offline_run[key], key
    assert not any(m.payload["ok"] for m in ctx.bus.messages if m.kind == "llm_call")
    assert set(run["drafted_by"].values()) == {FALLBACK_LABEL}
    assert "[by offline (fallback)]" in "\n".join(m.summary for m in ctx.bus.messages)
    assert all(t == f"(no translation — {FALLBACK_LABEL})" for f in run["findings"] for t in f.translations_en)


def test_agents_validate_even_without_the_base_class(tmp_path, offline_run):
    """A provider that ignores the base class and is not wrapped: each call site still copes."""
    llm = RawFakeLLM()
    ctx = make_ctx(tmp_path, llm)
    ctx.llm = llm  # bypass ObservedLLM's validation too
    run = run_all(ctx)
    assert llm.calls > 10
    for key in ("facts", "questions", "verdicts"):
        assert run[key] == offline_run[key], key


# ---- fail fast -----------------------------------------------------------------------

def test_provider_switches_off_after_repeated_failures(tmp_path, offline_run, capsys):
    llm = FakeLLM("raise", max_failures=3)
    ctx = make_ctx(tmp_path, llm)
    run = run_all(ctx)
    assert llm.calls == 3  # nothing is attempted after the switch-off
    assert not llm.enabled and "3 failed calls in a row" in llm.disabled_reason
    assert capsys.readouterr().err.count("disabled for the rest of this run") == 1
    off = [m for m in ctx.bus.messages if m.kind == "llm_disabled"]
    assert len(off) == 1 and off[0].receiver == "controller"
    assert "LLM switched off at" in ctx.bus.summary()
    assert "switched off after 3 failed calls in a row" in run["report"]
    assert run["verdicts"] == offline_run["verdicts"]
    assert set(run["drafted_by"].values()) == {FALLBACK_LABEL}  # labelled fallback, not "offline"


def test_fatal_error_switches_off_at_once(tmp_path, capsys):
    llm = FakeLLM("fatal")
    run_research(make_ctx(tmp_path, llm), load_passages(DATA_DIR / "circulars"))
    assert llm.calls == 1 and llm.disabled_reason == "invalid API key"
    assert capsys.readouterr().err.count("disabled") == 1


def test_success_resets_the_failure_count():
    class Flaky(LLMClient):
        name = "flaky"
        replies = [None, None, {"english": "ok"}, None, None, {"english": "ok"}]

        def _request(self, system, user, schema):
            return self.replies.pop(0)

    llm = Flaky()
    outs = [llm.complete_json("s", "u", prompts.TRANSLATOR_SCHEMA) for _ in range(6)]
    assert outs.count({"english": "ok"}) == 2 and llm.enabled


# ---- critic: the reply that used to be read as approval -------------------------------

class OneReply(LLMClient):
    name = "fake"

    def __init__(self, reply):
        self.reply = reply

    def _request(self, system, user, schema):
        return self.reply


def _critic_case(tmp_path, reply):
    ctx = make_ctx(tmp_path, OneReply(reply))
    fact = Fact(fact_id="F1", scheme="gramin_awas", topic="income_limit", kind="number", value=250000,
                unit="INR", circular_id="C1", page=1, pid="C1-p1", effective_date="2025-04-01",
                quote_hi="वार्षिक आय सीमा ₹2,50,000 है।", quote_en="")
    q = Question(qid="Q1", kind="factual", topic="income_limit", text_hi="आय सीमा कितनी है?",
                 text_en="", answer_type="number", fact_id="F1")
    return CriticAgent(ctx).review(q, fact)


@pytest.mark.parametrize("reply, depth, by", [
    ({"score": 2, "ok": "false", "reason": "x"}, 1, FALLBACK_LABEL),  # malformed → ignored, rules stand
    ({"score": 2, "ok": False, "reason": "unfair"}, 0, "fake"),       # a real veto
    ({"score": 7, "ok": True, "reason": ""}, 1, "fake"),              # cannot raise the score
    ({"score": -3, "ok": True, "reason": ""}, 0, "fake"),             # clamped at 0
])
def test_critic_reads_only_well_formed_reviews(tmp_path, reply, depth, by):
    verdict = _critic_case(tmp_path, reply)
    assert verdict["rubric"]["depth"] == depth and verdict["decided_by"] == by


# ---- the adapters, with fake SDK clients (no network) ---------------------------------

class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _claude_with(create):
    anthropic = pytest.importorskip("anthropic")
    from hia.llm.claude import ClaudeLLM

    llm = ClaudeLLM.__new__(ClaudeLLM)
    llm._anthropic, llm.model, llm.effort = anthropic, "claude-opus-5-5", "medium"
    llm.client = _Obj(beta=_Obj(messages=_Obj(create=create)), messages=_Obj(create=create))
    return llm


def _claude_response(text, stop="end_turn"):
    return _Obj(stop_reason=stop, content=[_Obj(type="text", text=text)])


def test_claude_client_has_short_timeout(monkeypatch):
    pytest.importorskip("anthropic")
    from hia.llm.claude import ClaudeLLM

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-a-real-key")
    llm = ClaudeLLM()  # building the client makes no network call
    assert llm.client.timeout == 60.0 and llm.client.max_retries == 1


def test_claude_adapter_good_bad_and_fatal():
    anthropic = pytest.importorskip("anthropic")
    import httpx

    good = _claude_with(lambda **kw: _claude_response(json.dumps({"english": "hello"})))
    assert good.complete_json("s", "u", prompts.TRANSLATOR_SCHEMA) == {"english": "hello"}
    for resp in (_claude_response("<html>proxy</html>"), _claude_response("{}", stop="refusal"),
                 _claude_response('{"english": "cut', stop="max_tokens"), _claude_response('{"wrong": 1}')):
        assert _claude_with(lambda resp=resp, **kw: resp).complete_json("s", "u", prompts.TRANSLATOR_SCHEMA) is None

    def proxy_page(**kw):  # e.g. APIResponseValidationError from a captive portal
        raise anthropic.APIResponseValidationError(
            httpx.Response(200, request=httpx.Request("POST", "https://example.invalid")), body=None)
    assert _claude_with(proxy_page).complete_json("s", "u", prompts.TRANSLATOR_SCHEMA) is None

    def bad_key(**kw):
        raise anthropic.AuthenticationError(
            "invalid x-api-key", response=httpx.Response(401, request=httpx.Request("POST", "https://example.invalid")),
            body=None)
    llm = _claude_with(bad_key)
    assert llm.complete_json("s", "u", prompts.TRANSLATOR_SCHEMA) is None and not llm.enabled

    def old_sdk(**kw):
        raise TypeError("create() got an unexpected keyword argument 'fallbacks'")
    llm = _claude_with(old_sdk)
    assert llm.complete_json("s", "u", prompts.TRANSLATOR_SCHEMA) is None and "SDK" in llm.disabled_reason


class _HTTPError(Exception):
    def __init__(self, status):
        super().__init__(f"HTTP {status}")
        self.status_code = status


def _openai_with(create):
    from hia.llm.openai_compat import OpenAICompatLLM

    return OpenAICompatLLM(client=_Obj(chat=_Obj(completions=_Obj(create=create))))


def _openai_response(content, refusal=None, finish="stop"):
    return _Obj(choices=[_Obj(finish_reason=finish, message=_Obj(content=content, refusal=refusal))])


def test_openai_adapter_uses_strict_schema_then_json_object():
    seen = []

    def create(**kw):
        seen.append(kw["response_format"]["type"])
        if kw["response_format"]["type"] == "json_schema":
            assert kw["response_format"]["json_schema"]["strict"] is True
            raise _HTTPError(400)  # this server does not support json_schema
        return _openai_response(json.dumps({"english": "hi"}))

    llm = _openai_with(create)
    assert llm.complete_json("s", "u", prompts.TRANSLATOR_SCHEMA) == {"english": "hi"}
    assert llm.complete_json("s", "u", prompts.TRANSLATOR_SCHEMA) == {"english": "hi"}
    assert seen == ["json_schema", "json_object", "json_object"]  # switched once, for good


def test_openai_adapter_refusal_truncation_and_bad_key(capsys):
    assert _openai_with(lambda **kw: _openai_response(None, refusal="no")).complete_json(
        "s", "u", prompts.TRANSLATOR_SCHEMA) is None
    assert _openai_with(lambda **kw: _openai_response('{"english": "x', finish="length")).complete_json(
        "s", "u", prompts.TRANSLATOR_SCHEMA) is None
    err = capsys.readouterr().err
    assert "declined" in err and "cut off" in err

    def bad_key(**kw):
        raise _HTTPError(401)
    llm = _openai_with(bad_key)
    assert llm.complete_json("s", "u", prompts.TRANSLATOR_SCHEMA) is None and not llm.enabled


# ---- provider start-up -----------------------------------------------------------------

def test_get_llm_never_crashes_and_reads_max_failures(monkeypatch):
    def broken():
        raise ValueError("bad config")

    monkeypatch.setitem(PROVIDERS, "broken", broken)
    assert isinstance(get_llm("broken"), OfflineLLM)
    monkeypatch.setitem(PROVIDERS, "fake", lambda: FakeLLM("good"))
    monkeypatch.setenv("LLM_MAX_FAILURES", "5")
    assert get_llm("fake").max_failures == 5
    monkeypatch.setenv("LLM_MAX_FAILURES", "lots")
    assert get_llm("fake").max_failures == 3


def test_offline_report_has_no_provenance_noise(offline_run):
    assert "Drafted by" not in offline_run["report"]
    assert "Fictional demo data" in offline_run["report"]


def test_offline_report_states_the_missing_translation_once_per_question(offline_run):
    report = offline_run["report"]
    assert "Candidate said (Hindi, verbatim; English translation needs an LLM" in report
    assert "” → (English translation needs an LLM" not in report  # no per-answer repetition
