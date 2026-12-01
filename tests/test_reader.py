"""The Reader (LLM) understands the answer; the rules check every claim against the answer's own words."""

from pathlib import Path

import pytest

from hia.agents import ReaderAgent, RunContext, VerifierAgent
from hia.bus import MessageBus
from hia.config import DATA_DIR, Settings
from hia.graphs import run_interview, run_research
from hia.graphs.interview import combine_readings
from hia.llm import LLMClient
from hia.models import Question
from hia.tools.corpus import load_passages


def reading(figures=(), items=(), conclusion="none", conclusion_quote="", hedged=False, hedge_quote="",
            dont_know=False):
    return {"figures": [dict(zip(("quote", "value", "role"), f)) for f in figures],
            "items": [dict(zip(("quote", "item"), i)) for i in items], "conclusion": conclusion,
            "conclusion_quote": conclusion_quote, "hedged": hedged, "hedge_quote": hedge_quote,
            "dont_know": dont_know}


class ReadingLLM(LLMClient):
    """Returns a fixed reading for the Reader; agrees with the rules everywhere else."""

    name = "fake"
    max_failures = 10**6  # other agents' calls "fail" on purpose (they use their rules); stay on

    def __init__(self, out):
        self.out = out

    def _request(self, system, user, schema):
        keys = set(schema["properties"])
        if "figures" in keys:
            return self.out
        if keys == {"qid", "reason"}:
            import re
            return {"qid": re.search(r"would ask (\S+) \(", user).group(1), "reason": "agree"}
        return None  # every other agent falls back to its rules


def ctx_with(tmp_path: Path, out) -> RunContext:
    ctx = RunContext.create(Settings(), ReadingLLM(out), MessageBus(), store_dir=tmp_path)
    run_research(ctx, load_passages(DATA_DIR / "circulars"))
    return ctx


def income_q(ctx):
    fact = ctx.bank.current("gramin_awas", "income_limit")
    return fact, Question(qid="Q-inc", kind="factual", topic="income_limit", text_hi="आय सीमा कितनी है?",
                          text_en="?", answer_type="number", fact_id=fact.fact_id,
                          fact_version=ctx.bank.pin(fact))


def test_english_number_words_are_understood_and_checked(tmp_path):
    answer = "I think it is two and a half lakh rupees now"
    ctx = ctx_with(tmp_path, reading(figures=[("two and a half lakh", 250000, "asserted")]))
    fact, q = income_q(ctx)
    claim = ReaderAgent(ctx).read(q, fact, answer)
    assert claim["figures"][0]["read_by"] == "llm"   # the parser cannot read English number words
    assert "₹2,50,000" in claim["text"]


def test_a_quote_that_is_not_in_the_answer_is_dropped(tmp_path):
    ctx = ctx_with(tmp_path, reading(figures=[("ढाई लाख", 250000, "asserted")]))
    fact, q = income_q(ctx)
    assert ReaderAgent(ctx).read(q, fact, "मुझे नहीं पता")["text"] == ""


def test_the_parser_overrules_a_misread_value(tmp_path):
    ctx = ctx_with(tmp_path, reading(figures=[("दो लाख", 250000, "asserted")]))  # LLM says 2.5 lakh; text says 2
    fact, q = income_q(ctx)
    claim = ReaderAgent(ctx).read(q, fact, "सीमा दो लाख है")
    assert claim["text"] == "" and "parser reads" in claim["dropped"][0]


def test_unknown_document_names_are_dropped(tmp_path):
    ctx = ctx_with(tmp_path, reading(items=[("आधार", "आधार कार्ड"), ("पैन", "पैन कार्ड (made up)")]))
    fact = ctx.bank.current("gramin_awas", "required_documents")
    q = Question(qid="Q-doc", kind="factual", topic="required_documents", text_hi="?", text_en="?",
                 answer_type="list", fact_id=fact.fact_id)
    claim = ReaderAgent(ctx).read(q, fact, "बस आधार और पैन")
    assert claim["items"] == ["आधार कार्ड"]
    assert any("not a known document name" in d for d in claim["dropped"])


@pytest.mark.parametrize("raw, read, expected", [
    ({"verdict": "missing", "reason": "r"}, {"verdict": "matched", "reason": "m"}, "matched"),      # fills a gap
    ({"verdict": "partial", "missing": ["a", "b"], "reason": "r"},
     {"verdict": "partial", "missing": ["b"], "reason": "m"}, "partial"),                          # names more
    ({"verdict": "matched", "reason": "r"}, {"verdict": "ambiguous", "reason": "m"}, "ambiguous"),  # noticed a hedge
    ({"verdict": "outdated", "reason": "r"}, {"verdict": "matched", "reason": "m"}, "outdated"),    # rules win
])
def test_combine_keeps_the_rules_in_charge(raw, read, expected):
    out = combine_readings(raw, read, "fake")
    assert out["verdict"] == expected
    if expected == raw["verdict"] and raw != read and expected != read["verdict"]:
        assert "rules' reading of the exact words is kept" in out["reason"]


class Script:
    name, candidate_id = "candidate", "script"

    def __init__(self, *turns):
        self.turns = list(turns)

    def respond(self, q, mode, prompt_hi):
        return (self.turns.pop(0) if self.turns else "पता नहीं"), 1.0


def test_interview_grades_an_answer_the_rules_alone_could_not_read(tmp_path):
    ctx = ctx_with(tmp_path, reading(figures=[("two and a half lakh", 250000, "asserted")]))
    _, q = income_q(ctx)
    state = run_interview(ctx, [q], Script("it is two and a half lakh"))
    [f] = state["findings"]
    assert f.verdict == "matched" and f.first_verdict == "matched"
    assert "fake reading, checked by rules" == f.graded_by
    kinds = [m.kind for m in ctx.bus.messages]
    assert kinds.index("read_request") < kinds.index("claim") < kinds.index("grade")
    assert f.claims and f.claims[0]["figures"][0]["value"] == 250000


def test_offline_has_no_reader_traffic(tmp_path):
    from hia.llm import OfflineLLM
    ctx = RunContext.create(Settings(), OfflineLLM(), MessageBus(), store_dir=tmp_path)
    run_research(ctx, load_passages(DATA_DIR / "circulars"))
    _, q = income_q(ctx)
    state = run_interview(ctx, [q], Script("सीमा ₹2.5 लाख है"))
    assert state["findings"][0].verdict == "matched"
    assert not any(m.kind in ("read_request", "claim") for m in ctx.bus.messages)
    assert VerifierAgent(ctx).name == "verifier"
