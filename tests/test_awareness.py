"""General-awareness practice round: loading, selection, grading, and LLM fallback. No network."""

from __future__ import annotations

import json
import urllib.error

import pytest

from hia import awareness as aw
from hia.llm import LLMClient

BANK = {q.qid: q for q in aw.load_bank(aw.SAMPLE_PATH)}


# ---- the sample bank ----------------------------------------------------------------

def test_sample_bank_is_well_formed():
    assert len(BANK) == 8
    for q in BANK.values():
        assert len(q.options) == 4 and 0 <= q.answer_index < 4
        assert len(set(q.options)) == 4, f"{q.qid} has duplicate options"
        assert q.subject and q.source == "hand-written sample (not MILU)"


# ---- normalizing benchmark rows ----------------------------------------------------

@pytest.mark.parametrize("row,want", [
    ({"question": "प्रश्न?", "option1": "a", "option2": "b", "option3": "c", "option4": "d",
      "target": "option3", "subject": "Public Administration"}, 2),
    ({"QUESTION": "प्रश्न?", "A": "a", "B": "b", "C": "c", "D": "d", "TARGET": "B"}, 1),
    ({"question": "प्रश्न?", "options": ["a", "b", "c", "d"], "answer": "4"}, 3),
    ({"question": "प्रश्न?", "options": ["a", "b", "c", "d"], "answer": "c"}, 2),
    ({"question": "प्रश्न?", "options": ["a", "b"], "answer_index": 0}, 0),
])
def test_normalize_row_variants(row, want):
    q = aw.normalize_row(row, "X", "test")
    assert q is not None and q.answer_index == want


@pytest.mark.parametrize("row", [
    {"question": "", "options": ["a", "b"], "answer": "A"},              # no question
    {"question": "प्रश्न?", "options": ["a"], "answer": "A"},             # one option
    {"question": "प्रश्न?", "options": ["a", "b"], "answer": "option7"},  # target out of range
    {"question": "प्रश्न?", "options": ["a", ""], "answer": "A"},          # empty option
    {"question": "प्रश्न?", "option1": "a", "option2": float("nan"), "target": "option1"},  # NaN → 1 option
])
def test_normalize_row_rejects_unusable(row):
    assert aw.normalize_row(row, "X", "test") is None


def test_load_bank_jsonl_is_attributed_to_milu(tmp_path):
    path = tmp_path / aw.MILU_FILE
    path.write_text(json.dumps({"question": "प्रश्न?", "option1": "a", "option2": "b", "target": "option2",
                                "subject": "Law and Ethics"}, ensure_ascii=False) + "\n\n", encoding="utf-8")
    [q] = aw.load_bank(path)
    assert q.source == aw.MILU_SOURCE and q.answer == "b"
    assert aw.default_bank_path(tmp_path) == aw.SAMPLE_PATH       # nothing at <store>/awareness yet
    (tmp_path / "awareness").mkdir()
    path.rename(aw.milu_path(tmp_path))
    assert aw.default_bank_path(tmp_path) == aw.milu_path(tmp_path)


# ---- selection ----------------------------------------------------------------------

def test_select_is_repeatable_filtered_and_spread():
    bank = list(BANK.values())
    a, b = aw.select(bank, 4, seed=7), aw.select(bank, 4, seed=7)
    assert [q.qid for q in a] == [q.qid for q in b]
    assert len({q.subject for q in a}) == 4               # round-robin: one per subject first
    only = aw.select(bank, 10, ["Public Administration"], seed=1)
    assert {q.subject for q in only} == {"Public Administration"} and len(only) == 2
    assert aw.select(bank, 3, ["No such subject"]) == []


# ---- offline grading ----------------------------------------------------------------

@pytest.mark.parametrize("qid,answer,want", [
    ("S1", "73वां संशोधन", "correct"),             # ं vs ँ
    ("S1", "73rd amendment", "correct"),           # English ordinal → figure
    ("S1", "42वाँ", "incorrect"),
    ("S2", "२००५", "correct"),                      # Devanagari digits
    ("S2", "शायद 2005 में", "correct"),
    ("S3", "50 दिन", "incorrect"),
    ("S3", "पता नहीं", "no_answer"),
    ("S4", "ग्राम सभा में गाँव के सब वयस्क मतदाता", "correct"),  # echoing the question is ignored
    ("S4", "गाँव की वोटर लिस्ट के सभी बालिग लोग", "unclear"),     # synonyms: rules say so, not 'wrong'
    ("S7", "21", "correct"),
    ("S8", "जिलाधिकारी", "correct"),               # nukta: ज़ = ज
    ("S8", "कलेक्टर", "correct"),
    ("S8", "ग्राम प्रधान", "incorrect"),
    ("S8", "   ", "no_answer"),
])
def test_grade_by_rules(qid, answer, want):
    assert aw.grade_by_rules(BANK[qid], answer)["verdict"] == want


@pytest.mark.parametrize("answer,want", [("ख", "correct"), ("B", "correct"), ("(b)", "correct"),
                                         ("2", "correct"), ("क", "incorrect"), ("73वाँ संशोधन", "correct")])
def test_multiple_choice_labels(answer, want):
    assert aw.grade_by_rules(BANK["S1"], answer, show_options=True)["verdict"] == want


def test_bare_letter_is_not_a_choice_when_options_are_hidden():
    assert aw.grade_by_rules(BANK["S1"], "ख")["verdict"] != "correct"


# ---- LLM grading and fallback -------------------------------------------------------

class FakeLLM(LLMClient):
    name = "fake"

    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def _request(self, system, user, schema):
        self.calls.append(user)
        return self.reply(user) if callable(self.reply) else self.reply


def test_llm_verdict_is_used_and_sees_the_key():
    llm = FakeLLM({"verdict": "correct", "feedback_en": "Right.", "feedback_hi": "सही।"})
    r = aw.grade(BANK["S8"], "डीएम साहब", llm)
    assert (r["verdict"], r["points"], r["graded_by"]) == ("correct", 1.0, "fake")
    assert "Answer key: ज़िलाधिकारी (कलेक्टर)" in llm.calls[0] and "डीएम साहब" in llm.calls[0]


@pytest.mark.parametrize("bad", [None, {"verdict": "maybe", "feedback_en": "", "feedback_hi": ""},
                                 {"verdict": "correct"}, "not json"])
def test_unusable_llm_reply_falls_back_to_rules(bad):
    r = aw.grade(BANK["S3"], "50 दिन", FakeLLM(bad))
    assert r["verdict"] == "incorrect" and r["graded_by"] == "rules (fake unavailable)"


def test_llm_exception_falls_back_to_rules():
    def boom(_):
        raise RuntimeError("network down")
    assert aw.grade(BANK["S3"], "100 दिन", FakeLLM(boom))["verdict"] == "correct"


def test_mcq_letter_skips_the_llm():
    llm = FakeLLM({"verdict": "incorrect", "feedback_en": "", "feedback_hi": ""})
    assert aw.grade(BANK["S1"], "ख", llm, show_options=True)["verdict"] == "correct"
    assert llm.calls == []


# ---- a full round -------------------------------------------------------------------

def test_round_scores_and_summary():
    qs = [BANK["S1"], BANK["S3"], BANK["S4"]]
    llm = FakeLLM(lambda user: {"verdict": "partially_correct" if "बालिग" in user else "incorrect",
                                "feedback_en": "ok", "feedback_hi": "ठीक"})
    rnd = aw.AwarenessRound(qs, llm=llm, show_options=True)
    assert "(ख) 73वाँ संशोधन" in rnd.prompt()
    rnd.answer("ख")                                   # exact label → rules, correct
    rnd.answer("पता नहीं")                            # LLM says incorrect
    rnd.answer("गाँव के सभी बालिग")                   # LLM says partially correct
    assert rnd.finished and rnd.score == 1.5
    md = rnd.summary_md(timestamp=False)
    assert "**Score: 1.5 / 3** (50%)" in md and "Correct answer: **100 दिन**" in md
    assert "do not enter the fact bank" in md
    with pytest.raises(RuntimeError):
        rnd.answer("extra")


def test_milu_attribution_in_summary():
    q = aw.AwarenessQuestion("M1", "प्रश्न?", ["a", "b"], 0, "Law and Ethics", aw.MILU_SOURCE)
    rnd = aw.AwarenessRound([q])
    rnd.answer("a")
    assert "CC-BY-4.0" in rnd.summary_md(timestamp=False)


# ---- download errors (no network) ---------------------------------------------------

def test_fetch_without_token_explains_what_to_do(tmp_path):
    with pytest.raises(aw.FetchError, match="HF_TOKEN"):
        aw.fetch_milu("", tmp_path)


@pytest.mark.parametrize("code,match", [(401, "rejected the token"), (403, "accept"), (500, "HTTP 500")])
def test_fetch_http_errors_are_actionable(tmp_path, monkeypatch, code, match):
    def fail(req, timeout):
        raise urllib.error.HTTPError(req.full_url, code, "x", {}, None)
    monkeypatch.setattr(aw.urllib.request, "urlopen", fail)
    with pytest.raises(aw.FetchError, match=match):
        aw.fetch_milu("hf_test", tmp_path)
    assert not aw.milu_path(tmp_path).exists()


def test_fetch_filters_subjects_and_dedupes(tmp_path, monkeypatch):
    import io

    import pandas as pd

    def parquet(rows):
        buf = io.BytesIO()
        pd.DataFrame(rows).to_parquet(buf)
        return buf.getvalue()

    row = {"question": "प्रश्न 1?", "option1": "a", "option2": "b", "option3": "c", "option4": "d",
           "target": "option1", "subject": "Public Administration"}
    files = {
        "Hindi/test-0.parquet": parquet([row, {**row, "question": "Physics?", "subject": "Physics"}]),
        "Hindi/validation-0.parquet": parquet([row]),          # duplicate of a test question
    }
    tree = json.dumps([{"type": "file", "path": p} for p in files] + [{"type": "directory", "path": "x"}])

    class Resp:
        def __init__(self, data):
            self.data = data

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return self.data

    def fake_urlopen(req, timeout):
        assert req.headers["Authorization"] == "Bearer hf_test"
        url = req.full_url
        return Resp(tree.encode() if "/api/" in url else files[url.split("/resolve/main/")[1]])

    monkeypatch.setattr(aw.urllib.request, "urlopen", fake_urlopen)
    path, counts = aw.fetch_milu("hf_test", tmp_path)
    assert counts == {"Public Administration": 1}
    [q] = aw.load_bank(path)
    assert q.question_hi == "प्रश्न 1?" and q.source == aw.MILU_SOURCE
