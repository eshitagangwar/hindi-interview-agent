"""The candidate chooses how questions are shown: Hindi only, Hindi + English, or English only."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from hia import display
from hia.agents import RunContext
from hia.agents.candidate import InteractiveCandidate
from hia.bus import MessageBus
from hia.config import DATA_DIR, Settings
from hia.graphs import load_question_set, run_interview, run_prepare, run_research
from hia.llm import OfflineLLM
from hia.report import render_report
from hia.tools.corpus import load_passages, load_postings

DEVANAGARI = re.compile(r"[ऀ-ॿ]")


# ---- what is shown -------------------------------------------------------------------------
def test_parts_for_each_language():
    assert display.parts("प्रश्न", "Question", "hi") == [("hi", "प्रश्न")]
    assert display.parts("प्रश्न", "Question", "hi+en") == [("hi", "प्रश्न"), ("en", "Question")]
    assert display.parts("प्रश्न", "Question", "en") == [("en", "Question")]


def test_english_mode_never_shows_nothing():
    """A question with no English version (Part 2 offline) is shown in Hindi, with a note."""
    for missing in ("", None, "(general awareness, Politics: no English translation offline)"):
        assert display.parts("प्रश्न", missing, "en") == [("hi", "प्रश्न"), ("note", display.NO_ENGLISH)]
        assert display.parts("प्रश्न", missing, "hi+en") == [("hi", "प्रश्न")]


@pytest.mark.parametrize("reply, code", [("1", "hi"), ("2", "hi+en"), ("3", "en"), ("", "hi+en"),
                                         ("English", "en"), ("हिंदी", "hi"), ("x", "hi+en")])
def test_choose(reply, code):
    assert display.choose(reply) == code


# ---- the terminal candidate ------------------------------------------------------------------
@pytest.fixture(scope="module")
def store(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("lang")
    ctx = RunContext.create(Settings(), OfflineLLM(), MessageBus(), store_dir=path)
    run_research(ctx, load_passages(DATA_DIR / "circulars"))
    postings = {p["posting_id"]: p for p in load_postings(DATA_DIR / "postings")}
    run_prepare(ctx, postings["housing_field_officer"], list(postings.values()))
    return path


def interview(store, language, answers, capsys):
    ctx = RunContext.create(Settings(), OfflineLLM(), MessageBus(), store_dir=store)
    ctx.settings.interview_language = language
    questions, not_asked = load_question_set(ctx, "housing_field_officer")
    replies = iter(answers)
    cand = InteractiveCandidate(read=lambda _prompt: next(replies, ""), language=language)
    state = run_interview(ctx, questions[:2], cand)
    shown = capsys.readouterr().out
    report = render_report(ctx, {"title_en": "t", "scheme": "gramin_awas"}, "live", questions[:2],
                           state["findings"], not_asked)
    return shown, report


def test_english_only_interview_shows_no_hindi(store, capsys):
    shown, report = interview(store, "en", ["2.5 lakh", "aadhaar card"], capsys)
    question_lines = [ln for ln in shown.splitlines() if ln.strip().startswith(("Q:", "EN:"))]
    assert question_lines and not any(DEVANAGARI.search(ln) for ln in question_lines)
    assert "Questions shown in: English only" in report


def test_hindi_only_interview_shows_no_english_line(store, capsys):
    shown, report = interview(store, "hi", ["ढाई लाख", "आधार कार्ड"], capsys)
    assert "प्रश्न / Q:" in shown and "EN:" not in shown
    assert "Questions shown in: Hindi only" in report


def test_default_shows_both(store, capsys):
    shown, _ = interview(store, "hi+en", ["ढाई लाख", "आधार कार्ड"], capsys)
    assert "प्रश्न / Q:" in shown and "EN:" in shown


def test_a_follow_up_is_shown_in_english_too(store, capsys):
    """Follow-ups have their own English (from the ask message), not the first question's."""
    shown, _ = interview(store, "en", ["jaldi", "dhai lakh", "", ""], capsys)   # no figure → follow-up
    question_lines = [ln for ln in shown.splitlines() if ln.strip().startswith("Q:")]
    assert len(question_lines) >= 2 and not any(DEVANAGARI.search(ln) for ln in question_lines)
