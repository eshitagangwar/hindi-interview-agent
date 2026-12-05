"""Romanised Hindi answers ("dhai lakh rupaye", "shayad 30 din", "pata nahi") are graded like Devanagari."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from hia.agents import RunContext, VerifierAgent
from hia.agents.verifier import is_non_answer
from hia.bus import MessageBus
from hia.config import Settings
from hia.llm import OfflineLLM
from hia.models import Fact
from hia.tools.romanised import to_devanagari


def fact(topic, value, unit, fid="F", status="current"):
    return Fact(fact_id=fid, scheme="x", topic=topic, kind="number", unit=unit, circular_id="C", page=1, pid="p",
                effective_date="2025-04-01", quote_hi="", quote_en="", value=value, status=status)


INCOME = fact("income_limit", 250000, "INR per year")
OLD_INCOME = fact("income_limit", 200000, "INR per year", "OLD", "superseded")
PENSION = fact("pension_amount", 1500, "INR per month")
AGE = fact("eligibility_age", 60, "years")
DAYS = fact("work_provision_days", 15, "days")
GRANT = fact("assistance_amount", 120000, "INR")


@pytest.fixture(scope="module")
def verifier():
    ctx = RunContext.create(Settings(), OfflineLLM(), MessageBus(), store_dir=Path(tempfile.mkdtemp()))
    return VerifierAgent(ctx)


# Hand-written spellings, typos and mixed English, not generated from the converter's table.
@pytest.mark.parametrize("f, answer, want", [
    (INCOME, "dhaai laakh", "matched"), (INCOME, "Dhai Lakh Rupay", "matched"),
    (INCOME, "2 lac 50 hajar", "matched"), (INCOME, "adhai lakh tak", "matched"),
    (INCOME, "do lakh pachas hazaar", "matched"), (INCOME, "do lakh aur pachas hazaar", "matched"),
    (INCOME, "sayad dhai lakh", "ambiguous"), (INCOME, "approx dhai lakh", "ambiguous"),
    (INCOME, "pakka nahi pata, shayad 2.5 lakh", "ambiguous"), (INCOME, "do se teen lakh", "ambiguous"),
    (INCOME, "teen lakh", "wrong"), (INCOME, "malum nahi", "missing"), (INCOME, "nahi pata sir", "missing"),
    (INCOME, "yaad nhi", "missing"),
    (PENSION, "pandra sau rupaye mahina", "matched"), (PENSION, "1500 rupay per month", "matched"),
    (PENSION, "dedh hajar", "matched"), (PENSION, "ek hazar panch so", "matched"),
    (AGE, "60 saal se upar", "matched"), (AGE, "saath sal", "matched"), (AGE, "umar 60 varsh", "matched"),
    (AGE, "pachpan saal", "wrong"), (AGE, "mujhe lagta hai 60 saal", "ambiguous"),
    (DAYS, "pandrah dino me", "matched"), (DAYS, "15 din ke andar kaam milna chahiye", "matched"),
    (DAYS, "shayad 30 din", "ambiguous"),
    (GRANT, "ek lakh bees hazaar", "matched"), (GRANT, "1.2 lakh rupees", "matched"), (GRANT, "sava lakh", "wrong"),
])
def test_romanised_answers_are_graded(verifier, f, answer, want):
    assert verifier.grade(f, [], answer, [])["verdict"] == want


def test_old_rule_and_retraction_in_romanised_hindi(verifier):
    assert verifier.grade(INCOME, [OLD_INCOME], "do lakh", [])["verdict"] == "outdated"
    assert verifier.grade(INCOME, [OLD_INCOME], "dhai lakh nahi, do lakh", [])["verdict"] == "outdated"


@pytest.mark.xfail(reason="weeks are not converted to days yet (do hafte = 14 days)", strict=True)
def test_weeks_are_not_read_yet(verifier):
    assert verifier.grade(fact("minimum_work_days", 14, "days of continuous work"), [], "do hafte", [])["verdict"] \
        == "matched"


def test_grade_says_how_a_romanised_answer_was_read(verifier):
    r = verifier.grade(INCOME, [], "dhai lakh rupaye", [])
    assert r["read_as"] == "ढाई lakh रुपये"
    assert "read_as" not in verifier.grade(INCOME, [], "ढाई लाख रुपये", [])


@pytest.mark.parametrize("text", [
    "I do not know", "mere saath kaam karne wale", "Aadhaar card aur ration card", "Rs 1500 per month",
    "ढाई लाख रुपये", "",
])
def test_ordinary_english_and_devanagari_are_left_alone(text):
    assert to_devanagari(text) == text


def test_dont_know_in_romanised_hindi_is_a_non_answer():
    assert is_non_answer("pata nahi") and is_non_answer("maloom nahin") and not is_non_answer("dhai lakh")
