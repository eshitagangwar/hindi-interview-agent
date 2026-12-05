"""myScheme test-set builder and the parser fixes it found. No network: small inline rows."""

from __future__ import annotations

import pytest

from hia import myscheme
from hia.benchmark import run_benchmark
from hia.tools.numbers import values


def row(name, benefits="", eligibility=""):
    return {"Scheme Name": name, "Benefits": benefits, "Eligibility Criteria": eligibility, "Level": "State",
            "State": "['X']", "Nodal Ministry": ""}


ROWS = [
    row("Old Age Samman Allowance", benefits="Pension of ₹3,000/- per month."),
    row("Kanyashree Prakalpa", benefits="A grant of ₹25,000/- is paid after a girl turns 18."),
    row("Freeship", eligibility="The annual income of the applicant&#39;s family must not exceed ₹2.50 Lakh."),
    row("Widow Pension", eligibility="The beneficiary should attain the age of 60 years or more."),
    row("Two Amounts", benefits="Pension of ₹1500 per month for 60-69 and ₹2000 per month for 70+."),
    row("Upper Bound", benefits="Financial assistance up to a maximum of Rs.30,000/- is provided."),
    row("Monthly Help", benefits="Financial assistance of ₹500 per month is given."),   # not one-time
    row("Pension to Women of Age 50 years and above", eligibility="The applicant's age of 50 years or more."),
    row("Typo", eligibility="The annual income should not exceed ₹1,30,000 lakh."),
]


@pytest.mark.parametrize("i, expected", [
    (0, [("pension_amount", 3000)]),
    (1, [("assistance_amount", 25000)]),
    (2, [("income_limit", 250000)]),        # HTML entity unescaped, "Lakh" in any case
    (3, [("eligibility_age", 60)]),
    (4, []),                                 # two amounts: ambiguous, skipped
    (5, []),                                 # "up to a maximum": not a fixed figure
    (6, []),                                 # a monthly amount is not one-time assistance
    (8, []),                                 # "1,30,000 lakh" is a source typo
])
def test_extract_keeps_only_unambiguous_single_figures(i, expected):
    assert [(f["topic"], f["value"]) for f in myscheme.extract(ROWS[i])] == expected


def test_build_drops_questions_whose_title_gives_the_answer():
    data = myscheme.build(ROWS, per_topic=10)
    names = {s["title"] for s in data["sources"]}
    assert "Pension to Women of Age 50 years and above" not in names
    assert {f["topic"] for f in data["facts"]} == set(myscheme.TOPICS)
    item = next(i for i in data["benchmark"] if i["topic"] == "pension_amount")
    labels = [a["label"] for a in item["sample_answers"]]
    assert labels == ["correct", "correct_number_words", "wrong", "hedged", "correct_romanised",
                      "hedged_romanised", "missing"]
    assert item["sample_answers"][4]["text"] == "teen hazaar rupaye har mahine"
    assert item["sample_answers"][1]["text"] == "तीन हज़ार रुपये।"


def test_generated_set_is_graded_by_the_real_verifier(tmp_path):
    path = myscheme.write(myscheme.build(ROWS, per_topic=10), tmp_path / "ms.json")
    rows = run_benchmark(path)["rows"]
    assert rows and all(r["full"] == r["want"] for r in rows)


def test_research_check_runs_the_research_workflow_on_the_sentences():
    res = myscheme.research_check(myscheme.build(ROWS, per_topic=10))
    outcome = {r["topic"]: r["outcome"] for r in res["rows"]}
    assert outcome["pension_amount"] == "correct" and outcome["income_limit"] == "correct"


def test_number_formatting_round_trips_through_the_parser():
    for n in (150, 375, 1500, 2750, 25000, 120000, 250000, 1234567):
        assert myscheme.indian(n).replace(",", "") == str(n)
        assert values(f"{myscheme.hindi_words(n)} रुपये") == [float(n)]


# ---- parser fixes found by this data -------------------------------------------------------
def test_capitalised_english_number_words_do_not_crash_the_parser():
    assert values("One time grant of Rs. 5000") == [5000.0]
    assert values("within Fifteen days") == [15.0]


@pytest.mark.parametrize("text, expected", [
    ("तीन सौ पचहत्तर रुपये", [375.0]),
    ("दो हज़ार सात सौ पचास रुपये", [2750.0]),
    ("एक सौ पच्चीस दिन", [125.0]),            # any unit, not only rupees
    ("500 50 रुपये", [500.0, 50.0]),         # digits stay separate figures
    ("सौ दिन और पचास परिवार", [100.0]),     # a count after a day figure is not merged
])
def test_hundreds_with_a_word_remainder(text, expected):
    assert values(text) == expected
