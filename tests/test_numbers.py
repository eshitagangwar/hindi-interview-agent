"""The number parser is the Verifier's eyes: every probe here once produced a wrong grade."""

import pytest

from hia.tools.numbers import FIGURE_KINDS, is_hedged, parse_numbers, values


def test_indian_grouping_and_words_agree():
    text = "आय सीमा ₹2,00,000 (दो लाख रुपये) से अधिक नहीं"
    assert values(text) == [200000.0, 200000.0]


def test_decimal_lakh_and_ids_ignored():
    assert values("परिपत्र KP-GAY-2024-07 में आय सीमा ₹2.5 लाख") == [250000.0]


def test_devanagari_digits():
    assert values("न्यूनतम आयु ६० वर्ष") == [60.0]


def test_hedge_detection():
    assert is_hedged("सहायता राशि लगभग डेढ़ लाख तक बढ़ाई जा सकती है")
    assert not is_hedged("₹1,20,000 की सहायता राशि दी जाएगी")


# Every way of writing the correct ₹2.5 lakh limit must read as exactly 250000.
@pytest.mark.parametrize("text", [
    "2 लाख 50 हज़ार", "दो लाख पचास हज़ार", "2,50,000", "Rs.2,50,000", "Rs 2,50,000", "INR 250000",
    "Rs.2.5 lakh", "₹2.5 लाख", "2.5लाख", "2.5 lacs", "ढाई लाख", "अढ़ाई लाख", "२.५ लाख", "2,50,000 रुपये",
])
def test_two_and_a_half_lakh_forms(text):
    assert values(text) == [250000.0]


@pytest.mark.parametrize("text, expected", [
    ("2.3 लाख", 230000.0),            # Decimal, not float: equals ₹2,30,000 exactly
    ("₹2,30,000", 230000.0),
    ("सवा लाख", 125000.0),
    ("सवा दो लाख", 225000.0),
    ("साढ़े तीन लाख", 350000.0),
    ("पौने दो लाख", 175000.0),
    ("एक लाख बीस हज़ार", 120000.0),
    ("1 करोड़ 20 लाख", 12000000.0),
    ("पांच सौ रुपये", 500.0),
    ("तीस दिन के भीतर", 30.0),
    ("साठ वर्ष", 60.0),
])
def test_compound_and_word_values(text, expected):
    assert values(text) == [expected]


def test_values_from_float_and_grouped_digits_are_equal():
    assert values("2.3 लाख") == values("₹2,30,000")


@pytest.mark.parametrize("text, kind", [
    ("1 अप्रैल 2025 से", "date"),
    ("01/04/2025 से", "date"),
    ("वित्तीय वर्ष 2024-25 में", "year"),
    ("सन् 2024 में", "year"),
    ("धारा 4 के अनुसार", "clause"),
    ("तीन किस्तों में", "count"),
    ("3 किस्तों में", "count"),
])
def test_dates_clauses_and_counts_are_typed_not_values(text, kind):
    parsed = parse_numbers(text)
    assert [p.kind for p in parsed] == [kind]
    assert values(text) == []


def test_effective_date_does_not_hide_the_figure():
    text = "1 अप्रैल 2025 से वार्षिक आय सीमा ₹2.5 लाख होगी, जो तीन किस्तों में नहीं बल्कि एकमुश्त है"
    assert values(text) == [250000.0]


def test_units_are_recorded():
    units = [(p.value, p.unit) for p in parse_numbers("₹1,20,000 की सहायता राशि 15 दिन के भीतर", FIGURE_KINDS)]
    assert units == [(120000.0, "INR"), (15.0, "days")]


def test_bare_number_words_are_not_figures():
    assert values("एक परिवार की आय दो गुना नहीं है") == []
    assert values("दस्तावेज जमा करें") == []  # "दस" inside a word is not ten


@pytest.mark.parametrize("text", ["2-3 लाख", "दो से तीन लाख", "₹2 लाख से ₹3 लाख", "30 दिन से 45 दिन"])
def test_ranges(text):
    parsed = parse_numbers(text, FIGURE_KINDS)
    assert len(parsed) == 2 and all(p.kind == "range" for p in parsed)
    assert parsed[0].unit == parsed[1].unit != ""


def test_range_left_end_borrows_multiplier():
    assert values("2-3 लाख") == [200000.0, 300000.0]


@pytest.mark.parametrize("text, retracted", [
    ("ढाई लाख नहीं, दो लाख", [True, False]),
    ("5 लाख रुपये नहीं", [True]),
    ("न कि दो लाख", [True]),
    ("₹2,00,000 से अधिक नहीं", [False]),          # a limit, not a retraction
    ("₹2,40,000 वाला परिवार पात्र नहीं है", [False]),
])
def test_retracted_figures(text, retracted):
    assert [p.retracted for p in parse_numbers(text, FIGURE_KINDS)] == retracted


@pytest.mark.parametrize("text", ["शायद 45 दिन", "मुझे लगता है दो लाख", "मेरे ख्याल से दो लाख",
                                  "पक्का नहीं, दो लाख", "maybe 2 lakh", "I think 2 lakh", "करीब दो लाख"])
def test_new_hedges(text):
    assert is_hedged(text)


def test_hedge_whole_word_only():
    assert not is_hedged("लगभगा")              # not a word, so not a hedge
    assert not is_hedged("about ₹2 lakh")      # 'about' dropped: too many false positives


def test_hedge_is_checked_only_in_the_figure_clause():
    text = "दस्तावेज बाद में भी जमा किए जा सकते हैं। आय सीमा ₹2.5 लाख है"
    fig = parse_numbers(text, FIGURE_KINDS)[0]
    assert is_hedged(text)                     # somewhere in the passage
    assert not is_hedged(text, fig.start)      # but not where the figure is
    hedged = "आय सीमा लगभग ₹2.5 लाख है। दस्तावेज आवश्यक हैं"
    assert is_hedged(hedged, parse_numbers(hedged, FIGURE_KINDS)[0].start)


def test_comma_in_digit_grouping_does_not_split_clause():
    text = "आय सीमा लगभग ₹2,50,000 है"
    assert is_hedged(text, parse_numbers(text, FIGURE_KINDS)[0].start)


@pytest.mark.parametrize("text, expected", [
    ("सीमा 2 लाख 2024 में थी", [(200000, "number"), (2024, "year")]),           # a year is not merged
    ("आय सीमा ढाई लाख और 30 दिन में आवेदन", [(250000, "number"), (30, "number")]),  # nor a day count
    ("2 लाख 50", [(200000, "number"), (50, "number")]),                           # nor a bare number
    ("2 लाख 50 हज़ार", [(250000, "number")]),                                      # a real compound is
])
def test_compound_merge_needs_a_smaller_multiplier(text, expected):
    assert [(p.value, p.kind) for p in parse_numbers(text)] == expected


@pytest.mark.parametrize("text, hedged", [
    ("₹3,00,000 तक आय वाले परिवार आवेदन कर सकते हैं", False),   # permissive modal: a firm rule
    ("राशन कार्ड भी लगता है", False),                           # "is needed"
    ("सहायता राशि बढ़ाई जा सकती है", True),                      # passive "could be raised"
    ("मुझे लगता है दो लाख", True),
    ("लगता है कि दो लाख", True),
])
def test_permissive_modals_are_not_hedges(text, hedged):
    assert is_hedged(text) is hedged
