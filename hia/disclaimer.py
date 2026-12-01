"""One place for the data disclaimer, so every output says the same accurate thing.

The project mixes two kinds of data:
  * the main demo corpus ("Kalpanik Pradesh") is fictional, created for the capstone to
    exercise every branch of the system;
  * data/benchmark/ and data/repository/real/ come from real, public Indian government
    documents, collected by an AI research agent (see data/benchmark/README.md).

Each scheme in data/glossary.json carries "provenance": "fictional" | "real", so a report
can say which kind of data it used.
"""

from __future__ import annotations

SHORT = ("Main demo data is fictional; data/benchmark/ and data/repository/real/ are real public "
         "documents (see data/DISCLAIMER.md)")

FICTIONAL = ("**Fictional demo data.** The circulars, figures and scheme names behind this report are "
             "fictional, created for the capstone demo (\"Kalpanik Pradesh\") to exercise the system. They "
             "describe no real scheme.")
REAL = ("**Real public sources.** The facts behind this report come from public Indian government documents "
        "(see each citation). An AI research agent collected and checked them, some from Internet Archive "
        "copies of official URLs, and the Hindi questions are this project's own translations. Check the "
        "cited source before relying on a figure.")
ALWAYS = ("This report supports a human interviewer's judgement. It is not a hiring decision, and not legal "
          "or eligibility advice.")


def provenance(schemes: set[str], glossary_schemes: dict) -> set[str]:
    """{'fictional', 'real'}: the kinds of data a set of schemes comes from (unknown → fictional)."""
    return {glossary_schemes.get(s, {}).get("provenance", "fictional") for s in schemes if s}


def report_banner(kinds: set[str]) -> str:
    parts = ([FICTIONAL] if "fictional" in kinds else []) + ([REAL] if "real" in kinds else [])
    return "> ⚠️ " + " ".join(parts or [FICTIONAL]) + " " + ALWAYS
