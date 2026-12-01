# Data disclaimer: what is fictional and what is real

This project uses two kinds of data. Every report says which kind it used.

**1. Fictional demo data (most of `data/`).** The main demo corpus was created for this
capstone so that every behaviour of the system can be shown and tested on demand. The
circulars, figures, dates, scheme names, state, job postings and candidate answers are all
**fictional**. "Kalpanik Pradesh" (काल्पनिक प्रदेश) literally means "imaginary state".
Collecting and checking real Hindi circulars at the scale planned in Assignment 1
(50–100 documents) was outside the time available, so the fictional set exercises the
design and a smaller real set tests it.

**2. Real public documents (`benchmark/`, `repository/real/`).** These come from public
Indian government sources (PMAY-G, NSAP, MGNREGA guidelines and circulars, PIB releases,
district recruitment notices). Before relying on them, note:
- **Collection.** An AI research agent collected them on 2026-11-29 and confirmed each fact
  against the fetched page. Many pages were read from Internet Archive copies of the
  official URLs.
- **Hindi text.** The Hindi questions and the sample answers are the agent's translations,
  not official Hindi text.
- **Labels.** The benchmark labels were also written by that agent, not by an independent
  reviewer.
- **Scanned documents.** Scanned documents were transcribed by eye.

See `benchmark/README.md`. Nothing in this repository is legal or eligibility advice.

## The fictional demo set

The fictional data was written to exercise the behaviours the design needs:

| File | What it is built to test |
|---|---|
| `circulars/01_housing_2024.json` | Baseline facts: income limit, assistance amount, application window, documents |
| `circulars/02_pension_2024.json` | A second scheme, so retrieval must filter by scheme |
| `circulars/03_housing_amendment_2025.json` | A newer circular that **supersedes** the 2024 income limit |
| `circulars/04_press_note_2025.json` | A **hedged** figure ("लगभग डेढ़ लाख … बढ़ाई जा सकती है") that the verifier must reject |
| `circulars/05_pension_procedure_2024.json` | A passage with **two** day figures (a 15-day report, a 45-day application window): the verifier rejects the first reading, and the researcher's clause-isolation retry is approved |
| `circulars/06_press_note_pension_2025.json` | A **firm** figure in a press note (₹1,500 a month) that disagrees with the circular's ₹1,000: the verifier approves the reading, but a press note never becomes the answer, so it is **escalated to the human review queue** (`python -m hia.cli review`) |
| `question_templates.json` | Offline question drafts. `assistance_amount` offers only drafts the critic rejects (a generic one and a *leading* one that states the figure), so the demo shows the critic → revise → redraft loop |
| `postings/*.json` | Duties to rank, including one duty with **no** supporting document |
| `candidates/*.json` | Scripted answers: outdated figure, missing → hedged → corrected after a confirmation request, partial list, low-confidence transcript (repeat), behavioural |
| `eval/answers.jsonl`, `eval/gold_facts.json` | Hand-labelled answers (the first line of `answers.jsonl` is a disclaimer record) and reference facts for `python -m hia.cli eval`, which compares the full system with a one-way ablation (see `eval/README.md`) |

The English text next to each Hindi passage (`text_en`) stands in for an
official translation so the report is readable without an LLM.

**Next step:** replace these files with real circulars from approved official
sources. The shapes stay the same, so no code changes are needed.

`repository/` holds fictional raw documents for the `ingest` workflow (a circular
amendment, a job posting, an untagged note and an irrelevant news item); see
`repository/README.md`.
