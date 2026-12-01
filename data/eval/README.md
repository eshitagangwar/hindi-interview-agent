# Evaluation set (fictional)

Everything here is **made up**, like the rest of `data/` (see `../DISCLAIMER.md`).
The answers and their labels were written during development by the project author with an
AI coding assistant, not by an independent reviewer. Errors were fixed against these same
cases, so this is a **development set**, not a held-out test. They are not real candidates,
and the numbers they produce are not real-world accuracy.

- `answers.jsonl` holds one labelled case per line (the first line is a `_disclaimer`
  record, skipped by the loader):
  - `scheme` and `topic`: which fact the question asks about. The question text comes
    from `../question_templates.json`, using `template` (default `specific`; `scenario`
    adds the ₹2,40,000 eligibility case). `assistance_amount` has no `specific` template
    (it offers only drafts the Critic rejects), so it is asked with the Curator's direct
    question ("… सहायता राशि कितनी है?").
  - `turns`: the candidate's replies, in order. The first reply answers the question;
    the later ones answer whatever the Interviewer asks next (a follow-up, a confirmation
    or a repeat). A turn can be `{"text": ..., "confidence": 0.4}`, which simulates a
    poor speech-to-text result. When the turns run out, the candidate says
    "इससे ज़्यादा मुझे नहीं पता।" ("I don't know any more than that.").
  - `grade`: the verdict the Verifier should give the **first** turn on its own.
    It is left out for low-confidence turns, which are never graded.
  - `final`: the verdict a careful examiner would record **after the whole exchange**.
  - `category`: correct, outdated, wrong, missing, partial, hedged, ambiguous (several
    figures, a range or a retraction), compound_amount, hindi_number_words,
    list_variant (hyphens or English names) or low_confidence.
- `gold_facts.json` lists what the fact bank should contain after reading `../circulars/`.

Run `python -m hia.cli eval` to write `samples/eval_results.md`.
