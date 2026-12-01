# Benchmark on real policy documents (v1)

> Built from **real, public Indian government documents** (PMAY-G, NSAP, MGNREGA): see `data/benchmark/README.md`. An AI research agent collected the facts and confirmed each one against the fetched page; many pages were read from Internet Archive snapshots. The Hindi questions and sample answers are translations, not official text. Benchmarking only; not legal advice.

LLM: `offline` · 35 items, 52 facts, 10 sources (8 read successfully).

## Headline

| Measure | Result |
|---|---|
| Rule-gradable sample answers graded correctly (Verifier + superseded history) | **53/61 (87%)** |
| Same answers, no superseded history (ablation) | 47/61 (77%) |
| Items the rules cannot grade yet (need the LLM Reader) | 18 of 35 (58 sample answers) |
| All labelled answers graded correctly (gradable or not) | 53/119 (45%) |

Scope: this benchmark tests **only the Verifier** (the real facts are handed to it directly; research and prepare do not run on this data). The labels were written by the same AI research agent that collected the facts, not by an independent reviewer, and some grader errors were fixed against these cases, so treat it as a **development set**. All results are offline rules.

## By label

| Label | Correct (full) | Correct (no history) |
|---|---|---|
| correct | 16/17 | 16/17 |
| correct_number_words | 13/15 | 13/15 |
| outdated | 6/6 | 0/6 |
| wrong | 9/12 | 9/12 |
| hedged | 7/8 | 7/8 |
| missing | 2/2 | 2/2 |
| partial | 0/1 | 0/1 |

## Confusion (full system)

| label ↓ / got → | matched | outdated | wrong | ambiguous | missing | partial |
|---|---|---|---|---|---|---|
| matched | **29** | · | · | 2 | 1 | · |
| outdated | · | **6** | · | · | · | · |
| wrong | 1 | · | **9** | · | 2 | · |
| ambiguous | · | · | · | **7** | 1 | · |
| missing | · | · | · | · | **2** | · |
| partial | 1 | · | · | · | · | · |

## Errors (8) — each one is a concrete improvement target

- `B04` PMAY-G · minimum_house_size — label **correct_number_words**, got **missing** (reference 25): “पच्चीस वर्ग मीटर।”
- `B07` PMAY-G · instalments_minimum — label **wrong**, got **missing** (reference 3): “दो किस्तों में।”
- `B07` PMAY-G · instalments_minimum — label **hedged**, got **missing** (reference 3): “शायद तीन, पक्का नहीं पता।”
- `B09` PMAY-G · completion_time_limit — label **correct_number_words**, got **ambiguous** (reference 12): “बारह महीने यानी एक साल।”
- `B26` NSAP-NFBS · assistance_amount — label **correct**, got **ambiguous** (reference 20,000): “₹20,000 एकमुश्त, मृतक की उम्र 18-60 के बीच।”
- `B28` MGNREGA · guaranteed_days — label **wrong**, got **matched** (reference 100): “हर व्यक्ति को 100 दिन।”
- `B32` MGNREGA · job_card_issue_days — label **partial**, got **matched** (reference 15): “15 दिन में।”
- `B32` MGNREGA · job_card_issue_days — label **wrong**, got **missing** (reference 15): “₹50 फ़ीस लगती है, एक महीने में।”

## Not rule-gradable yet

- `B03` assistance_amount_condition (3 answers): asks about 'assistance_amount_condition', not the figure 'assistance_amount'
- `B05` mgnregs_convergence_persondays (3 answers): no single current figure (a list, condition or free-text rule)
- `B10` required_documents (4 answers): no single current figure (a list, condition or free-text rule)
- `B11` exclusion_criteria (4 answers): no single current figure (a list, condition or free-text rule)
- `B12` exclusion_criteria (3 answers): no single current figure (a list, condition or free-text rule)
- `B13` automatic_inclusion_criteria (3 answers): no single current figure (a list, condition or free-text rule)
- `B14` cost_sharing (3 answers): no single current figure (a list, condition or free-text rule)
- `B15` target_houses (3 answers): no single current figure (a list, condition or free-text rule)
- `B17` eligibility (3 answers): no single current figure (a list, condition or free-text rule)
- `B21` eligibility_bpl (3 answers): no single current figure (a list, condition or free-text rule)
- `B22` required_documents (3 answers): no single current figure (a list, condition or free-text rule)
- `B23` sanction_timeline (3 answers): no single current figure (a list, condition or free-text rule)
- `B24` pension_amount (3 answers): no single current figure (a list, condition or free-text rule)
- `B25` pension_amount (3 answers): no single current figure (a list, condition or free-text rule)
- `B27` eligibility_overlap (3 answers): no single current figure (a list, condition or free-text rule)
- `B30` unemployment_allowance (4 answers): no single current figure (a list, condition or free-text rule)
- `B31` wage_payment_days (3 answers): no single current figure (a list, condition or free-text rule)
- `B35` required_documents (4 answers): no single current figure (a list, condition or free-text rule)

## Caveats from the research agent

- Access: pmayg.nic.in and rural.nic.in did not resolve from the research host. nrega.dord.gov.in and pmayg.dord.gov.in returned HTTP 401, and nsap.nic.in timed out. Most documents were therefore downloaded from Internet Archive (Wayback Machine) snapshots of the official URLs; each source's 'note' gives the snapshot used. The 'url' field holds the original official URL. Only pib.gov.in was fetched live.
- S7 (Hindi OM, 2011) and S8 (OM, 2012) are scanned images. Their quotes were transcribed visually from the page images, so check them character by character before treating them as exact strings.
- PMAY-G Hindi framework (S2) is a scanned PDF that could not be extracted or rendered here. No Hindi PMAY-G guideline text is used; the Hindi PMAY-G source is the PIB Hindi release (S4).
- PMAY-G exclusion criteria (F15) are from the 2022 framework. The Aug 2024 Cabinet release (S3/F21) says the Awaas+ update will use 'modified exclusion criteria' but does not list them. The revised list (reported elsewhere to change items such as the income threshold and the refrigerator/landline/two-wheeler criteria) was NOT verified from an official document, so F15 is marked 'unclear' and no revised values are included.
- There is a scope mismatch for the Rs 1.30 lakh rate. FFI 2022 (F01/F02) applies it to Hill States, NE States, difficult areas and IAP districts. The 2024 PIB release (F03/F04) mentions only NER and Hill States (HP, Uttarakhand, J&K, Ladakh). Whether difficult areas/IAP districts still get Rs 1.30 lakh in 2024-29 was not confirmed.
- MGNREGA facts come from Operational Guidelines 2013 (S9). Later changes were NOT verified: delay compensation at 0.05% of unpaid wages per day (Schedule II amendment), extra 50 days in drought/calamity-notified areas, 150 days for ST households with forest-rights titles, and any newer Master Circular. M07 (delay compensation under the Payment of Wages Act) is therefore marked 'unclear'. The MGNREGA Act compilation (S10) could not be parsed, so no fact cites the Act text directly.
- NSAP amounts (N02/N03/N09/N11/N12) are from the Oct 2014 guidelines, the latest NSAP guideline document found. No later revision of the central amounts was found, but none was ruled out by a newer official source. The NSAP FAQ page (S6) is undated and shows older figures (widow pension Rs 200 for ages 40-59, disability pension for ages 18-59, NFBS Rs 10,000 for deaths at ages 18-65). These are recorded as superseded because the 2012 OM and 2014 guidelines revise them.
- N17 (total pension Rs 200-1000 depending on the State) is a statement on the FAQ page, not a current State-wise figure. Actual State top-ups vary and were not verified.
- The optional State scheme with a Hindi circular was not covered. The Hindi circular in the set is the central Ministry of Rural Development OM of 30 June 2011 on IGNOAPS (S7).
- No official Hindi version of the MGNREGA Operational Guidelines or the NSAP 2014 guidelines was fetched. All question_hi strings and the Hindi parts of the sample answers are the author's own translations (translated=true).
- Sample answer labels: correct, outdated (uses a real superseded figure from the facts), wrong, partial, missing, hedged, correct_number_words (the correct value written in Hindi number words). 'hedged' answers may contain a correct or approximate value with uncertainty markers; score them separately.
- Location fields give the section/para plus the PDF page index and the printed page number. PMAY-G FFI printed page = PDF page - 16; MGNREGA OG printed page = PDF page - 8; NSAP 2014 printed page = PDF page - 6.
