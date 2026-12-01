# Real-policy benchmark (v1)

Unlike the rest of `data/`, this folder is built from **real, public Indian government
documents**:
- the PMAY-G Framework for Implementation (2022);
- the PIB releases on PMAY-G for 2024-29 (English and Hindi);
- the NSAP guidelines (October 2014), FAQ and office memoranda;
- the MGNREGA Operational Guidelines (2013).

`real_policy_v1.json` holds:
- `sources`: 10 documents, each with its official URL and a `fetched_ok` flag;
- `facts`: 52 facts, each with the exact quote, page or section, date, and status
  (current, superseded or unclear);
- `benchmark`: 35 interview items with 119 labelled sample answers;
- `caveats`.

How it was made, and what to check before you rely on it:
- **Collection.** An AI research agent collected the data on 2026-11-29 and confirmed
  every fact against the fetched page. Most official sites did not respond from the
  research host, so many documents were read from Internet Archive snapshots of the
  official URLs.
- **Hindi text.** The `question_hi` strings and the Hindi parts of the sample answers
  are translations made by that agent (`translated: true`). They are not official
  Hindi text.
- **Scanned circulars.** Two Hindi circulars are scanned images whose quotes were
  transcribed by eye. Check them character by character.
- **Currency.** The figures are as stated in the cited documents. Later revisions
  that the agent could not verify are listed under `caveats`, for example MGNREGA
  amendments after 2013.

This data is for benchmarking only. It is **not legal or eligibility advice**.

Run it: `python -m hia.cli benchmark` → `samples/benchmark_real.md`.

## Real job postings (`real_job_postings_v1.json`)

Six real recruitment notices, all scanned Hindi PDFs that the research agent read visually:
- **P1, P2** Gram Rozgar Sevak, MGNREGA (Ranchi, Jharkhand, 2021 and 2023);
- **P3** Anganwadi Lady Supervisor, ICDS (Muzaffarpur, Bihar, 2025);
- **P4, P5** Panchayat Sahayak (Uttar Pradesh): the 2024 advertisement and the 2021
  Government Order that sets out the duties;
- **P6** Assistant District Coordinator, RGSA (Bilaspur, Chhattisgarh, 2025).

Most notices list eligibility but not duties; only P5 states the duties. No notice was
found for Awas Mitra (PMAY-G), BC Sakhi or a pension field officer. Each entry keeps its
PDF URL and the listing page that links to it.
