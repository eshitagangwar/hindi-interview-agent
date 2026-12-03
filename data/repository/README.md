# Document repository (fictional)

Drop documents here as `.txt`, `.md`, `.pdf` or Word `.docx` files and run `python -m hia.cli ingest`.
PDF and Word files are converted to text (front matter may be typed at the top of the document;
without it, the Librarian needs an LLM key). Scanned PDFs and old `.doc` files are reported, not read.
Like everything in `data/`, these files are **made up** (see `../DISCLAIMER.md`).

Front matter (optional; without it the Librarian needs an LLM key to read metadata):

```
---
type: circular            # circular | press_note | posting
circular_id: KP-GAY-2026-01
scheme: gramin_awas       # must be a scheme in data/glossary.json
jurisdiction: Kalpanik Pradesh
effective_date: 2026-04-01
supersedes: KP-GAY-2024-07
title_en: ...
---
```

Circular body: one passage per line, optionally `Hindi text | English text`;
a line `[page 2]` starts a new page.
Posting body: `- ...` lines under `Duties:` (English), and `- Hindi | English`
lines under `Behavioural:`.

| File | What it shows |
|---|---|
| `housing_assistance_amendment_2026.txt` | A new circular: after `research`, ₹1,50,000 supersedes the 2024 assistance figure |
| `senior_housing_field_officer.txt` | A new job posting you can `prepare` and be interviewed on |
| `pension_note_untagged.txt` | No front matter: rejected offline (needs an LLM to read its metadata) |
| `cricket_news.txt` | Irrelevant: skipped |

**Exception: `real/`** holds REAL public documents for the Gram Rozgar Sevak demo: verbatim
passages of the MGNREGA Operational Guidelines 2013 and a real 2023 Ranchi recruitment
notice. Ingest it with `python -m hia.cli ingest --repo data/repository/real`. The other
files here are not affected, because ingest does not read sub-folders.
