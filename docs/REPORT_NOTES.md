# Notes for the final capstone report (Activity 7.1)

These notes collect the facts behind the report sections that an independent review rated
PARTIAL: scope, design evolution and evaluation. Every number below was reproduced by
running the commands named. Adapt the wording; do not copy the numbers without re-running.

## Who the system is for (state this explicitly)

Assignment 1 named the **candidate** as the primary user (Hindi mock interviews with
feedback) and the **interviewer / hiring manager** as secondary. The build serves both from
one session:
- the candidate practises in Hindi, gets follow-ups that hint at what is missing, and is
  asked to confirm a doubted answer;
- the interviewer gets the English report with citations.

The report doubles as the candidate's feedback, but there is no separate candidate-facing
feedback view. Say so, or add one as a next step.

## Scope: planned vs achieved

| Item | Planned (checkpoint) | Achieved |
|---|---|---|
| Policy documents | 50–100 Hindi documents (A1) | 6 fictional circulars (demo); 10 real public sources in the benchmark, of which 8 were read successfully and only 2 are Hindi; 1 real MGNREGA guideline extract (5 verbatim passages) in the interview pipeline |
| Job postings | 50–100 local postings (A1) | 2 fictional; 6 real notices collected (scanned Hindi PDFs, read by an AI agent); 1 real interviewable job (Gram Rozgar Sevak, Ranchi 2023) |
| Questions per role | 10–15 (A1) | 5–6 per posting, including 1 behavioural and, for the income topic, 1 scenario probe |
| Language | Hindi documents and interview | Interview in Hindi; real sources mostly English; the Hindi questions for the real job are this project's translations |
| Interview length | 20 minutes (A1) | 20-minute budget enforced (`interview_time_budget_s`) |

## Design evolution: planned → built → why

| Module / checkpoint | Planned | Built | Why / note |
|---|---|---|---|
| M1 (A1) | One agent: research → interview → report | Three nested loops, then four LangGraph workflows (ingest, research, prepare, interview) | Each loop has its own goal, action space and caps (Checkpoint 2) |
| M2 (Checkpoint 2) | Long-term vs short-term memory; caps; supersession recorded, never discarded | Versioned fact bank with superseded values kept; per-interview `last_judged` state; caps in `hia/config.py` | Built as planned; dispute / correction memory, "the only mechanism by which the agent improves", is **not built** (designed in ROADMAP step 1) |
| M3 (A2/A3; the two files have identical text, so confirm which one was submitted) | Retrieval with `intfloat/multilingual-e5-base`; prototype with bilingual concept vectors and a **cosine cutoff of 0.45** | Keyword retrieval plus query rewriting with Hindi glossary terms; jurisdiction and version filters | Simpler and exact at tens of facts (Hindi queries hit@1 8/8, English 0/8). This is a **step back** from the A2 prototype: e5 + a vector DB are TODO once the bank is large |
| M4 (A4) | ToT beam search: width 2, depth 3, branching 3, **15 nodes**, **20 s per topic**, persisted branch records; CrewAI writer / reviewer; LangChain; an **MCP server** for read-only evidence; a beam vs single-draft baseline | One level of best-of-N template drafts, scored by the Critic on a 4-part rubric (pass ≥ 6/8, no zero), beam width 2, one redraft from the reasons. LangGraph plus an in-process message bus instead of CrewAI / LangChain / MCP | One orchestration framework that is also used in the course lab; deterministic and testable offline. Full ToT, MCP and the single-draft baseline are **not built** |
| M5 (A5) | 4 roles (Research, Curator, Verifier/Critic, Interviewer) in 2 workflows; hybrid sequential + iterative-validation coordination; structured messages with task ids | 8 agents in 4 workflows: Librarian (ingest), Planner (adaptive order) and Reader (LLM answer understanding) were added; messages carry `msg_id`, `task_id`, `reply_to`, `attempt` | Librarian: turn real documents and postings into data. Planner: adapt the interview to the answers. Reader: understand free-form answers while rules keep the final grade |
| M6 (Untitled document) | Release gates: 120 independently reviewed cases (≥ 20 needing intervention), groundedness 100%, accuracy ≥ 95%, intervention recall ≥ 95%, language consistency ≥ 95%, zero unsafe tool actions, p50/p95 latency; reviewer identity in approval records; operator alert on an unauthorized tool attempt | Safety boundaries built: publish only after verification, read-only roles, confirm before recording a conflict, no grading of low-confidence transcripts, review queue. The gates are **not measured** (see below) | Time; no independent reviewer; no LLM key |

## Success criteria (Module 6 gates) vs current results

| Gate (M6) | Current result | Status |
|---|---|---|
| 120 independently reviewed cases | 34 fictional development cases + 119 real-policy sample answers, labelled by the author with an AI assistant or by the AI research agent | ⬜ not met |
| Groundedness 100% (every judgement cites a verified fact) | Every factual grade cites a published, version-pinned fact; an uncovered duty gets no question | ✅ by construction (not independently audited) |
| Accuracy ≥ 95% | Fictional dev set: 32/34 final (94%), 31/33 first turn. Real benchmark: 53/61 single-figure answers (87%), **53/119 of all answers (45%)** | ⬜ below the gate on real data |
| Intervention recall ≥ 95% (conflicts reach a human) | Same-date conflicts and press notes go to the review queue (`review`); not measured as recall | ⬜ not measured |
| Language consistency ≥ 95% | Not measured | ⬜ |
| Zero unsafe tool actions | Fact-bank writes are role-checked (`demo --tamper` is denied); web fetch is limited to `.gov.in` / `.nic.in` over https; no adversarial / prompt-injection test | 🟡 partly |
| p50 / p95 latency | Not measured (offline runs take well under a second per step; LLM mode never ran against a real API) | ⬜ |
| Reviewer identity, operator alerts | Not built: a denied write raises an error and posts one `denied` message on the bus; `review` only lists items | ⬜ |

## Evaluation: how to describe it honestly

- **Fictional development set** (`python -m hia.cli eval`):
  - **Results:** 32/34 final outcomes vs 18/34 for the one-way ablation; first turn 31/33 vs 24/33; fact bank 8/8 vs 6/8 (file order) and 7/8 (reverse); 342 vs 170 bus messages.
  - **Limits:** the labels were written during development with an AI assistant, and the rubric-pass row is partly self-referential.
- **Real-policy benchmark** (`python -m hia.cli benchmark`):
  - **Results:** 53/61 single-figure answers with superseded history (87%) vs 47/61 without; outdated answers recognised 6/6 vs 0/6; **53/119 of all labelled answers (45%)**, because 18 of 35 items need the LLM Reader.
  - **Limits:** it tests the Verifier only; the labels and translations were written by the AI research agent; some errors were fixed against these cases.
- **Everything is offline.** The LLM layer is tested with fake clients only. There is no single-prompt baseline and no LLM-mode result yet.
- **A concrete failure to quote:** "शायद एक महीने में" ("maybe within a month", for a 15-day rule) is first graded as *no figure given*, because months are not converted to days. The Interviewer then follows up rather than recording it as wrong.

## Known limitations to list

- Without an LLM, the English report leaves the candidate's Hindi answers untranslated.
- Human review can only list queue items, not resolve them; there is no reviewer identity.
- Permissions are an enforced convention, not process isolation.
- Real data is small, mostly English, partly read from Internet Archive copies, and its Hindi text is translated.
- Not built: dispute memory, full ToT, MCP, e5 / vector DB, web search, OCR, speech-to-text, the single-prompt baseline and the M6 gates.
