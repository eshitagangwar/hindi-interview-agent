# Module 7: Capstone Project — Final Capstone Report

## Project title

**Hindi Interview Agents: a multi-agent system that researches welfare-policy circulars, interviews candidates in Hindi, and checks every answer against a cited source**

## Problem and user

Many regional jobs in India are field roles that deliver government welfare schemes: Gram Rozgar Sevak (MGNREGA), housing assistants (PMAY-G), pension officers (NSAP), Panchayat Sahayak. Doing them well takes two things:
- knowing the current local rules: income limits, assistance amounts, deadlines, required documents;
- explaining those rules in the local language.

Hiring for these roles breaks down in three places:
1. **The knowledge is locked in regional-language documents.** Guidelines and circulars are published mostly in Hindi, spread across many PDFs and portals, and revised over time.
2. **Interviewers do not know what to ask.** Without reading that material they fall back on generic questions ("tell me about this scheme") and have no reference answer to compare against.
3. **Interviewers often do not speak the language.** A hiring manager in another state cannot tell whether a candidate knows the rules or can explain them in Hindi.

A plain prompt to a language model makes this worse. It answers with a confident figure assembled from similar schemes. If that figure matches an older, superseded circular, it can mark a candidate who states the *current* rule as wrong. I call this "inverted grading" (Checkpoint 2).

**Users.** The system serves two users from one session:
- **The candidate** (the primary user in my original plan) practises a realistic interview in Hindi. Follow-ups hint at what is missing without giving the answer away.
- **The interviewer or hiring manager** gets a specific, cited question set and an English report that ties every judgement to the candidate's own words and to a source passage.

The report doubles as the candidate's feedback; a separate candidate-facing view is a next step.

## System goal and scope

**Goal.** Given a job posting and a collection of policy documents, the system:
1. extracts and verifies checkable facts, each with its source, page and effective date;
2. builds a cited Hindi question set covering the duties of the role;
3. runs the interview with follow-ups and confirmations;
4. produces an English report in which every factual judgement is tied to a quote from the candidate and a passage from a source.

**What success looks like.**
- A judgement is made only against a verified fact pinned to its version.
- An answer that matches a superseded rule is reported as *outdated*, not *wrong*.
- Uncertain cases are routed to confirmation, a repeat request or human review instead of being guessed.
- A duty with no supporting source is reported as *uncovered*, and no question is invented for it.
- My Module 6 plan set release gates (120 independently reviewed cases, ≥ 95% accuracy, 100% groundedness). These are only partly measured so far; see *Evaluation*.

**Boundaries.**
- The system assesses factual knowledge only, never accent, manner or personality.
- Behavioural answers are recorded but not scored.
- It makes no hiring decision.
- Interviews are capped at 20 minutes, 2 follow-ups per question, 1 confirmation and 1 repeat request. Research and preparation have retry caps (2 research attempts per passage, 3 retrieval queries per topic, 1 redraft).

**Scope achieved vs planned.**
- **Planned** (Assignment 1): 50–100 Hindi documents and postings.
- **Main demo:** a fictional corpus ("Kalpanik Pradesh": 6 circulars, 2 postings, 4 repository documents) built to exercise every branch.
- **Real-policy benchmark:** 10 public sources, 52 cited facts, 35 items with 119 labelled answers.
- **Real job:** a real 2023 Gram Rozgar Sevak notice, interviewed on against verbatim MGNREGA guideline passages.

## Final system architecture

The system has **8 agents in 4 LangGraph workflows**. They share a versioned fact bank and coordinate through a structured message bus.

| Workflow | Agents and loop |
|---|---|
| **0 · Ingest** | **Librarian** classifies each document (circular, press note, job posting, irrelevant) and extracts its metadata. Rule checks reject anything the text does not support: the ID must appear in the text, the date must be real, the scheme must be known, a posting must have duties. Circulars go to research; postings become interviewable jobs. |
| **1 · Research** | **Researcher** proposes a fact from a passage. **Verifier** re-checks it with deterministic tools (right topic, right unit, one firm figure, no hedge such as "लगभग", "about"). A retryable rejection returns a hint, and the Researcher gets one re-read. Only the research controller may publish to the fact bank. A newer circular supersedes an older one by effective date, and the old value is kept. Same-date conflicts and press notes go to a human review queue. |
| **2 · Prepare** | **Curator** ranks the posting's duties, retrieves facts (rewriting the query with Hindi glossary terms when the English wording misses) and drafts question branches. **Critic** scores each draft on a 4-part rubric (pass ≥ 6/8, no zero), prunes generic or answer-revealing drafts, keeps a beam of 2, and can send the drafts back for one revision. The best draft is committed and pinned to its fact version. When both pass, a recall question and a scenario question are kept as a main question and its probe. |
| **3 · Interview** | **Planner** picks the next approved question from the answers so far:<br>• a strong answer unlocks the scenario probe;<br>• a weak one skips it;<br>• an outdated answer moves related topics forward;<br>• two strong answers in a row swap a recall question for its scenario.<br>**Interviewer** asks in Hindi, follows up without revealing the answer, asks for confirmation or a repeat. **Verifier** grades each answer against the pinned fact and its older versions: matched, partial, outdated, wrong, ambiguous or missing. **Reader** (LLM mode only) turns a free-form answer into a quoted claim, which the rules check. The English report ends the session. |

**Reasoning loops.** Each workflow is a propose → check → retry or route loop with explicit caps, implemented as LangGraph conditional edges.

**Memory.**
- *Long-term:* the fact bank, keyed by scheme, jurisdiction and topic. It holds current and superseded versions, quotes, pages, effective dates and the review queue.
- *Pinned question sets:* each question remembers the fact version it was written against. If research changes that fact, the question is marked *stale* and not graded.
- *Short-term:* per-interview state, never written to the fact bank. It holds the last reliable grade, the items credited so far and the follow-ups used, which lets "हाँ" ("yes") after a confirmation request keep the earlier verdict.

**Tools.**
- An Indian number and date parser: ₹2,00,000; 2.5 लाख; दो लाख पचास हज़ार; Devanagari digits; English number words; "a fortnight". It also detects hedges, retractions ("X नहीं", "not X"), ranges and paragraph numbers.
- Date-based supersession.
- Keyword retrieval with glossary query rewriting.
- A web fetcher limited to `.gov.in` / `.nic.in` over https.

**Multi-agent coordination.** The coordination combines sequential handoffs with iterative validation loops. Every handoff is a structured message (`msg_id`, `task_id`, `reply_to`, `attempt`, sender and receiver roles). Key handoffs are read back from the bus rather than passed in memory. Each run ends with a coordination summary: who talked to whom, how many times each loop ran against its cap, rejections and escalations.

**Guardrails, logging and human intervention.**
- Permissions are checked in code: only the research controller can write the fact bank, and a blocked write posts a `denied` message.
- Every message is written to a JSONL trace.
- Conflicting sources go to a human review queue.
- The report is decision support for a human interviewer.

**Tree-of-Thought** is implemented as one level of best-of-N drafts pruned by the Critic's rubric and beam (see *Design evolution*).

## Design evolution across the program

| Module | What I planned | What I built | Why it changed or helped |
|---|---|---|---|
| **M1** (Assignment 1) | One research → interview → report pipeline | Separate loops for grounding, curation and interviewing | Each part has a different goal, actions and observations, so each needed its own loop and caps |
| **M2** (Checkpoint 2) | Three nested loops; long-term vs short-term memory; caps; supersession recorded, never discarded | Versioned fact bank with superseded values kept; per-interview memory; caps in configuration | Recognising *outdated* answers became the clearest benefit (see *Evaluation*). Dispute and correction memory, "the only mechanism by which the agent improves", is designed but **not built** |
| **M3** (Assignment 2) | multilingual-e5 embeddings; a prototype with bilingual concept vectors and a cosine cutoff of 0.45 | Keyword retrieval with Hindi glossary query rewriting, plus scheme, jurisdiction and version filters | At tens of facts keyword search is exact and testable offline (Hindi queries hit@1 8/8, English 0/8, which shows the cross-lingual gap). This is a step back from the prototype; e5 plus a vector database is the planned next step once the bank is large |
| **M4** (Assignment 4) | ToT beam search (width 2, depth 3, branching 3, 15 nodes, 20 s per topic); CrewAI writer and reviewer; LangChain; an MCP server for read-only evidence; a beam vs single-draft baseline | One level of template drafts, a 4-part Critic rubric, beam width 2, one redraft from the Critic's reasons; LangGraph plus an in-process message bus | One orchestration framework, also used in the course lab, kept the system deterministic and fully testable without an API key. The Critic still prunes 5 of 11 drafts and drives a real revision. Full ToT, MCP and the single-draft baseline remain next steps |
| **M5** (Assignment 5) | 4 roles in 2 workflows, hybrid coordination, structured messages | 8 agents in 4 workflows | **Librarian**: turn real documents and job notices into data. **Planner**: adapt the interview to the answers. **Reader**: understand free-form answers while the rules keep the final grade. Messages gained task ids and reply links so request → reply is visible |
| **M6** (safety and evaluation) | Verification before publishing, read-only roles, confirm before recording a conflict, no grading of low-confidence transcripts; release gates (120 independently reviewed cases, ≥ 95% accuracy, 100% groundedness, latency) | All of those safety boundaries are built; an evaluation harness with a one-way ablation and a real-policy benchmark | The gates themselves are not yet measured. I had no independent reviewer and no LLM key |

## Implementation overview

- **Language and frameworks.**
  - **Python 3.11+.** This review reran all 374 tests on Python 3.11.9. The repository documents a prior 3.14 pass, which was not rerun here.
  - **LangGraph 1.2** `StateGraph`s implement the four workflows; step limits come from the configured caps.
  - **Streamlit 1.67** provides the UI, with Altair charts:
    - a chat interview with a live "agents talking" feed;
    - pipeline buttons;
    - memory views;
    - evaluation charts;
    - workflow diagrams.

    It is bound to 127.0.0.1.
- **Deterministic tools** in `hia/tools/` cover what language models do badly: Indian number and date parsing, date-based supersession, retrieval, allowlisted web fetch (HTML and PDF via `pypdf`), and permission checks.
- **LLM layer** (`hia/llm/`), pluggable:
  - **Providers:** offline (the default), **Claude** via the Anthropic SDK (default model `claude-opus-5-5`), and any OpenAI-compatible server (OpenAI, Groq, OpenRouter, Ollama, vLLM).
  - **Safety:** every reply is validated against a JSON schema. Any error falls back to the rules for that step, and the provider switches itself off after repeated failures.
  - **Where it is used:** the Librarian, Researcher, Curator, Critic, Planner, Reader and the English translation in the report.
  - **Testing:** it has been tested only against fake clients, since I had no API key.
- **Interfaces:**
  - a CLI (`python -m hia.cli` with `ingest`, `research`, `prepare`, `interview`, `demo`, `eval`, `benchmark`, `diagrams`, `review`);
  - the Streamlit app;
  - Mermaid diagrams generated from the LangGraph graphs.
- **Size:** about 6,800 lines of Python in `hia/` and `app/`, and 374 offline tests.

## Evaluation and results

I evaluated the system three ways. All results are **offline (rules only)**.

**1. Fictional development set** (`python -m hia.cli eval`; 34 labelled answers covering correct, outdated, wrong, missing, partial, hedged, compound amounts, Hindi number words and list variants). I compared the full system with a **one-way ablation**: the same agents and tools, but every handoff happens once. No research-time verification, no supersession, no follow-ups or confirmations.

| Measure | Full system | One-way |
|---|---|---|
| Final interview outcome matches the label | **28/34 (82%)** | 18/34 (53%) |
| First-answer grade matches the label | 31/33 (94%) | 24/33 (73%) |
| Fact bank matches gold facts (file order / reverse order) | 8/8 / 8/8 | 6/8 / 7/8 |
| Messages on the bus (coordination cost) | 298 | 170 |

The "do you confirm?" question after a doubted answer is now off by default, because it was repetitive and took time. With it on, the final outcome is 32/34 (94%) but the 34 cases take 60 candidate turns instead of 49; the 4 extra cases are candidates who corrected a slip when asked to confirm.

The Critic rejected 5 of 11 drafts. Its reasons were "too generic" (5) and "reveals the answer" (1); one draft can fail both checks.

**2. Real-policy benchmark** (`python -m hia.cli benchmark`): 10 public sources (PMAY-G 2022 framework, PIB 2024 releases, NSAP 2014 guidelines and circulars, MGNREGA 2013 guidelines), 52 cited facts, 35 items, 119 labelled answers.

| Measure | Result |
|---|---|
| Single-figure answers graded correctly, with superseded history | **53/61 (87%)** |
| Same answers without superseded history | 47/61 (77%) |
| Outdated answers recognised as outdated | **6/6** with history, 0/6 without |
| All 119 labelled answers, gradable or not | 53/119 (45%) |

18 of the 35 items (lists, conditions, free-text rules) cannot be graded by the rules and need the LLM Reader. The 8 remaining errors are concrete targets:
- unknown units ("पच्चीस वर्ग मीटर", 25 square metres);
- the same duration in two units ("बारह महीने यानी एक साल", 12 months, i.e. one year);
- instalment counts;
- semantic mistakes such as "100 days per *person*" instead of per household.

**3. End-to-end on a real job.** A real 2023 Ranchi Gram Rozgar Sevak notice and five verbatim passages from the MGNREGA Operational Guidelines 2013 went through ingest → research → prepare → interview:
- the Verifier published 4 facts (100 guaranteed days, work within 15 days, job card within a fortnight, at least 14 days of continuous work);
- the system produced 4 cited questions plus a behavioural one;
- it reported the unemployment-allowance duty as uncovered.

A scripted candidate's answers were graded matched, matched after a follow-up, matched, and wrong after confirmation. Running on real documents exposed parser gaps that I then fixed:
- English number words;
- "a fortnight";
- a paragraph number read as a figure;
- case-sensitive terms;
- a duplicate question.

**Reliability.**
- 374 offline tests cover every workflow route, every fact-bank event, the message protocol, the permission guard, the LLM fallbacks (with good, malformed and failing fake providers), the UI (headless) and the real MGNREGA pipeline.
- The demo, eval and benchmark outputs are reproducible: a fresh run matches the committed samples.

**Limits of this evaluation.**
- **Who wrote the labels.** The labels were written during development: the fictional set by me with an AI coding assistant, the real benchmark by the AI research agent that collected the facts. Some errors were fixed against these same cases, so both are **development sets**, not held-out tests.
- **What the benchmark covers.** It tests the Verifier only.
- **Missing comparisons.** There is no single-prompt baseline and no result from a real LLM.

## Safety and reliability considerations

- **Verify before publishing.** A fact enters the fact bank only if the Verifier finds its figure in the cited passage, with page and effective date. Hedged or ranged figures, conflicting figures and missing metadata are rejected. A dropped fact is logged with its reason.
- **Supersession and human review.** A newer circular supersedes an older one by effective date, and the older value is kept so outdated answers are recognised. Same-date conflicts and press notes never become the reference answer; they go to a human review queue (`review`).
- **Version pinning.** Each question remembers its fact version. If the fact changes, the question is marked stale instead of being graded against the wrong reference.
- **Interview safeguards.**
  - Doubted answers are confirmed once before they are recorded.
  - Low-confidence transcripts are never graded; the candidate is asked to repeat.
  - Follow-ups never name the missing fact.
  - Behavioural answers are not scored.
  - Strict caps bound every loop, and there is a 20-minute budget.
- **Least privilege.** Only the research controller may write the fact bank; other agents get read-only views. A blocked write is posted as a `denied` message (`demo --tamper`). This is an enforced, auditable convention, not process isolation.
- **LLM containment.** Every LLM reply is schema-validated, and any error falls back to the rules. The provider switches off after 3 consecutive failures. Every decision is tagged with who made it (`[by claude]`, `[by rules]`), and the report states how many LLM calls were answered or fell back. Figures, dates and supersession are always decided by the rules. The Reader's claims count only where every quote appears word for word in the answer.
- **Exposure and data.** The web fetcher reads only `.gov.in` / `.nic.in` over https and checks every redirect against that list. The UI listens on 127.0.0.1 only. API keys live in a git-ignored `.env`. Every report states whether its data is fictional or from real public sources.
- **Human oversight.** The report is decision support for a human interviewer, not a hiring decision.

**Gaps.** Human review can list queue items but cannot yet resolve them or record who resolved them. There is no operator alert on a denied write. Prompt injection in fetched documents is not yet tested.

## Limitations and next steps

**Limitations**
- **All results are offline rules.** The LLM features (the Reader, LLM drafting, translation of the candidate's answers) are tested only with fake clients. Without an LLM, the English report leaves the candidate's Hindi answers untranslated.
- **Small, self-labelled evaluation data.** The real data is mostly English. Some was read from Internet Archive copies of official URLs, and its Hindi questions are translations.
- **Retrieval** is keyword-based. It handles Hindi glossary terms but not semantic matches.
- **Parser gaps:** months are not converted to days, and units such as square metres are not recognised.
- **Not built:** dispute and correction memory, full Tree-of-Thought search, the MCP server, OCR for scanned Hindi PDFs (most real notices are scans), automatic web search, and speech-to-text (the low-confidence path is ready for it).

**Next steps (in priority order)**
1. Add an API key and re-run `eval` and `benchmark` in LLM mode. Add a single-prompt baseline.
2. Build an independently labelled set of about 120 cases (≥ 20 needing intervention) and measure the Module 6 gates.
3. Add multilingual-e5 embeddings and a vector database (Chroma or FAISS) once the fact and question bank grows, tuning the cutoff on the evaluation set.
4. Build the dispute and correction flow, including resolving review-queue items with reviewer identity.
5. Grow the real corpus: a search API for finding sources, OCR for scanned Hindi PDFs, and official Hindi guideline text.
6. Implement the full Tree-of-Thought search planned in Module 4, and speech-to-text with confidence scores.

## Public GitHub repository

**Repository:** [eshitagangwar/hindi-interview-agent](https://github.com/eshitagangwar/hindi-interview-agent)

The repository is structured for a technical reviewer:
- **`README.md`** opens with *Start here*:
  - setup (Python 3.11+, `pip install -r requirements.txt`);
  - a table of one-line commands (demo, web UI, interview, real job, own documents, web fetch, eval, benchmark);
  - how to turn on the LLM flow;
  - a status table of what works and what is missing.

  It then covers the problem, agents, workflows, message protocol, permissions, diagrams and guardrails.
- **Code:**
  - `hia/`: agents, LangGraph workflows, tools, LLM layer, message bus, report, eval, benchmark, CLI;
  - `app/`: the Streamlit UI;
  - `tests/`: 374 offline tests, run with `python -m pytest -q`.
- **Data** (`data/`):
  - the fictional demo corpus;
  - `data/benchmark/` and `data/repository/real/` (real public documents, with provenance and caveats in `data/benchmark/README.md` and `data/DISCLAIMER.md`).
- **Samples** (`samples/`):
  - a demo interview report and the full agent message trace (JSONL);
  - a report for the real Gram Rozgar Sevak job;
  - `eval_results.md` with the ablation;
  - `benchmark_real.md`.

  All can be regenerated offline.
- **Docs:**
  - `docs/diagrams/`: a one-page system overview (Markdown and PNG) and one generated diagram per workflow;
  - `docs/ROADMAP.md`: status and next steps;
  - `docs/REPORT_NOTES.md`: planned vs built, design evolution, Module 6 gates vs current results.
- **To review quickly:**
  1. Run `python -m hia.cli --trace demo` to watch the agents coordinate.
  2. Run `streamlit run app/streamlit_app.py` to try the UI.
  3. Run `python -m hia.cli eval` and `python -m hia.cli benchmark` to reproduce the numbers above.


## Validation addendum - 30 November 2026

**Conclusion.** The checked project substantially implements the capstone prototype described above. It is not yet validated for real hiring use or ready for unrestricted release. The Module 6 release gates and several planned integrations remain open.

| Check | Evidence from this review | Result |
|---|---|---|
| Architecture | `hia/agents/` contains the eight named roles; `hia/graphs/` contains ingest, research, prepare and interview workflows. The message bus, fact bank, CLI and Streamlit app are present. | Implemented in code |
| Automated tests | A fresh temporary Python 3.11.9 runtime with `requirements.txt` ran `python -m pytest -q -p no:cacheprovider`. | 374 passed |
| Fictional evaluation | A fresh offline `hia.cli eval` run reproduced 32/34 final outcomes for the full system versus 18/34 for the one-way ablation; first-turn agreement was 31/33 versus 24/33. | Reproduced; development data only |
| Real-policy benchmark | A fresh offline `hia.cli benchmark` run reproduced 53/61 correct rule-gradable answers with superseded history versus 47/61 without; 53/119 across all labelled answers. The data file contains 10 sources, 52 facts, 35 items and 119 answers; the benchmark reports that 8 sources were read successfully. | Reproduced; Verifier-only benchmark |
| Public data and secrets | The tracked source has no `.env` or live credential file. The only key-like strings found were explicitly fake test values. Candidate fixtures are synthetic; real-policy material is identified as public in the data documentation. `.gitignore` excludes local keys, credentials, databases and fetched pages. | Reviewed for this publication |

**Still open.** The proposed release gates require about 120 independently labelled cases, at least 95% assessment accuracy and 100% groundedness. The current labels were written during development, the real-policy benchmark reaches 87% on rule-gradable answers and 45% across all labelled answers, and no live LLM run was verified. A single-prompt baseline, independent human review, broader Hindi source coverage, scanned-PDF OCR, speech-to-text, automatic source discovery, full Tree-of-Thought search, a read-only MCP server, and dispute/correction memory remain future work. Human review items can be listed but not resolved in the current interface. The report should be used as a capstone demonstration and human decision support, never as an automated hiring decision.
