# Roadmap

> ⚠️ All data in this project is **fictional** (see [`data/DISCLAIMER.md`](../data/DISCLAIMER.md)).
> Every status below was checked on that fictional data, offline.

## Status

| Piece | State |
|---|---|
| 4 agents (Researcher, Verifier/Critic, Curator, Interviewer) + scripted or live Candidate | ✅ working |
| Message protocol: `msg_id`, `task_id`, `reply_to`, `attempt`, roles, structured payloads; key handoffs read back from the bus | ✅ working (`hia/bus.py`, `hia/models.py`) |
| Role-checked fact-bank access with an audit trail (only `research_controller` writes; `--tamper` demo). It catches mistakes, not code that lies about its role | ✅ working (`hia/permissions.py`) |
| Workflow 1: research → verify → fact bank (retryable vs terminal rejections, supersession by effective date, jurisdiction, review queue) | ✅ working |
| Workflow 2: agenda ranking, query rewrite, best-of-N template drafts, Critic rubric + beam pruning, revise from reasons, uncovered duties, version pins | ✅ working (template drafts offline) |
| Workflow 3: interview loop, targeted follow-ups, confirmation, low-confidence repeat, stale-reference check, time budget, behavioural | ✅ working (typed / scripted answers) |
| Adaptive interviewing: Planner picks the next approved question from the answers so far (deepen / basics / related / streak / fall back), with reasons in the trace and report; question sets keep a scenario *probe* next to the main recall question | ✅ working offline (rules); LLM may re-pick within the allowed list (`hia/agents/planner.py`) |
| LLM answer understanding: Reader turns free-form answers into quoted claims, checked by the parser and vocabulary; Verifier grades exact words first, reading fills gaps | ✅ tested with fake LLMs; needs a key for real (`hia/agents/reader.py`) |
| Workflow 0 ingest: Librarian catalogues a local repository (circulars → research, postings → interviewable jobs), with rule checks on metadata | ✅ working offline with front matter; LLM reads untagged documents (`hia/graphs/ingest.py`) |
| Web research: fetch given URLs from official domains (https, `.gov.in`/`.nic.in` allowlist, redirect checks, HTML/PDF → text, provenance), cache them, ingest | ✅ working (`ingest --url` / `--url-file`, `hia/tools/sources.py::WebSource`) |
| Web *search* (finding URLs automatically) | ✅ new jobs: Claude web search on official domains, human-approved (`hia/discovery.py`) |
| Real-policy benchmark (10 official sources, 52 cited facts, 35 items / 119 labelled answers; `benchmark` command) | ✅ 53/61 rule-gradable answers correct (87%), 47/61 without supersession; 18 items need the LLM Reader |
| Vector database (Chroma / FAISS) for the fact and question bank | ⬜ next step 4: TODO once the bank is large enough; today's keyword scan is exact at this size |
| Live interview robustness: empty line = no answer (repeat); Ctrl-D / Ctrl-C keeps findings, records the question in progress as interrupted, lists the rest as not asked | ✅ working |
| Mermaid diagrams generated from the compiled graphs (`python -m hia.cli diagrams`) | ✅ working (`docs/diagrams/`, README) |
| English report with Hindi quotes, citations, first-answer vs final verdicts ("how it got there") and LLM provenance (`N calls answered, M fell back`) | ✅ working (translation needs an LLM) |
| Pluggable LLM layer (offline / Claude / OpenAI-compatible): schema validation, never-raise, fail-fast switch-off | ✅ tested against fake SDK clients; needs a key to exercise for real |
| Caps named for exactly what they allow (`max_research_attempts`, `max_retrieval_queries`, ...); LangGraph step limits derived from the caps | ✅ working (`hia/config.py`) |
| `.env` parsing (`export`, inline comments, quotes, BOM; bad `CLAUDE_EFFORT` warns) | ✅ working |
| Offline tests | ✅ passing (`python -m pytest`) |
| Evaluation harness + one-way ablation (`hia/eval.py`, `data/eval/`) | ✅ preliminary, offline, fictional labels → `samples/eval_results.md` |
| Interviewer dispute + correction memory | ⬜ designed below (next step 1), not built |
| Sturdier retrieval / critic / list-matching heuristics | ⬜ next step 4; known gaps are visible in the eval (`c27`, `c28`) |
| Full Tree-of-Thought drafting | ⬜ next step 5; today it is one level of beam-pruned template drafts |

## Next steps, in priority order

1. **Dispute and correction memory (the long-term improvement mechanism).**
   Checkpoint 2 names this as the only way the system learns: when an interviewer
   disputes a judgement and the source turns out to have been misread, the correction
   must persist so the next candidate is not mis-graded. Today the only fix is editing
   `store/factbank.json` by hand. Planned design (kept small on purpose):
   - `python -m hia.cli dispute --fact <fact_id> --reason "<text>" --reviewer <name>`
     appends a record to `store/corrections.json`
     (`{fact_id, fact_version, reason, reviewer, opened_at, status: "open"}`) and posts a
     `dispute` message on the bus (sender `reviewer[human]`).
   - While a dispute is open the fact is **under review**: the Verifier refuses to grade
     against it (the interview records the question as *not judged · under review*, the
     same way it handles a stale reference today), and `prepare` lists the topic as
     *pending review*.
   - `python -m hia.cli review` (today read-only) gains `--resolve <fact_id> --keep` or
     `--correct <value> --quote "<passage text>"`. A correction is re-checked by the
     Verifier against the cited passage, like any proposal, and is written only by the
     research controller (the permissions table does not change). The fact version
     changes, so questions pinned to the old version become *stale* and `prepare` must
     be re-run.
   - The report gains a "Disputes" section, and the demo can script one dispute
     (misread figure → corrected → the next interview grades against the new value).
2. **Add an API key** (`.env`) and rerun `demo` and `eval` to see LLM extraction,
   drafting, list matching and translation, and to fill the "LLM mode" gap in the eval.
3. **Grow the evaluation set** (`hia/eval.py` exists; `python -m hia.cli eval`):
   - more labelled answers, preferably written or checked by a second person;
   - circular fixtures for a second jurisdiction, an exception clause and injected text;
   - a **single-prompt baseline** given the same circulars (the comparison planned in
     Assignment 4), next to the existing one-way ablation.
4. **Harden the heuristics** (low severity at demo scale, real once there is an LLM
   drafter or a bigger corpus):
   - *Retrieval* (`tools/retrieval.py`): filter by topic before cutting to `top_k`, drop
     Hindi stopwords (की, का, के, में, से, है, और), and match whole tokens so आय does not
     match आयु. Then swap `search` for `intfloat/multilingual-e5-base` embeddings (same
     signature) and tune the cutoff on the eval set.
   - *Critic* (`agents/critic.py`): run the leak check on `text_hi` **and** `text_en` with
     the number parser; treat a figure within ±1% of the reference, or any superseded
     value, as a leak; match the "too generic" cue words as whole tokens (today किन
     matches inside लेकिन) and require a topic glossary term.
   - *List grading* (`agents/verifier.py`, `data/glossary.json`): add item aliases
     (आधार / Aadhaar, प्रमाण-पत्र / प्रमाणपत्र, income certificate), normalise hyphens and
     spaced compounds, and let a "X नहीं" in a *later* turn remove an item already credited
     (within one answer it already earns no credit). This fixes eval cases `c27` and `c28`.
5. **Tree-of-Thought:** extend the Curator's one-level drafting to the depth-3 beam
   search from Assignment 4 (angle → facts given → final question) with a 15-node budget.
6. **Real data and web research:** `ingest --url` already fetches from an allowlist of
   official domains, keeps the URL and fetch date, and hands the text to the Librarian.
   Done: new-job discovery (`hia/discovery.py`) finds candidate URLs with Claude web search,
   keeps only allowlisted results and fetches only approved ones. Next: OCR for scanned PDFs.

   With an LLM key the Librarian can then also turn real job listings into
   interviewable postings. Add PDF text extraction and OCR for scanned circulars.
7. **Speech:** speech-to-text that returns a confidence score, feeding the existing
   low-confidence branch.

## How this maps to the final report (Activity 7.1)

| Report section | Where the material is |
|---|---|
| Project title / Problem and user | README title and "The problem"; Assignment 1 |
| System goal and scope | README intro and Guardrails (factual knowledge only, no hiring decision); Checkpoint 2 "Boundaries" |
| Final system architecture | README "Agents", "Workflows", "Protocol: message fields", "Permissions", "Diagrams"; `hia/graphs/*.py` docstrings. Memory: fact bank + version pins (long-term), `last_judged` (short-term); dispute memory as designed in next step 1 |
| Design evolution M1→M6 | `docs/REPORT_NOTES.md` (planned → built → why, including Module 6 safety/evaluation and the dropped CrewAI/MCP/e5 items). Assignments 1–5 + Untitled document (M6): loops → retrieval → ToT → multi-agent → safety/eval → this build. Name the honest gaps: ToT became one level of beam-pruned drafts; dispute memory is designed, not built |
| Implementation overview | LangGraph `StateGraph`s, Python 3.11+, pluggable LLM layer (`hia/llm/`: offline, Claude via the Anthropic SDK, OpenAI-compatible), deterministic tools (`hia/tools/`: Indian number parser, fact bank, keyword retrieval) |
| Evaluation and results | README "Evaluation" table; `samples/eval_results.md` (final label 32/34 full vs 18/34 one-way; first-turn label 31/33 vs 24/33; fact bank 8/8 vs 6/8 and 7/8; 342 vs 170 bus messages, both counted; per-step cause attribution); the coordination summary of `demo`; 370+ offline tests |
| Safety and reliability | README Guardrails and caps table; Verifier and Critic vetoes; role-checked permissions with audit (a convention against mistakes, not isolation) and `--tamper`; LLM never-raise / validate / fail-fast with provenance; stale-reference check; review queue; live-session exits |
| Limitations and next steps | This file; README "Limitations"; `samples/eval_results.md` "Not measured yet"; fictional-data disclaimer |
| Public GitHub repository | This folder: README (problem, architecture, setup, usage), code in `hia/`, `samples/` (report, trace, eval results), `docs/diagrams/`, `tests/`. **Still to do before publishing: choose a license and add a `LICENSE` file** (none is included, so nobody else may reuse the code yet) |
