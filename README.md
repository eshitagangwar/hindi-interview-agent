# Hindi Interview Agents — a multi-agent capstone

A multi-agent system that researches (Hindi) policy circulars, builds a cited
question set from a job posting, interviews a candidate in Hindi, and writes an
English report in which every judgement is tied to the candidate's own words
and to a source passage.

Built for the CMU Agentic AI capstone. The design follows my Checkpoints 1–5
(reasoning loops, retrieval, Tree-of-Thought drafting, multi-agent coordination).
This build implements the drafting as best-of-N template drafts pruned by a
critic (one level of branches); the full Tree-of-Thought search is a next step
in [`docs/ROADMAP.md`](docs/ROADMAP.md).

> ⚠️ **The main demo data is fictional.** Its circulars, figures, scheme names and postings
> ("Kalpanik Pradesh") were created for this capstone so that every behaviour can be shown
> and tested; collecting real Hindi circulars at the planned scale was out of reach in the
> time available. **Exceptions:** `data/benchmark/` and
> `data/repository/real/` come from real, public government documents (PMAY-G, NSAP,
> MGNREGA), collected by an AI research agent; check them before relying on them.
> See [`data/DISCLAIMER.md`](data/DISCLAIMER.md) and [`data/benchmark/README.md`](data/benchmark/README.md).

## Start here

### 1. Set up (once)

Needs Python 3.11 or newer (the macOS system `python3` is 3.9 and will not work).

```bash
cd hindi-interview-agents
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q                      # every test runs offline, no key needed
```

### 2. Run it (no API key needed)

| I want to… | Command |
|---|---|
| Watch the agents coordinate (scripted candidate) | `python -m hia.cli --trace demo` |
| Use the web UI (chat interview, live agent feed, pipeline buttons, eval charts) | `streamlit run app/streamlit_app.py` → http://127.0.0.1:8501 |
| Be interviewed myself in the terminal | `python -m hia.cli research && python -m hia.cli prepare --posting housing_field_officer && python -m hia.cli interview --posting housing_field_officer --interactive` |
| Be interviewed for the **real** Gram Rozgar Sevak (MGNREGA) job | `python -m hia.cli ingest --repo data/repository/real`, then `research`, then `prepare --posting gram_rozgar_sevak_ranchi`, then `interview --posting gram_rozgar_sevak_ranchi --interactive` |
| Bring my own documents | put `.txt` files in a folder, then `python -m hia.cli ingest --repo <folder>` (format: `data/repository/README.md`) |
| Fetch official web pages | `python -m hia.cli ingest --url https://<site>.gov.in/...` (only `.gov.in` / `.nic.in`, https) |
| Get evaluation numbers | `python -m hia.cli eval` (fictional, full pipeline) and `python -m hia.cli benchmark` (real policy facts) |
| Check that the questions are good | `python -m hia.cli quality --posting housing_field_officer` (add `--judge` for an independent LLM judge; see [below](#question-quality-audit)) |
| Be interviewed with both job and general-awareness questions | `python -m hia.cli interview --posting housing_field_officer --interactive` (Part 2 is on by default; `--awareness 0` turns it off) |
| Practise general-awareness questions in Hindi | `python -m hia.cli awareness` (8 sample questions; `--fetch` downloads MILU, see [below](#general-awareness-practice-optional)) |

Offline, every decision comes from deterministic rules. How answers are graded is
explained under *Guardrails* and in `hia/agents/verifier.py`.

### 3. Turn on the LLM flow

1. `cp .env.example .env`
2. In `.env`, set `LLM_PROVIDER=claude` and `ANTHROPIC_API_KEY=...`, **or**
   `LLM_PROVIDER=openai` and `OPENAI_API_KEY=...` (`pip install openai`). Any
   OpenAI-compatible server works with `OPENAI_BASE_URL`, e.g. a local Ollama.
3. Run anything as before (or pick the provider in the UI sidebar). The first line
   says which provider started; a missing key falls back to offline with a warning.
4. Check that it is really in use. The trace shows `llm_call` messages and
   `[by claude]` tags, and the report header says "N calls answered, M fell back to rules".
5. Measure it: re-run `eval` and `benchmark` and compare with the offline numbers below.

What changes with an LLM:
- the Librarian reads documents that have no front matter;
- the Researcher proposes topics and figures;
- the Curator writes new drafts;
- the Critic adds a clarity score;
- the Planner may re-order the approved questions;
- the **Reader** understands free-form answers;
- answers are translated into English for the report.

What does not change: figures, dates, supersession, permissions and the
follow-up/confirm caps stay with the rules. Details: *Adding a model / API key*.

### 4. What works and what is missing

| Area | Status |
|---|---|
| 8 agents, 4 LangGraph workflows, message bus, enforced fact-bank permissions | ✅ working offline |
| Web UI (Streamlit, local-only) | ✅ working |
| Eval on fictional data + one-way ablation | ✅ 28/34 full vs 18/34 one-way (32/34 with the optional confirmation turn) (`samples/eval_results.md`); a **development set**: labels written by the author with an AI coding assistant, not an independent reviewer; offline only |
| Benchmark on real policy facts | ✅ 53/61 rule-gradable answers (87%) with supersession vs 47/61 without; **53/119 of all labelled answers (45%)**, as 18 of 35 items need the LLM Reader (`samples/benchmark_real.md`); tests the Verifier only; labels by the AI research agent |
| Real data set | 🟡 small: 10 sources, 52 facts, 6 job notices, 1 real interviewable job (MGNREGA). Hindi questions are translations; many pages read from Internet Archive copies |
| LLM mode | 🟡 built and tested with **fake** LLMs only; needs a real key to measure quality, cost and speed |
| Independently labelled eval set, single-prompt baseline, LLM-mode results | ⬜ missing |
| Vector database (Chroma / FAISS) + multilingual-e5 retrieval | ⬜ TODO once the fact/question bank is large enough; today's keyword retrieval is exact at this size (`hia/tools/retrieval.py`) |
| Automatic web *search* (finding URLs) | ✅ for new jobs: Claude web search on `.gov.in`/`.nic.in`, approved before fetching (`hia/discovery.py`) |
| OCR for scanned Hindi PDFs | ⬜ missing (most real Hindi notices are scans) |
| Full Tree-of-Thought drafting | ⬜ one level of drafts + Critic beam today |
| Interviewer dispute / correction memory | ⬜ designed in the ROADMAP, not built |
| Speech-to-text | ⬜ typed answers only; the low-confidence path is ready |
| `LICENSE` file | ⬜ choose one before publishing |

The full plan and the mapping to the capstone report sections are in [`docs/ROADMAP.md`](docs/ROADMAP.md). Notes for the report (planned vs achieved, design evolution, Module 6 gates vs current results): [`docs/REPORT_NOTES.md`](docs/REPORT_NOTES.md).

## The problem

Regional field-officer jobs (welfare schemes, village banking, local support)
need knowledge that lives in regional-language circulars. Hiring managers often
neither read those circulars nor speak the language, so they ask generic
questions and cannot check the answers. This system gives them a specific,
cited question set and an English report they can verify.

## Agents

| Agent (code) | Job | Fact bank | Never does |
|---|---|---|---|
| **Researcher** (`agents/researcher.py`) | Reads passages, proposes checkable facts (amounts, day counts, document lists) | no access | Publish its own facts |
| **Verifier / Critic** (`agents/verifier.py`, `agents/critic.py`; one role, two classes) | Checks proposed facts against the source; scores question drafts on a rubric; grades answers | read-only | Write facts or questions |
| **Curator** (`agents/curator.py`) | Ranks duties from the posting, retrieves facts, drafts questions (best-of-N template drafts, beam-pruned by the Critic, redrafted from its reasons) | read-only | Commit a question without a citation |
| **Interviewer** (`agents/interviewer.py`) | Asks in Hindi, follows up, asks to confirm, records findings and translations for the English report (`hia/report.py`) | read-only | Grade answers itself |
| **Librarian** (`agents/librarian.py`) | Catalogues a document repository: classifies each document, extracts a circular or a job posting in the project's JSON shapes. IDs must appear in the text, dates must be real, schemes must be known | no access | Publish a fact: catalogued circulars still go through Researcher → Verifier |
| **Planner** (`agents/planner.py`) | Picks the next question from the approved set using the answers so far, and logs why: a strong answer unlocks a scenario probe, a weak one skips it, an outdated figure moves related topics forward, two strong answers in a row swap a recall question for its scenario | no access | Invent or edit a question |
| **Reader** (`agents/reader.py`, LLM mode only) | Turns a free-form answer (Hindi, English, mixed, number words) into the candidate's claim: figures and their role, documents, conclusion, hedging. Every claim must quote the answer word for word; the parser overrules a misread figure | read-only | Grade: the Verifier grades the exact words first and uses the reading only to fill gaps |

The **Candidate** is a person (or a scripted file in the demo): `agents/candidate.py`.
The **controller** is each workflow's routing code (the LangGraph edges); only the
research controller's `publish` node may write the fact bank (see *Permissions* below).

Deterministic **tools** do what models do badly: an Indian number/date parser
(`₹2,00,000`, `2.5 लाख`, `दो लाख`, Devanagari digits), date comparison for
superseded circulars, and a versioned **fact bank** (long-term memory).
Per-interview state is short-term memory and is never written to the fact bank:
follow-ups used, items credited so far, and `last_judged` (the last reliable
grade: verdict, stated figure, superseded citation, wrong items, eligibility
conclusion). A "हाँ" to a confirmation request keeps that grade; a badly
transcribed last turn falls back to it; follow-ups read it to point at what is
still missing ("a document about identity is also required") without naming it.

## Workflows (LangGraph)

One-page system overview (all four workflows, agents, memory, optional LLM): [docs/diagrams/overview.md](docs/diagrams/overview.md) · [PNG](docs/diagrams/overview.png)


```
0  ingest     Librarian reads each document in a repository (data/repository/*.txt by default):
              circular / press note → catalogued for research · job posting → a new interviewable job
              · irrelevant → skipped · missing or invalid metadata → rejected with the reason
              (front matter gives metadata; without it an LLM reads it and the rules check it)
1  research   Researcher ─propose─▶ Verifier ─approve─▶ fact bank   (newer circular supersedes older)
              reject + reason: retryable → re-read with a new strategy (max 2 attempts)
                               terminal (hedge, range, no metadata) → drop at once
2  prepare    Curator ─plan─▶ retrieve ─(miss → rewrite; up to 3 queries, 2 for a duty with no glossary
              topic → "uncovered")─▶ draft branches
              ─▶ Critic scores a 4-part rubric (≥6/8, no zero) ─▶ best one committed
              none pass → Curator revises using the reasons (generic → direct, reveals → masked) → re-review
3  interview  Planner ─next (with reason)─▶ Interviewer ─ask─▶ Candidate ─answer─▶ Interviewer
              ─grade_request─▶ Verifier [─read_request─▶ Reader (LLM) ─claim─▶ Verifier] grades:
              matched → next · missing/partial → targeted follow-up ≤2; an answer that still gives
              no checkable figure or item is recorded "unverified", a partial one stays partial
              · wrong/outdated/ambiguous/wrong item → record (a "do you confirm?" turn is optional:
                settings.confirm_answers, off by default because it was repetitive)
              · low transcript confidence → "please repeat", no judgement
              · time budget spent → stop; the rest is "Not asked (time budget)"
              ─▶ record ─▶ Planner picks the next question (or skips one, with a reason) ─▶ … ─▶ English report
```

Every handoff is a structured message on a **message bus** (`hia/bus.py`).
For the key handoffs the bus is the real channel, read with
`bus.latest(receiver, task_id, kinds)`: the Verifier reads the Researcher's
proposal from its `propose` message, the Researcher reads the rejection reason
and retry hint from its `reject` message, the Curator reads the Critic's reasons
from its `revise` message (the demo's `assistance_amount` topic shows this loop),
the Candidate reads the question from its `ask` message, and the Verifier reads
the answer and the pinned fact from the Interviewer's `grade_request`. Elsewhere the LangGraph state carries the data and the bus message is
the audit record. With `--trace` every message is printed (a reply shows
`↳ re #027`), and the demo saves the whole trace as JSONL.

### Protocol: message fields

Each message is an `AgentMessage` (`hia/models.py`), one JSON line in the trace:

| Field | Meaning | Example |
|---|---|---|
| `step`, `msg_id` | order on the bus | `27`, `"#027"` |
| `sender`, `receiver` | party names | `"verifier"`, `"researcher"` |
| `sender_role`, `receiver_role` | `agent` · `tool` · `controller` · `human`, so tools are never counted as agents | trace shows `factbank[tool]`, `controller[ctl]`, `candidate[human]` |
| `kind` | the verb | `propose`, `approve`, `reject`, `drop`, `skip`, `publish`, `plan`, `hit`, `miss`, `rank`, `revise`, `commit`, `uncovered`, `ask`, `answer`, `grade_request`, `grade`, `record`, `stale`, `stop`, `escalate`, `denied`, `llm_call`, `llm_disabled` |
| `task_id` | the unit of work; a reply inherits it | `research:GAY24-p1`, `prepare:income_limit`, `interview:<qid>` |
| `reply_to` | `msg_id` of the request this answers; a reply is always sent by that request's receiver (a test checks this) | `"#026"` |
| `attempt` | 1-based try number within the task (0 = not a retryable step) | `2` on a re-read (a retry is a second `propose` with `attempt` 2) |
| `summary` | one readable line (what `--trace` prints) | `GAY24-p1: value 200,000 (INR) matches the passage` |
| `payload` | the structured content: proposals, verdicts with reasons and retry hints, rubric scores, grades, pinned fact versions | `{"verdict": {"ok": true, "reason": "..."}}` |

Every workflow run (`research`, `prepare`, `interview`, `demo`) ends with a
**coordination summary** (`review`, `eval` and `diagrams` send no messages): who talked to whom (with message
kinds), each loop's total and the most one task used against its cap
(re-reads, query rewrites, draft revisions, follow-ups, confirmations, repeats),
and counts of rejections, beam ranking, drops, escalations to a human,
permission denials and LLM calls (answered vs fell back to rules).

### Permissions (role-checked in code, with an audit trail)

`hia/permissions.py` declares who may touch the fact bank:

| Role | Fact bank |
|---|---|
| `research_controller` (the `publish` node, after Verifier approval) | read + **write** |
| Verifier, Critic, Curator, Interviewer, report, other controllers | read-only view |
| Researcher, Candidate | no access |

`ctx.bank` (the controllers' view) and `ctx.bank_for(role)` (an agent's view)
return a read-only `FactBankReader` (reads return copies; `add`/`save` raise
`PermissionDenied`). Only `ctx.bank_writer("research_controller")` returns the
writable bank. A blocked attempt raises `PermissionDenied` and posts a `denied`
message on the bus; `python -m hia.cli --trace demo --tamper` shows one (the
Curator tries to write).

What this guarantees: the check trusts the role name the caller passes, and all
agents are ordinary Python sharing one `RunContext`. So it is an explicit,
auditable convention that catches *mistakes* (an agent writing through its view,
or asking for the writer under its own name); it does not stop code that lies
about its role. A test checks that only the research graph (plus the eval
harness and the denied `--tamper` demo) asks for the writer, and that the
Researcher's code never touches the bank.

### Diagrams

One diagram per workflow, generated from the compiled LangGraph graphs with
`python -m hia.cli diagrams` (also written to `docs/diagrams/`). Each node is
labelled and coloured by the agent that owns it.

<!-- diagrams:begin (generated by `python -m hia.cli diagrams`) -->
#### Workflow 0 · ingest a document repository

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	next_doc("Controller · next_doc"):::controller
	read("Librarian · read"):::librarian
	extract_circular("Librarian · extract_circular"):::librarian
	extract_posting("Librarian · extract_posting"):::librarian
	catalogue("Controller · catalogue"):::controller
	reject("Controller · reject"):::controller
	skip("Controller · skip"):::controller
	duplicate("Controller · duplicate"):::controller
	__end__([<p>__end__</p>]):::last
	__start__ --> next_doc;
	catalogue --> next_doc;
	duplicate --> next_doc;
	extract_circular -. &nbsp;checks pass&nbsp; .-> catalogue;
	extract_circular -. &nbsp;circular number already catalogued&nbsp; .-> duplicate;
	extract_circular -. &nbsp;missing / invalid metadata&nbsp; .-> reject;
	extract_posting -. &nbsp;checks pass&nbsp; .-> catalogue;
	extract_posting -. &nbsp;job id already catalogued&nbsp; .-> duplicate;
	extract_posting -. &nbsp;unknown scheme / no duties&nbsp; .-> reject;
	next_doc -. &nbsp;done&nbsp; .-> __end__;
	next_doc -. &nbsp;same file already catalogued&nbsp; .-> duplicate;
	next_doc -. &nbsp;next document&nbsp; .-> read;
	read -. &nbsp;circular / press note&nbsp; .-> extract_circular;
	read -. &nbsp;job posting&nbsp; .-> extract_posting;
	read -. &nbsp;irrelevant&nbsp; .-> skip;
	reject --> next_doc;
	skip --> next_doc;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
	classDef controller fill:#f3f4f6,stroke:#6b7280
	classDef librarian fill:#e0e7ff,stroke:#4338ca
```

Nodes by owner (controller = the workflow's routing code, not an agent):

- **Controller**: `next_doc`, `catalogue`, `reject`, `skip`, `duplicate`
- **Librarian**: `read`, `extract_circular`, `extract_posting`

#### Workflow 1 · research → fact bank

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	next_passage("Controller · next_passage"):::controller
	propose("Researcher · propose"):::researcher
	verify("Verifier · verify"):::verifier
	retry("Controller · retry"):::controller
	publish("Controller · publish"):::controller
	drop("Controller · drop"):::controller
	skip("Controller · skip"):::controller
	__end__([<p>__end__</p>]):::last
	__start__ --> next_passage;
	drop --> next_passage;
	next_passage -. &nbsp;done&nbsp; .-> __end__;
	next_passage -. &nbsp;next passage&nbsp; .-> propose;
	propose -. &nbsp;re-read gave the same proposal&nbsp; .-> drop;
	propose -. &nbsp;no checkable fact&nbsp; .-> skip;
	propose -. &nbsp;a proposal&nbsp; .-> verify;
	publish --> next_passage;
	retry --> propose;
	skip --> next_passage;
	verify -. &nbsp;rejected, terminal or retries used&nbsp; .-> drop;
	verify -. &nbsp;approved&nbsp; .-> publish;
	verify -. &nbsp;rejected, retryable with a hint&nbsp; .-> retry;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
	classDef controller fill:#f3f4f6,stroke:#6b7280
	classDef researcher fill:#dbeafe,stroke:#1d4ed8
	classDef verifier fill:#dcfce7,stroke:#15803d
```

Nodes by owner (controller = the workflow's routing code, not an agent):

- **Controller**: `next_passage`, `retry`, `publish`, `drop`, `skip`
- **Researcher**: `propose`
- **Verifier**: `verify`

#### Workflow 2 · prepare a cited question set

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	plan("Curator · plan"):::curator
	pick_topic("Controller · pick_topic"):::controller
	retrieve("Curator · retrieve"):::curator
	rewrite("Curator · rewrite"):::curator
	uncovered("Curator · uncovered"):::curator
	pending_review("Controller · pending_review"):::controller
	draft("Curator · draft"):::curator
	critic("Critic · critic"):::critic
	revise("Controller · revise"):::controller
	commit("Controller · commit"):::controller
	discard("Controller · discard"):::controller
	behavioral("Curator · behavioral"):::curator
	__end__([<p>__end__</p>]):::last
	__start__ --> plan;
	commit --> pick_topic;
	critic -. &nbsp;best draft passes&nbsp; .-> commit;
	critic -. &nbsp;none pass, revisions used / unfixable&nbsp; .-> discard;
	critic -. &nbsp;none pass, fixable&nbsp; .-> revise;
	discard --> pick_topic;
	draft --> critic;
	pending_review --> pick_topic;
	pick_topic -. &nbsp;done&nbsp; .-> behavioral;
	pick_topic -. &nbsp;next duty&nbsp; .-> retrieve;
	plan --> pick_topic;
	retrieve -. &nbsp;hit&nbsp; .-> draft;
	retrieve -. &nbsp;topic blocked by a conflict&nbsp; .-> pending_review;
	retrieve -. &nbsp;miss, queries left&nbsp; .-> rewrite;
	retrieve -. &nbsp;miss, queries used&nbsp; .-> uncovered;
	revise --> draft;
	rewrite --> retrieve;
	uncovered --> pick_topic;
	behavioral --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
	classDef controller fill:#f3f4f6,stroke:#6b7280
	classDef critic fill:#fef9c3,stroke:#a16207
	classDef curator fill:#ffedd5,stroke:#c2410c
```

Nodes by owner (controller = the workflow's routing code, not an agent):

- **Curator**: `plan`, `retrieve`, `rewrite`, `uncovered`, `draft`, `behavioral`
- **Controller**: `pick_topic`, `pending_review`, `revise`, `commit`, `discard`
- **Critic**: `critic`

#### Workflow 3 · interview

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	plan("Planner · plan"):::planner
	stale("Verifier · stale"):::verifier
	stop("Interviewer · stop"):::interviewer
	ask("Interviewer · ask"):::interviewer
	answer("Candidate · answer"):::candidate
	grade("Verifier · grade"):::verifier
	followup("Interviewer · followup"):::interviewer
	confirm("Interviewer · confirm"):::interviewer
	repeat("Interviewer · repeat"):::interviewer
	clarify("Interviewer · clarify"):::interviewer
	probe("Prober · probe"):::prober
	time_up("Controller · time_up"):::controller
	record("Interviewer · record"):::interviewer
	__end__([<p>__end__</p>]):::last
	__start__ --> plan;
	answer --> grade;
	ask --> answer;
	clarify --> ask;
	confirm --> ask;
	followup --> ask;
	grade -. &nbsp;candidate asks instead of answering&nbsp; .-> clarify;
	grade -. &nbsp;wrong / outdated / ambiguous / wrong item (if confirm_answers)&nbsp; .-> confirm;
	grade -. &nbsp;missing / partial&nbsp; .-> followup;
	grade -. &nbsp;behavioural, checklist points unmentioned (Tree-of-Thoughts search)&nbsp; .-> probe;
	grade -. &nbsp;matched / recorded / after confirm&nbsp; .-> record;
	grade -. &nbsp;low transcript confidence&nbsp; .-> repeat;
	grade -. &nbsp;time budget spent&nbsp; .-> time_up;
	plan -. &nbsp;done&nbsp; .-> __end__;
	plan -. &nbsp;next question chosen (with reason)&nbsp; .-> ask;
	plan -. &nbsp;pinned fact changed&nbsp; .-> stale;
	plan -. &nbsp;time budget spent&nbsp; .-> stop;
	probe --> ask;
	record --> plan;
	repeat --> ask;
	stale --> plan;
	time_up --> record;
	stop --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
	classDef candidate fill:#ede9fe,stroke:#6d28d9,stroke-dasharray:4 2
	classDef controller fill:#f3f4f6,stroke:#6b7280
	classDef interviewer fill:#fce7f3,stroke:#be185d
	classDef planner fill:#cffafe,stroke:#0e7490
	classDef prober fill:#fae8ff,stroke:#a21caf
	classDef verifier fill:#dcfce7,stroke:#15803d
```

Nodes by owner (controller = the workflow's routing code, not an agent):

- **Planner**: `plan`
- **Verifier**: `stale`, `grade`
- **Interviewer**: `stop`, `ask`, `followup`, `confirm`, `repeat`, `clarify`, `record`
- **Candidate**: `answer`
- **Prober**: `probe`
- **Controller**: `time_up`
<!-- diagrams:end -->

## Web UI (Streamlit)

```bash
streamlit run app/streamlit_app.py      # from the project folder → http://127.0.0.1:8501
```

| Tab | What you can do |
|---|---|
| 🎤 Interview | Pick a job and answer in a chat. Next to it, a live feed shows every agent hand-off: the Planner's choice and reason, the Verifier's grade, follow-ups, confirmations. At the end you get the English report (downloadable) |
| 🛠️ Pipeline | Run workflow 0–2 with buttons (ingest → research → prepare), upload `.txt`/`.md` documents to your own repository, and see each run's message trace and coordination summary |
| 🗄️ Memory | The fact bank (current and superseded facts), the human review queue, and every prepared question set (main questions and scenario probes) |
| 📊 Eval & diagrams | Full system vs one-way ablation as a chart (with a table view), message counts, and the LangGraph workflow diagrams |

The sidebar picks the store folder and the LLM provider (keys come from `.env`). Its **Show grading after each answer**
switch is off by default: like a real panel, the candidate then sees only the next question, and the
⚖️ verdicts and the agent feed stay hidden until the interview ends (the report has them all). Turn it on
for demos. Correct answers are never shown mid-interview either way.
The app listens on **127.0.0.1 only** (`.streamlit/config.toml`), so nobody else on your
network can reach it. To show it to someone, share your screen; do not change the
address to `0.0.0.0`. The diagram view loads Mermaid from the jsDelivr CDN, so it needs
internet access (everything else works offline).

## Bring your own documents and jobs (workflow 0)

```bash
python -m hia.cli --trace ingest            # catalogue data/repository/ (or --repo <folder>)
python -m hia.cli research                  # new circulars → Researcher → Verifier → fact bank
python -m hia.cli prepare --posting senior_housing_field_officer
python -m hia.cli interview --posting senior_housing_field_officer --interactive
```

**File types:** `.txt`, `.md` and Word `.docx`, in a folder (`--repo`) or through the web
app's upload box.

> **PDF is switched off for now.** Many Hindi PDFs (for example commission advertisements)
> are typed in legacy fonts such as Kruti Dev, whose text comes out as Latin letters
> (`vkWuykbu vkosnu` for `ऑनलाइन आवेदन`), so the agents cannot read them. A PDF in a folder,
> an upload or a web link is reported with that reason instead. The PDF code is kept:
> set `PDF_ENABLED = True` in `hia/tools/sources.py` to turn it back on (the notes below
> about PDFs then apply again).

Word (and, when enabled, PDF) files are converted to text first:

- page numbers are kept, so every fact still cites its page;
- a PDF breaks lines where the layout did, so lines are rejoined into sentences (a figure
  and its topic stay in one passage); Word paragraphs stay separate;
- bullets, even ones drawn as pictures in a PDF, still give a job posting its duties;
- Hindi PDFs are read with PyMuPDF, which keeps vowel signs and conjuncts (`pypdf`, the
  fallback, often breaks them: "प रपत्र" instead of "परिपत्र");
- Research makes one LLM call per passage, so a long PDF or Word file (more than 60
  passages) keeps only the passages that mention a glossary topic; the record says how
  many were kept;
- files that cannot be read are listed with the reason, not guessed: scanned
  (image-only) PDFs need OCR (a next step), and old `.doc` files must be saved as `.docx`
  or PDF.

**Read from the text by rules** (`hia/tools/doc_meta.py`): the issue date ("दिनांक: 15 मार्च 2026",
"Dated 3 Jan 2013"), the date it takes effect ("1 अप्रैल 2026 से प्रभावी", "w.e.f. 01.04.2013"),
in Hindi or English words or figures, and the circular it amends or replaces ("परिपत्र
KP-VP-2024-02 में संशोधन", "के स्थान पर", "in supersession of ..."). Front matter a person
wrote wins; otherwise what the text states wins over the LLM's reading. Each record's
`metadata_from` says where every field came from, and an explicitly named predecessor makes
the fact bank record the supersession as *explicit* rather than *date-inferred*.

**Duplicates.** Each catalogued record keeps the SHA-256 of its file. On the next ingest, a
file seen before is skipped before it is read (no LLM call, nothing new to research). The
same circular or job in a second file (e.g. PDF and Word) is skipped with the name of the
file it duplicates, and remembered in `<store>/corpus/duplicates.json`; delete a record
from the catalogue to replace it. A changed version of the *same* file replaces its
record. In the web app, uploading files selects **My uploads** automatically.

Real documents usually have no front matter, so the Librarian needs an LLM key to read
their type, number, scheme, jurisdiction and date. A Hindi jurisdiction ("काल्पनिक प्रदेश")
is filed under its English name (`jurisdictions` in `data/glossary.json`), so a newer
circular can still supersede an older one.

The sample repository is fictional (see `data/repository/README.md` for the file format).
After this run, the ingested 2026 circular supersedes the 2024 assistance figure
(₹1,20,000 → ₹1,50,000), and the new job's question is pinned to it. Offline, a
document without front matter is rejected with the reason; with an LLM key, the
Librarian reads its metadata, and the rules still refuse anything the text does
not support. `ingest --url <https URL>` (or `--url-file`) first fetches pages from
official domains only (`.gov.in`, `.nic.in`), checks every redirect against that list,
turns HTML or PDF into text, records the URL and fetch date, and caches the result in
`data/repository/web/`.

### New job → find its circulars on official websites (opt-in)

When a job description is ingested, Workflow 0 first checks whether it is already in
the database: the same file (SHA-256), or the same job id in the catalogue or in the
built-in `data/postings`. Only a **new** job goes on:

1. **Coverage:** which of its duties the fact bank cannot ask about yet (no glossary
   topic, or no current fact for that topic). If every duty is covered, nothing is searched.
2. **Fictional schemes are not searched**: they have no circulars on the web.
3. **Search:** one query per gap (at most 4), built only from the posting (scheme name,
   duty topic, state), sent to Claude's server-side web search restricted to `gov.in` and
   `nic.in`. This uses the same `ANTHROPIC_API_KEY`; there is no separate search key. Each
   search takes about 20 s and is a paid call. Results are only links (title, URL, cited snippet),
   saved to `<store>/discovery/<posting_id>.json`.
4. **Approval:** a person ticks which links to fetch. Links already fetched for another job are
   shown but not offered again.
5. **Fetch and ingest:** approved links go through `WebSource` (https, allowlist checked on
   every redirect) and then the normal Workflow 0. Facts still go through research → Verifier.

```bash
python -m hia.cli ingest --repo data/repository/real --discover             # asks which links to fetch
python -m hia.cli ingest --repo my_jobs/ --discover --approve all --research
python -m hia.cli discover --posting <id>                                   # search for an existing job
python -m hia.cli discover --posting <id> --approve 1,3                     # fetch from the saved search
```

In the web app: tick *When a new job is added, search official websites for its circulars*
before **Run ingest**; the links appear in a panel with checkboxes and a **Fetch approved
links and ingest them** button. Offline, it says why no search ran.

## General awareness practice (optional)

A separate practice round of general-knowledge questions in Hindi (सामान्य जानकारी), on
governance and welfare topics. It is **practice only**: the questions come from an exam
benchmark, not from verified circulars, so they never enter the fact bank and never change
a job interview report. Code: `hia/awareness.py`; web UI: the 🧠 *General awareness* tab.

```bash
python -m hia.cli awareness                        # 5 questions, options hidden (answer in your own words)
python -m hia.cli awareness -n 10 --options        # multiple-choice drill: answer क / ख / ग / घ
python -m hia.cli awareness --subject "Public Administration" --seed 3
python -m hia.cli awareness --list-subjects
```

**Questions.** Out of the box it uses 8 hand-written sample questions
(`data/awareness/sample_hi.json`). For real exam questions, download
[MILU](https://huggingface.co/datasets/ai4bharat/MILU) (AI4Bharat, CC-BY-4.0): about 14,800
native Hindi multiple-choice questions from Indian state and regional exams.
MILU is gated, so:

1. Log in to Hugging Face, open the MILU page and accept its terms (approval is automatic).
2. Create a read token at https://huggingface.co/settings/tokens and add `HF_TOKEN=hf_...` to `.env`.
3. `python -m hia.cli awareness --fetch` keeps only the Public Administration, Social Welfare
   and Development, Politics and Governance, Law and Ethics, and Ethics and Human Rights
   subjects (`--subject` to choose others), saved to `store/awareness/milu_hindi.jsonl`
   (git-ignored, so the dataset is not redistributed with this repo).

**Grading.** The correct option is the answer key. With an LLM, the model judges a free
answer against it (synonyms, number words and spoken wording are fine) and gives one line of
feedback in Hindi and English. Offline, or if the model's reply is unusable, rules match the
answer's words and figures against each option; when they cannot tell, the verdict is
*unclear* rather than a guess. A bare option letter in multiple-choice mode is always graded
by the rules. The summary (`store/reports/awareness_*.md`) shows each answer, the key, who
graded it and the source, with MILU attribution.

### One session, both kinds of question

A live interview (terminal `--interactive` or the web chat) has two parts:

1. **Job policy questions**, up to 20 minutes, chosen by the Planner from the job's
   cited question set.
2. **General awareness**, 3 questions in up to 10 more minutes, from subjects that fit
   welfare-scheme jobs (Social Welfare and Development, Public Administration,
   Politics and Governance; a posting can set `awareness_subjects`). They come from the
   downloaded MILU set, or the sample questions if MILU was not downloaded.

Part 2 is announced to the candidate, graded silently (the answers are not shown
during the session), and reported in its own section at the end of the report, with
a one-line score under the summary. It never changes the job assessment. Change the
lengths with `--minutes`, `--awareness N` (0 = none) and `--awareness-minutes`, or in
the web app's start screen. A scripted candidate (demo, tests) gets Part 2 only if
its file has `general_awareness` answers; its `awareness_qids` then fix which sample
questions are asked, so the demo is the same every run. The demo candidate answers
one correctly, asks for clarification on the next and then answers it wrongly, and
gets the third right (2 / 3).

## Quick start (no API key needed)

Requires **Python 3.11 or newer** (tested on 3.11 and 3.14; LangGraph does not
support the macOS system `python3`, which is 3.9).

```bash
cd hindi-interview-agents
python3.11 -m venv .venv && source .venv/bin/activate     # or any python3.11+
pip install -r requirements.txt

python -m hia.cli --trace demo       # research → prepare → interview, scripted candidate
python -m pytest                     # all tests run offline (bare `pytest` works too)
```

Outputs:

- `demo` uses one fixed folder, `<tmp>/hia_demo` (e.g. `/tmp/hia_demo`), and **wipes
  it at the start of every run**, so a second run looks exactly like the first (the
  "newer circular supersedes older" event is always there) and no temporary folders
  pile up. It prints the store path; the report and trace go to `<store>/reports/`.
- `--save-samples` (or `--out samples`) refreshes the committed
  `samples/report_housing_field_officer_candidate_a.md` and `samples/trace_demo.jsonl`.
  The sample report has no timestamp, so it changes only when the results do. The
  trace's first JSON line is a fictional-data disclaimer, not a message.
  Apart from `eval`, which writes `samples/eval_results.md`, nothing else writes to `samples/`.
- `research` / `prepare` / `interview` use `store/` (git-ignored) unless you pass
  `--store DIR`: `factbank.json`, `review_queue.json`, `questions_*.json`, `reports/`.

Other commands:

```bash
python -m hia.cli --trace research
python -m hia.cli --trace prepare --posting pension_field_officer
python -m hia.cli interview --posting housing_field_officer --interactive   # type answers yourself
                                # (needs a question set: run research and prepare first)
python -m hia.cli review        # facts waiting for a human decision (store/review_queue.json;
                                # after `research`, the firm pension press note PR25-p2 is there)
python -m hia.cli --trace demo --tamper   # also show a blocked fact-bank write
python -m hia.cli diagrams      # regenerate docs/diagrams/*.md and the README diagrams
python -m hia.cli eval          # labelled answers + one-way ablation → samples/eval_results.md
```

## Evaluation and the one-way ablation

Current results (offline rules, 34 fictional labelled answers; regenerate with
`python -m hia.cli eval`):

| Measure | Full system | One-way ablation |
|---|---|---|
| Interview outcome matches the final label | **28/34 (82%)** | 18/34 (53%) |
| First-turn grade matches the first-turn label | 31/33 (94%) | 24/33 (73%) |
| Fact bank matches the 8 gold facts (file order / reverse order) | 8/8 · 8/8 | 6/8 · 7/8 |
| Candidate turns for the 34 cases | 49 | 34 |

**The confirmation question is off by default.** It asked "do you confirm?" after every wrong,
outdated or unsure answer, which was repetitive and took time. Switched on (`confirm_answers`), the
full system scores **32/34 (94%) with 60 turns** instead of 28/34 with 49: the 4 extra cases are
candidates who corrected a slip when asked (c07, c11, c16, c18). Without it, their first answer stands.

The first-turn row compares the grading itself (some final labels need a turn the
one-way variant does not have); the final row adds what the follow-ups,
confirmations and repeats contribute. Both message counts are measured on a real
bus and include the candidate's answers and the report records. The two misses
in the first-turn grade are hyphenated and English document names, left in on
purpose. Also measured: the Critic prunes 5 of 11 drafts and the Curator redrafts
once (the `assistance_amount` topic); keyword retrieval finds 0/8 facts from
English queries and 8/8 from Hindi glossary queries, which is why the Curator
rewrites queries into Hindi. That committed questions all pass the Critic's
rubric (and the one-way first drafts all fail it) holds by construction, so it is
reported in the results file with that caveat, not in this table.

`python -m hia.cli eval` (`hia/eval.py`) scores the system on a small, **fictional**,
development set labelled by the author with an AI coding assistant (`data/eval/`, described in `data/eval/README.md`) and writes
[`samples/eval_results.md`](samples/eval_results.md). It reports:

- grader accuracy, with a confusion matrix of verdicts (the real Verifier, first turn only);
- interview outcomes after follow-ups, confirmations and repeats (the real interview graph);
- the fact bank compared with gold facts, with the circulars read in file order and in reverse;
- the Critic's prune rate, and how many committed questions fail its rubric;
- retrieval hit@1 and hit@3 for English queries and for Hindi glossary queries.

The **ablation** runs the same labels through a *one-way* variant. It uses the same
agents and tools, but every hand-off happens once. The Verifier does not check
research proposals, the fact bank keeps whichever fact arrived last, the Critic does
not review drafts, and the interview grades the first answer once, with no follow-up,
confirmation or superseded history. The gap between the two variants is the evidence
for the multi-agent design. For each one-way error the results file puts back each
missing step on its own (a checked reference fact, the superseded history, the extra
turns) and re-runs the case; a step is named only if it alone fixes the case, so a
case can have several causes, or need several steps at once. The set is small and I
labelled it myself, so treat the numbers as preliminary.

### Matching job duties to topics

Preparing a job starts by deciding which policy topic each duty needs ("Verify the minimum age of
applicants" → `eligibility_age`). The Curator first looks for glossary keywords in the duty, in
English or Hindi, preferring the most specific term. If none match and an LLM is set, it asks the
LLM to pick one of the **existing** topics or "none". The schema lists only glossary topics, so it
cannot invent one, and a wrong pick still has to pass retrieval and the Critic. Each LLM decision
appears in the trace as a `map` message, and answers are cached per run.

```bash
python -m hia.cli duties          # keywords only vs keywords + LLM, on data/eval/duty_topics.json
```

On 28 hand-labelled duties worded the way real job ads word them (6 with no fitting topic),
keywords alone found the topic for 3 of 22 duties; with Claude, 22 of 22, with no wrong topic
picked and all 6 "no topic" duties left unmapped (`samples/duty_matching.md`). The labels were
written by us, so treat it as a check, not a benchmark.

### Question-quality audit

The Critic's rubric chooses which drafts are kept, so its scores cannot also prove
that the kept questions are good. `python -m hia.cli quality --posting <id>` (or the
Eval tab in the web UI) checks a prepared question set separately from the Critic:

| Evidence | How |
|---|---|
| Linked to a job duty | the question's topic maps to a duty in the posting; duties with no question are listed |
| Answer is in the cited circular | the reference figure or list is written in the cited quote, and that circular is still in force |
| No give-away | the question does not contain the answer (same leak test as clarification replies) |
| Asks one thing | a second question part the cited fact cannot answer would go ungraded, so it is flagged |
| Separates candidates | simulated candidates (rule in force, superseded rule, part of a list, vague, "don't know") are graded by the real Verifier; only the first may get credit |
| Independent judge (`--judge`) | a separate panel-member prompt scores relevance, clarity, fairness, meaningfulness (1-5), and picks blind, in random order, between the prepared question and the generic "What do you know about X?" |
| Human ratings (`--ratings a.csv b.csv`) | the command writes a rating sheet (CSV, opens in Excel) with the same four criteria; filled sheets are averaged into the report |

Output: `store/reports/quality_<id>.md` and `quality_<id>_rating_sheet.csv`. The
automatic checks and the simulated candidates are reproducible; the judge may be the
same model as the Critic, so it is a second opinion; human ratings are the strongest
evidence. A first run on the housing set flagged a real problem: the
application-window question also asks *which office*, but the cited fact holds only
the number of days, so that half of the answer was never graded.

### Benchmark on real policy documents

`python -m hia.cli benchmark` → `samples/benchmark_real.md`. The data comes from real, public
government documents (PMAY-G, NSAP pensions, MGNREGA): 10 sources, 52 cited facts and
35 items with 119 labelled answers (see `data/benchmark/README.md` for how it was collected
and its caveats). The Verifier grades every answer that has a single figure:

| Measure | Result |
|---|---|
| Answers graded correctly, with superseded history | **53/61 (87%)** |
| Same answers, no superseded history | 47/61 (77%) |
| Outdated answers recognised as outdated | 6/6 with history, 0/6 without |
| Items the rules cannot grade yet (lists, conditions, free text) | 18 of 35: they need the LLM Reader |
| All 119 labelled answers, gradable or not | 53/119 (45%) |

Read these numbers with their limits:
- The benchmark tests **only the Verifier**: the real facts are handed to it directly.
- Its labels were written by the AI research agent that collected the facts.
- Some errors were fixed against these same cases, so it is a development set.
- Everything runs on offline rules.

The 8 remaining errors are listed in the report as concrete targets, for example
"पच्चीस वर्ग मीटर" (an unknown unit), "बारह महीने यानी एक साल" (12 months = 1 year) and
"दो किस्तों में" (an instalment count). "सौ दिन" (a bare hundred) was one, and is fixed.

### Choosing the question language

Before the interview, the candidate chooses how questions are shown: **हिंदी** only, **हिंदी + English**
(default) or **English** only (web app: a choice above "Start interview"; terminal: asked at the start, or
`--language hi|hi+en|en`). It changes only what is shown: answers can be in any form and grading is the
same. The report records the choice ("Questions shown in: English only"), so an interviewer knows whether
the candidate needed English. A question with no English version (Part 2 offline) is shown in Hindi with
a note rather than left blank. Code: `hia/display.py`.

### Romanised Hindi answers

Candidates often type Hindi in English letters. Before grading, `hia/tools/romanised.py` rewrites
the words that carry a figure or change its meaning into Devanagari, and leaves everything else as
typed: "dhai lakh rupaye" → "ढाई lakh रुपये", "shayad 30 din" → "शायद 30 दिन" (a hedge), "pata nahi"
(don't know), "dhai lakh nahi, do lakh" (a retraction), "parivar patra hai" (eligible). Words that are
also English or everyday Hindi ("do", "saath" = with) are converted only before a unit or number.
The report keeps the candidate's own text and notes how it was read.

| Check | Result |
|---|---|
| 714 romanised answers in the myScheme set, with / without the converter | 714/714 · 0/714 |
| 24 hand-written spellings (typos, mixed English), first try | 20/24 → 28/29 after fixes (`tests/test_romanised.py`) |

Without the converter, correct answers were graded "missing" and hedges like "shayad 3000 rupaye"
were graded **correct**. The 714 answers use the converter's own spellings, so the hand-written set is
the fairer test. Known gap: weeks are not converted to days ("do hafte").

### Larger real test set: myScheme (342 real schemes)

The two sets above are small (34 and 119 answers). `hia/myscheme.py` builds a larger one from
**myscheme.gov.in**, using the Hugging Face dataset
[`pramanikkunal65/GovtScheme_AI`](https://huggingface.co/datasets/pramanikkunal65/GovtScheme_AI)
(MIT; a scrape of 4,644 central and state schemes, English text):

```bash
python -m hia.cli import-myscheme --per-topic 100        # downloads the CSV once → data/benchmark/myscheme_v1.json
python -m hia.cli benchmark --data data/benchmark/myscheme_v1.json --research   # → samples/benchmark_myscheme.md
```

- **Facts:** a scheme sentence that states exactly one figure for pension, one-time assistance,
  income limit or minimum age. Ranges, "up to", several amounts and answer-naming titles are skipped.
- **Answers:** for each fact, labelled Hindi answers made by rule: digits, lakh form, Hindi number
  words, a wrong figure, a hedge and "don't know". No LLM, no cost.
- **Two checks:** the Verifier grades every answer, and the research workflow runs on each sentence.

| Measure (357 facts, 1,887 answers, offline) | First run (unseen) | After fixes |
|---|---|---|
| Answers graded correctly | 1882/1902 (99%) | 1887/1887 |
| Research: correct figure published | 0/360 (all declined) | **265/357 (74%)** · 3 wrong topic · 89 declined |

The first run found real problems, fixed since: a parser crash on "One time grant…", "तीन सौ
पचहत्तर" read as two figures, offline research knowing only Hindi topic phrases, and questions
whose scheme title gave the answer away.

Read these numbers with their limits:
- The gold values come from patterns, not from a person. A random sample of 50 is written to
  `data/benchmark/myscheme_v1_review_sample.csv` for a human check.
- Template answers are much tidier than real candidates' speech, so the grading score is an
  upper bound, not real-world accuracy.
- There are no outdated answers (myScheme has only current rules), and the text is a scrape
  that may be out of date.

### Interview for a real job: Gram Rozgar Sevak (MGNREGA)

```bash
python -m hia.cli ingest --repo data/repository/real    # real notice + real guideline passages
python -m hia.cli research                               # 4 real facts pass the Verifier
python -m hia.cli prepare --posting gram_rozgar_sevak_ranchi
python -m hia.cli interview --posting gram_rozgar_sevak_ranchi --interactive
```

The posting is a real 2023 Ranchi (Jharkhand) notice. The facts are verbatim passages
of the MGNREGA Operational Guidelines 2013:
- 100 days of guaranteed employment per household;
- work within 15 days of applying;
- a job card within a fortnight;
- an application for at least 14 days of continuous work.

The notice lists no duties, so the duties are the entitlements the post implements; the
file says so. "Handle unemployment allowance claims" is reported as uncovered because
there is no glossary topic for it yet. The Hindi questions are this project's own
translations, and the guideline's effective date is given only as the year 2013.



## Adding a model / API key later

Nothing is hardcoded. Copy `.env.example` to `.env` and fill in one block:

| Provider | Set in `.env` |
|---|---|
| Offline (default) | `LLM_PROVIDER=offline` |
| Claude | `LLM_PROVIDER=claude`, `ANTHROPIC_API_KEY=...`; optional `CLAUDE_MODEL` (default `claude-opus-5-5`), `CLAUDE_EFFORT` (`low`·`medium`·`high`·`xhigh`·`max`, default `medium`), `CLAUDE_TIMEOUT_S` (default 60) |
| OpenAI | `LLM_PROVIDER=openai`, `OPENAI_API_KEY=...`, `OPENAI_MODEL=...` (default `gpt-4.1-mini`; needs `pip install openai`) |
| Any OpenAI-compatible server (Groq, OpenRouter, Ollama, vLLM) | as OpenAI, plus `OPENAI_BASE_URL=...` (a local server needs no key) |
| Your own | subclass `LLMClient` in `hia/llm/`, implement `_request`, register a factory in `PROVIDERS` in `hia/llm/__init__.py`, set `LLM_PROVIDER=<name>` |

Or override per run: `python -m hia.cli --llm claude demo`. The first line of
every run says which provider actually started; a missing key or SDK prints a
warning and the run continues offline.

`.env` format (`hia/config.py`): `KEY=value`, `export KEY=value`, `"quoted"` or
`'quoted'` values, and comments after an unquoted value
(`LLM_PROVIDER=claude  # note`) all work; a UTF-8 byte-order mark is ignored.
A non-empty variable already set in your shell wins over `.env`. An unknown
`CLAUDE_EFFORT` prints a warning and uses `medium`.

**What the LLM adds when enabled:** fact extraction, extra question drafts,
clarity review, recognising list items phrased differently, and English
translation of the candidate's answers. **What it never replaces:** the
deterministic checks. A figure is accepted only if the parser finds it in the
passage, and an answer is graded against the cited fact.

**How a bad provider is contained** (`hia/llm/base.py`, tested with a fake LLM in
`tests/test_llm_fake.py`):

- *Never raise.* Any provider error becomes "no reply", and that step uses the
  offline rules.
- *Validate.* Every reply is checked against its JSON schema (`hia/agents/prompts.py`)
  in the adapter and again at the agent. A missing key, a wrong type
  (`{"ok": "false"}`) or an unknown topic counts as no reply.
- *Fail fast.* After `LLM_MAX_FAILURES` (default 3) failed calls in a row, or
  one fatal error (bad key, unknown model, bad request), the provider is
  switched off for the rest of the run. This is logged once and posted on the
  bus as `llm_disabled`. Calls time out after 60 s (`CLAUDE_TIMEOUT_S`) with one
  SDK retry.
- *Provenance.* In LLM mode, trace lines and the report say who produced each
  decision: `[by claude]`, `[by offline (fallback)]`, or `[by rules]` when no
  LLM was needed.

## Guardrails

- A fact needs a source passage, page and effective date. Hedged figures
  (`लगभग`, `शायद`, the passive "may be" `बढ़ाई जा सकती है`, `मुझे लगता है`) and passages
  with conflicting figures are rejected. A plain permissive modal is not a hedge:
  "₹3 लाख तक आय वाले परिवार आवेदन कर सकते हैं" ("families … can apply") is a firm rule.
- Facts are keyed by **(scheme, jurisdiction, topic)**, so another state's circular
  never replaces the local rule. Only an official circular with a strictly newer
  **effective date** supersedes (even when it repeats a value, so the result never
  depends on arrival order); the old value is kept so a candidate quoting it is
  reported as *outdated*, not *wrong*. A candidate who gives the current figure and
  also names the superseded one as the old rule ("पहले 2 लाख थी, अब ढाई लाख") is
  *correct*. Supersession is per rule: the report says so, because one circular can be
  superseded for the income limit and still be current for the documents list.
- Same-date conflicts **block** the topic (reported as *pending review*, not
  asked) and are saved to `store/review_queue.json` with both passages. A press
  note that disagrees with a circular goes to review and never becomes the answer
  (demo: `PR25-p2`, a firm ₹1,500 pension figure, is escalated to `reviewer[human]`).
- Each question **pins the fact version** it was written for. If research runs
  again and that fact changes, the interview marks the question *stale, not
  judged* instead of grading against the wrong reference.
- A duty with no cited source is reported as **uncovered**; no question is invented.
- Reflection loops act on feedback. A Verifier rejection carries a reason and, if a
  re-read can help, a strategy hint: "figures disagree" → the Researcher cites only the
  clause that names the topic (demo: `VP24-p4`, 15-day report vs 45-day window);
  "items not found" → read only the list sentence. A hedge, a range or missing metadata
  is terminal, so the passage is dropped after one attempt (demo: `PR25-p1`), and a
  re-read that gives the same proposal is dropped too. In LLM mode the reason goes into
  the prompt.
- The critic scores each draft on grounded · specific · hides_answer · depth (0-2 each)
  and passes it only at ≥6/8 with no zero. If no draft passes, the Curator redrafts each
  pruned one from the critic's reasons (too generic → a direct कितनी/कौन-कौन question;
  reveals the figure → the figure is replaced by a question word). Uncited or non-current
  facts are not redrafted; the topic is discarded. Drafting is best-of-N template
  drafting, beam-pruned by the Critic (one level of branches), not a full
  Tree-of-Thought search; that is ROADMAP next step 5.
- Caps (`Settings` in `hia/config.py`; the coordination summary prints the loop caps next to what the run used):

  | Setting | Default | Exactly what it allows |
  |---|---|---|
  | `max_research_attempts` | 2 | Researcher proposals per passage: the first + at most 1 re-read |
  | `max_retrieval_queries` | 3 | Curator queries per topic: the first + at most 2 rewrites, then "uncovered". A duty with no glossary topic stops after 2. There are 3 query strategies, so a higher cap repeats the last one |
  | `max_draft_revisions` | 1 | Curator redrafts per topic after the Critic rejects every draft |
  | `beam_width` | 2 | drafts kept after the Critic ranks them |
  | `max_followups` | 2 | Interviewer follow-ups per question (missing / partial answers) |
  | `confirm_answers` | off | one "do you confirm?" turn after a wrong / outdated / ambiguous answer (off: recorded at once) |
  | `max_repeats` | 1 | "please repeat" requests per question on a low-confidence transcript |
  | `max_clarifications` | 2 | "I don't understand" turns per question answered by a rephrasing (not graded) |
  | `interview_time_budget_s` | 1200 | Part 1 of a session: 20 minutes of job policy questions; the rest is listed as not asked |
  | `awareness_questions` | 3 | Part 2: general-awareness questions after the job questions (0 = no Part 2) |
  | `awareness_time_budget_s` | 600 | Part 2's own 10 minutes, so Part 1 cannot crowd it out (30 min per session in total) |

  LangGraph's step limit for each workflow is computed from these caps and the
  input size, so raising a cap or adding duties never aborts a run.
- Low-confidence transcripts are never graded. Behavioural answers are recorded, never scored
  (a non-answer is re-asked once). A behavioural question can carry a **checklist** of 3-4 points
  (`hia/checklist.py`; format in `data/repository/README.md`). The report then says "covered 3 of 4
  points", with a ✅ or ⬜ per point and the words that showed each one. A point linked to a rule is
  pinned to the current fact when the questions are prepared and checked with the same number reading
  as factual answers; the others use key phrases. It is a guide for the human interviewer: no verdict,
  no pass/fail, and a point not mentioned is not counted as an error.
- **Follow-up for behavioural answers.** When a real behavioural answer leaves checklist points
  unmentioned, one more question is asked. **By default it is the fixed open question** "आप और कौन-कौन से
  कदम उठाएँगे?" ("What other steps would you take?"), because it recovered as many points or more than the
  search in every evaluation run (below). Setting `probe_strategy = "tree"` (or `PROBE_STRATEGY=tree` in
  `.env`, or the *Behavioural follow-up* choice in the web app) uses the **Tree-of-Thoughts search**
  instead (`hia/agents/prober.py`), kept to demonstrate and compare. Level 1 picks *what* to probe: each unmentioned point, or "dig into" a vague step the
  candidate promised (a phrase that must really be in their answer). Level 2 writes 3 wordings (LLM, or
  templates offline) and rejects any that give the answer away, repeat the question, are yes/no, or are
  not short spoken Hindi. The survivors are ranked. If every wording of an option fails, the search goes
  back and tries the next option; if all fail, the fixed follow-up is asked. At most 4 LLM calls. Every
  option, rejected wording and backtrack is posted on the bus (🌳 in the web app's feed) and summarised in
  the report; points first mentioned after the follow-up are marked *(after the follow-up)*. Settings:
  `probe_followups` (on), `probe_strategy` (`fixed` | `tree`, default `fixed`), `probe_breadth` = 3,
  `probe_beam` = 2.

  `python -m hia.cli probe-eval` compares it with the fixed follow-up ("what other steps would you
  take?") and a one-shot version (top option, first wording, no checks) on 13 fictional cases. Points
  recovered, of 23 the candidates knew but had not said:

  | Candidates played by | Prober wordings | Fixed | One-shot | Tree of Thoughts | Results |
  |---|---|---|---|---|---|
  | fixed rules | offline templates | **9** | 6 (2 give-aways) | 6 | [`probe_eval.md`](samples/probe_eval.md) |
  | Claude | offline templates | **23** | 21 (2 give-aways) | **23** | [`probe_eval_llm_candidates.md`](samples/probe_eval_llm_candidates.md) |
  | Claude | Claude | **22** | 18 (1 give-away) | 19 | [`probe_eval_claude_llm_candidates.md`](samples/probe_eval_claude_llm_candidates.md) |

  **The tree did not recover more points than the generic question in any run.** Claude-played candidates
  tell an open "what else?" everything they know, while a targeted follow-up narrows the reply to one
  topic. The tree did beat one-shot (it never gave an answer away), and with Claude its questions build on
  the candidate's own words ("आपने रसीद देखने की बात कही…"). The cost was 3 LLM calls per follow-up. One
  run per setting, 13 fictional cases, and LLM candidates are not real people, so small differences may be
  noise. The Claude runs also showed the checklist's key phrases ticking 2 points the candidate did not
  know ("नियम", "डुप्लीकेट" used in passing); those are not credited.
- Live interviews (`--interactive`): an empty line is treated as *no answer*
  (sent with confidence 0, so the Interviewer asks the candidate to repeat; nothing
  is put in their mouth). Ctrl-D or Ctrl-C ends the session: the findings so far
  are kept and the report lists the rest as "Not asked (candidate ended the
  session)". The question in progress is recorded as *interrupted* with the answers
  already given and the last reliable grade (or "Not finished" if none was graded);
  only the questions after it are listed as not asked.
- The scenario question ("income ₹2,40,000 — is this family eligible?") grades the
  पात्र / पात्र नहीं conclusion as a second item, and the critic's depth score (2 vs 1) for it rests on
  the question's structure, not on the drafter's "scenario" label.
- The report never shows a prompted answer as plain "correct": the Summary has a
  *First answer* and a *Final* column, and each question says how the verdict was
  reached ("first answer partly correct → follow-up (it described the missing item) →
  correct"). A list follow-up describes the missing document, so it counts as prompting
  (as does the optional confirmation request, when switched on).
- The system assesses factual knowledge only (not accent, manner or personality)
  and makes no hiring decision.

## Project layout

```
hia/
  agents/      librarian, researcher, verifier, critic, curator, planner, interviewer, reader,
               candidate, prompts, context (shared run context)
  graphs/      ingest.py, research.py, prepare.py, interview.py   (LangGraph StateGraphs)
  llm/         base.py (interface + guards), offline.py, claude.py, openai_compat.py
  tools/       numbers.py (Indian number parser), factbank.py, retrieval.py, corpus.py,
               sources.py (local repository + allowlisted web fetch)
  bus.py       message bus (channel + trace + coordination summary)
  permissions.py  who may read / write the fact bank
  disclaimer.py   fictional vs real data banner
  live.py      chat-driven interview for the UI
  diagrams.py  Mermaid export of the four graphs
  report.py    English report
  eval.py      fictional development set + one-way ablation
  benchmark.py real-policy benchmark (Verifier only)
  cli.py       entry point
app/           Streamlit UI (local-only, 127.0.0.1)
data/          fictional demo corpus + data/benchmark/ and data/repository/real/ (real public documents)
tests/         offline tests
samples/       generated reports, trace, eval_results.md, benchmark_real.md
docs/diagrams/ generated Mermaid diagrams + overview.md / overview.png
docs/ROADMAP.md  next steps and how this maps to the final report
docs/REPORT_NOTES.md  planned → built → why, for the design-evolution section
```

## Limitations and next steps

See *What works and what is missing* at the top, and [`docs/ROADMAP.md`](docs/ROADMAP.md)
for the plan. The most important gaps for the capstone report:
- an independently labelled evaluation set, with LLM-mode results and a single-prompt baseline;
- a larger real data set, which needs OCR for scanned Hindi PDFs and a search API;
- a vector database once the bank is large enough;
- the dispute and correction flow, which would make human corrections part of long-term memory.

Add a `LICENSE` file before publishing.

> ⚠️ Reminder: the main demo data (circulars, figures, schemes, postings, candidate
> answers and evaluation labels) is **fictional** ([`data/DISCLAIMER.md`](data/DISCLAIMER.md)).
> The real-data folders are listed at the top of this README. Nothing here is legal or
> eligibility advice, and the system makes no hiring decision.
