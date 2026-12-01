# Hindi Interview Agent

A Python application for the capstone's four agent roles and two workflows. It prepares evidence-grounded Hindi questions for welfare field-officer roles, conducts a typed interview, and exports an English report with original Hindi quotes and policy citations.

The included Sakhi program, district, circulars, postings and candidate answers are fictional. The demo uses six policy versions covering five topics and prepares ten questions. Its policy reference date is August 1, 2026.

## Quick start

Use Python 3.11 or newer. Open a terminal in the extracted `hindi_interview_agent` folder.

```bash
python -m hindi_agent demo
```

The default demo needs no installation, API key, model download or network access. On Windows, `py -3` can replace `python`.

It creates two separate SQLite files under `runs/state/` and these reports:

- `runs/demo/retrieval_on/report.json` and `report.md`
- `runs/demo/retrieval_off/report.json` and `report.md`

The enabled run confirms the candidate's superseded INR 120,000 answer and cites the applicable INR 150,000 rule. The disabled run uses the same saved questions and responses, then records unverified findings with empty citations. Captured synthetic reports are also included in `examples/`.

## Run an interview yourself

```bash
python -m hindi_agent ingest data/synthetic_corpus.json --synthetic
python -m hindi_agent prepare --posting data/posting.json --as-of 2026-08-01 --count 10
```

Copy the returned `plan_id` and run:

```bash
python -m hindi_agent interview --plan YOUR_PLAN_ID
```

Type Hindi answers. `/stop` ends the session and exports the report. For a confirmation request, type `हाँ`, `हां`, `yes`, or repeat the original response. Corrected answers are checked again. Interviews end after coverage, 20 minutes, or candidate withdrawal.

Individual operations support resumable sessions and retry handling:

```bash
python -m hindi_agent start --plan YOUR_PLAN_ID
python -m hindi_agent next YOUR_SESSION_ID
python -m hindi_agent answer YOUR_SESSION_ID --text "₹१,५०,०००" --event-id response-001 --revision 0
python -m hindi_agent report YOUR_SESSION_ID --output runs/my-report
```

Use the revision returned by `next`. Reuse an event ID only for retries of the identical response. Add `--transcript-confidence 0.7` to exercise the transcript clarification path. The initial 0.85 threshold needs calibration with a chosen speech provider. Audio capture and speech-to-text are future integration work.

## Architecture

| Role | Implementation |
|---|---|
| Research agent | Controlled fetching, source extraction and proposed-fact staging in `research.py`. |
| Question curator | JD topic ranking, three retrieval attempts, reference selection and ToT in `curator.py`. |
| Verifier and critic | Source gates, question rubric and answer checking in `verifier.py`. |
| Interview agent | Session state, confirmations, follow-ups and stopping rules in `interview.py`. Report assembly uses `report.py`. |
| Application controller | Routing, publication and persistence boundaries in `controller.py`. |

Flow 1 grounds the corpus. Flow 2 prepares questions and conducts interviews. These implement the original loops A, B and C.

```mermaid
flowchart TD
    A["Official Hindi sources"] --> B["Researcher stages facts"]
    B --> C["Verifier checks source passages"]
    C --> D["Controller publishes versioned fact bank"]
    D --> E["Curator retrieves applicable evidence"]
    F["JD and ranked duties"] --> E
    E --> G["Curator and critic select questions"]
    G --> H["Questions with pinned references"]
    H --> I["Interviewer captures Hindi answer"]
    I --> J["Verifier checks claims"]
    J -->|Clarify or confirm| I
    J --> K["English report with quotes and citations"]
```

SQLite is the initial storage choice. Approved source and fact records are immutable. Version resolution uses jurisdiction, publication/effective dates and explicit supersession links. It loads a rule's full history even when search returns only an old circular. Conflicts become uncovered topics.

Embeddings are cached in memory and searched by cosine similarity over the scoped corpus. The curator uses a read-only evidence connection. Source versions are copied into each question plan and session. Later amendments do not change an ongoing interview's references.

Candidate responses live in the separate session database. Transactions, event IDs and optimistic revisions protect publication and session updates from partial writes and retries. Worker models receive evidence payloads and no filesystem, browsing, delegation or code-execution tools.

## Execution modes and validation

| Mode | Behavior | Validation completed |
|---|---|---|
| Default offline | Reviewed concept vectors, fixture questions, scenario templates and conservative answer checks. | End-to-end CLI runs and automated tests. |
| CrewAI | Four role workers for extraction, drafting, critic review, semantic assessment and report translation. | Mock model contract tests. Live provider calls require your model and credentials. |
| E5 through LangChain | `intfloat/multilingual-e5-base` with prefixes, normalized vectors and token-limit checks. | Mock embedding contract tests. Full weights and live retrieval evaluation require network access. |
| MCP | Read-only fact search, fact lookup, policy resolution and branch inspection. | Actual installed SDK tool registration and invocation tests. |

The offline checker recognizes a limited number grammar and exact reviewed consent/residence aliases. Complex or qualified responses trigger clarification. Offline English translations cover the fixture phrases. Other answers retain the original quote with a translation-unavailable message. CrewAI mode supplies semantic checking and translation.

## Optional E5 retrieval

Create a virtual environment, then install:

```bash
python -m pip install -e ".[retrieval]"
```

Select a numeric cutoff using labeled English/Hindi queries:

```bash
python -m hindi_agent --encoder e5 --threshold YOUR_CALIBRATED_CUTOFF prepare --posting data/posting.json --as-of 2026-08-01
```

Replace the cutoff placeholder with a number between 0 and 1. The concept encoder's 0.45 cutoff is specific to its fixture vectors. E5 may download model weights. Query and passage inputs receive their respective prefixes. Inputs exceeding 512 tokens are rejected for re-segmentation and review, avoiding silent loss of exceptions.

## Optional CrewAI workers

```bash
python -m pip install -e ".[llm]"
```

Set provider credentials and `HINDI_AGENT_MODEL` in your shell. `.env.example` shows the variable names. The application does not load that template automatically.

Bash example:

```bash
export HINDI_AGENT_MODEL="openai/YOUR_MODEL_NAME"
export OPENAI_API_KEY="YOUR_KEY"
python -m hindi_agent --backend crewai prepare --posting data/posting.json --as-of 2026-08-01
```

PowerShell example:

```powershell
$env:HINDI_AGENT_MODEL="openai/YOUR_MODEL_NAME"
$env:OPENAI_API_KEY="YOUR_KEY"
python -m hindi_agent --backend crewai prepare --posting data/posting.json --as-of 2026-08-01
```

The model is an explicit deployment choice. Provider calls may incur charges. The application validates model JSON, evidence IDs and verbatim candidate quotes. Numeric disagreement between deterministic checks and model findings triggers human review.

Both global flags can be supplied before a command:

```bash
python -m hindi_agent --backend crewai --encoder e5 --threshold YOUR_CALIBRATED_CUTOFF prepare --posting data/posting.json --as-of 2026-08-01
```

## Research and human review

```bash
python -m hindi_agent --backend crewai research --url YOUR_OFFICIAL_DOCUMENT_URL --source-id YOUR_CIRCULAR_ID --scheme YOUR_SCHEME --jurisdiction YOUR_DISTRICT --effective-date YYYY-MM-DD --published-date YYYY-MM-DD
```

Use direct HTTPS text or text-extractable PDF URLs under `.gov.in` or `.nic.in`. The fetcher rejects redirects and limits downloads to 2 MB. Install `python -m pip install -e ".[pdf]"` for PDF extraction. Scanned PDFs need OCR and review before import. Source URL selection is explicit. Autonomous web discovery is future integration work.

`ingest` accepts a JSON source/fact bundle following `data/synthetic_corpus.json`. Preserve original pages and citations. `--synthetic` attests that synthetic fixture annotations have been reviewed. Official records require semantic verification or enter pending human review.

```bash
python -m hindi_agent review
python -m hindi_agent review-decision --fact YOUR_PENDING_FACT_ID --decision approve --reason "Checked the original passage, conditions and policy dates."
```

Use `--decision reject` to reject a proposal. Human approval preserves deterministic source-integrity checks. A quote or number failing those checks needs a corrected record under a new version ID. Policy conflicts remain unresolved until the applicability or replacement relationship is clarified.

## Read-only MCP server

```bash
python -m pip install -e ".[mcp]"
python -m hindi_agent.mcp_server --policy-db runs/state/policy.db
```

Configure an MCP client to launch that command through stdio. Tools are `search_evidence`, `get_fact`, `resolve_rule` and `get_branches`. The current MCP search tool uses and identifies the concept encoder. The CLI independently supports E5. The application database persists state, and MCP provides read-only access to selected records.

## ToT and guardrails

Scenario preparation uses beam width two, up to three children per node, depth three, at most 15 evaluated nodes and a 20-second topic budget. Branches preserve parent IDs and prior choices. The depths choose an angle, refine candidate information and produce the final question.

The critic scores relevance, coverage, Hindi clarity and answerability from 0 to 2. A complete question needs at least 6/8 with no zero category. Evidence failures are pruned before ranking. Ties prefer higher totals, then shorter questions. Valid distinct angles are retained. A verified direct question can serve as fallback within the remaining budget. Otherwise, coverage is marked incomplete.

Offline scenario generation and scoring use reviewed templates. CrewAI mode generates and critiques alternative text. Evaluate live model quality against a reviewed single-draft baseline before drawing conclusions about ToT's benefits.

```bash
python -m hindi_agent branches YOUR_PLAN_ID
```

Candidate discrepancies require confirmation. Unclear transcripts trigger correction before assessment. Two exhausted clarification attempts produce an unverified finding. Behavioral answers are recorded for a person to interpret. The report supports human judgment and includes unassessed questions when an interview ends early.

## Tests and evaluation

```bash
python -m unittest discover -s tests -v
python -m hindi_agent.evaluate --output runs/evaluation.json
```

The included test suite has 45 tests. Tests exercise normal CLI commands, version history, pinned references, multilingual numeric forms, clarification, confirmation, ToT limits, read-only access, transaction rollback, human review, event retries and stale revisions. LLM and embedding contract tests use fake outputs. The optional MCP SDK is exercised directly when installed.

`evaluate` measures status agreement and uncertainty handling over nine synthetic income-rule cases, with reference retrieval and checker timing. These are regression fixtures. A larger reviewed dataset is required to assess the proposed 95% accuracy, uncertainty and language-consistency targets and 100% groundedness target.

For capstone work, use public, synthetic or anonymized information. Included examples contain synthetic data only.

## Integration references

- https://huggingface.co/intfloat/multilingual-e5-base
- https://docs.crewai.com/en/concepts/agents
- https://docs.langchain.com/oss/python/integrations/embeddings/sentence_transformers
- https://github.com/modelcontextprotocol/python-sdk
