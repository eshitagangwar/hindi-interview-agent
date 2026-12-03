> Main demo data is fictional; data/benchmark/ and data/repository/real/ are real public documents; see [data/DISCLAIMER.md](../../data/DISCLAIMER.md).

### Workflow 1 · research → fact bank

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
