> Main demo data is fictional; data/benchmark/ and data/repository/real/ are real public documents; see [data/DISCLAIMER.md](../../data/DISCLAIMER.md).

### Workflow 3 · interview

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
