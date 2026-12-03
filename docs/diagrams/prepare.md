> Main demo data is fictional; data/benchmark/ and data/repository/real/ are real public documents; see [data/DISCLAIMER.md](../../data/DISCLAIMER.md).

### Workflow 2 · prepare a cited question set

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
