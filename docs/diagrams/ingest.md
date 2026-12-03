> Main demo data is fictional; data/benchmark/ and data/repository/real/ are real public documents; see [data/DISCLAIMER.md](../../data/DISCLAIMER.md).

### Workflow 0 · ingest a document repository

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
