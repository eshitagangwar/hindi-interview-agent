"""Workflow 0 — ingest a document repository into the catalogue.

    next_doc ─▶ read (Librarian) ─┬─ circular / press note ─▶ extract_circular ─┬─ checks pass ─▶ catalogue ─▶ next_doc
        ▲                         ├─ job posting ─────────▶ extract_posting ───┤
        │                         └─ irrelevant ─▶ skip ─┐                     └─ problems ─▶ reject ─┐
        └────────────────────────────────────────────────┴────────────────────────────────────────────┘

The catalogue is <store>/corpus/circulars/*.json and <store>/corpus/postings/*.json,
in exactly the shapes of data/circulars and data/postings. Ingest never
publishes a fact: `research` then reads the catalogued circulars, and every
fact goes through the Researcher → Verifier → fact bank pipeline as usual. A
catalogued posting is a job you can `prepare` and be interviewed on.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from ..agents import RunContext
from ..agents.librarian import LibrarianAgent
from ..tools.sources import RawDocument

NODE_OWNERS = {"next_doc": "controller", "read": "librarian", "extract_circular": "librarian",
               "extract_posting": "librarian", "catalogue": "controller", "reject": "controller",
               "skip": "controller"}


def corpus_dirs(store_dir: Path) -> tuple[Path, Path]:
    return store_dir / "corpus" / "circulars", store_dir / "corpus" / "postings"


class IngestState(TypedDict, total=False):
    docs: list[RawDocument]
    i: int
    read: dict
    record: dict | None
    problems: list[str]
    catalogued: list[dict]
    rejected: list[dict]
    skipped: list[str]


def build_ingest_graph(ctx: RunContext, curated_ids: set[str]):
    librarian, bus = LibrarianAgent(ctx), ctx.bus
    circ_dir, post_dir = corpus_dirs(ctx.store_dir)

    def doc(state: IngestState) -> RawDocument:
        return state["docs"][state["i"]]

    def task(state: IngestState) -> str:
        return f"ingest:{doc(state).doc_id}"

    def next_doc(state: IngestState) -> IngestState:
        return {"read": {}, "record": None, "problems": []}

    def route_next(state: IngestState) -> str:
        return "done" if state["i"] >= len(state["docs"]) else "read"

    def read(state: IngestState) -> IngestState:
        d = doc(state)
        r = librarian.read(d)
        bus.send(librarian.name, "controller", "classify", f"{d.doc_id}: {r['type']} (read from {r['read_by']})",
                 task=task(state), doc=d.doc_id, type=r["type"], read_by=r["read_by"])
        return {"read": r}

    def route_type(state: IngestState) -> str:
        t = state["read"]["type"]
        return {"circular": "extract_circular", "press_note": "extract_circular",
                "posting": "extract_posting"}.get(t, "skip")

    def extract_circular(state: IngestState) -> IngestState:
        rec, problems = librarian.circular(doc(state), state["read"]["meta"])
        if rec and rec["circular_id"] in curated_ids:
            problems = [*problems, f"{rec['circular_id']} is already in the curated data/circulars"]
        return {"record": rec, "problems": problems}

    def extract_posting(state: IngestState) -> IngestState:
        rec, problems = librarian.posting(doc(state), state["read"]["meta"])
        return {"record": rec, "problems": problems}

    def route_check(state: IngestState) -> str:
        return "reject" if state["problems"] else "catalogue"

    def catalogue(state: IngestState) -> IngestState:
        rec, kind = state["record"], state["read"]["type"]
        if kind == "posting":
            path = post_dir / f"{rec['posting_id']}.json"
            what = f"job posting '{rec['posting_id']}' ({len(rec['duties'])} duties) — ready for prepare/interview"
        else:
            path = circ_dir / f"{rec['circular_id']}.json"
            n = sum(len(p["passages"]) for p in rec["pages"])
            what = f"{rec['doc_type']} {rec['circular_id']} ({n} passages) — facts still need research + Verifier"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        bus.send("controller", "catalogue", "catalogue", f"{doc(state).doc_id}: {what}", task=task(state),
                 reply_to=bus.latest("controller", task(state), kinds=("classify",)), path=str(path))
        return {"catalogued": [*state.get("catalogued", []), {"doc": doc(state).doc_id, "kind": kind,
                                                               "path": str(path)}],
                "i": state["i"] + 1}

    def reject(state: IngestState) -> IngestState:
        why = "; ".join(state["problems"])
        hint = "" if ctx.llm.enabled else " (add front matter, or set an LLM key so the Librarian can read it)"
        bus.send("controller", librarian.name, "reject", f"{doc(state).doc_id}: {why}{hint}", task=task(state),
                 reply_to=bus.latest("controller", task(state), kinds=("classify",)), problems=state["problems"])
        return {"rejected": [*state.get("rejected", []), {"doc": doc(state).doc_id, "problems": state["problems"]}],
                "i": state["i"] + 1}

    def skip(state: IngestState) -> IngestState:
        bus.send("controller", "catalogue", "skip", f"{doc(state).doc_id}: not relevant to the schemes",
                 task=task(state), reply_to=bus.latest("controller", task(state), kinds=("classify",)))
        return {"skipped": [*state.get("skipped", []), doc(state).doc_id], "i": state["i"] + 1}

    g = StateGraph(IngestState)
    for name, fn in [("next_doc", next_doc), ("read", read), ("extract_circular", extract_circular),
                     ("extract_posting", extract_posting), ("catalogue", catalogue), ("reject", reject),
                     ("skip", skip)]:
        g.add_node(name, fn)
    g.add_edge(START, "next_doc")
    g.add_conditional_edges("next_doc", route_next, {"read": "read", "done": END})
    g.add_conditional_edges("read", route_type, {"extract_circular": "extract_circular",
                                                 "extract_posting": "extract_posting", "skip": "skip"})
    for name in ("extract_circular", "extract_posting"):
        g.add_conditional_edges(name, route_check, {"catalogue": "catalogue", "reject": "reject"})
    for name in ("catalogue", "reject", "skip"):
        g.add_edge(name, "next_doc")
    return g.compile()


def run_ingest(ctx: RunContext, docs: list[RawDocument], curated_ids: set[str]) -> IngestState:
    ctx.bus.section("WORKFLOW 0 · ingest repository → catalogue",
                    "librarian classifies and extracts each document → rules check it → circulars go to "
                    "research, postings become interviewable jobs")
    graph = build_ingest_graph(ctx, curated_ids)
    return graph.invoke({"docs": docs, "i": 0, "catalogued": [], "rejected": [], "skipped": []},
                        config={"recursion_limit": 10 + 6 * max(1, len(docs))})
