"""Workflow 0 — ingest a document repository into the catalogue.

    next_doc ─▶ read (Librarian) ─┬─ circular / press note ─▶ extract_circular ─┬─ checks pass ─▶ catalogue ─▶ next_doc
        ▲  │                      ├─ job posting ─────────▶ extract_posting ───┤
        │  │                      └─ irrelevant ─▶ skip ─┐                     ├─ problems ─▶ reject ─┐
        │  └─ same file already catalogued ─▶ duplicate ─┤                     └─ number already catalogued ─▶ duplicate
        └────────────────────────────────────────────────┴────────────────────────────────────────────┘

Duplicates: every record keeps the SHA-256 of its original file. A file seen
before is skipped before the Librarian reads it (no LLM call, nothing to
re-research). A different file with a circular number or job id already in the
catalogue (the same circular as PDF and Word, or a second copy) is skipped too,
naming the file it duplicates; a changed version of the *same* file replaces
its record.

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
from ..config import DATA_DIR
from ..agents.librarian import LibrarianAgent
from ..tools.sources import RawDocument

NODE_OWNERS = {"next_doc": "controller", "read": "librarian", "extract_circular": "librarian",
               "extract_posting": "librarian", "catalogue": "controller", "reject": "controller",
               "skip": "controller", "duplicate": "controller"}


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
    duplicates: list[dict]
    duplicate_of: str


def build_ingest_graph(ctx: RunContext, curated_ids: set[str]):
    librarian, bus = LibrarianAgent(ctx), ctx.bus
    circ_dir, post_dir = corpus_dirs(ctx.store_dir)

    def existing() -> dict[str, dict]:
        """Catalogued records by path: {"id", "kind", "sha256", "source"} (read fresh: the batch adds to it)."""
        out = {}
        for kind, folder, key in (("circular", circ_dir, "circular_id"), ("posting", post_dir, "posting_id")):
            for path in folder.glob("*.json") if folder.exists() else []:
                try:
                    rec = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                out[str(path)] = {"id": rec.get(key, path.stem), "kind": kind, "sha256": rec.get("sha256", ""),
                                  "source": rec.get("source", "")}
        return out

    seen_path = ctx.store_dir / "corpus" / "duplicates.json"  # fingerprints of files found to be duplicates

    def seen_duplicates() -> dict[str, dict]:
        try:
            return json.loads(seen_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    def file_name(d: RawDocument) -> str:
        return Path(d.source).name if "://" not in d.source else d.source

    def same_source(rec_source: str, d: RawDocument) -> bool:
        return rec_source.startswith(f"INGESTED from {d.source}")

    def doc(state: IngestState) -> RawDocument:
        return state["docs"][state["i"]]

    def task(state: IngestState) -> str:
        return f"ingest:{doc(state).doc_id}"

    def next_doc(state: IngestState) -> IngestState:
        if state["i"] >= len(state["docs"]):
            return {"read": {}, "record": None, "problems": [], "duplicate_of": ""}
        d = doc(state)
        seen = next((r for r in existing().values() if d.sha256 and r["sha256"] == d.sha256), None)
        dup = f"unchanged — this exact file is already catalogued as {seen['kind']} {seen['id']}" if seen else ""
        old = seen_duplicates().get(d.sha256) if d.sha256 and not dup else None
        if old and any(r["kind"] == old.get("kind") and r["id"] == old.get("id") for r in existing().values()):
            dup = f"unchanged — {old['reason']}"  # still a duplicate of a record that is still there
        return {"read": {}, "record": None, "problems": [], "duplicate_of": dup}

    def route_next(state: IngestState) -> str:
        if state["i"] >= len(state["docs"]):
            return "done"
        return "duplicate" if state.get("duplicate_of") else "read"

    def already_catalogued(kind: str, rec_id: str, d: RawDocument) -> str:
        """Why `rec_id` is a duplicate, or "" (a changed version of the same file may replace its record)."""
        for path, r in existing().items():
            if r["kind"] == kind and r["id"] == rec_id and not same_source(r["source"], d):
                src = r["source"].removeprefix("INGESTED from ").split(" (converted", 1)[0]
                return (f"{kind} {rec_id} is already catalogued from {Path(src).name if '://' not in src else src}"
                        f" — delete {Path(path).name} from the catalogue to replace it")
        return ""

    def duplicate(state: IngestState) -> IngestState:
        d, why = doc(state), state["duplicate_of"]
        if d.sha256 and not why.startswith("unchanged"):  # remember it: next time it is skipped unread
            rec, kind = state["record"] or {}, state["read"].get("type")
            seen = seen_duplicates()
            seen[d.sha256] = {"reason": why, "kind": "posting" if kind == "posting" else "circular",
                              "id": rec.get("posting_id") if kind == "posting" else rec.get("circular_id")}
            seen_path.parent.mkdir(parents=True, exist_ok=True)
            seen_path.write_text(json.dumps(seen, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        bus.send("controller", "catalogue", "duplicate", f"{file_name(d)}: {why}", task=task(state))
        return {"duplicates": [*state.get("duplicates", []), {"doc": file_name(d), "reason": why}],
                "i": state["i"] + 1}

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
        dup = already_catalogued("circular", rec["circular_id"], doc(state)) if rec and rec["circular_id"] else ""
        return {"record": rec, "problems": problems, "duplicate_of": dup}

    def extract_posting(state: IngestState) -> IngestState:
        rec, problems = librarian.posting(doc(state), state["read"]["meta"])
        dup = already_catalogued("posting", rec["posting_id"], doc(state)) if rec and rec["posting_id"] else ""
        if rec and rec["posting_id"] and (DATA_DIR / "postings" / f"{rec['posting_id']}.json").exists():
            dup = f"posting {rec['posting_id']} is already one of the built-in jobs in data/postings"
        return {"record": rec, "problems": problems, "duplicate_of": dup}

    def route_check(state: IngestState) -> str:
        if state["problems"]:
            return "reject"
        return "duplicate" if state.get("duplicate_of") else "catalogue"

    def catalogue(state: IngestState) -> IngestState:
        rec, kind = state["record"], state["read"]["type"]
        if kind == "posting":
            path = post_dir / f"{rec['posting_id']}.json"
            what = f"job posting '{rec['posting_id']}' ({len(rec['duties'])} duties) — ready for prepare/interview"
        else:
            path = circ_dir / f"{rec['circular_id']}.json"
            n = sum(len(p["passages"]) for p in rec["pages"])
            what = f"{rec['doc_type']} {rec['circular_id']} ({n} passages) — facts still need research + Verifier"
        if path.exists():
            what += " (replaces the earlier version of this file)"
        rec = {**rec, "sha256": doc(state).sha256}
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
                     ("skip", skip), ("duplicate", duplicate)]:
        g.add_node(name, fn)
    g.add_edge(START, "next_doc")
    g.add_conditional_edges("next_doc", route_next, {"read": "read", "duplicate": "duplicate", "done": END})
    g.add_conditional_edges("read", route_type, {"extract_circular": "extract_circular",
                                                 "extract_posting": "extract_posting", "skip": "skip"})
    for name in ("extract_circular", "extract_posting"):
        g.add_conditional_edges(name, route_check, {"catalogue": "catalogue", "reject": "reject",
                                                    "duplicate": "duplicate"})
    for name in ("catalogue", "reject", "skip", "duplicate"):
        g.add_edge(name, "next_doc")
    return g.compile()


def run_ingest(ctx: RunContext, docs: list[RawDocument], curated_ids: set[str]) -> IngestState:
    ctx.bus.section("WORKFLOW 0 · ingest repository → catalogue",
                    "librarian classifies and extracts each document → rules check it → circulars go to "
                    "research, postings become interviewable jobs")
    graph = build_ingest_graph(ctx, curated_ids)
    return graph.invoke({"docs": docs, "i": 0, "catalogued": [], "rejected": [], "skipped": [], "duplicates": []},
                        config={"recursion_limit": 10 + 6 * max(1, len(docs))})
