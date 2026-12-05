"""Workflow 1 — build the fact bank.

    next_passage ─▶ propose (Researcher) ─▶ verify (Verifier) ─┬─ ok ──▶ publish ─▶ next_passage
         ▲               ▲                                      ├─ retryable ─▶ retry ─┘
         │               └──── reason + strategy hint ──────────┤   (≤ max_research_attempts proposals)
         └──────────── drop / skip ◀──── terminal reason ───────┘

The reflection loop is real: a retryable rejection comes with a strategy hint
(e.g. "isolate the clause that names the topic") and the Researcher re-reads
the passage that way. A terminal rejection (the source hedges, gives a range,
lacks metadata, ...) drops the passage at once, and so does a retry that
produces exactly the same proposal again — asking twice adds nothing.

The bus is the channel: the Verifier reads the proposal from its latest
`propose` message, and the Researcher reads the reason and hint from its
latest `reject` message (task_id "research:<pid>"). Only the `publish` node
holds the fact-bank writer (role research_controller); see hia/permissions.py.
"""

from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from ..agents import ResearcherAgent, RunContext, VerifierAgent
from ..agents.verifier import STRATEGY_TEXT, _fmt, retry_hint
from ..models import Fact, Passage


class ResearchState(TypedDict, total=False):
    passages: list[Passage]
    i: int
    attempt: int
    feedback: str
    hint: str | None          # strategy the Verifier suggests for a re-read; None = terminal
    proposal: dict | None
    previous: dict | None     # the rejected proposal, to spot a retry that changes nothing
    ok: bool
    published: list[str]
    rejected: list[dict]
    skipped: list[str]
    review_queue: list[dict]


# Which party owns each node; used for the trace and the Mermaid diagrams.
NODE_OWNERS = {"next_passage": "controller", "propose": "researcher", "verify": "verifier",
               "retry": "controller", "publish": "controller", "drop": "controller", "skip": "controller"}


def task_of(p: Passage) -> str:
    return f"research:{p.pid}"


def describe_event(event: str, fact: Fact, other: Fact | None) -> tuple[str, str, str]:
    """Turn a FactBank.add() event into (receiver, kind, summary) for the message bus."""
    fid, oid = fact.fact_id, (other.fact_id if other else None)
    if event == "new":
        return "factbank", "publish", f"{fid} = {fact.display_value()} {fact.unit} [{fact.jurisdiction}]"
    if event == "already_stored":
        return "factbank", "publish", f"{fid} already in bank from a previous run; unchanged"
    if event == "updated":
        return "factbank", "publish", (f"{fid} re-extracted with a new value "
                                       f"({other.display_value()} → {fact.display_value()}); replaced in place")
    if event == "corroborates":
        return "factbank", "publish", f"{fid} restates {oid} ({fact.display_value()}); added as a citation"
    if event == "reissues":
        return "factbank", "publish", (f"{fid} is newer than {oid} and re-issues the same value "
                                       f"({fact.display_value()}); {fid} is now the cited source, old kept")
    if event == "supersedes":
        return "factbank", "publish", (f"{fid} supersedes {oid} ({other.display_value()} → "
                                       f"{fact.display_value()}, {fact.supersession_basis}); old kept")
    if event == "resolves_conflict":
        return "factbank", "publish", (f"{fid} is newer than the conflicting facts; "
                                       f"conflict resolved, {fact.display_value()} is current")
    if event == "superseded_on_arrival":
        return "factbank", "publish", f"{fid} stored as superseded by {oid}"
    if event == "conflict":
        return "reviewer", "escalate", f"{fid} conflicts with {oid} (same date); topic blocked until review"
    # needs_review
    why = f"disagrees with {oid}" if oid else "has no official source"
    return "reviewer", "escalate", f"{fid} from a {fact.doc_type} {why}; sent to review, not published"


def _same_reading(a: dict, b: dict) -> bool:
    """Two proposals that would get the same verdict (same topic, value, items, evidence)."""
    keys = ("topic", "value", "items", "evidence_hi")
    return all(a.get(k) == b.get(k) for k in keys)


def build_research_graph(ctx: RunContext):
    researcher, verifier, bus = ResearcherAgent(ctx), VerifierAgent(ctx), ctx.bus
    controller = "controller"

    def next_passage(state: ResearchState) -> ResearchState:
        return {"attempt": 0, "feedback": "", "hint": None, "proposal": None, "previous": None}

    def route_next(state: ResearchState) -> str:
        return "done" if state["i"] >= len(state["passages"]) else "propose"

    def propose(state: ResearchState) -> ResearchState:
        p, task, n = state["passages"][state["i"]], task_of(state["passages"][state["i"]]), state["attempt"] + 1
        # On a retry, the Researcher reads the Verifier's rejection from its inbox on the bus.
        rejection = bus.latest(researcher.name, task, kinds=("reject",)) if state["attempt"] else None
        feedback = rejection.payload["reason"] if rejection else ""
        strategy = (rejection.payload["hint"] if rejection else None) or "whole_passage"
        proposal = researcher.propose(p, state["attempt"], feedback, strategy)
        if proposal is None:
            bus.send(researcher.name, controller, "skip", f"{p.pid}: no checkable fact", task=task, attempt=n)
            return {"proposal": None}
        shown = ("(no figure found)" if proposal["kind"] == "number" and proposal["value"] is None else
                 f"{_fmt(proposal['value'])} {proposal.get('unit', '')}".strip()
                 if proposal["kind"] == "number" else proposal["items"])
        note = f"attempt {state['attempt'] + 1}"
        if state["attempt"]:
            note += f", {STRATEGY_TEXT[strategy]}"
        if proposal.get("evidence_hi"):
            note += f"; evidence: “{proposal['evidence_hi']}”"
        note += ctx.llm.tag(proposal["decided_by"])  # " [by claude]" / " [by offline (fallback)]" in LLM mode
        bus.send(researcher.name, verifier.name, "propose", f"{p.pid} [{proposal['topic']}] = {shown} ({note})",
                 task=task, reply_to=rejection, attempt=n, pid=p.pid, topic=proposal["topic"], strategy=strategy,
                 evidence_hi=proposal.get("evidence_hi", ""), proposal=proposal, decided_by=proposal["decided_by"],
                 source_version={"circular_id": p.circular_id, "effective_date": p.effective_date})
        return {"proposal": proposal}

    def route_proposal(state: ResearchState) -> str:
        if state["proposal"] is None:
            return "skip"
        if state.get("previous") is not None and _same_reading(state["proposal"], state["previous"]):
            return "drop"  # the re-read changed nothing, so the verdict cannot change either
        return "verify"

    def verify(state: ResearchState) -> ResearchState:
        p, task = state["passages"][state["i"]], task_of(state["passages"][state["i"]])
        request = bus.latest(verifier.name, task, kinds=("propose",))  # the Verifier reads its inbox
        proposal = request.payload["proposal"]
        ok, reason = verifier.check_fact(proposal, p)
        verdict = {"ok": ok, "reason": reason}
        if ok:
            bus.send(verifier.name, controller, "approve", f"{p.pid}: {reason}",
                     reply_to=request, attempt=request.attempt, verdict=verdict)
            return {"ok": True, "feedback": "", "hint": None}
        hint = retry_hint(reason)
        if hint == proposal["strategy"]:
            hint = None  # that strategy was just tried; nothing new to suggest
        advice = f" → retry with {STRATEGY_TEXT[hint]}" if hint else " → terminal (a re-read cannot fix the source)"
        bus.send(verifier.name, researcher.name, "reject", f"{p.pid}: {reason}{advice}",
                 reply_to=request, attempt=request.attempt, reason=reason, hint=hint, verdict=verdict)
        return {"ok": False, "feedback": reason, "hint": hint}

    def route_verdict(state: ResearchState) -> str:
        if state["ok"]:
            return "publish"
        if state["hint"] and state["attempt"] + 1 < ctx.settings.max_research_attempts:
            return "retry"
        return "drop"

    def retry(state: ResearchState) -> ResearchState:
        return {"attempt": state["attempt"] + 1, "previous": state["proposal"]}

    def publish(state: ResearchState) -> ResearchState:
        p, prop = state["passages"][state["i"]], state["proposal"]
        fact = Fact(
            fact_id=f"{p.circular_id}:{p.pid}",
            scheme=p.scheme, topic=prop["topic"], kind=prop["kind"], unit=prop["unit"],
            circular_id=p.circular_id, page=p.page, pid=p.pid, effective_date=p.effective_date,
            quote_hi=p.text_hi, quote_en=p.text_en, value=prop["value"], items=prop["items"],
            jurisdiction=p.jurisdiction, doc_type=p.doc_type, supersedes=p.supersedes,
        )
        approval = bus.latest(controller, task_of(p), kinds=("approve",))
        event, other = ctx.bank_writer("research_controller").add(fact)  # the only fact-bank write
        review = list(state.get("review_queue", []))
        fid, oid = fact.fact_id, (other.fact_id if other else None)
        if event in ("conflict", "needs_review"):
            review.append({"event": event, "new": fid, "existing": oid})
        receiver, kind, summary = describe_event(event, fact, other)
        bus.send(controller, receiver, kind, summary, reply_to=approval, event=event, fact_id=fid,
                 source_version={"circular_id": fact.circular_id, "effective_date": fact.effective_date})
        return {"published": [*state.get("published", []), fid], "review_queue": review, "i": state["i"] + 1}

    def drop(state: ResearchState) -> ResearchState:
        p = state["passages"][state["i"]]
        n = state["attempt"] + 1
        if state.get("previous") is not None and state["proposal"] and _same_reading(state["proposal"], state["previous"]):
            why = "the re-read gave the same proposal"
        elif state.get("hint"):
            why = "retry limit reached"
        else:
            why = "terminal reason"
        # Not a reply: the rejection went to the Researcher, so the controller only cites it.
        last = bus.latest(researcher.name, task_of(p), kinds=("reject",))
        after = f" (after {last.msg_id})" if last else ""
        bus.send(controller, "factbank", "drop",
                 f"{p.pid} excluded after {n} attempt{'s' if n > 1 else ''} ({why}){after}: {state['feedback']}",
                 task=task_of(p), attempt=n, why=why, reason=state["feedback"],
                 caused_by=last.msg_id if last else None)
        rejected = [*state.get("rejected", []),
                    {"pid": p.pid, "reason": state["feedback"], "attempts": n, "why_dropped": why}]
        return {"rejected": rejected, "i": state["i"] + 1}

    def skip(state: ResearchState) -> ResearchState:
        p = state["passages"][state["i"]]
        return {"skipped": [*state.get("skipped", []), p.pid], "i": state["i"] + 1}

    g = StateGraph(ResearchState)
    for name, fn in [("next_passage", next_passage), ("propose", propose), ("verify", verify),
                     ("retry", retry), ("publish", publish), ("drop", drop), ("skip", skip)]:
        g.add_node(name, fn)
    g.add_edge(START, "next_passage")
    g.add_conditional_edges("next_passage", route_next, {"propose": "propose", "done": END})
    g.add_conditional_edges("propose", route_proposal, {"verify": "verify", "skip": "skip", "drop": "drop"})
    g.add_conditional_edges("verify", route_verdict, {"publish": "publish", "retry": "retry", "drop": "drop"})
    g.add_edge("retry", "propose")
    for name in ("publish", "drop", "skip"):
        g.add_edge(name, "next_passage")
    return g.compile()


def research_step_limit(settings, n_passages: int) -> int:
    """LangGraph recursion_limit sized from the caps, so a large corpus never aborts the run.

    Worst case per passage: next_passage, then (propose, verify) per attempt with a
    retry node between attempts, then publish/drop/skip.
    """
    attempts = max(1, settings.max_research_attempts)
    per_passage = 1 + 2 * attempts + (attempts - 1) + 1
    return n_passages * per_passage + 10


def run_research(ctx: RunContext, passages: list[Passage]) -> ResearchState:
    ctx.bus.section("WORKFLOW 1 · research → fact bank",
                    "researcher proposes a fact → verifier checks it against the passage → "
                    "controller publishes, or the researcher re-reads, or the passage is dropped")
    graph = build_research_graph(ctx)
    state = graph.invoke(
        {"passages": passages, "i": 0, "published": [], "rejected": [], "skipped": [], "review_queue": []},
        config={"recursion_limit": research_step_limit(ctx.settings, len(passages))},
    )
    ctx.bank_writer("research_controller").save()  # also writes store/review_queue.json for the reviewer
    return state
