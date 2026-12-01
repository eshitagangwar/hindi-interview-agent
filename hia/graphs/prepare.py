"""Workflow 2 — curate a cited question set for one posting.

    plan ─▶ pick_topic ─▶ retrieve ─┬─ hit ─▶ draft (Curator) ─▶ critic ─┬─ best passes ─▶ commit ─▶ pick_topic
                ▲          ▲        ├─ miss ─▶ rewrite ─┘              ├─ none pass, fixable ─▶ revise ─▶ draft
                │          └────────┘ (≤ max_retrieval_queries)        └─ revisions used / unfixable ─▶ discard
                ├──── uncovered ◀── queries used
                └──── pending_review ◀── topic blocked by a conflict in the fact bank

The critic scores each draft on a 4-category rubric (pass: ≥6/8, no zero).
If no draft passes, `revise` hands the pruned drafts and the critic's reasons
back to the Curator, which redrafts each one with a different strategy
(too generic → direct question; reveals the figure → masked figure).

commit pins the fact version on the question (Question.fact_version), so a
later research run cannot silently change what the answer is graded against.

Message vocabulary: the Critic sends `reject` (rubric failed), `rank` (passed
but lost to a better draft in the beam) or `approve` (the winner); the
controller then sends `commit` to the question set. All messages for one topic
share task_id "prepare:<topic>", and every verdict replies to its draft.
"""

from __future__ import annotations

import json
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from ..agents import CriticAgent, CuratorAgent, RunContext
from ..agents.critic import rubric_text
from ..models import Fact, Question


class PrepareState(TypedDict, total=False):
    posting: dict
    all_postings: list[dict]
    agenda: list[dict]
    t: int
    attempt: int
    revision: int
    fact: Fact | None
    feedback: str
    failed: list[dict]        # pruned drafts + the critic's reasons, input to a revision
    drafts: list[Question]    # current branches, waiting for the critic
    draft_msgs: dict          # qid → msg_id of the propose message, so verdicts can reply to it
    best: Question | None
    runner_up: Question | None  # second draft in the beam; may be kept as an adaptive probe
    questions: list[Question]
    uncovered: list[dict]
    pending_review: list[dict]
    discarded: list[str]


# Which party owns each node; used for the Mermaid diagrams.
NODE_OWNERS = {"plan": "curator", "pick_topic": "controller", "retrieve": "curator", "rewrite": "curator",
               "uncovered": "curator", "pending_review": "controller", "draft": "curator", "critic": "critic",
               "revise": "controller", "commit": "controller", "discard": "controller", "behavioral": "curator"}


def task_of(item: dict) -> str:
    return f"prepare:{item['topic'] or item['duty']}"


def build_prepare_graph(ctx: RunContext):
    curator, critic, bus = CuratorAgent(ctx), CriticAgent(ctx), ctx.bus
    s = ctx.settings

    def plan(state: PrepareState) -> PrepareState:
        agenda = curator.plan_agenda(state["posting"], state["all_postings"])
        ranked = ", ".join(f"{a['topic'] or 'no-glossary-topic'}×{a['frequency']}" for a in agenda)
        bus.send(curator.name, "controller", "plan", f"agenda ranked by duty frequency: {ranked}",
                 task=f"prepare:{state['posting']['posting_id']}", agenda=agenda)
        return {"agenda": agenda, "t": 0}

    def pick_topic(state: PrepareState) -> PrepareState:
        return {"attempt": 0, "revision": 0, "fact": None, "feedback": "", "failed": [], "best": None, "runner_up": None,
                "drafts": [], "draft_msgs": {}}

    def route_pick(state: PrepareState) -> str:
        return "done" if state["t"] >= len(state["agenda"]) else "retrieve"

    def retrieve(state: PrepareState) -> PrepareState:
        item = state["agenda"][state["t"]]
        posting = state["posting"]
        fact, terms, how = curator.retrieve(posting["scheme"], item, state["attempt"],
                                            jurisdiction=posting.get("jurisdiction"))
        label, meta = item["topic"] or item["duty"], {"task": task_of(item), "attempt": state["attempt"] + 1}
        if fact:
            bus.send("factbank", curator.name, "hit", f"[{label}] via {how} → {fact.fact_id}", **meta,
                     terms=terms, fact_id=fact.fact_id)
        else:
            bus.send("factbank", curator.name, "miss", f"[{label}] via {how} {terms[:3]} → nothing", **meta,
                     terms=terms)
        return {"fact": fact}

    def route_retrieve(state: PrepareState) -> str:
        if state["fact"] is not None:
            return "draft"
        topic, posting = state["agenda"][state["t"]]["topic"], state["posting"]
        if topic and ctx.bank.blocked(posting["scheme"], topic, posting.get("jurisdiction")):
            return "pending_review"  # a source exists but humans must settle a conflict first
        unmapped = state["agenda"][state["t"]]["topic"] is None
        if unmapped and state["attempt"] >= 1:
            return "uncovered"  # no glossary entry: nothing left to rewrite with
        if state["attempt"] + 1 < s.max_retrieval_queries:
            return "rewrite"
        return "uncovered"

    def rewrite(state: PrepareState) -> PrepareState:
        return {"attempt": state["attempt"] + 1}

    def uncovered(state: PrepareState) -> PrepareState:
        item = state["agenda"][state["t"]]
        bus.send(curator.name, "controller", "uncovered",
                 f"'{item['duty']}' — no cited source after {state['attempt'] + 1} queries; no question invented",
                 task=task_of(item), attempt=state["attempt"] + 1)
        return {"uncovered": [*state.get("uncovered", []), item], "t": state["t"] + 1}

    def pending_review(state: PrepareState) -> PrepareState:
        item = state["agenda"][state["t"]]
        bus.send(curator.name, "controller", "uncovered",
                 f"'{item['duty']}' — topic [{item['topic']}] is pending human review "
                 "(conflicting sources); no question asked", task=task_of(item))
        return {"pending_review": [*state.get("pending_review", []), item], "t": state["t"] + 1}

    def draft(state: PrepareState) -> PrepareState:
        """Curator: draft the branches (or redraft the pruned ones from the critic's reasons)."""
        fact, scheme = state["fact"], state["posting"]["scheme"]
        task = task_of(state["agenda"][state["t"]])
        sent: dict[str, str] = {}
        if state["revision"] == 0:
            drafts = curator.draft(fact, scheme, state["feedback"])
            msg = bus.send(curator.name, critic.name, "propose",
                           f"[{fact.topic}] {len(drafts)} branches: {', '.join(d.strategy for d in drafts)}"
                           + ctx.llm.tag(drafts[0].drafted_by if drafts else ""),
                           task=task, attempt=1, drafts=[{"qid": d.qid, "strategy": d.strategy, "text_hi": d.text_hi,
                                                          "drafted_by": d.drafted_by} for d in drafts])
            sent = {d.qid: msg for d in drafts}
        else:
            revise_msg = bus.latest(curator.name, task, kinds=("revise",))
            revised = curator.revise(fact, scheme, state["failed"])
            drafts = [q for q, _ in revised]
            for q, change in revised:
                sent[q.qid] = bus.send(curator.name, critic.name, "propose",
                                       f"[{fact.topic}] revised {q.strategy} ({change}): {q.text_hi}"
                                       + ctx.llm.tag(q.drafted_by),
                                       reply_to=revise_msg, attempt=state["revision"] + 1,
                                       qid=q.qid, strategy=q.strategy, change=change, text_hi=q.text_hi,
                                       drafted_by=q.drafted_by)
        return {"drafts": drafts, "draft_msgs": sent}

    def review(state: PrepareState) -> PrepareState:
        """Critic: score every draft on the rubric, keep a beam, pick the best."""
        fact, sent, n = state["fact"], state["draft_msgs"], state["revision"] + 1
        passing: list[Question] = []
        failed: list[dict] = []
        verdicts: dict[str, dict] = {}
        for q in state["drafts"]:
            verdict = critic.review(q, fact)
            q.critic_score = verdict["score"]
            verdicts[q.qid] = verdict
            if verdict["passed"]:
                passing.append(q)
            else:
                failed.append({"question": q, "reasons": verdict["reasons"]})
                bus.send(critic.name, curator.name, "reject",
                         f"{q.strategy} — {'; '.join(verdict['reasons'])} [{rubric_text(verdict['rubric'])}]"
                         + ctx.llm.tag(verdict["decided_by"]),
                         reply_to=sent.get(q.qid), attempt=n, qid=q.qid, verdict=verdict, rubric=verdict["rubric"])
        passing.sort(key=lambda q: q.critic_score, reverse=True)
        beam = passing[: s.beam_width]
        for q in passing[s.beam_width:]:
            bus.send(critic.name, curator.name, "rank", f"{q.strategy} — outside beam (score {q.critic_score}/8)",
                     reply_to=sent.get(q.qid), attempt=n, qid=q.qid, score=q.critic_score)
        best = beam[0] if beam else None
        if best and len(beam) > 1:
            a, b = beam[1].critic_score, best.critic_score
            why = f"{a}/8 < {b}/8" if a < b else f"tie at {a}/8; the first draft proposed wins"
            bus.send(critic.name, curator.name, "rank",
                     f"{beam[1].strategy} — kept in beam, lost to {best.strategy} ({why})",
                     reply_to=sent.get(beam[1].qid), attempt=n, qid=beam[1].qid, score=beam[1].critic_score)
        if best:
            by = verdicts[best.qid]["decided_by"]
            bus.send(critic.name, "controller", "approve",
                     f"{best.qid} (score {best.critic_score}/8): {best.text_hi}" + ctx.llm.tag(by),
                     reply_to=sent.get(best.qid), attempt=n, qid=best.qid, score=best.critic_score, decided_by=by)
        feedback = " | ".join(f"{f['question'].strategy}: {'; '.join(f['reasons'])}" for f in failed)
        runner_up = beam[1] if len(beam) > 1 else None
        return {"best": best, "runner_up": runner_up, "feedback": feedback, "failed": failed}

    def route_review(state: PrepareState) -> str:
        if state["best"] is not None:
            return "commit"
        if state["revision"] < s.max_draft_revisions and curator.can_revise(state["failed"]):
            return "revise"
        return "discard"

    def revise(state: PrepareState) -> PrepareState:
        bus.send("controller", curator.name, "revise",
                 f"no draft passed; {len(state['failed'])} sent back with the critic's reasons: {state['feedback']}",
                 task=task_of(state["agenda"][state["t"]]), attempt=state["revision"] + 1,
                 reasons={f["question"].qid: f["reasons"] for f in state["failed"]})
        return {"revision": state["revision"] + 1}

    def commit(state: PrepareState) -> PrepareState:
        """Commit the winning draft. If the beam also holds a draft of the other level
        (a recall question and a scenario), keep both: the recall question is the main
        question and the scenario becomes its probe, which the interview Planner asks
        only after a strong answer (see agents/planner.py)."""
        best, alt = state["best"], state.get("runner_up")
        version = ctx.bank.pin(state["fact"])  # remember which version these questions were written for
        approval = bus.latest("controller", task_of(state["agenda"][state["t"]]), kinds=("approve",))
        level = lambda q: "scenario" if q.expected_eligible is not None else "recall"  # noqa: E731
        main, probe = best, None
        if alt is not None and level(alt) != level(best):
            main, probe = (alt, best) if level(best) == "scenario" else (best, alt)
        main.role, main.level, main.fact_version = "main", level(main), version
        bus.send("controller", "question_set", "commit", f"{main.qid} added as the main {main.level} question, "
                 f"pinned to {version['circular_id']} ({version['value']})", reply_to=approval, qid=main.qid,
                 fact_version=version, role="main")
        added = [main]
        if probe is not None:
            probe.role, probe.level, probe.probe_of, probe.fact_version = "probe", level(probe), main.qid, version
            bus.send("controller", "question_set", "commit", f"{probe.qid} kept as the {probe.level} probe of "
                     f"{main.qid}: the Planner asks it only after a strong answer", reply_to=approval,
                     qid=probe.qid, fact_version=version, role="probe", probe_of=main.qid)
            added.append(probe)
        return {"questions": [*state.get("questions", []), *added], "t": state["t"] + 1}

    def discard(state: PrepareState) -> PrepareState:
        topic = state["fact"].topic
        why = "after a revision" if state["revision"] else "and the reasons cannot be fixed by redrafting"
        bus.send("controller", curator.name, "drop",
                 f"[{topic}] discarded: no draft survived review {why} ({state['feedback']})",
                 task=task_of(state["agenda"][state["t"]]), attempt=state["revision"] + 1)
        return {"discarded": [*state.get("discarded", []), topic], "t": state["t"] + 1}

    def add_behavioral(state: PrepareState) -> PrepareState:
        extra = curator.behavioral(state["posting"])
        for q in extra:
            bus.send("controller", "question_set", "commit", f"{q.qid} behavioural (asked, recorded, never scored)",
                     task=f"prepare:{q.qid}", qid=q.qid)
        return {"questions": [*state.get("questions", []), *extra]}

    g = StateGraph(PrepareState)
    for name, fn in [("plan", plan), ("pick_topic", pick_topic), ("retrieve", retrieve), ("rewrite", rewrite),
                     ("uncovered", uncovered), ("pending_review", pending_review), ("draft", draft), ("critic", review), ("revise", revise),
                     ("commit", commit), ("discard", discard), ("behavioral", add_behavioral)]:
        g.add_node(name, fn)
    g.add_edge(START, "plan")
    g.add_edge("plan", "pick_topic")
    g.add_conditional_edges("pick_topic", route_pick, {"retrieve": "retrieve", "done": "behavioral"})
    g.add_conditional_edges("retrieve", route_retrieve, {"draft": "draft", "rewrite": "rewrite", "uncovered": "uncovered",
                                                         "pending_review": "pending_review"})
    g.add_edge("rewrite", "retrieve")
    g.add_edge("draft", "critic")
    g.add_conditional_edges("critic", route_review, {"commit": "commit", "revise": "revise", "discard": "discard"})
    g.add_edge("revise", "draft")
    for name in ("commit", "discard", "uncovered", "pending_review"):
        g.add_edge(name, "pick_topic")
    g.add_edge("behavioral", END)
    return g.compile()


def prepare_step_limit(settings, n_duties: int) -> int:
    """LangGraph recursion_limit sized from the caps and the number of duties.

    Worst case per topic: pick_topic, retrieve per query with a rewrite between
    queries, then (draft, critic) per revision with a revise node between, then
    commit/discard/uncovered.
    """
    queries = max(1, settings.max_retrieval_queries)
    rounds = 1 + max(0, settings.max_draft_revisions)
    per_topic = 1 + queries + (queries - 1) + 2 * rounds + (rounds - 1) + 1
    return n_duties * per_topic + 10


def run_prepare(ctx: RunContext, posting: dict, all_postings: list[dict]) -> PrepareState:
    ctx.bus.section(f"WORKFLOW 2 · prepare questions · {posting['posting_id']}",
                    "curator retrieves a cited fact and drafts questions → critic scores them on a rubric → "
                    "the best one is committed; a duty with no source gets no question")
    graph = build_prepare_graph(ctx)
    state = graph.invoke(
        {"posting": posting, "all_postings": all_postings, "questions": [], "uncovered": [],
         "pending_review": [], "discarded": []},
        config={"recursion_limit": prepare_step_limit(ctx.settings, len(posting.get("duties", [])))},
    )
    out = ctx.store_dir / f"questions_{posting['posting_id']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "posting_id": posting["posting_id"],
                "questions": [q.to_dict() for q in state["questions"]],
                "uncovered": state["uncovered"],
                "pending_review": state["pending_review"],
                "discarded": state["discarded"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return state


def load_question_set(ctx: RunContext, posting_id: str) -> tuple[list[Question], list[dict]]:
    """Returns (questions, not_asked). Each not-asked duty carries a "reason":
    "uncovered" (no cited source) or "pending_review" (sources conflict)."""
    path = ctx.store_dir / f"questions_{posting_id}.json"
    if not path.exists():
        raise SystemExit(f"no question set at {path} — run `python -m hia.cli prepare --posting {posting_id}` first")
    data = json.loads(path.read_text(encoding="utf-8"))
    not_asked = [{**u, "reason": "uncovered"} for u in data.get("uncovered", [])]
    not_asked += [{**u, "reason": "pending_review"} for u in data.get("pending_review", [])]
    return [Question(**q) for q in data["questions"]], not_asked
