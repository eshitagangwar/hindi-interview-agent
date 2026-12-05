"""Workflow 3 — run one interview and write the report.

    plan (Planner) ─▶ ask (Interviewer) ─▶ answer (Candidate) ─▶ grade (Verifier [+ Reader]) ─┬─ matched / behavioural ─▶ record ─▶ plan
       │         ▲                                              ├─ missing / partial ─▶ followup (≤ max_followups)
       │         └──── followup / confirm / repeat / clarify ◀──┤─ wrong / outdated / ambiguous / wrong item ─▶ record
       │                                                        │     (or confirm once, if settings.confirm_answers)
       │                                                        ├─ low transcript confidence ─▶ repeat (no judgement)
       │                                                        ├─ candidate asks instead ("समझ नहीं आया") ─▶ clarify ─▶ ask the same question, rephrased (≤ max_clarifications, not graded)
       │                                                        ├─ after a confirm turn ─▶ record (always)
       │                                                        └─ time budget spent mid-question ─▶ time_up ─▶ record
       ├─ cited fact changed since prepare (version pin) ─▶ stale ─▶ plan   (not asked, not judged)
       ├─ time budget spent ─▶ stop ─▶ END   (remaining questions → "Not asked (time budget)")
       └─ all asked ─▶ END

The Planner (agents/planner.py) picks each next question from the approved
set, using the findings so far: a strong answer unlocks the question's
scenario probe, a weak one skips it, an outdated answer moves related topics
forward. Its reason is posted on the bus and printed in the report. In LLM
mode the Reader (agents/reader.py) also reads each factual answer into a
claim; the Verifier grades the exact words first and uses the Reader's
checked reading only to fill gaps (see combine_readings).

Short-term memory (managed state) for the current question:
  * matched_items — list items credited so far (a later turn only adds to them);
  * last_judged   — the last *reliable* grade: verdict, stated figures, superseded
    citation, wrong items, eligibility conclusion. A confirmation reply such as
    "हाँ" keeps it; a badly transcribed last turn falls back to it; follow-ups
    read it to point at what is still missing.

All messages for one question share task_id "interview:<qid>". The bus is the
channel for each hand-off: the Candidate reads the question from its latest
`ask`; the answer replies to it; the Interviewer forwards the answer and the
pinned fact to the Verifier in a `grade_request`; and the Verifier's `grade`
replies to that request (the full grade dict is in the payload). A reply is
always sent by the party the request was addressed to.
"""

from __future__ import annotations

import time
from typing import Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from .. import checklist
from ..agents import InterviewerAgent, PlannerAgent, ReaderAgent, RunContext, VerifierAgent
from ..agents.candidate import CandidateLeft
from ..agents.prober import ProberAgent
from ..agents.verifier import is_non_answer
from ..models import Finding, Question


# Which party owns each node; used for the Mermaid diagrams.
NODE_OWNERS = {"plan": "planner", "stale": "verifier", "stop": "interviewer", "ask": "interviewer",
               "answer": "candidate", "grade": "verifier", "followup": "interviewer", "confirm": "interviewer", "probe": "prober",
               "repeat": "interviewer", "clarify": "interviewer", "time_up": "controller",
               "record": "interviewer"}


def task_of(q: Question) -> str:
    return f"interview:{q.qid}"


class InterviewState(TypedDict, total=False):
    questions: list[Question]
    qi: int
    remaining: list[int]   # indices of approved questions not yet asked or skipped
    skipped: list[dict]    # questions the Planner decided not to ask, with its reason
    asked_because: str     # the Planner's reason for the current question
    next: str              # plan's routing decision: ask | stale | stop | done
    claims: list[dict]     # the Reader's checked reading of each turn (LLM mode only)
    mode: str  # question | followup | confirm | repeat
    followups: int
    confirmed: bool
    repeats: int
    clarifications: list[dict]  # clarification turns for this question (not graded)
    clarify_reply: dict         # set by `clarify`: the reply the next `ask` sends instead of the question
    answers: list[str]
    matched_items: list[str]
    grade: dict
    first_verdict: str  # the grade of the first answer, before any follow-up, confirmation or repeat
    trail: list[list[str]]  # [mode, verdict] for every turn: how the final verdict was reached
    last_judged: dict
    cut_short: bool
    findings: list[Finding]
    started: float
    stopped_early: bool
    not_asked: list[Question]
    stop_reason: str  # why not_asked is non-empty: 'time budget' or 'candidate ended the session'
    probe: dict       # behavioural: the deeper follow-up the Prober chose ({} if none)
    probe_at: int     # behavioural: how many answers came before that follow-up


def build_interview_graph(ctx: RunContext, candidate: Any, clock: Callable[[], float] = time.monotonic):
    """clock: seconds as a float. Tests inject a fake clock to exercise the time budget."""
    interviewer, verifier, bus, s = InterviewerAgent(ctx), VerifierAgent(ctx), ctx.bus, ctx.settings
    planner, reader, prober = PlannerAgent(ctx), ReaderAgent(ctx), ProberAgent(ctx)

    def current(state: InterviewState) -> Question:
        return state["questions"][state["qi"]]

    def over_budget(state: InterviewState) -> bool:
        return clock() - state["started"] > s.interview_time_budget_s

    def plan(state: InterviewState) -> InterviewState:
        """Planner: choose the next approved question from what the candidate has shown so far."""
        reset: InterviewState = {"mode": "question", "followups": 0, "confirmed": False, "repeats": 0,
                                 "clarifications": [], "clarify_reply": {},
                                 "answers": [], "matched_items": [], "grade": {}, "first_verdict": "",
                                 "trail": [], "last_judged": {}, "cut_short": False, "claims": [],
                                 "probe": {}, "probe_at": 0}
        if state.get("stopped_early") or over_budget(state):
            return {**reset, "next": "stop"}
        if not state["remaining"]:
            return {**reset, "next": "done"}
        findings, questions = state.get("findings", []), state["questions"]
        last = findings[-1] if findings else None
        request = bus.send(interviewer.name, planner.name, "plan_request",
                           f"after {last.qid}: {last.verdict}" if last else "first question",
                           task="interview:plan", remaining=[questions[i].qid for i in state["remaining"]])
        d = planner.plan(questions, state["remaining"], findings, state.get("skipped", []))
        for sk in d["skips"]:
            bus.send(planner.name, interviewer.name, "skip", f"{sk['qid']} — {sk['reason']} ({sk['rule']})",
                     reply_to=request, qid=sk["qid"], rule=sk["rule"])
        skipped = [x for x in state.get("skipped", []) if x["idx"] != d["unskip"]] + d["skips"]
        gone = {x["idx"] for x in d["skips"]} | ({d["pick"]} if d["pick"] is not None else set())
        remaining = [i for i in state["remaining"] if i not in gone]
        if d["pick"] is None:
            bus.send(planner.name, interviewer.name, "next", f"none — {d['reason']}", reply_to=request,
                     rule=d["rule"])
            return {**reset, "remaining": remaining, "skipped": skipped, "next": "done"}
        q = questions[d["pick"]]
        bus.send(planner.name, interviewer.name, "next", f"{q.qid} — {d['reason']} ({d['rule']})"
                 + ctx.llm.tag(d["decided_by"]), reply_to=request, qid=q.qid, rule=d["rule"],
                 decided_by=d["decided_by"])
        stale_now = q.kind == "factual" and ctx.bank.stale_reason(q.fact_id, q.fact_version)
        return {**reset, "qi": d["pick"], "remaining": remaining, "skipped": skipped,
                "asked_because": f"{d['reason']} ({d['rule']})", "next": "stale" if stale_now else "ask"}

    def route_plan(state: InterviewState) -> str:
        return state["next"]

    def stop(state: InterviewState) -> InterviewState:
        rest = [state["questions"][i] for i in state["remaining"]]
        bus.send(interviewer.name, "controller", "stop",
                 f"time budget spent; ending interview — {len(rest)} question(s) not asked: "
                 f"{', '.join(q.qid for q in rest)}", task="interview:session", not_asked=[q.qid for q in rest])
        return {"stopped_early": True, "not_asked": rest}

    def stale(state: InterviewState) -> InterviewState:
        """The Verifier refuses to grade against a reference that changed after prepare."""
        q = current(state)
        reason = ctx.bank.stale_reason(q.fact_id, q.fact_version)
        bus.send(verifier.name, interviewer.name, "stale",
                 f"{q.qid}: stale reference, not asked or judged — {reason}; re-run prepare",
                 task=task_of(q), reason=reason, fact_version=q.fact_version)
        finding = Finding(qid=q.qid, topic=q.topic, kind=q.kind, verdict="stale", fact_id=q.fact_id,
                          notes=[f"stale reference: {reason}"])
        return {"findings": [*state.get("findings", []), finding]}

    def ask(state: InterviewState) -> InterviewState:
        q = current(state)
        pending = state.get("clarify_reply") or {}
        if pending:  # answer the candidate's clarification request, then the same question stands
            mode, text_hi, text_en = "clarify", pending["reply_hi"], pending["reply_en"]
        else:
            memory = {"grade": state.get("last_judged") or state["grade"], "matched": state["matched_items"],
                      "probe": state.get("probe")}
            mode, (text_hi, text_en) = state["mode"], interviewer.prompt(q, state["mode"], memory)
        last_grade = bus.latest(interviewer.name, task_of(q), kinds=("grade",))  # a follow-up replies to the grade
        bus.send(interviewer.name, candidate.name, "ask", f"({mode}) {text_hi}", task=task_of(q),
                 reply_to=last_grade, attempt=len(state["answers"]) + 1, qid=q.qid, mode=mode,
                 text_hi=text_hi, en=text_en)
        return {"clarify_reply": {}}

    def answer(state: InterviewState) -> InterviewState:
        """Candidate: reads the question from its inbox on the bus and answers."""
        q = current(state)
        asked = bus.latest(candidate.name, task_of(q), kinds=("ask",))
        if hasattr(candidate, "prompt_en"):  # the English of THIS prompt (a follow-up differs from q.text_en)
            candidate.prompt_en = asked.payload.get("en", "")
        reply, confidence = candidate.respond(q, asked.payload["mode"], asked.payload["text_hi"])
        bus.send(candidate.name, interviewer.name, "answer", f"{reply}  [conf {confidence:.2f}]",
                 reply_to=asked, attempt=asked.attempt, qid=q.qid, answer_hi=reply, confidence=confidence)
        return {"answers": [*state["answers"], reply], "grade": {"confidence": confidence}}

    def grade(state: InterviewState) -> InterviewState:
        q = current(state)
        # Interviewer → Verifier hand-off: the answer and the pinned fact go over the bus,
        # and the Verifier grades what it reads from its inbox.
        answered = bus.latest(interviewer.name, task_of(q), kinds=("answer",))
        attempt = answered.attempt if answered else 0
        bus.send(interviewer.name, verifier.name, "grade_request",
                 f"{q.qid}: grade this answer against {q.fact_id or 'nothing (behavioural)'}",
                 task=task_of(q), reply_to=answered, attempt=attempt, qid=q.qid, mode=state["mode"],
                 answer_hi=state["answers"][-1], confidence=state["grade"].get("confidence", 1.0),
                 fact_id=q.fact_id, fact_version=q.fact_version)
        request = bus.latest(verifier.name, task_of(q), kinds=("grade_request",))
        answer, confidence = request.payload["answer_hi"], request.payload["confidence"]
        claim = None  # the Reader's checked reading (LLM mode, factual questions)
        asked = bus.latest(candidate.name, task_of(q), kinds=("ask",))
        clar = None
        if confidence >= s.min_transcript_confidence and len(state.get("clarifications", [])) < s.max_clarifications:
            clar = interviewer.clarify(q, state["mode"], answer, asked.payload["text_hi"] if asked else q.text_hi,
                                       asked.payload.get("en", "") if asked else q.text_en)
        if confidence < s.min_transcript_confidence:
            result = {"verdict": "unclear", "reason": f"transcript confidence {confidence:.2f} too low; not judged"}
        elif clar is not None:
            result = {"verdict": "clarify", "clarification": clar, "decided_by": clar["decided_by"],
                      "reason": "candidate asked for clarification instead of answering; not graded, "
                                "the question is rephrased"}
        elif q.kind == "behavioral":
            engaged = not is_non_answer(answer) and len(answer.split()) >= 4
            result = {"verdict": "recorded", "engaged": engaged,
                      "reason": "behavioural answer recorded verbatim; not scored"
                      + ("" if engaged else " (answer did not engage with the question)")}
        elif (fact := ctx.bank.get(q.fact_id)) is None:
            result = {"verdict": "stale", "reason": f"cited fact {q.fact_id} missing from the bank; not judged"}
        else:
            history = ctx.bank.history(fact.scheme, fact.topic, fact.jurisdiction or None)
            if reader.active:  # LLM mode: the Reader says what the candidate claimed, checked against the words
                ask_read = bus.send(verifier.name, reader.name, "read_request", f"{q.qid}: what does the candidate claim?",
                                    task=task_of(q), reply_to=request, attempt=attempt, answer_hi=answer)
                claim = reader.read(q, fact, answer)
                if claim is not None:
                    bus.send(reader.name, verifier.name, "claim", f"{q.qid}: “{claim['text'] or '(nothing usable)'}”"
                             + (f" — dropped: {'; '.join(claim['dropped'])}" if claim["dropped"] else ""),
                             reply_to=ask_read, attempt=attempt, claim=claim)
            grade_with = lambda text: verifier.grade(  # noqa: E731
                fact, history, text, state["matched_items"], question_hi=q.text_hi,
                earlier=state.get("last_judged"), expected_eligible=q.expected_eligible)
            result = grade_with(answer)
            if claim is not None and claim["text"]:
                result = combine_readings(result, grade_with(claim["text"]), ctx.llm.name)
            if state["mode"] == "confirm":
                before = (state.get("last_judged") or {}).get("verdict")
                if result["verdict"] == "matched" and before != "matched":
                    result["reason"] += " (corrected after confirmation request)"
                elif result["verdict"] == before:
                    result["reason"] += " (kept after confirmation request)"
        bus.send(verifier.name, interviewer.name, "grade",
                 f"{q.qid}: {result['verdict']} — {result['reason']}" + ctx.llm.tag(result.get("decided_by", "")),
                 reply_to=request, attempt=attempt, grade=result, fact_version=q.fact_version)
        update: InterviewState = {"grade": result, "matched_items": result.get("matched", state["matched_items"])}
        if result["verdict"] == "clarify":
            return update  # not an answer: no first verdict, no trail entry, no memory change
        if q.kind == "factual" and reader.active:
            update["claims"] = [*state.get("claims", []), claim or {}]
        if not state.get("first_verdict"):
            update["first_verdict"] = result["verdict"]
        update["trail"] = [*state.get("trail", []), [state["mode"], result["verdict"]]]
        if result["verdict"] not in ("unclear", "stale"):
            update["last_judged"] = result  # the last reliable grade, kept as short-term memory
        return update

    def next_step(state: InterviewState) -> str:
        g, v = state["grade"], state["grade"]["verdict"]
        if v == "clarify":
            return "clarify"
        if v == "unclear":
            return "repeat" if state["repeats"] < s.max_repeats else "record"
        if state["mode"] == "confirm":
            return "record"  # a confirmation reply always ends the question
        if (s.confirm_answers and (v in ("wrong", "outdated", "ambiguous") or g.get("wrong_items"))
                and not state["confirmed"]):
            return "confirm"  # optional: a claim that contradicts the source is confirmed once before recording
        if state["mode"] == "probe":
            return "record"  # the reply to the deeper follow-up ends the question
        if v in ("missing", "partial"):
            return "followup" if state["followups"] < s.max_followups else "record"
        if v == "recorded" and g.get("engaged", True) and wants_probe(state):
            return "probe"
        if v == "recorded" and not g.get("engaged", True):
            return "followup" if state["followups"] < 1 else "record"  # re-ask a behavioural question once
        return "record"

    def route_grade(state: InterviewState) -> str:
        step = next_step(state)
        if step != "record" and over_budget(state):
            return "time_up"
        return step

    def time_up(state: InterviewState) -> InterviewState:
        bus.send(interviewer.name, "controller", "stop", f"{current(state).qid}: time budget spent mid-question",
                 task=task_of(current(state)))
        return {"cut_short": True, "stopped_early": True}

    def wants_probe(state: InterviewState) -> bool:
        """One deeper follow-up, for a real behavioural answer that left checklist points unmentioned."""
        q = current(state)
        if not (s.probe_followups and q.checklist and state["followups"] == 0 and not state.get("probe")):
            return False
        results = checklist.check(q.checklist, state["answers"], f"{q.text_hi} {q.text_en}")
        return not all(r["covered"] for r in results)

    def probe(state: InterviewState) -> InterviewState:
        """The follow-up: the fixed open question (default), or a Tree-of-Thoughts search (probe_strategy "tree")."""
        q = current(state)
        if s.probe_strategy == "tree":
            results = checklist.check(q.checklist, state["answers"], f"{q.text_hi} {q.text_en}")
            chosen = prober.search(q, state["answers"], results, task=task_of(q))
        else:
            chosen = prober.fixed(task=task_of(q))
        return {"mode": "probe", "probe": chosen, "probe_at": len(state["answers"])}

    def followup(state: InterviewState) -> InterviewState:
        return {"mode": "followup", "followups": state["followups"] + 1}

    def confirm(state: InterviewState) -> InterviewState:
        return {"mode": "confirm", "confirmed": True}

    def repeat(state: InterviewState) -> InterviewState:
        return {"mode": "repeat", "repeats": state["repeats"] + 1}

    def clarify(state: InterviewState) -> InterviewState:
        """The candidate's message was a question, not an answer: drop it from the answers,
        keep it in the clarification log, and let `ask` send the reply. The mode is kept,
        so a clarification during a confirmation still ends in a confirmation reply."""
        c = state["grade"]["clarification"]
        return {"answers": state["answers"][:-1], "clarifications": [*state.get("clarifications", []), c],
                "clarify_reply": c}

    def record(state: InterviewState) -> InterviewState:
        q, g = current(state), dict(state["grade"])
        notes = [g.get("reason", "")]
        if g["verdict"] == "clarify":  # time ran out right after a clarification request
            state = {**state, "answers": state["answers"][:-1],
                     "clarifications": [*state.get("clarifications", []), g["clarification"]]}
            g = dict(state["last_judged"]) if state.get("last_judged") else \
                {"verdict": "missing", "reason": "no answer: the candidate asked for clarification"}
            notes = [g.get("reason", ""), "time budget spent right after a clarification request"]
        elif g["verdict"] == "unclear" and state.get("last_judged"):
            g = dict(state["last_judged"])  # fall back to the last reliable grade
            notes = [g.get("reason", ""), "last turn could not be heard reliably; earlier grade kept"]
        if g.get("read_as"):  # a romanised answer: say how it was read, so a person can check it
            notes.append(f"romanised Hindi read as “{g['read_as']}”")
        unverified_if_answered(g, state["answers"], notes)
        if state.get("cut_short"):
            notes.append("time budget spent before this question was finished")
        finding = make_finding(interviewer, q, state, g, notes)
        last_grade = bus.latest(interviewer.name, task_of(q), kinds=("grade",))
        bus.send(interviewer.name, "report", "record", f"{q.qid} → {finding.verdict}", task=task_of(q),
                 reply_to=last_grade,
                 verdict=finding.verdict, turns=len(state["answers"]))
        return {"findings": [*state.get("findings", []), finding]}

    g = StateGraph(InterviewState)
    for name, fn in [("plan", plan), ("stale", stale), ("stop", stop), ("ask", ask), ("answer", answer), ("grade", grade),
                     ("followup", followup), ("confirm", confirm), ("repeat", repeat), ("clarify", clarify),
                     ("probe", probe),
                     ("time_up", time_up),
                     ("record", record)]:
        g.add_node(name, fn)
    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", route_plan, {"ask": "ask", "stale": "stale", "stop": "stop", "done": END})
    g.add_edge("stale", "plan")
    g.add_edge("stop", END)
    g.add_edge("ask", "answer")
    g.add_edge("answer", "grade")
    g.add_conditional_edges("grade", route_grade, {"record": "record", "followup": "followup", "confirm": "confirm", "probe": "probe",
                                                   "repeat": "repeat", "clarify": "clarify", "time_up": "time_up"})
    for name in ("followup", "confirm", "repeat", "clarify", "probe"):
        g.add_edge(name, "ask")
    g.add_edge("time_up", "record")
    g.add_edge("record", "plan")
    return g.compile()


def combine_readings(raw: dict, read: dict, provider: str) -> dict:
    """Rules first: the grade of the candidate's exact words stands, unless the Reader's
    (checked) reading fills a gap the rules could not read, or noticed a hedge.

    * raw found nothing checkable, the reading did   → use the reading's grade
    * the reading names more of what was asked       → use the reading's grade
    * raw says correct, the reading says unsure      → ambiguous (the candidate is asked to confirm)
    * otherwise                                      → keep raw, note any disagreement
    """
    by = f"{provider} reading, checked by rules"
    fills = ((raw["verdict"] == "missing" and read["verdict"] != "missing")
             or (raw["verdict"] in ("missing", "partial")
                 and len(read.get("missing", [])) < len(raw.get("missing", []))))
    hedge = raw["verdict"] == "matched" and read["verdict"] == "ambiguous"
    if fills or hedge:
        return {**read, "decided_by": by, "reason": f"{read['reason']} (understood by the {provider} Reader, "
                                                    "every claim checked against the answer's own words)"}
    if read["verdict"] != raw["verdict"]:
        return {**raw, "reason": f"{raw['reason']} (the {provider} Reader read it as {read['verdict']}; "
                                 "the rules' reading of the exact words is kept)"}
    return raw


def unverified_if_answered(g: dict, answers: list[str], notes: list[str]) -> None:
    """'missing' means "said they did not know". If the candidate did say something,
    but nothing checkable, the honest verdict is 'unverified'."""
    if g["verdict"] == "missing" and not all(is_non_answer(a) for a in answers):
        g["verdict"] = "unverified"
        notes.append("candidate answered but gave no checkable figure or item")


def make_finding(interviewer: InterviewerAgent, q: Question, state: InterviewState, g: dict,
                 notes: list[str]) -> Finding:
    """One question's Finding: the verdict, the candidate's words, and how the verdict was reached
    (first-answer verdict and the follow-ups, confirmation and repeats it took)."""
    return Finding(
        qid=q.qid, topic=q.topic, kind=q.kind, verdict=g["verdict"],
        answers_hi=list(state["answers"]),
        translations_en=[interviewer.translate(a) for a in state["answers"]],
        matched_items=list(state["matched_items"]), missing_items=g.get("missing", []),
        wrong_items=g.get("wrong_items", []),
        stated_values=g.get("stated", []), fact_id=q.fact_id,
        superseded_fact_ids=[g["superseded_fact_id"]] if g.get("superseded_fact_id") else [],
        notes=notes, graded_by=g.get("decided_by", ""),
        first_verdict=state.get("first_verdict", ""), followups=state.get("followups", 0),
        confirms=int(bool(state.get("confirmed"))), repeats=state.get("repeats", 0),
        trail=[list(t) for t in state.get("trail", [])],
        clarifications=list(state.get("clarifications", [])),
        asked_because=state.get("asked_because", ""), claims=list(state.get("claims", [])),
        checklist=behavioural_checklist(q, state),
        probe=dict(state.get("probe") or {}),
    )


def behavioural_checklist(q: Question, state: InterviewState) -> list[dict]:
    """Checklist over every answer; a point first mentioned after the Prober's follow-up is marked prompted."""
    if not q.checklist:
        return []
    asked = f"{q.text_hi} {q.text_en}"
    results = checklist.check(q.checklist, list(state["answers"]), asked)
    at = state.get("probe_at") or 0
    before = checklist.check(q.checklist, list(state["answers"][:at]), asked) if at else results
    return [{**r, "prompted": r["covered"] and not b["covered"]} for r, b in zip(results, before)]


def interview_step_limit(settings, n_questions: int) -> int:
    """LangGraph recursion_limit sized from the caps and the number of questions.

    Worst case per question: plan, ask, answer, grade, then one 4-step loop
    (followup/confirm/repeat → ask → answer → grade) per follow-up, the one
    confirmation and each repeat, then time_up and record.
    """
    loops = (max(0, settings.max_followups) + 1 + max(0, settings.max_repeats) + max(0, settings.max_clarifications)
             + 1)  # + the Prober's one deeper follow-up
    return n_questions * (6 + 4 * loops) + 10


def run_interview(ctx: RunContext, questions: list[Question], candidate: Any,
                  clock: Callable[[], float] = time.monotonic) -> InterviewState:
    """Run the graph. If a live candidate leaves (Ctrl-D / Ctrl-C), the findings
    recorded so far are kept, the question in progress is recorded as
    interrupted (with the last reliable grade, if any answer was graded), and
    only the questions after it are listed as not asked."""
    ctx.bus.section(f"WORKFLOW 3 · interview · {getattr(candidate, 'candidate_id', 'candidate')}",
                    "interviewer asks → verifier grades against the pinned fact → interviewer follows up, "
                    "asks for confirmation or a repeat, then records")
    graph = build_interview_graph(ctx, candidate, clock)
    state: InterviewState = {"questions": questions, "qi": 0, "remaining": list(range(len(questions))),
                             "skipped": [], "findings": [], "started": clock(),
                             "stopped_early": False, "not_asked": [], "stop_reason": ""}
    try:
        # stream_mode="values" yields the full state after every step, so we always hold the latest one.
        for state in graph.stream(state, config={"recursion_limit": interview_step_limit(ctx.settings, len(questions))},
                                  stream_mode="values"):
            pass
    except CandidateLeft:
        # The candidate can only leave while answering, so questions[qi] was asked.
        q, rest = state["questions"][state["qi"]], [state["questions"][i] for i in state.get("remaining", [])]
        judged = state.get("last_judged") or {}
        g = dict(judged) if judged else {"verdict": "interrupted", "reason": ""}
        note = ("candidate ended the session during this question; the last graded answer is shown"
                if judged else "candidate ended the session during this question; no answer was graded")
        notes = [g.get("reason", ""), note]
        unverified_if_answered(g, state.get("answers", []), notes)
        finding = make_finding(InterviewerAgent(ctx), q, state, g, notes)
        ctx.bus.send("candidate", "controller", "stop",
                     f"candidate ended the session during {q.qid}; {len(rest)} question(s) not asked: "
                     f"{', '.join(r.qid for r in rest)}", task="interview:session", interrupted=q.qid,
                     not_asked=[r.qid for r in rest])
        state = {**state, "findings": [*state.get("findings", []), finding], "stopped_early": True,
                 "not_asked": rest, "stop_reason": "candidate ended the session"}
    if state.get("not_asked") and not state.get("stop_reason"):
        state = {**state, "stop_reason": "time budget"}
    return state
