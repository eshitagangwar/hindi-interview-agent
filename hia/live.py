"""A live interview that a UI (or a test) can drive one answer at a time.

The interview graph (hia/graphs/interview.py) is synchronous: when it needs an
answer it calls `candidate.respond(...)`. A chat UI works the other way round:
it gets one message per user action. `LiveInterview` bridges the two by running
the graph in a background thread with a `ChatCandidate` that hands each
question to the UI through a queue and waits for the typed answer.

    session = LiveInterview(ctx, posting, questions, not_asked)
    session.start()
    turn = session.wait_for_turn()     # the first question (Hindi + English)
    turn = session.answer("सीमा ₹2.5 लाख है")   # next question, or None when finished
    session.report                     # the English report (markdown)

Nothing here opens a network port; the Streamlit app (app/streamlit_app.py)
binds to 127.0.0.1 only (see .streamlit/config.toml).
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field

from .agents import RunContext
from .agents.candidate import CandidateLeft
from .graphs import run_interview
from .models import Question
from .report import render_report
from .session import run_awareness, with_part2

_END = object()  # sentinel: the candidate ended the session


@dataclass
class Turn:
    qid: str
    mode: str      # question | followup | confirm | repeat
    text_hi: str
    text_en: str
    step: int      # bus step of the `ask` message (where this turn starts in the trace)


class ChatCandidate:
    """Candidate whose answers come from a chat box instead of the terminal."""

    name = "candidate"

    def __init__(self, ctx: RunContext, candidate_id: str = "live") -> None:
        self.ctx, self.candidate_id = ctx, candidate_id
        self.turns: queue.Queue = queue.Queue()
        self.answers: queue.Queue = queue.Queue()

    def respond(self, q: Question, mode: str, prompt_hi: str) -> tuple[str, float]:
        asked = self.ctx.bus.latest(self.name, f"interview:{q.qid}", kinds=("ask",))
        self.turns.put(Turn(q.qid, mode, prompt_hi, (asked.payload.get("en", "") if asked else ""),
                            asked.step if asked else len(self.ctx.bus.messages)))
        answer = self.answers.get()
        if answer is _END:
            raise CandidateLeft("candidate ended the session")
        answer = str(answer).strip()
        return (answer, 1.0) if answer else ("", 0.0)  # an empty box is "no answer": the Interviewer asks again


@dataclass
class LiveInterview:
    ctx: RunContext
    posting: dict
    questions: list[Question]
    not_asked: list[dict] = field(default_factory=list)
    candidate_id: str = "live"

    def __post_init__(self) -> None:
        self.candidate = ChatCandidate(self.ctx, self.candidate_id)
        self.state: dict | None = None
        self.report: str = ""
        self.error: str = ""
        self.current: Turn | None = None
        self.part2: dict | None = None
        self._thread = threading.Thread(target=self._run, daemon=True)

    # ---- lifecycle ------------------------------------------------------------------
    def start(self) -> None:
        self._thread.start()

    @property
    def finished(self) -> bool:
        return not self._thread.is_alive() and (self.state is not None or bool(self.error))

    def _run(self) -> None:
        try:
            self.state = run_interview(self.ctx, self.questions, self.candidate)
            if self.state.get("stop_reason") != "candidate ended the session":
                self.part2 = run_awareness(self.ctx, self.posting, self.candidate)
            self.report = with_part2(render_report(
                self.ctx, self.posting, self.candidate_id, self.questions, self.state["findings"], self.not_asked,
                not_asked_time=self.state.get("not_asked"),
                not_asked_reason=self.state.get("stop_reason") or "time budget",
                skipped=self.state.get("skipped")), self.part2)
        except Exception as exc:  # surfaced in the UI rather than lost in a thread
            self.error = f"{type(exc).__name__}: {exc}"

    # ---- the chat side ----------------------------------------------------------------
    def wait_for_turn(self, timeout: float = 15.0) -> Turn | None:
        """The next question, or None once the interview has finished (or on timeout)."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                self.current = self.candidate.turns.get(timeout=0.05)
                return self.current
            except queue.Empty:
                if not self._thread.is_alive():
                    self.current = None
                    return None
        return self.current

    def answer(self, text: str, timeout: float = 15.0) -> Turn | None:
        self.candidate.answers.put(text)
        return self.wait_for_turn(timeout)

    def end(self, timeout: float = 15.0) -> None:
        """End early: findings so far are kept, the rest is listed as not asked."""
        if self._thread.is_alive():
            self.candidate.answers.put(_END)
            self._thread.join(timeout)
        self.current = None
