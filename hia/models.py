"""Data records exchanged between agents."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Passage:
    pid: str
    circular_id: str
    scheme: str
    jurisdiction: str
    doc_type: str
    page: int
    effective_date: str
    text_hi: str
    text_en: str
    supersedes: str | None = None


@dataclass
class Fact:
    """A verified, citable fact in the shared fact bank (long-term memory)."""

    fact_id: str
    scheme: str
    topic: str
    kind: str  # "number" | "list"
    unit: str
    circular_id: str
    page: int
    pid: str
    effective_date: str
    quote_hi: str
    quote_en: str
    value: float | None = None
    items: list[str] = field(default_factory=list)
    jurisdiction: str = ""        # facts are keyed by (scheme, jurisdiction, topic)
    doc_type: str = "circular"    # only an official "circular" can become the reference answer
    supersedes: str | None = None  # circular_id this document says it amends, if any
    status: str = "current"  # "current" | "superseded" | "conflict" | "pending_review"
    superseded_by: str | None = None
    supersession_basis: str | None = None  # "explicit" (named in `supersedes`) | "date-inferred"
    corroborated_by: list[str] = field(default_factory=list)  # other documents stating the same value

    def display_value(self) -> str:
        if self.kind == "list":
            return ", ".join(self.items)
        if self.value is None:
            return "?"
        v = int(self.value) if float(self.value).is_integer() else self.value
        return f"{v:,}" if isinstance(v, int) else str(v)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Question:
    qid: str
    kind: str  # "factual" | "behavioral"
    topic: str
    text_hi: str
    text_en: str
    answer_type: str = "free"  # "number" | "list" | "free"
    fact_id: str | None = None
    strategy: str = ""
    critic_score: int = 0
    # Version pin, written when the question is committed: which fact version
    # the question was written against. The interview refuses to grade
    # against a fact that has since changed (see graphs/interview.py).
    fact_version: dict[str, Any] = field(default_factory=dict)
    # Scenario questions only ("income ₹2,40,000 — is this family eligible?"):
    # the reference conclusion, worked out from the cited fact when drafted.
    # None means the question asks for no eligibility conclusion.
    expected_eligible: bool | None = None
    # Who wrote the draft: the LLM provider ('claude'), 'offline (fallback)' if the
    # provider failed, or 'offline' in offline mode.
    drafted_by: str = ""
    # Adaptive interviewing (see agents/planner.py). A topic can have a "main"
    # question, always on the agenda, and a "probe": a harder scenario version
    # the Planner asks only after a strong answer to the main question.
    role: str = "main"            # "main" | "probe"
    probe_of: str | None = None   # for a probe: the qid of its main question
    level: str = ""               # "recall" (asks for the fact) | "scenario" (applies it) | "" (behavioural)
    # Behavioural only: points a good answer usually touches, checked as mentioned / not (hia/checklist.py).
    # Never a score. Rule-linked points carry the pinned fact's figure.
    checklist: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Finding:
    """Outcome for one interview question (short-term, per-session memory)."""

    qid: str
    topic: str
    kind: str
    # matched | partial | missing | unverified | wrong | outdated | ambiguous | recorded | unclear | stale
    # | interrupted (the candidate ended the session before any answer to this question was graded)
    verdict: str
    answers_hi: list[str] = field(default_factory=list)
    translations_en: list[str] = field(default_factory=list)
    matched_items: list[str] = field(default_factory=list)
    missing_items: list[str] = field(default_factory=list)
    wrong_items: list[str] = field(default_factory=list)  # named by the candidate, not in the circular
    stated_values: list[float] = field(default_factory=list)
    fact_id: str | None = None
    superseded_fact_ids: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    # Who produced the last grade: 'rules', the LLM provider, or 'offline (fallback)'.
    graded_by: str = ""
    # How the verdict was reached, so a prompted answer is not reported as plain "correct":
    first_verdict: str = ""   # the grade of the first answer, before any follow-up / confirm / repeat
    followups: int = 0        # follow-ups asked (a list follow-up describes a missing item)
    confirms: int = 0         # confirmation requests (sent only when the answer was doubted)
    repeats: int = 0          # "please repeat" requests after a low-confidence transcript
    # Clarification turns: the candidate asked ("समझ नहीं आया") instead of answering. Not graded;
    # each entry is {"request", "reply_hi", "reply_en", "decided_by"}.
    clarifications: list[dict] = field(default_factory=list)
    trail: list[list[str]] = field(default_factory=list)  # [mode, verdict] per turn, e.g. ["followup", "matched"]
    asked_because: str = ""   # the Planner's reason for asking this question next
    claims: list[dict] = field(default_factory=list)  # per turn: what the Reader (LLM) understood, if it ran
    # Behavioural only: [{"point", "covered", "evidence", "how", "prompted"}] (hia/checklist.py). Not a score.
    checklist: list[dict] = field(default_factory=list)
    # Behavioural only: the deeper follow-up the Prober chose ({"text_hi", "target", "decided_by", ...}), if any.
    probe: dict = field(default_factory=dict)


@dataclass
class AgentMessage:
    """One handoff on the message bus. The trace of these IS the demo."""

    step: int
    sender: str
    receiver: str
    kind: str  # propose | approve | reject | rank | publish | commit | ask | answer | grade | denied | ...
    summary: str
    payload: dict[str, Any] = field(default_factory=dict)
    msg_id: str = ""              # "#027"
    task_id: str = ""             # "research:GAY24-p1" | "prepare:income_limit" | "interview:<qid>"
    reply_to: str | None = None   # msg_id of the request this message answers
    attempt: int = 0              # 1-based try number within the task (0 = not a retryable step)
    sender_role: str = "agent"    # agent | tool | controller | human
    receiver_role: str = "agent"
