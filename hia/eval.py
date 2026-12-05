"""Evaluation harness: numbers for the report's "Evaluation and results" section.

    python -m hia.cli eval                 # prints the headline numbers, writes samples/eval_results.md

Everything runs offline and deterministically on the FICTIONAL data (see
data/DISCLAIMER.md). It measures:

1. Grader accuracy. Each labelled answer in data/eval/answers.jsonl is graded
   by the real VerifierAgent (first turn only) and compared with its "grade" label.
2. Interview outcome. The same cases run through the real interview graph,
   with follow-ups, confirmations and repeats, and the recorded verdict is
   compared with the "final" label.
3. Research correctness. The fact bank is compared with data/eval/gold_facts.json,
   with the circulars arriving in file order and in reverse order.
4. Prepare quality. The Critic's prune rate, and how many committed questions
   leak the answer or are too generic.
5. Retrieval hit@1 / hit@3, with English queries vs Hindi glossary queries.

The ablation is the multi-agent evidence. The same labels are run through a
ONE-WAY variant: the same agents and tools, but every hand-off happens once
and nobody checks anyone.
  * research:  the Researcher's first reading is published. No Verifier, no retry.
  * fact bank: the last passage to arrive wins. No supersession rules and no press-note rule.
  * prepare:   the Curator's first draft is committed. No Critic.
  * interview: the first answer is graded once against that bank, with no
               superseded history, and recorded. No follow-up, confirm or repeat.
               Its five hand-offs are still posted on a bus, so the message
               cost of both variants is counted, not assumed.

For each one-way error, `one_way_causes` puts back each missing step on its
own (a checked reference fact, the superseded history, the interview loop)
and re-runs the case; a step is named only if it alone fixes the case.
"""

from __future__ import annotations

import json
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

from .agents import CriticAgent, CuratorAgent, ResearcherAgent, RunContext, VerifierAgent
from .agents.critic import REVEALS_FIGURE, REVEALS_ITEM, TOO_GENERIC
from .agents.verifier import expected_conclusion
from .bus import MessageBus
from .config import DATA_DIR, SAMPLES_DIR, Settings
from .graphs import run_interview, run_prepare, run_research
from .llm import OfflineLLM
from .llm.base import LLMClient
from .models import Fact, Passage, Question
from .tools.corpus import load_json, load_passages, load_postings
from .tools.retrieval import search

EVAL_DIR = DATA_DIR / "eval"
POSTING_ID = "housing_field_officer"
# What the scripted candidate says once its turns run out (an honest "that is all I know").
OUT_OF_TURNS = "इससे ज़्यादा मुझे नहीं पता।"


# ---- inputs ------------------------------------------------------------------------
def load_cases(path: Path = EVAL_DIR / "answers.jsonl") -> list[dict]:
    """One JSON object per line. A turn is a string or {"text": ..., "confidence": ...}.
    A line with a "_disclaimer" key (the file's first line) is not a case."""
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            case = json.loads(line)
            if "_disclaimer" in case:
                continue
            case["turns"] = [t if isinstance(t, dict) else {"text": t} for t in case["turns"]]
            cases.append(case)
    return cases


def load_gold(path: Path = EVAL_DIR / "gold_facts.json") -> list[dict]:
    return load_json(path)["facts"]


class EvalCandidate:
    """Replays one case's turns in order, whatever the Interviewer asks."""

    name = "candidate"

    def __init__(self, case: dict) -> None:
        self.candidate_id = case["id"]
        self.turns = list(case["turns"])
        self.modes: list[str] = []

    def respond(self, q: Question, mode: str, prompt_hi: str) -> tuple[str, float]:
        self.modes.append(mode)
        if not self.turns:
            return OUT_OF_TURNS, 1.0
        turn = self.turns.pop(0)
        return turn["text"], float(turn.get("confidence", 1.0))


# ---- the one-way variant -------------------------------------------------------------
def fact_from(p: Passage, proposal: dict) -> Fact:
    """Build a Fact from a passage and a proposal, as research.publish does."""
    return Fact(fact_id=f"{p.circular_id}:{p.pid}", scheme=p.scheme, topic=proposal["topic"],
                kind=proposal["kind"], unit=proposal["unit"], circular_id=p.circular_id, page=p.page,
                pid=p.pid, effective_date=p.effective_date, quote_hi=p.text_hi, quote_en=p.text_en,
                value=proposal["value"], items=proposal["items"], jurisdiction=p.jurisdiction,
                doc_type=p.doc_type, supersedes=p.supersedes)


class OneWayBank:
    """A fact store with no rules: the last fact to arrive for (scheme, topic) wins."""

    def __init__(self) -> None:
        self.facts: dict[tuple[str, str], Fact] = {}

    def current(self, scheme: str, topic: str) -> Fact | None:
        return self.facts.get((scheme, topic))

    def get(self, fact_id: str | None) -> Fact | None:
        return next((f for f in self.facts.values() if f.fact_id == fact_id), None)

    def all(self) -> list[Fact]:
        return list(self.facts.values())


def one_way_research(ctx: RunContext, passages: list[Passage]) -> OneWayBank:
    """The Researcher's first reading of each passage is published. Nobody checks it."""
    researcher, bank = ResearcherAgent(ctx), OneWayBank()
    for p in passages:
        proposal = researcher.propose(p, attempt=0)
        if proposal is not None:
            bank.facts[(p.scheme, proposal["topic"])] = fact_from(p, proposal)
    return bank


def one_way_prepare(ctx: RunContext, bank: OneWayBank, posting: dict, all_postings: list[dict]) -> list[Question]:
    """The Curator's first draft for each duty is committed. No Critic."""
    curator, committed = CuratorAgent(ctx), []
    for item in curator.plan_agenda(posting, all_postings):
        fact = bank.current(posting["scheme"], item["topic"]) if item["topic"] else None
        if fact is not None:
            committed.append(curator.draft(fact, posting["scheme"])[0])
    return committed


# ---- one system under test -------------------------------------------------------------
@dataclass
class Variant:
    """One way of wiring the agents, ready to be scored."""

    name: str
    ctx: RunContext
    bank: object                      # FactBankReader (full) or OneWayBank (one-way)
    questions: list[Question]         # factual questions that prepare committed
    prune: dict = field(default_factory=dict)

    def current(self, scheme: str, topic: str) -> Fact | None:
        return self.bank.current(scheme, topic)


def _ctx(llm: LLMClient, store: Path) -> RunContext:
    return RunContext.create(Settings(), llm, MessageBus(), store_dir=store)


def build_full(llm: LLMClient, store: Path, passages: list[Passage], posting: dict,
               postings: list[dict]) -> Variant:
    ctx = _ctx(llm, store)
    run_research(ctx, passages)
    prep = run_prepare(ctx, posting, postings)
    kinds = Counter(m.kind for m in ctx.bus.messages if m.sender == "critic")
    rejects = [m for m in ctx.bus.messages if m.sender == "critic" and m.kind == "reject"]
    reasons = Counter(r for m in rejects for r in m.payload["verdict"]["reasons"])
    reviewed = kinds["reject"] + kinds["rank"] + kinds["approve"]  # every reviewed draft gets one of these
    revisions = sum(1 for m in ctx.bus.messages if m.kind == "revise")
    prune = {"reviewed": reviewed, "rejected": kinds["reject"], "revisions": revisions,
             "leaks_caught": reasons[REVEALS_FIGURE] + reasons[REVEALS_ITEM], "generic_caught": reasons[TOO_GENERIC]}
    return Variant("full", ctx, ctx.bank, [q for q in prep["questions"] if q.kind == "factual"], prune)


def build_one_way(llm: LLMClient, store: Path, passages: list[Passage], posting: dict,
                  postings: list[dict]) -> Variant:
    ctx = _ctx(llm, store)  # its own (empty) FactBank: the one-way variant never writes it
    bank = one_way_research(ctx, passages)
    return Variant("one-way", ctx, bank, one_way_prepare(ctx, bank, posting, postings))


# ---- 1 + 2: grading and interview outcomes -----------------------------------------------
def case_question(ctx: RunContext, case: dict, fact: Fact) -> Question:
    """The question for a case, from data/question_templates.json ("specific" unless the case says otherwise).

    A topic with no such template (assistance_amount offers only drafts the
    Critic rejects) is asked with the Curator's direct question instead.
    """
    spec = ctx.glossary.spec(fact.topic)
    tpl = ctx.templates["topics"][fact.topic].get(case.get("template", "specific"))
    if tpl is None:
        direct = CuratorAgent(ctx).direct_question(fact, fact.scheme)
        tpl = {"hi": direct.text_hi, "en": direct.text_en}
    fill = {"scheme_hi": ctx.glossary.scheme_name(fact.scheme, "hi"),
            "scheme_en": ctx.glossary.scheme_name(fact.scheme, "en"),
            "label_hi": spec["label_hi"], "label_en": spec["label_en"]}
    text_hi = tpl["hi"].format(**fill)
    expected = (expected_conclusion(text_hi, fact.value, spec.get("eligible_if"))
                if fact.kind == "number" else None)
    return Question(qid=f"E-{case['id']}", kind="factual", topic=fact.topic, text_hi=text_hi,
                    text_en=tpl["en"].format(**fill), answer_type=fact.kind, fact_id=fact.fact_id,
                    expected_eligible=expected)


def grade_first_turn(ctx: RunContext, case: dict, fact: Fact | None, history: list[Fact]) -> str:
    """The Verifier's verdict on the first turn alone, against `fact` and its superseded `history`."""
    if fact is None:
        return "no_reference"
    q = case_question(ctx, case, fact)
    return VerifierAgent(ctx).grade(fact, history, case["turns"][0]["text"], [], question_hi=q.text_hi,
                                    expected_eligible=q.expected_eligible)["verdict"]


def full_history(v: Variant, fact: Fact | None) -> list[Fact]:
    """The superseded versions the full system's fact bank keeps for this fact's topic."""
    return v.bank.history(fact.scheme, fact.topic, fact.jurisdiction or None) if fact else []


def first_grade(v: Variant, case: dict) -> str:
    """The Verifier's verdict on the first turn alone (no interview loop).
    Supersession awareness: only the full system grades against the superseded history."""
    fact = v.current(case["scheme"], case["topic"])
    return grade_first_turn(v.ctx, case, fact, full_history(v, fact) if v.name == "full" else [])


def run_loop(ctx: RunContext, case: dict, fact: Fact) -> dict:
    """The real interview graph (follow-ups, confirmations, repeats) for one case, on ctx's fact bank."""
    q = case_question(ctx, case, fact)
    q.fact_version = ctx.bank.pin(fact)
    before = len(ctx.bus.messages)
    candidate = EvalCandidate(case)
    finding = run_interview(ctx, [q], candidate)["findings"][0]
    return {"verdict": finding.verdict, "turns": len(candidate.modes), "modes": candidate.modes,
            "messages": len(ctx.bus.messages) - before}


def one_way_interview(v: Variant, case: dict) -> dict:
    """One-way: ask once, grade the first answer once, record it. The five hand-offs are
    posted on the variant's own bus (the same protocol as the full system), so the
    message cost is counted, not assumed."""
    bus, fact = v.ctx.bus, v.current(case["scheme"], case["topic"])
    before, task = len(bus.messages), f"interview:E-{case['id']}"
    verdict = first_grade(v, case)
    ask = bus.send("interviewer", "candidate", "ask", f"(question) {case['id']}", task=task, attempt=1)
    answer = bus.send("candidate", "interviewer", "answer", case["turns"][0]["text"], reply_to=ask, attempt=1)
    request = bus.send("interviewer", "verifier", "grade_request", f"grade against {fact.fact_id if fact else '—'}",
                       reply_to=answer, attempt=1)
    graded = bus.send("verifier", "interviewer", "grade", verdict, reply_to=request, attempt=1)
    bus.send("interviewer", "report", "record", f"E-{case['id']} → {verdict}", reply_to=graded)
    return {"verdict": verdict, "turns": 1, "messages": len(bus.messages) - before}


def interview_outcome(v: Variant, case: dict) -> dict:
    """Full: the real interview graph. One-way: the first answer's grade is the record."""
    if v.name != "full":
        return one_way_interview(v, case)
    return run_loop(v.ctx, case, v.current(case["scheme"], case["topic"]))


# What each missing coordination step is called in the write-up.
CAUSE_REFERENCE = "wrong reference fact (no Verifier at research time)"
CAUSE_HISTORY = "outdated answer called wrong (no supersession history)"
CAUSE_TURNS = "needed a second turn (no follow-up / repeat)"
CAUSE_CONFIRM = "needed the confirmation question (optional, off by default in both variants)"
CAUSE_SEVERAL = "needs more than one of the missing steps at once"
CAUSE_GRADER = "grader error (same in both variants)"


def one_way_causes(case: dict, got: str, full_got: str, full: Variant, one_way: Variant,
                   loop_ctx: RunContext, confirm_got: str | None = None) -> list[str]:
    """Which missing coordination steps, each restored *on its own*, fix a one-way error.

    The one-way variant lacks three things: a checked reference fact, the
    superseded history and the extra interview turns. Each is put back alone
    and the case is re-run; a step is a cause only if that alone gives the
    label. A case can have several causes. [] means the one-way result was right.
    """
    if got == case["final"]:
        return []
    want = case["final"]
    ow_fact = one_way.current(case["scheme"], case["topic"])
    full_fact = full.current(case["scheme"], case["topic"])
    causes = []
    if full_fact is not None and (ow_fact is None or ow_fact.fact_id != full_fact.fact_id) \
            and grade_first_turn(full.ctx, case, full_fact, []) == want:
        causes.append(CAUSE_REFERENCE)
    if ow_fact is not None and grade_first_turn(one_way.ctx, case, ow_fact, full_history(full, full_fact)) == want:
        causes.append(CAUSE_HISTORY)
    loop_fact = loop_ctx.bank.current(case["scheme"], case["topic"])
    if loop_fact is not None and run_loop(loop_ctx, case, loop_fact)["verdict"] == want:
        causes.append(CAUSE_TURNS)
    if not causes:
        causes.append(CAUSE_SEVERAL if full_got == want else
                      CAUSE_CONFIRM if confirm_got == want else CAUSE_GRADER)
    return causes


def loop_context(llm: LLMClient, store: Path, one_way: Variant) -> RunContext:
    """A context whose fact bank holds exactly the one-way facts as current (no history),
    so the interview loop can be restored without restoring anything else."""
    ctx = _ctx(llm, store)
    writer = ctx.bank_writer("research_controller")
    for f in one_way.bank.all():
        writer.add(replace(f, doc_type="circular", supersedes=None, status="current"))  # as published, unchecked
    return ctx


def score(pairs: list[tuple[str, str]]) -> dict:
    """pairs: (label, predicted). Accuracy plus a confusion matrix {label: {predicted: n}}."""
    confusion: dict[str, Counter] = defaultdict(Counter)
    for label, got in pairs:
        confusion[label][got] += 1
    correct = sum(1 for label, got in pairs if label == got)
    return {"n": len(pairs), "correct": correct, "accuracy": correct / len(pairs) if pairs else 0.0,
            "confusion": {k: dict(c) for k, c in confusion.items()}}


# ---- 3: research against the gold facts -------------------------------------------------
def research_check(bank: object, gold: list[dict]) -> dict:
    wrong = []
    for g in gold:
        f = bank.current(g["scheme"], g["topic"])
        got = None if f is None else (sorted(f.items) if f.kind == "list" else f.value)
        want = sorted(g["items"]) if "items" in g else g["value"]
        if got != want:
            wrong.append({**g, "got": got, "source": f.fact_id if f else None,
                          "doc_type": f.doc_type if f else None})
    return {"n": len(gold), "correct": len(gold) - len(wrong), "wrong": wrong}


# ---- 4: question quality ------------------------------------------------------------------
def audit_questions(ctx: RunContext, v: Variant) -> dict:
    """Run the Critic's rubric over what was committed (for one-way this is an after-the-fact audit)."""
    critic, bad = CriticAgent(ctx), []
    for q in v.questions:
        verdict = critic.review(q, v.bank.get(q.fact_id))
        if not verdict["passed"]:
            bad.append({"qid": q.qid, "text_hi": q.text_hi, "reasons": verdict["reasons"]})
    return {"committed": len(v.questions), "failing": bad}


# ---- 5: retrieval ---------------------------------------------------------------------------
def retrieval_check(ctx: RunContext) -> dict:
    """For every current fact, query the bank with the topic's English terms and with its Hindi glossary terms."""
    rows = {"English glossary terms": "en", "Hindi glossary terms": "hi"}
    out = {}
    facts = [f for f in ctx.bank.all() if f.status == "current"]
    for label, key in rows.items():
        hit1 = hit3 = 0
        for f in facts:
            hits = [h.topic for h, _ in search(ctx.bank, f.scheme, ctx.glossary.spec(f.topic)[key], top_k=3)]
            hit1 += bool(hits[:1] == [f.topic])
            hit3 += f.topic in hits
        out[label] = {"n": len(facts), "hit@1": hit1, "hit@3": hit3}
    return out


# ---- the whole run ----------------------------------------------------------------------------
def run_eval(llm: LLMClient | None = None, cases_path: Path = EVAL_DIR / "answers.jsonl",
             gold_path: Path = EVAL_DIR / "gold_facts.json", data_dir: Path = DATA_DIR) -> dict:
    llm = llm or OfflineLLM()
    cases, gold = load_cases(cases_path), load_gold(gold_path)
    passages = load_passages(data_dir / "circulars")
    postings = load_postings(data_dir / "postings")
    posting = next(p for p in postings if p["posting_id"] == POSTING_ID)
    with tempfile.TemporaryDirectory(prefix="hia_eval_") as tmp:  # throw-away stores, removed afterwards
        return _run(llm, cases, gold, passages, posting, postings, Path(tmp))


def _run(llm: LLMClient, cases: list[dict], gold: list[dict], passages: list[Passage], posting: dict,
         postings: list[dict], tmp: Path) -> dict:
    full = build_full(llm, tmp / "full", passages, posting, postings)
    one_way = build_one_way(llm, tmp / "one_way", passages, posting, postings)
    # Arrival order matters to a bank without rules: run both again with the circulars reversed.
    rev = list(reversed(passages))
    research = {
        "file order": {"full": research_check(full.bank, gold), "one-way": research_check(one_way.bank, gold)},
        "reverse order": {
            "full": research_check(build_full(llm, tmp / "full_rev", rev, posting, postings).bank, gold),
            "one-way": research_check(one_way_research(_ctx(llm, tmp / "ow_rev"), rev), gold)},
    }

    loop_ctx = loop_context(llm, tmp / "one_way_loop", one_way)
    rows = []
    for case in cases:
        row = {"id": case["id"], "category": case["category"], "topic": case["topic"],
               "answer": case["turns"][0]["text"], "grade_label": case.get("grade"), "final_label": case["final"]}
        if case.get("grade"):
            row["grade_full"] = first_grade(full, case)
            row["grade_one_way"] = first_grade(one_way, case)
        row["full"] = interview_outcome(full, case)
        full.ctx.settings.confirm_answers = True   # the optional "do you confirm?" turn, for comparison
        row["full_confirm"] = interview_outcome(full, case)
        full.ctx.settings.confirm_answers = False
        row["one_way"] = interview_outcome(one_way, case)
        row["one_way_causes"] = one_way_causes(case, row["one_way"]["verdict"], row["full"]["verdict"],
                                               full, one_way, loop_ctx, row["full_confirm"]["verdict"])
        rows.append(row)

    graded = [r for r in rows if r["grade_label"]]
    return {
        "llm": llm.name,
        "cases": rows,
        "grader": score([(r["grade_label"], r["grade_full"]) for r in graded]),
        "grader_one_way": score([(r["grade_label"], r["grade_one_way"]) for r in graded]),
        "interview": {
            "full": score([(r["final_label"], r["full"]["verdict"]) for r in rows]),
            "full_confirm": score([(r["final_label"], r["full_confirm"]["verdict"]) for r in rows]),
            "one-way": score([(r["final_label"], r["one_way"]["verdict"]) for r in rows]),
        },
        "turns": {"full": sum(r["full"]["turns"] for r in rows),
                  "full_confirm": sum(r["full_confirm"]["turns"] for r in rows),
                  "one-way": sum(r["one_way"]["turns"] for r in rows)},
        "research": research,
        "prepare": {"full": audit_questions(full.ctx, full), "one-way": audit_questions(full.ctx, one_way),
                    "prune": full.prune},
        "retrieval": retrieval_check(full.ctx),
        "messages": {"full": sum(r["full"]["messages"] for r in rows),
                     "one-way": sum(r["one_way"]["messages"] for r in rows)},
    }


# ---- the write-up -----------------------------------------------------------------------------
VERDICT_ORDER = ("matched", "partial", "outdated", "wrong", "ambiguous", "missing", "unverified")


def _pct(a: int, n: int) -> str:
    return f"{a}/{n} ({100 * a / n:.0f}%)" if n else "0/0"


def _num(v) -> str:
    return f"{v:,.0f}" if isinstance(v, (int, float)) else str(v)


def _confusion(conf: dict) -> list[str]:
    cols = [v for v in VERDICT_ORDER if any(v in row for row in conf.values())]
    cols += sorted({g for row in conf.values() for g in row} - set(cols))
    lines = ["| label ↓ / got → | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for label in [v for v in VERDICT_ORDER if v in conf] + sorted(set(conf) - set(VERDICT_ORDER)):
        cells = [(f"**{conf[label].get(c, 0)}**" if c == label else str(conf[label].get(c, 0) or "·"))
                 for c in cols]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return lines


def render_markdown(r: dict) -> str:
    """samples/eval_results.md. No timestamps, so the file only changes when the results do."""
    g, full, ow = r["grader"], r["interview"]["full"], r["interview"]["one-way"]
    rows = r["cases"]
    cats = Counter(c["category"] for c in rows)
    out = [
        "# Evaluation results (preliminary)",
        "",
        "> ⚠️ **All data here is fictional** (see `data/DISCLAIMER.md`). The circulars, figures and "
        "labelled answers in `data/eval/` were written during development by the project author with an AI "
        "coding assistant, not by an independent reviewer, and errors were fixed against these same cases: "
        "this is a **development set**, not a held-out test. All results are offline rules. These numbers show "
        "how the design behaves on a small, hand-made set. They are not a measure of real-world accuracy.",
        "",
        f"Generated by `python -m hia.cli eval` · LLM: `{r['llm']}` · {len(rows)} labelled answers "
        f"({', '.join(f'{k} {v}' for k, v in sorted(cats.items()))}).",
        "",
        "## Headline: full multi-agent system vs one-way ablation",
        "",
        "The one-way variant uses the same agents and tools, but every hand-off happens once and nobody "
        "checks anyone. The Verifier does not check research proposals, so there is no retry. The fact bank "
        "keeps whichever fact arrived last and has no supersession rules. The Critic does not review drafts. "
        "The interview grades the first answer once, with no superseded history, and asks no follow-up, "
        "confirmation or repeat.",
        "",
        "| Measure | Full system | One-way |",
        "|---|---|---|",
        f"| Interview outcome matches the final label | **{_pct(full['correct'], full['n'])}** | "
        f"{_pct(ow['correct'], ow['n'])} |",
        f"| First-turn grade matches the first-turn label | {_pct(g['correct'], g['n'])} "
        f"| {_pct(r['grader_one_way']['correct'], r['grader_one_way']['n'])} |",
    ]
    for order, res in r["research"].items():
        out.append(f"| Fact bank matches the gold facts ({order}) | {_pct(res['full']['correct'], res['full']['n'])} "
                   f"| {_pct(res['one-way']['correct'], res['one-way']['n'])} |")
    pf, po = r["prepare"]["full"], r["prepare"]["one-way"]
    fc, t = r["interview"].get("full_confirm"), r.get("turns", {})
    out += [
        f"| Candidate turns for the {len(rows)} cases (questions answered) | {t.get('full', '—')} "
        f"| {t.get('one-way', '—')} |",
        f"| Bus messages for the {len(rows)} interview cases (all parties, counted on the bus) "
        f"| {r['messages']['full']} | {r['messages']['one-way']} |",
        "",
        "Two labels per case: the *first-turn* label is what the first answer alone deserves; the *final* "
        "label is what a careful examiner records after the whole exchange. Some final labels need a turn the "
        "one-way variant does not have (a follow-up, a confirmation or a repeat), so the first-turn row is the "
        "fairer comparison of the grading itself, and the final row shows what the extra turns add.",
        "",
        "**Confirmation question (optional, off by default).** The full system no longer asks \u201cdo you "
        "confirm?\u201d after a wrong, outdated or unsure answer: it was repetitive and cost time. With it switched "
        f"on (`confirm_answers`), the interview outcome is {_pct(fc['correct'], fc['n']) if fc else '—'} with "
        f"{t.get('full_confirm', '—')} candidate turns, against {_pct(full['correct'], full['n'])} with "
        f"{t.get('full', '—')} turns without it. The difference is candidates who corrected a slip when asked "
        "to confirm; without the question, their first answer is recorded.",
        "",
        "The messages row is the cost of the extra coordination: the full system sends "
        f"{r['messages']['full'] / max(1, r['messages']['one-way']):.1f}× as many messages. Both columns are "
        "counted on a real bus (ask, answer, grade request, grade, record; plus every follow-up, confirmation "
        "and repeat in the full system), and include the candidate's answers and the report records.",
        "",
        "Why the one-way variant got cases wrong. Each missing step (a checked reference fact, the superseded "
        "history, the extra turns) is put back on its own and the case is re-run; a step is listed if that "
        "alone fixes the case, so a case can appear in more than one row:",
        "",
        "| Missing step | Cases |",
        "|---|---|",
    ]
    causes: dict[str, list[str]] = defaultdict(list)
    for c in rows:
        for cause in c["one_way_causes"]:
            causes[cause].append(c["id"])
    out += [f"| {k} | {len(v)}: {', '.join(v)} |" for k, v in sorted(causes.items(), key=lambda kv: (-len(kv[1]), kv[0]))]
    out.append("")

    out += ["## 1. Grader accuracy (Verifier, first turn only)", "",
            f"Accuracy: **{_pct(g['correct'], g['n'])}**, over the cases that have a first-turn label. "
            "Low-confidence transcripts are not graded, so they are left out.", "", *_confusion(g["confusion"]), ""]
    errors = [c for c in rows if c["grade_label"] and c["grade_label"] != c["grade_full"]]
    if errors:
        out += ["Grader errors (known gaps, left in on purpose):", ""]
        out += [f"- `{c['id']}` ({c['category']}) “{c['answer']}”: label **{c['grade_label']}**, "
                f"got **{c['grade_full']}**" for c in errors]
        out.append("")

    out += ["## 2. Interview outcome (after follow-ups, confirmations and repeats)", "",
            "### Full system", "", *_confusion(full["confusion"]), "", "### One-way", "",
            *_confusion(ow["confusion"]), "", "### Per category", "",
            "| Category | n | Full | One-way |", "|---|---|---|---|"]
    for cat in sorted(cats):
        cs = [c for c in rows if c["category"] == cat]
        out.append(f"| {cat} | {len(cs)} | {sum(c['full']['verdict'] == c['final_label'] for c in cs)} "
                   f"| {sum(c['one_way']['verdict'] == c['final_label'] for c in cs)} |")
    out += ["", "<details><summary>Every case</summary>", "",
            "| id | category | first answer | label (first → final) | full (turns) | one-way |",
            "|---|---|---|---|---|---|"]
    for c in rows:
        mark = "" if c["full"]["verdict"] == c["final_label"] else " ✗"
        mark_ow = "" if c["one_way"]["verdict"] == c["final_label"] else " ✗"
        out.append(f"| {c['id']} | {c['category']} | {c['answer']} | {c['grade_label'] or '—'} → {c['final_label']} "
                   f"| {c['full']['verdict']}{mark} ({c['full']['turns']}) | {c['one_way']['verdict']}{mark_ow} |")
    out += ["", "</details>", ""]

    out += ["## 3. Research: fact bank vs gold facts", "",
            "Each variant reads the same circulars twice: in file order, then in reverse order.", ""]
    for order, res in r["research"].items():
        for name in ("full", "one-way"):
            wrong = res[name]["wrong"]
            detail = "; ".join(f"{w['scheme']}/{w['topic']} = {_num(w['got'])} from `{w['source']}` ({w['doc_type']}), "
                               f"gold {_num(w.get('value', w.get('items')))}" for w in wrong) or "all correct"
            out.append(f"- **{name}, {order}:** {_pct(res[name]['correct'], res[name]['n'])}. {detail}")
    out.append("")

    pr = r["prepare"]["prune"]
    out += ["## 4. Prepare: Critic prune rate and question quality", "",
            f"- Drafts the Critic reviewed: {pr['reviewed']}. Rejected (pruned): **{_pct(pr['rejected'], pr['reviewed'])}**. "
            f"Too generic: {pr['generic_caught']}. Answer leaks: {pr['leaks_caught']}.",
            f"- Draft revisions (the Critic rejected every draft, the Curator redrafted from its reasons): "
            f"{pr['revisions']}.",
            f"- Full system: {pf['committed']} questions committed, {len(pf['failing'])} of them fail the rubric "
            "(by construction: it commits only drafts that this same rubric passed).",
            f"- One-way (the Curator's first draft, no Critic): {po['committed']} committed, "
            f"{len(po['failing'])} fail the rubric:"]
    out += [f"  - `{b['qid']}`: {b['text_hi']} ({'; '.join(b['reasons'])})" for b in po["failing"]]
    out += ["- Caveat: these two counts are not independent evidence. The full system commits only rubric-passing "
            "drafts and the offline templates list the generic 'open' draft first, so \"first draft\" is the worst "
            "case. If a draft were picked at random, the expected failure rate would be about the prune rate above. "
            "The 'leading' assistance_amount draft states the figure, so leak catching and the masked "
            "redraft are exercised here and in the demo trace (`tests/test_reflection.py` covers more cases).", ""]

    out += ["## 5. Retrieval hit@1 / hit@3 (keyword search over the Hindi quotes)", "",
            "| Query | n | hit@1 | hit@3 |", "|---|---|---|---|"]
    out += [f"| {k} | {v['n']} | {_pct(v['hit@1'], v['n'])} | {_pct(v['hit@3'], v['n'])} |"
            for k, v in r["retrieval"].items()]
    out += ["", "English queries find nothing because the fact bank holds Hindi text. This is the cross-lingual "
            "gap that the Curator's query rewrite closes, by retrying with Hindi glossary terms. Multilingual "
            "embeddings are the next step (docs/ROADMAP.md).", ""]

    out += ["## Not measured yet", "",
            "- LLM mode: every number above is from the deterministic offline rules.",
            "- Latency: offline runs take milliseconds, so timing them says nothing about the real system.",
            "- A second jurisdiction, exception clauses and injected text in circulars. The code supports "
            "jurisdictions, but the fictional corpus has only one.",
            "- Inter-rater agreement on the labels: one person (me) wrote them all.", ""]
    return "\n".join(out)


def write_results(path: Path = SAMPLES_DIR / "eval_results.md", llm: LLMClient | None = None) -> tuple[Path, dict]:
    result = run_eval(llm)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_markdown(result), encoding="utf-8")
    return path, result
