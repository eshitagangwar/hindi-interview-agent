"""Question-quality audit: evidence that a prepared question set is good and meaningful.

The Critic's rubric decides which drafts are kept, so its scores cannot also be
the proof that the kept questions are good (that would be marking your own
homework). This audit adds evidence that does not come from the Critic:

1. Automatic checks (rules, no LLM), per question:
   * job_link     — the question tests a duty listed in the job posting;
   * source       — the reference answer is written in the cited circular's own
                    quote, and that circular is still the one in force;
   * no_giveaway  — the question does not contain the answer (same leak test as
                    the clarification replies, agents/clarifier.py);
   * one_thing    — it asks one thing, and that thing is what the source answers
                    (a second question part would go ungraded).
2. Discrimination test: simulated candidates answer each fact question and the
   real Verifier grades them. A meaningful question gives credit to the
   candidate who knows the rule in force and to nobody else: not the one with the
   old figure, not the vague one, not the one who does not know.
3. Independent judge (optional, needs an LLM): a separate prompt playing a
   recruitment-panel member scores each question 1-5 on relevance, clarity,
   fairness and meaningfulness, and, blind and in random order, picks between
   the prepared question and the generic question an interviewer would
   otherwise ask ("What do you know about X?").
4. Human ratings: a CSV sheet with the same four criteria for teachers or
   peers to fill in; `summarise_ratings` turns filled sheets into averages.
   This is the strongest evidence of the four; the others are reproducible.
"""

from __future__ import annotations

import csv
import random
import re
import statistics
import json
from pathlib import Path
from typing import Any

from .agents import CuratorAgent, RunContext
from .agents.clarifier import leaks
from .agents.interviewer import _indian
from .agents.verifier import VerifierAgent
from .llm.base import validated
from .models import Fact, Question
from .tools.numbers import normalise, values

CRITERIA = ("relevance", "clarity", "fairness", "meaningful")
CRITERIA_HELP = {
    "relevance": "tests something this job's duties need",
    "clarity": "clear, natural Hindi; one thing asked",
    "fairness": "a trained officer could answer it from the official source; one correct answer",
    "meaningful": "separates a prepared candidate from an unprepared one; not trivia",
}
CHECKS = ("job_link", "source", "no_giveaway", "one_thing")
CHECK_LABEL = {
    "job_link": "Linked to a job duty",
    "source": "Answer is in the cited circular (in force)",
    "no_giveaway": "Does not give the answer away",
    "one_thing": "Asks one thing the source answers",
}

# Interrogative groups: two different groups in one fact question = two questions in one.
_ASKS = {
    "how much / how many": ("कितनी", "कितना", "कितने"),
    "which": ("कौन", "किस", "किन"),
    "where": ("कहाँ", "कहां"),
    "when": ("कब",),
    "how": ("कैसे",),
}
_UNIT_WORD = {"days": "दिन", "years": "वर्ष", "months": "महीने"}
UNPREPARED = "मुझे इसकी जानकारी नहीं है।"
VAGUE = "यह योजना के नियमों के अनुसार तय होता है, अधिकारी इसे देखते हैं।"


# ---- 1. automatic checks --------------------------------------------------------------------
def asks(text_hi: str) -> list[str]:
    """The interrogative groups a Hindi question uses ("how much", "which", ...)."""
    words = set(re.findall(r"[ऀ-ॿ]+", text_hi.replace("-", " ")))
    return [name for name, cues in _ASKS.items() if any(c in words for c in cues)]


def _duty_for(ctx: RunContext, posting: dict, topic: str) -> str | None:
    curator = CuratorAgent(ctx)
    return next((d["text_en"] for d in posting.get("duties", []) if curator.duty_topic(d["text_en"]) == topic), None)


def answer_text(ctx: RunContext, fact: Fact) -> str:
    """The reference answer as a person would say it (₹2,50,000; 30 दिन; a, b, c)."""
    if fact.kind == "list":
        return ", ".join(fact.items)
    unit = ctx.glossary.spec(fact.topic).get("value_unit")
    if unit == "INR":
        return f"₹{_indian(fact.value)}"
    return f"{_indian(fact.value)} {_UNIT_WORD.get(unit, '')}".strip()


def in_source(fact: Fact) -> bool:
    """Is the reference answer written in the cited quote itself?"""
    if fact.kind == "list":
        quote = normalise(fact.quote_hi)
        return bool(fact.items) and all(normalise(i) in quote for i in fact.items)
    return fact.value is not None and fact.value in values(fact.quote_hi)


def automatic_checks(ctx: RunContext, posting: dict, q: Question) -> dict:
    """{check: (passed, note)} for one question."""
    out: dict[str, tuple[bool, str]] = {}
    if q.kind == "behavioral":
        listed = any(b.get("qid") == q.qid or b.get("text_hi") == q.text_hi for b in posting.get("behavioral", []))
        out["job_link"] = (listed, "written in the job posting itself" if listed else "not in the posting")
        n = len(re.findall(r"[?？]", q.text_hi))
        out["one_thing"] = (n <= 1, "one situation, one question" if n <= 1 else f"{n} questions in one")
        return out  # no reference answer by design: source / giveaway do not apply

    duty = _duty_for(ctx, posting, q.topic)
    out["job_link"] = (duty is not None, f"duty: “{duty}”" if duty else f"no duty in the posting maps to {q.topic}")

    fact = ctx.bank.get(q.fact_id)
    if fact is None:
        out["source"] = (False, f"cited fact {q.fact_id} is not in the fact bank")
        return out
    current = ctx.bank.current(fact.scheme, fact.topic, fact.jurisdiction or None)
    pinned = (q.fact_version or {}).get("fact_id", fact.fact_id)
    where = f"{fact.circular_id}, p.{fact.page}"
    if current is None or current.fact_id != pinned:
        out["source"] = (False, f"{where} is no longer in force"
                                + (f" (now {current.circular_id})" if current else ""))
    elif not in_source(fact):
        out["source"] = (False, f"the answer is not written in the quote from {where}")
    else:
        out["source"] = (True, f"{where}: “{fact.quote_hi}”")

    numbers = [fact.value] if fact.value is not None else []
    said = f"{q.text_hi} {q.text_en}"
    gave = leaks(said, numbers, list(fact.items))
    out["no_giveaway"] = (not gave, "the question contains the answer" if gave else "answer not in the question")

    groups = asks(q.text_hi)
    scenario = q.expected_eligible is not None  # amount + "is this family eligible?" is one task by design
    extra = [g for g in groups if g not in ("how much / how many", "which")] if not scenario else []
    ok = len(groups) <= 1 or scenario or not extra
    if ok and len(groups) > 1 and not scenario and fact.kind == "number" and "which" in groups:
        ok = False  # "how many days, and which office?": the source has only the days
        extra = ["which"]
    out["one_thing"] = (ok, "asks one thing" if ok else
                        f"also asks “{' / '.join(extra)}”, but the cited fact holds only the "
                        f"{'figure' if fact.kind == 'number' else 'list'}, so that part goes ungraded")
    return out


# ---- 2. discrimination test -----------------------------------------------------------------
def simulated_answers(ctx: RunContext, q: Question, fact: Fact) -> list[dict]:
    """Candidates of different preparation, with the verdict a meaningful question should give."""
    conclusion = ""
    if q.expected_eligible is not None:
        conclusion = " यह परिवार पात्र है।" if q.expected_eligible else " यह परिवार पात्र नहीं है।"
    out = [{"who": "knows the rule in force", "answer": answer_text(ctx, fact) + "।" + conclusion,
            "should_pass": True}]
    old = [f for f in ctx.bank.history(fact.scheme, fact.topic, fact.jurisdiction or None)
           if f.fact_id != fact.fact_id and (f.value is not None or f.items)]
    if old:
        out.append({"who": f"knows only the old rule ({old[0].circular_id})",
                    "answer": answer_text(ctx, old[0]) + "।", "should_pass": False})
    if fact.kind == "list" and len(fact.items) > 1:
        out.append({"who": "knows part of the list", "answer": fact.items[0] + "।", "should_pass": False})
    out += [{"who": "vague answer", "answer": VAGUE, "should_pass": False},
            {"who": "does not know", "answer": UNPREPARED, "should_pass": False}]
    return out


def discrimination(ctx: RunContext, q: Question) -> dict | None:
    """Grade each simulated candidate with the real Verifier. None for behavioural questions."""
    fact = ctx.bank.get(q.fact_id) if q.fact_id else None
    if q.kind == "behavioral" or fact is None:
        return None
    verifier = VerifierAgent(ctx)
    history = ctx.bank.history(fact.scheme, fact.topic, fact.jurisdiction or None)
    rows = []
    for sim in simulated_answers(ctx, q, fact):
        g = verifier.grade(fact, history, sim["answer"], [], question_hi=q.text_hi,
                           expected_eligible=q.expected_eligible)
        passed = g["verdict"] == "matched"
        rows.append({**sim, "verdict": g["verdict"], "ok": passed == sim["should_pass"]})
    return {"rows": rows, "separates": all(r["ok"] for r in rows)}


# ---- 3. independent judge (optional) ----------------------------------------------------------
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        **{c: {"type": "integer"} for c in CRITERIA},  # 1-5; clamped in judge() (no min/max in Claude schemas)
        "issues": {"type": "array", "items": {"type": "string"}},
        "verdict": {"type": "string"},
    },
    "required": [*CRITERIA, "issues", "verdict"],
    "additionalProperties": False,
}
JUDGE_SYSTEM = (
    "You sit on a recruitment panel for Indian government field posts and review interview questions "
    "written by someone else. Be strict and specific; a 5 must be earned. Score 1-5 on: "
    + "; ".join(f"{c} = {h}" for c, h in CRITERIA_HELP.items())
    + ". For a situational (behavioural) question there is no reference answer: judge fairness as 'a "
    "reasonable candidate can answer from experience'. List concrete problems in `issues` (empty if none) "
    "and give a one-sentence `verdict`. Reply in English."
)
PAIR_SCHEMA = {
    "type": "object",
    "properties": {"better": {"type": "string", "enum": ["A", "B", "same"]}, "why": {"type": "string"}},
    "required": ["better", "why"],
    "additionalProperties": False,
}
PAIR_SYSTEM = (
    "You sit on a recruitment panel for Indian government field posts. Two interview questions test the same "
    "duty. Which one better tells a well-prepared candidate apart from an unprepared one, and can be marked "
    "fairly against the official rule? Answer A, B or same, with one sentence why. Judge only the questions; "
    "their order means nothing."
)


def generic_question(ctx: RunContext, q: Question) -> tuple[str, str] | None:
    """The fallback an interviewer asks without preparation: 'What do you know about X?'."""
    if q.kind == "behavioral":
        return None
    spec = ctx.glossary.spec(q.topic)
    tpl = ctx.templates["open"]
    return tpl["hi"].format(label_hi=spec["label_hi"]), tpl["en"].format(label_en=spec["label_en"])


def judge(ctx: RunContext, posting: dict, q: Question, rng: random.Random) -> dict | None:
    """Independent LLM scores and a blind pairwise comparison; None offline or on failure."""
    llm = ctx.llm
    if llm is None or not llm.enabled or llm.name == "offline":
        return None
    fact = ctx.bank.get(q.fact_id) if q.fact_id else None
    duties = "; ".join(d["text_en"] for d in posting.get("duties", []))
    user = (f"Job: {posting.get('title_en', posting.get('posting_id'))}\nDuties: {duties}\n"
            f"Question (Hindi, as asked): {q.text_hi}\n(English: {q.text_en})\n")
    if fact is not None:
        user += (f"Official source: {fact.circular_id}, p.{fact.page}: {fact.quote_hi}\n"
                 f"Reference answer: {answer_text(ctx, fact)}\n")
    else:
        user += "Situational question: no reference answer.\n"
    scores = validated(llm.complete_json(JUDGE_SYSTEM, user, JUDGE_SCHEMA), JUDGE_SCHEMA)
    if scores is None:
        return None
    out: dict[str, Any] = {"scores": {c: min(5, max(1, int(scores[c]))) for c in CRITERIA}, "issues": scores["issues"],
                           "verdict": scores["verdict"], "pair": None}
    generic = generic_question(ctx, q)
    if generic is not None:
        ours_first = rng.random() < 0.5  # random order, so a position bias cannot favour either side
        a, b = ((q.text_hi, q.text_en), generic) if ours_first else (generic, (q.text_hi, q.text_en))
        duty = _duty_for(ctx, posting, q.topic) or q.topic
        pair_user = (f"Duty: {duty}\nOfficial rule: {fact.quote_hi if fact else ''}\n"
                     f"Question A: {a[0]} ({a[1]})\nQuestion B: {b[0]} ({b[1]})")
        pick = validated(llm.complete_json(PAIR_SYSTEM, pair_user, PAIR_SCHEMA), PAIR_SCHEMA)
        if pick is not None:
            ours = "A" if ours_first else "B"
            result = "same" if pick["better"] == "same" else ("prepared" if pick["better"] == ours else "generic")
            out["pair"] = {"generic_hi": generic[0], "generic_en": generic[1], "winner": result,
                           "why": pick["why"], "order": "prepared first" if ours_first else "generic first"}
    return out


# ---- the audit --------------------------------------------------------------------------------
def audit(ctx: RunContext, posting: dict, questions: list[Question], not_asked: list[dict] | None = None,
          use_judge: bool = False, seed: int = 7) -> dict:
    rng = random.Random(seed)
    rows = []
    for q in questions:
        fact = ctx.bank.get(q.fact_id) if q.fact_id else None
        rows.append({
            "qid": q.qid, "kind": q.kind, "role": q.role, "topic": q.topic,
            "text_hi": q.text_hi, "text_en": q.text_en,
            "answer": answer_text(ctx, fact) if fact else None,
            "critic_score": q.critic_score,
            "checks": automatic_checks(ctx, posting, q),
            "discrimination": discrimination(ctx, q),
            "judge": judge(ctx, posting, q, rng) if use_judge else None,
        })
    covered = {r["topic"] for r in rows if r["kind"] != "behavioral"}
    curator = CuratorAgent(ctx)
    duties = [{"duty": d["text_en"], "topic": curator.duty_topic(d["text_en"])} for d in posting.get("duties", [])]
    for d in duties:
        d["covered"] = d["topic"] in covered if d["topic"] else False
        why = next((n.get("reason") for n in not_asked or [] if n.get("duty") == d["duty"]), None)
        d["reason"] = None if d["covered"] else (why or "no question")
    return {"posting_id": posting.get("posting_id"), "title_en": posting.get("title_en", ""),
            "llm": ctx.llm.name if ctx.llm else "offline", "rows": rows, "duties": duties,
            "judge_requested": use_judge}


def headline(result: dict) -> dict:
    """Counts for the summary table: {check: (passed, applicable)}, plus discrimination and judge."""
    rows = result["rows"]
    out: dict[str, Any] = {}
    for c in CHECKS:
        got = [r["checks"][c][0] for r in rows if c in r["checks"]]
        out[c] = (sum(got), len(got))
    disc = [r["discrimination"]["separates"] for r in rows if r["discrimination"]]
    out["separates"] = (sum(disc), len(disc))
    duties = result["duties"]
    out["duties"] = (sum(d["covered"] for d in duties), len(duties))
    judged = [r["judge"] for r in rows if r["judge"]]
    if judged:
        out["judge"] = {c: statistics.mean(j["scores"][c] for j in judged) for c in CRITERIA}
        pairs = [j["pair"]["winner"] for j in judged if j["pair"]]
        out["pairs"] = {k: pairs.count(k) for k in ("prepared", "generic", "same")}
        out["judged"] = len(judged)
    return out


def flagged(result: dict) -> list[tuple[str, str]]:
    """(qid, problem) for every failed check, wrong discrimination, judge score ≤ 2 or lost comparison."""
    out = []
    for r in result["rows"]:
        out += [(r["qid"], f"{CHECK_LABEL[c]}: {note}") for c, (ok, note) in r["checks"].items() if not ok]
        if r["discrimination"] and not r["discrimination"]["separates"]:
            bad = [x["who"] for x in r["discrimination"]["rows"] if not x["ok"]]
            out.append((r["qid"], f"does not separate candidates: wrong verdict for {', '.join(bad)}"))
        j = r["judge"]
        if j:
            out += [(r["qid"], f"judge scored {c} {j['scores'][c]}/5") for c in CRITERIA if j["scores"][c] <= 2]
            if j["pair"] and j["pair"]["winner"] == "generic":
                out.append((r["qid"], "judge preferred the generic question"))
    return out


def _yes(ok: bool) -> str:
    return "✅" if ok else "⚠️"


def render(result: dict, ratings: dict | None = None) -> str:
    h = headline(result)
    rows = result["rows"]
    lines = [f"# Question quality — {result['title_en'] or result['posting_id']}", "",
             f"{len(rows)} questions ({sum(r['kind'] != 'behavioral' for r in rows)} on official rules, "
             f"{sum(r['kind'] == 'behavioral' for r in rows)} situational). "
             "The Critic's rubric chose these questions, so its scores are not used as evidence here; "
             "every check below is separate from it.", "",
             "## Summary", "", "| Evidence | Result |", "|---|---|",
             f"| Job duties with a question | {h['duties'][0]} / {h['duties'][1]} |"]
    lines += [f"| {CHECK_LABEL[c]} | {h[c][0]} / {h[c][1]} |" for c in CHECKS if h[c][1]]
    lines.append(f"| Separates prepared from unprepared candidates (simulated) | {h['separates'][0]} / "
                 f"{h['separates'][1]} |")
    if "judge" in h:
        lines.append(f"| Independent judge ({result['llm']}), mean of 1-5 | "
                     + ", ".join(f"{c} {v:.1f}" for c, v in h["judge"].items()) + " |")
        p = h["pairs"]
        lines.append(f"| Judge, blind: prepared vs generic question | prepared {p['prepared']}, "
                     f"generic {p['generic']}, same {p['same']} |")
    elif result["judge_requested"]:
        lines.append("| Independent judge | not run: needs an LLM (set LLM_PROVIDER in .env) |")
    if ratings:
        lines.append(f"| Human ratings ({ratings['raters']} rater(s)), mean of 1-5 | "
                     + ", ".join(f"{c} {v:.1f}" for c, v in ratings["mean"].items()) + " |")

    flags = flagged(result)
    lines += ["", "## Needs attention", ""]
    lines += [f"- **{qid}** — {msg}" for qid, msg in flags] or ["- Nothing flagged."]
    missing = [d for d in result["duties"] if not d["covered"]]
    lines += [f"- Duty without a question: “{d['duty']}” ({d['reason']})" for d in missing]

    lines += ["", "## Question by question", ""]
    for r in rows:
        lines += [f"### {r['qid']} · {'situational' if r['kind'] == 'behavioral' else r['topic']}", "",
                  f"**{r['text_hi']}**  ", f"*{r['text_en']}*", ""]
        if r["answer"]:
            lines.append(f"Reference answer: **{r['answer']}**")
            lines.append("")
        lines += [f"- {_yes(ok)} {CHECK_LABEL[c]} — {note}" for c, (ok, note) in r["checks"].items()]
        d = r["discrimination"]
        if d:
            lines += ["", f"Simulated candidates ({'separates them' if d['separates'] else 'does NOT separate them'}):",
                      "", "| Candidate | Says | Verifier | Expected |", "|---|---|---|---|"]
            lines += [f"| {x['who']} | {x['answer']} | {x['verdict']} | "
                      f"{'credit' if x['should_pass'] else 'no credit'} {_yes(x['ok'])} |" for x in d["rows"]]
        j = r["judge"]
        if j:
            lines += ["", "Judge: " + ", ".join(f"{c} {j['scores'][c]}/5" for c in CRITERIA)
                      + f". {j['verdict']}"]
            lines += [f"  - issue: {i}" for i in j["issues"]]
            if j["pair"]:
                pr = j["pair"]
                lines.append(f"  - blind comparison with “{pr['generic_hi']}” ({pr['order']}): "
                             f"**{pr['winner']}** — {pr['why']}")
        if ratings and r["qid"] in ratings["by_question"]:
            m = ratings["by_question"][r["qid"]]
            lines += ["", "Human ratings: " + ", ".join(f"{c} {v:.1f}" for c, v in m.items())]
        lines.append("")

    lines += ["## How to read this", "",
              "- **Automatic checks** are rules, so anyone can rerun them and get the same result.",
              "- **Simulated candidates** come from the fact itself (the rule in force, the superseded rule, "
              "part of a list, a vague answer, no answer). They show the question has one checkable answer that the "
              "real Verifier credits only to the prepared candidate. They are not real people.",
              "- **The judge** is a separate prompt from the Critic, but it may be the same model, so treat it "
              "as a second opinion, not ground truth. The blind comparison hides which question is the prepared "
              "one and randomises the order.",
              "- **Human ratings** (rating sheet below) are the strongest evidence. Ask 2-3 people who know the "
              "job to fill in the sheet independently.", ""]
    return "\n".join(lines)


# ---- 4. human rating sheet ----------------------------------------------------------------------
SHEET_FIELDS = ["qid", "question_hi", "question_en", "reference_answer", "source", *CRITERIA, "comment"]


def write_rating_sheet(result: dict, path: Path, ctx: RunContext | None = None) -> Path:
    """A CSV for human raters: one row per question, criteria to score 1-5 (blank = skip)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:  # BOM: Excel opens Hindi correctly
        w = csv.DictWriter(fh, SHEET_FIELDS)
        w.writeheader()
        w.writerow({"qid": "(how to score)", "question_hi": "", "question_en": "",
                    "reference_answer": "", "source": "",
                    **{c: f"1-5: {CRITERIA_HELP[c]}" for c in CRITERIA}, "comment": "optional"})
        for r in result["rows"]:
            src = r["checks"].get("source", (None, ""))[1] if r["kind"] != "behavioral" else "situational"
            w.writerow({"qid": r["qid"], "question_hi": r["text_hi"], "question_en": r["text_en"],
                        "reference_answer": r["answer"] or "", "source": src,
                        **{c: "" for c in CRITERIA}, "comment": ""})
    return path


def summarise_ratings(paths: list[Path]) -> dict:
    """Averages over filled rating sheets (one per rater). Blank and non-numeric cells are skipped."""
    per_q: dict[str, dict[str, list[int]]] = {}
    raters = 0
    for p in paths:
        with Path(p).open(encoding="utf-8-sig", newline="") as fh:
            rows = [r for r in csv.DictReader(fh) if r.get("qid") and not r["qid"].startswith("(")]
        scored = False
        for r in rows:
            for c in CRITERIA:
                v = (r.get(c) or "").strip()
                if v.isdigit() and 1 <= int(v) <= 5:
                    per_q.setdefault(r["qid"], {k: [] for k in CRITERIA})[c].append(int(v))
                    scored = True
        raters += scored
    by_q = {q: {c: statistics.mean(v) for c, v in cs.items() if v} for q, cs in per_q.items()}
    allv = {c: [v for cs in per_q.values() for v in cs[c]] for c in CRITERIA}
    return {"raters": raters, "by_question": by_q,
            "mean": {c: statistics.mean(v) for c, v in allv.items() if v}}


# ---- duty → topic matching (the first step of preparing a job) --------------------------------
DUTY_CASES = Path(__file__).resolve().parents[1] / "data" / "eval" / "duty_topics.json"


def duty_matching(ctx: RunContext, path: Path = DUTY_CASES) -> dict:
    """Score the Curator's duty → topic step on hand-labelled duties.

    Two columns: keywords only (the offline rules) and the full matcher (keywords, then the
    LLM when no keyword matches). A null label means "no topic fits"; picking one is a stretch."""
    from .agents.curator import CuratorAgent
    cases = json.loads(path.read_text(encoding="utf-8"))["cases"]
    curator, rows = CuratorAgent(ctx), []
    for c in cases:
        lowered = c["duty"].lower()
        kw = max(((len(t), s["topic"]) for s in ctx.glossary.topics for t in s["en"] + s.get("hi", [])
                  if t.lower() in lowered), default=(0, None))[1]
        full, how = curator.match_duty(c["duty"])
        rows.append({"duty": c["duty"], "want": c["topic"], "keywords": kw, "full": full, "how": how})

    def tally(col: str) -> dict:
        topic_rows = [r for r in rows if r["want"]]
        return {"correct": sum(r[col] == r["want"] for r in rows), "total": len(rows),
                "covered": sum(r[col] == r["want"] for r in topic_rows), "with_topic": len(topic_rows),
                "stretched": sum(r[col] is not None and r[col] != r["want"] for r in rows)}

    return {"rows": rows, "keywords": tally("keywords"), "full": tally("full"), "llm": ctx.llm.name}


def render_duty_matching(result: dict) -> str:
    k, f = result["keywords"], result["full"]
    lines = ["# Duty → topic matching", "",
             f"{k['total']} hand-labelled duties (`data/eval/duty_topics.json`), worded as real job ads word "
             f"them; {k['total'] - k['with_topic']} have no fitting topic.", "",
             "| Matcher | Correct | Duties with a topic found | Wrong topic picked |", "|---|---|---|---|",
             f"| Keywords only (offline) | {k['correct']}/{k['total']} | {k['covered']}/{k['with_topic']} | "
             f"{k['stretched']} |",
             f"| Keywords + {result['llm']} | {f['correct']}/{f['total']} | {f['covered']}/{f['with_topic']} | "
             f"{f['stretched']} |", "",
             "| Duty | Expected | Keywords | Keywords + LLM | How |", "|---|---|---|---|---|"]
    for r in result["rows"]:
        mark = "" if r["full"] == r["want"] else " ✗"
        lines.append(f"| {r['duty']} | {r['want'] or '—'} | {r['keywords'] or '—'} | {r['full'] or '—'}{mark} | "
                     f"{r['how']} |")
    return "\n".join(lines) + "\n"
