"""One interview session, two parts: job policy questions, then general awareness.

    Part 1 · policy     the interview graph (graphs/interview.py), its own time
                        budget (Settings.interview_time_budget_s, 20 min)
    Part 2 · awareness  a few general-awareness questions (MILU, or the sample),
                        from subjects that fit the job, with their own budget
                        (Settings.awareness_time_budget_s, 10 min)

Part 2 never changes Part 1: it is scored separately and reported in its own
section, because its questions come from an exam benchmark, not from the cited
circulars the job assessment is built on. As in Part 1, the candidate is not
told whether an answer was right; the report has the answers.

Part 2 is asked of live candidates (terminal, web chat) from random questions.
A scripted candidate gets it only if its file has "general_awareness" answers;
its "awareness_qids" then fix which sample questions are asked, so the answers
written in advance fit them and every demo run is the same.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

from . import awareness as aw
from .agents import RunContext
from .agents.candidate import CandidateLeft
from .agents.interviewer import REPEAT
from .models import Question

TOPIC = "general_awareness"
# Subjects that fit welfare-scheme field jobs; a posting can set its own with "awareness_subjects".
SCHEME_SUBJECTS = ("Social Welfare and Development", "Public Administration", "Politics and Governance")
INTRO = ("अब कुछ सामान्य जानकारी के प्रश्न। ये नौकरी के आकलन से अलग गिने जाएँगे।",
         "Now a few general awareness questions. They are scored separately from the job assessment.")


def subjects_for(posting: dict) -> list[str]:
    return list(posting.get("awareness_subjects") or SCHEME_SUBJECTS)


def takes_awareness(candidate: Any) -> bool:
    return bool(getattr(candidate, "takes_awareness", True))


def pick_questions(posting: dict, n: int, bank_path: Path, seed: int | None = None) -> list[aw.AwarenessQuestion]:
    """n questions from the job's subjects; from the whole bank if those subjects have too few."""
    bank = aw.load_bank(bank_path)
    chosen = aw.select(bank, n, subjects_for(posting), seed)
    if len(chosen) < n:
        extra = [q for q in aw.select(bank, len(bank), None, seed) if q not in chosen]
        chosen += extra[: n - len(chosen)]
    return chosen


def _as_question(i: int, q: aw.AwarenessQuestion, text_hi: str, text_en: str) -> Question:
    """The candidate interface takes a Question; general awareness has no fact behind it."""
    return Question(qid=f"GA{i}", kind="awareness", topic=TOPIC, text_hi=text_hi, text_en=text_en,
                    answer_type="free")


def run_awareness(ctx: RunContext, posting: dict, candidate: Any, n: int | None = None,
                  bank_path: Path | None = None, seed: int | None = None,
                  clock: Callable[[], float] = time.monotonic) -> dict:
    """Ask Part 2. Returns {"results", "not_asked", "subjects", "stop_reason", "source"}.

    Each question is shown in Hindi and in English (translated by the LLM for MILU,
    hand-written for the sample) with its options numbered 1, 2, 3, 4 in both; the
    candidate replies with the number (or in words). Each question: ask → answer → (a clarification request gets a rephrasing, at most
    max_clarifications; an empty answer gets one "please repeat") → grade, silently."""
    s = ctx.settings
    n = s.awareness_questions if n is None else n
    fixed = list(getattr(candidate, "awareness_qids", None) or [])
    if fixed and bank_path is None:
        bank_path = aw.SAMPLE_PATH  # a scripted candidate's answers were written for these sample questions
    bank_path = bank_path or aw.default_bank_path(ctx.store_dir)
    out: dict = {"results": [], "not_asked": [], "subjects": subjects_for(posting), "stop_reason": "",
                 "bank": aw.MILU_SOURCE if bank_path.suffix == ".jsonl" else "sample questions"}
    if n <= 0 or not takes_awareness(candidate):
        return out
    if fixed:
        by_id = {q.qid: q for q in aw.load_bank(bank_path)}
        questions = [by_id[i] for i in fixed if i in by_id][:n]
    else:
        questions = pick_questions(posting, n, bank_path, seed)
    llm = ctx.llm if ctx.llm.enabled else None
    rnd = aw.AwarenessRound(questions, llm=llm, max_clarifications=s.max_clarifications,
                            show_options=s.awareness_show_options)
    ctx.bus.section("SESSION PART 2 · general awareness",
                    "interviewer asks → candidate answers → graded silently (separate from the job assessment)")
    started = clock()
    bus, name = ctx.bus, "interviewer"
    for i, q in enumerate(questions, 1):
        if clock() - started > s.awareness_time_budget_s:
            out["stop_reason"] = "time budget"
            out["not_asked"] = [x.question_hi for x in questions[i - 1:]]
            break
        task = f"interview:GA{i}"
        aw.translate(q, llm)  # MILU is Hindi only: the LLM adds English; the sample has it hand-written
        english = rnd.prompt_en(q) or f"(general awareness, {q.subject or 'general'}: no English translation offline)"
        text_hi, text_en = rnd.prompt(q), english
        if i == 1:
            text_hi, text_en = f"{INTRO[0]}\n\n{text_hi}", f"{INTRO[1]}\n\n{text_en}"
        repeats = 0
        while True:
            bus.send(name, "candidate", "ask", f"(general awareness) {text_hi}", task=task,
                     qid=f"GA{i}", mode="question", text_hi=text_hi, en=text_en)
            try:
                answer, confidence = candidate.respond(_as_question(i, q, text_hi, text_en), "question", text_hi)
            except CandidateLeft:
                out["stop_reason"] = "candidate ended the session"
                out["not_asked"] = [x.question_hi for x in questions[i - 1:]]
                return {**out, "results": rnd.results}
            bus.send("candidate", name, "answer", answer or "(no answer)", task=task, confidence=confidence)
            if (not answer.strip() or confidence < s.min_transcript_confidence) and repeats < s.max_repeats:
                repeats += 1
                text_hi, text_en = f"{REPEAT[0]}\n\n{rnd.prompt(q)}", f"{REPEAT[1]}\n\n{english}"
                continue
            r = rnd.answer(answer)
            if r["kind"] == "clarify":
                bus.send(name, "candidate", "clarify", r["reply_en"], task=task, decided_by=r["decided_by"])
                text_hi, text_en = r["reply_hi"], r["reply_en"]
                continue
            bus.send(name, "report", "grade", f"GA{i}: {r['verdict']} (general awareness, by {r['graded_by']})",
                     task=task, verdict=r["verdict"])
            break
    return {**out, "results": rnd.results}


def score(part2: dict) -> tuple[float, int]:
    return sum(r["points"] for r in part2["results"]), len(part2["results"])


def summary_line(part2: dict) -> str:
    got, n = score(part2)
    if not n and not part2["not_asked"]:
        return ""
    return (f"**Part 2 · General awareness:** {got:g} / {n}"
            + (f" ({100 * got / n:.0f}%)" if n else "")
            + " — scored separately; it does not change the job assessment above (details at the end).")


def render_section(part2: dict) -> str:
    """The report section for Part 2 (English, with the Hindi question and the candidate's own words)."""
    got, n = score(part2)
    if not n and not part2["not_asked"]:
        return ""
    lines = ["## Part 2 · General awareness (not part of the job assessment)", "",
             f"**Score: {got:g} / {n}**" + (f" ({100 * got / n:.0f}%)" if n else "")
             + f" · subjects: {', '.join(part2['subjects'])} · questions: {part2['bank']}", "",
             f"> These questions come from {'an exam benchmark (MILU)' if part2['bank'] == aw.MILU_SOURCE else 'a hand-written practice set'}, "
             "not from the cited circulars, so they are reported here and never mixed into the job findings. "
             "The candidate was not told the answers during the session.",
             ""]
    for i, r in enumerate(part2["results"], 1):
        lines += [f"### GA{i}. {r['question_hi']}",
                  *[f"- Asked for clarification: “{c['request']}” → {c['reply_en']}" for c in r.get("clarifications", [])],
                  f"- Candidate said: {r['answer'].strip() or '_(no answer)_'}",
                  f"- Correct answer: **{r['key']}**",
                  f"- Result: {r['verdict'].replace('_', ' ')} · graded by {r['graded_by']}",
                  f"- {r['feedback_en']}",
                  f"- Source: {r['source']}" + (f" · {r['subject']}" if r["subject"] else ""), ""]
    if part2["not_asked"]:
        lines += [f"**Not asked ({part2['stop_reason']}):**", ""]
        lines += [f"- {t}" for t in part2["not_asked"]]
        lines.append("")
    if any(r["source"] == aw.MILU_SOURCE for r in part2["results"]):
        lines.append(f"Questions from MILU by AI4Bharat ({aw.MILU_PAGE}), licensed CC-BY-4.0.")
    return "\n".join(lines).rstrip() + "\n"


def with_part2(report: str, part2: dict | None) -> str:
    """The Part 1 report with the Part 2 summary line under its Summary table and the section at the end."""
    if not part2 or not render_section(part2):
        return report
    line = summary_line(part2)
    marker = "\n## Summary\n"
    if marker in report:
        head, tail = report.split(marker, 1)
        # after the summary table: the first blank line following a table row
        idx = tail.find("|\n\n")
        if idx != -1:
            tail = tail[: idx + 2] + "\n" + line + "\n" + tail[idx + 2:]
        report = head + marker + tail
    return report.rstrip() + "\n\n" + render_section(part2)
