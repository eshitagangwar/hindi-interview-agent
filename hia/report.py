"""English report for the (non-Hindi-speaking) interviewer.

Every factual judgement is tied to the candidate's own Hindi words and to the
cited passage, so a reader can check it.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone

from .agents.context import RunContext
from .agents.interviewer import NO_TRANSLATION_OFFLINE
from .disclaimer import provenance, report_banner
from .display import REPORT_LABEL
from .models import Finding, Question

_VERDICT_TEXT = {
    "matched": "✅ Correct — matches the rule currently in force",
    "partial": "🟡 Partly correct — some required items missing or wrong",
    "missing": "⚪ Not answered — the candidate said they did not know",
    "unverified": "⚪ Not verified — candidate answered, but gave no checkable figure or item within the follow-ups",
    "wrong": "❌ Incorrect — not supported by any circular (figure or items)",
    "outdated": "🕓 Outdated — matches a superseded version of this rule",
    "ambiguous": "❓ Ambiguous — hedged, a range, or several figures; candidate did not commit to one",
    "unclear": "❔ Not judged — answer could not be heard reliably",
    "recorded": "📝 Recorded — behavioural answer, not scored",
    "stale": "⏸ Not judged — the cited circular changed after the questions were prepared (re-run prepare)",
    "interrupted": "⏹ Not finished — the candidate ended the session before an answer was graded",
}

# Short names for the "how it got there" line.
_SHORT = {"matched": "correct", "partial": "partly correct", "missing": "no answer", "unverified": "not verified",
          "wrong": "incorrect", "outdated": "outdated", "ambiguous": "ambiguous", "unclear": "not heard clearly",
          "recorded": "recorded", "stale": "stale", "interrupted": "not finished"}


def _cite(fact) -> str:
    """Citation with the source-language quote, plus the English one when it adds something."""
    text = f"`{fact.circular_id}`, page {fact.page}, effective {fact.effective_date}\n  > {fact.quote_hi}"
    if fact.quote_en.strip() and fact.quote_en.strip() != fact.quote_hi.strip():
        text += f"\n  > *{fact.quote_en}*"
    return text


_ASKED = {
    "followup": "follow-up",
    "confirm": "confirmation request (sent only because the answer was doubted)",
    "repeat": "repeat request (transcript unclear)",
}


def how_it_got_there(f: Finding, answer_type: str = "") -> str:
    """'first answer partly correct → follow-up (it described the missing item) → correct'.

    A follow-up for a list describes the missing document, and a confirmation
    request is only sent when the answer was doubted, so a final "correct"
    reached this way was prompted, and the report says so.
    """
    if f.kind != "factual" or not f.trail:
        return ""
    (_, first), rest = f.trail[0], f.trail[1:]
    if not rest:
        return "first answer, no follow-up or repeat (unprompted)"
    parts, before = [f"first answer {_SHORT.get(first, first)}"], first
    for mode, verdict in rest:
        asked = _ASKED.get(mode, mode)
        if mode == "followup":
            asked += (" (it described the missing item)" if answer_type == "list" and before == "partial"
                      else " (it asked again)")
        parts += [asked, _SHORT.get(verdict, verdict)]
        before = verdict
    return " → ".join(parts)


def _summary_rows(findings: list[Finding]) -> list[str]:
    final = Counter(f.verdict for f in findings)
    first = Counter(f.first_verdict for f in findings if f.first_verdict)
    order = [v for v in _VERDICT_TEXT if v in final or v in first]
    return [f"| {_VERDICT_TEXT[v]} | {first.get(v, 0) or '·'} | {final.get(v, 0) or '·'} |" for v in order]


def render_report(ctx: RunContext, posting: dict, candidate_id: str,
                  questions: list[Question], findings: list[Finding], uncovered: list[dict],
                  not_asked_time: list[Question] | None = None, not_asked_reason: str = "time budget",
                  timestamp: bool = True, skipped: list[dict] | None = None) -> str:
    """not_asked_time: questions never asked because the interview stopped early;
    not_asked_reason says why ("time budget" or "candidate ended the session").
    timestamp=False leaves the generation time out (committed samples change only with the results).
    skipped: questions the interview Planner chose not to ask, each with its reason."""
    qmap = {q.qid: q for q in questions}
    when = f" · Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}" if timestamp else ""

    lines = [
        f"# Interview report — {posting['title_en']}",
        "",
        f"Candidate: **{candidate_id}**{when} · LLM: `{ctx.llm.name}`{_llm_usage(ctx)}"
        f" · Questions shown in: {REPORT_LABEL.get(ctx.settings.interview_language, 'Hindi + English')}",
        "",
        report_banner(provenance({posting.get("scheme", "")} | {f.scheme for f in ctx.bank.all()
                                                                  if any(fd.fact_id == f.fact_id for fd in findings)},
                                 ctx.glossary.schemes)),
        "",
        "## Summary",
        "",
        "*First answer* is the grade before any follow-up or repeat; *Final* is what was "
        "recorded. A final \"correct\" that differs from the first answer was prompted (see each question).",
        "",
        "| Outcome | First answer | Final |",
        "|---|---|---|",
        *_summary_rows(findings),
        "",
    ]
    if any(f.verdict == "outdated" or f.superseded_fact_ids for f in findings):
        lines += ["*Supersession is per rule (clause), not per document:* a newer circular can amend one rule "
                  "(e.g. the income limit) while the older circular stays the current source for its other rules.",
                  ""]
    if not_asked_time:
        lines += [f"**Not asked ({not_asked_reason})** — the interview stopped early; these were never asked, "
                  "so they say nothing about the candidate:", ""]
        lines += [f"- {q.text_en or q.qid} (`{q.qid}`)" for q in not_asked_time]
        lines.append("")
    if skipped:
        lines += ["**Not asked by choice** — the Planner adapts the interview to the answers; these approved "
                  "questions were not needed:", ""]
        lines += [f"- {(qmap[s['qid']].text_en if s['qid'] in qmap else s['qid'])} (`{s['qid']}`) — {s['reason']}"
                  for s in skipped]
        lines.append("")
    no_source = [u for u in uncovered if u.get("reason", "uncovered") == "uncovered"]
    in_review = [u for u in uncovered if u.get("reason") == "pending_review"]
    if no_source:
        lines += ["**Not covered** (no cited source found, so no question was invented):", ""]
        lines += [f"- {u['duty']}" for u in no_source]
        lines.append("")
    if in_review:
        lines += [f"**Pending human review** (sources conflict, see `{ctx.bank.review_path}`; not asked):", ""]
        lines += [f"- {u['duty']} (`{u.get('topic')}`)" for u in in_review]
        lines.append("")

    lines += ["## Question by question", ""]
    for n, f in enumerate(findings, 1):
        q = qmap.get(f.qid)
        lines += [f"### {n}. {q.text_en if q else f.qid}", "", f"*Asked in Hindi:* {q.text_hi if q else ''}", ""]
        if f.asked_because:
            lines += [f"*Why this question now (Planner):* {f.asked_because}", ""]
        lines += [f"**Result:** {_VERDICT_TEXT.get(f.verdict, f.verdict)}", ""]
        read = [c for c in f.claims if c.get("text")]
        if read:
            lines += ["*Understood by the Reader (LLM), every claim checked against the answer's words:* "
                      + " · ".join(f"“{c['text']}”" for c in read), ""]
        how = how_it_got_there(f, q.answer_type if q else "")
        if how:
            lines += [f"**How it got there:** {how}", ""]
        if ctx.llm.name != "offline":  # provenance: which provider actually produced each decision
            lines += [f"*Drafted by:* {q.drafted_by if q and q.drafted_by else '—'} · "
                      f"*Graded by:* {f.graded_by or '—'}", ""]
        untranslated = all(en == NO_TRANSLATION_OFFLINE for en in f.translations_en)
        if not f.answers_hi:
            lines += ["**Candidate said:** nothing (the session ended before an answer)", ""]
        elif untranslated:
            lines += [f"**Candidate said (Hindi, verbatim; {NO_TRANSLATION_OFFLINE[1:-1]}):**", ""]
            lines += [f"- “{hi}”" for hi in f.answers_hi]
        else:
            lines += ["**Candidate said (Hindi, verbatim → English):**", ""]
            lines += [f"- “{hi}” → {en}" for hi, en in zip(f.answers_hi, f.translations_en)]
        lines.append("")
        if f.clarifications:
            lines += [f"**Asked for clarification ({len(f.clarifications)}×, not graded):**", ""]
            lines += [f"- Candidate: “{c['request']}” → Interviewer ({c['decided_by']}): {c['reply_en']}"
                      for c in f.clarifications]
            lines.append("")
        if f.probe and f.probe.get("strategy") == "fixed":
            lines += [f"**Follow-up:** “{f.probe['text_hi']}” — {f.probe.get('text_en', '')} (the fixed open question; "
                      "asked because checklist points were unmentioned)", ""]
        elif f.probe:
            p = f.probe
            how = (f"probed “{p['target']}”" if p.get("target") else "no searched wording passed the checks, so the "
                   "fixed follow-up was asked")
            lines += [f"**Deeper follow-up** (Tree-of-Thoughts search, {p.get('decided_by', '')}): “{p['text_hi']}”"
                      + (f" — {p['text_en']}" if p.get("text_en") else ""), "",
                      f"*Why this one:* {how}; {len(p.get('options', []))} option(s) considered, "
                      f"{len(p.get('rejected', []))} wording(s) rejected"
                      + (f", backtracked {p['backtracks']}×" if p.get("backtracks") else "") + ".", ""]
            for r in p.get("rejected", [])[:4]:
                lines.append(f"- rejected “{r['text_hi']}” — {'; '.join(r['reasons'])}")
            if p.get("rejected"):
                lines.append("")
        if f.checklist:
            got, n = sum(c["covered"] for c in f.checklist), len(f.checklist)
            lines += [f"**Checklist — covered {got} of {n} points** (a guide for the interviewer, not a score):", ""]
            for c in f.checklist:
                lines.append(f"- {'✅' if c['covered'] else '⬜'} {c['point']}"
                             + (" *(after the follow-up)*" if c.get("prompted") else "")
                             + (f" — {c['how']}: “{c['evidence']}”" if c["covered"] else " — not mentioned"))
            lines += ["", "A point not mentioned is not an error: the candidate may know it and not have said it.", ""]
        fact = ctx.bank.get(f.fact_id) if f.kind == "factual" and f.verdict != "stale" else None
        if fact is not None:
            lines += [f"**Reference answer (rule in force):** {fact.display_value()} ({fact.unit})", "",
                      f"**Source:** {_cite(fact)}", ""]
            if fact.kind == "list" and (f.matched_items or f.missing_items or f.wrong_items):
                lines += [f"Named: {', '.join(f.matched_items) or '—'} · Missing: {', '.join(f.missing_items) or '—'}", ""]
            if f.wrong_items:
                lines += [f"**Claimed, but not supported by the current circular:** {', '.join(f.wrong_items)}", ""]
            q_exp = q.expected_eligible if q else None
            if q_exp is not None:
                lines += [f"**Expected conclusion:** {'eligible' if q_exp else 'not eligible'} under the current circular", ""]
            for old_id in f.superseded_fact_ids:
                old = ctx.bank.get(old_id)
                if old is None:
                    continue
                newer = ctx.bank.get(old.superseded_by)
                amended = f", amended by `{newer.circular_id}`" if newer else ""
                lines += [f"**Candidate's figure comes from a superseded version of this rule{amended}:** {_cite(old)}",
                          "", "The candidate holds outdated knowledge rather than invented information.", ""]
        lines += [f"*Checker note:* {'; '.join(x for x in f.notes if x)}", ""]
    return "\n".join(lines)


def _llm_usage(ctx: RunContext) -> str:
    """' (12 calls answered, 3 fell back to rules)' so a fallback-only run is not reported as an LLM run."""
    if ctx.llm.name == "offline":
        return ""
    st = ctx.bus.stats()
    text = f" ({st['llm_ok']} calls answered, {st['llm_fell_back']} fell back to rules"
    if ctx.llm.disabled_reason:
        text += f"; switched off after {ctx.llm.disabled_reason}, later steps used offline rules"
    return text + ")"
