"""Evaluation of the Prober (the Tree-of-Thoughts follow-up) against two simpler ways of following up.

    fixed     today's fixed follow-up: "what other steps would you take?"
    one-shot  one line of thought: the top-ranked option, its first wording, no checks, no going back
    tree      the full search (agents/prober.py): options, wordings, hard checks, ranking, going back

Each case in data/eval/probe_cases.json has a SIMULATED candidate (see the file's comment). The reply to a
follow-up is decided by what it asks: a generic question gets what the candidate volunteers, a question about
the vague step they promised gets what is behind it, a question aimed at one point gets that point if the
candidate knows it. A point the follow-up itself names is not credited (the answer was given away), and a
yes/no or repeated question gets nothing new. Measured per version: checklist points recovered, follow-ups
that gave an answer away, invalid follow-ups, and LLM calls.

Caveat, stated in the write-up too: the leak and validity measures use the same rules the tree search applies,
so the tree scores 0 there by construction. The informative measure is points recovered.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from . import checklist
from .agents import RunContext
from .agents.prober import FALLBACK, ProberAgent
from .bus import MessageBus
from .config import DATA_DIR, Settings
from .llm import LLMClient, OfflineLLM
from .models import Question
from .tools.numbers import normalise, parse_numbers
from .tools.romanised import to_devanagari

CASES = DATA_DIR / "eval" / "probe_cases.json"

# The LLM-played candidate (run_probe_eval(candidate_llm=...)): it answers whatever follow-up was actually
# asked, instead of the fixed rules in simulate(). It is told what it knows, and the words to use for each
# point, so the same checklist reads every reply.
CANDIDATE_SYSTEM = (
    "You are role-playing a candidate in a spoken job interview in Hindi for a government field post in India. "
    "You already gave a first answer. The interviewer now asks a follow-up. Reply in 1-2 short sentences of "
    "simple spoken Hindi (Devanagari), as a real candidate would.\n"
    "What you know but did NOT say in your first answer (with the words you would use):\n{knows}\n"
    "Rules: answer the question that was asked, honestly and naturally. Mention something you know only if "
    "the question is about it or would naturally bring it to mind; do not recite everything you know unless "
    "the question invites it. Never claim knowledge that is not in the list above; if the question asks about "
    "something you do not know, say so briefly or give a general reply. If the question itself tells you an "
    "answer, you may agree with it."
)
CANDIDATE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["reply"],
                    "properties": {"reply": {"type": "string"}}}
VARIANTS = ("fixed", "one-shot", "tree")


def load_cases(path: Path = CASES) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["cases"]


def question(case: dict) -> Question:
    return Question(qid=case["id"], kind="behavioral", topic=case["id"], text_hi=case["question_hi"],
                    text_en=case["question_en"], answer_type="free",
                    checklist=[{**p, "value": float(p["value"])} if "value" in p else dict(p) for p in case["checklist"]])


def leaked(wording: tuple[str, str], q: Question, uncovered: list[dict]) -> list[str]:
    """Points the follow-up itself names (a key phrase not in the question, or the rule's figure)."""
    text, asked = checklist._norm(" ".join(wording)), checklist._norm(f"{q.text_hi} {q.text_en}")
    figures = [f.value for f in parse_numbers(normalise(to_devanagari(" ".join(wording))))]
    out = []
    for p in uncovered:
        by_word = any(k and checklist._norm(k) in text and checklist._norm(k) not in asked for k in p.get("keywords", []))
        by_value = p.get("value") is not None and any(abs(v - p["value"]) < 0.5 for v in figures)
        if by_word or by_value:
            out.append(p["point"])
    return out


def follow_up(variant: str, prober: ProberAgent, q: Question, said: str, results: list[dict]) -> dict:
    uncovered = [p for p, r in zip(q.checklist, results) if not r["covered"]]
    if variant == "fixed":
        return {"text_hi": FALLBACK[0], "text_en": FALLBACK[1], "target": "", "kind": "fixed"}
    if variant == "one-shot":
        options = prober.options(q, said, uncovered)
        if not options:
            return {"text_hi": FALLBACK[0], "text_en": FALLBACK[1], "target": "", "kind": "fixed"}
        opt = options[0]
        wordings, _ = prober.wordings(q, said, opt)
        hi, en = wordings[0]
        return {"text_hi": hi, "text_en": en, "target": opt.label, "kind": opt.kind}
    out = prober.search(q, [said], results, task=f"probe_eval:{q.qid}")
    kind = "fixed" if not out["target"] else ("dig" if out["target"].startswith("dig into") else "point")
    return {**out, "kind": kind}


def simulate(case: dict, q: Question, asked: dict, uncovered: list[dict], prober: ProberAgent) -> dict:
    wording = (asked["text_hi"], asked["text_en"])
    gave_away = leaked(wording, q, uncovered)
    invalid = [w for w in prober.problems(wording, q, []) if not w.startswith("gives the answer away")]
    if asked["kind"] == "fixed":
        revealed = list(case["volunteers"])
    elif asked["kind"] == "dig":
        revealed = list(case["dig_reveals"])
    else:
        revealed = [asked["target"]] if asked["target"] in case["knows"] else []
    credited = [] if invalid else [p for p in revealed if p not in gave_away]
    return {"asked": asked["text_hi"], "target": asked["target"], "credited": credited, "gave_away": gave_away,
            "invalid": invalid}


def simulate_llm(case: dict, q: Question, asked: dict, uncovered: list[dict], prober: ProberAgent,
                 candidate_llm: LLMClient) -> dict:
    """Like simulate(), but the candidate is played by an LLM and its reply is read by the checklist."""
    wording = (asked["text_hi"], asked["text_en"])
    gave_away = leaked(wording, q, uncovered)
    invalid = [w for w in prober.problems(wording, q, []) if not w.startswith("gives the answer away")]
    by_label = {p["point"]: p for p in q.checklist}
    knows = "\n".join(f"- {checklist.text(by_label[k])} (you would say: “{by_label[k]['keywords'][0]}”)"
                      for k in case["knows"]) or "- nothing more"
    user = (f"Interview question: {q.text_hi}\nYour first answer: {case['first_answer']}\n"
            f"Interviewer's follow-up: {asked['text_hi']}")
    out = candidate_llm.complete_json(CANDIDATE_SYSTEM.format(knows=knows), user, CANDIDATE_SCHEMA)
    reply = (out or {}).get("reply", "")
    before = {r["point"] for r in checklist.check(q.checklist, [case["first_answer"]], f"{q.text_hi} {q.text_en}")
              if r["covered"]}
    after = checklist.check(q.checklist, [case["first_answer"], reply], f"{q.text_hi} {q.text_en}")
    new = [p["point"] for p, r in zip(q.checklist, after) if r["covered"] and r["point"] not in before]
    credited = [p for p in new if p not in gave_away and p in case["knows"]]
    # Ticked but not something this candidate knew: a key phrase used in passing ("नियम", "अधिकारी").
    false_ticks = [p for p in new if p not in case["knows"]]
    return {"asked": asked["text_hi"], "target": asked["target"], "credited": credited, "gave_away": gave_away,
            "invalid": invalid, "reply": reply, "reply_failed": out is None, "false_ticks": false_ticks}


def run_probe_eval(llm: LLMClient | None = None, cases: list[dict] | None = None,
                   candidate_llm: LLMClient | None = None) -> dict:
    """llm: what the Prober uses. candidate_llm: if given, an LLM plays the candidates (else the fixed rules)."""
    llm = llm or OfflineLLM()
    cases = cases or load_cases()
    rows, totals = [], {v: {"recovered": 0, "gave_away": 0, "invalid": 0, "llm_calls": 0, "false_ticks": 0}
                        for v in VARIANTS}
    available, store = 0, Path(tempfile.mkdtemp(prefix="hia_probe_eval_"))  # the Prober reads no facts
    for case in cases:
        q = question(case)
        said = case["first_answer"]
        results = checklist.check(q.checklist, [said], f"{q.text_hi} {q.text_en}")
        uncovered = [p for p, r in zip(q.checklist, results) if not r["covered"]]
        available += len(case["knows"])
        row = {"id": case["id"], "note": case["note"], "knows": len(case["knows"])}
        for v in VARIANTS:
            bus = MessageBus()
            ctx = RunContext.create(Settings(), llm, bus, store_dir=store)
            prober = ProberAgent(ctx)
            asked = follow_up(v, prober, q, said, results)
            out = (simulate_llm(case, q, asked, uncovered, prober, candidate_llm) if candidate_llm
                   else simulate(case, q, asked, uncovered, prober))
            out["llm_calls"] = sum(1 for m in bus.messages if m.kind == "llm_call" and m.receiver == "prober")
            row[v] = out
            t = totals[v]
            t["recovered"] += len(out["credited"])
            t["gave_away"] += bool(out["gave_away"])
            t["invalid"] += bool(out["invalid"])
            t["llm_calls"] += out["llm_calls"]
            t["false_ticks"] += len(out.get("false_ticks", []))
        rows.append(row)
    return {"llm": llm.name, "candidate": candidate_llm.name if candidate_llm else "rules", "n": len(cases),
            "available": available, "totals": totals, "rows": rows,
            "reply_failures": sum(row[v].get("reply_failed", False) for row in rows for v in VARIANTS)}


def render(r: dict) -> str:
    t, n, avail = r["totals"], r["n"], r["available"]
    out = [
        "# Prober evaluation: Tree-of-Thoughts follow-up vs simpler follow-ups",
        "",
        f"Regenerate with `python -m hia.cli{' --llm ' + r['llm'] if r['llm'] != 'offline' else ''} probe-eval"
        f"{' --candidate llm' if r.get('candidate', 'rules') != 'rules' else ''}` · Prober wordings: "
        f"**{r['llm']}** · candidates played by: **{'fixed rules' if r.get('candidate', 'rules') == 'rules' else r['candidate'] + ' (LLM)'}**"
        f" · {n} fictional cases (`data/eval/probe_cases.json`)."
        + (f" · {r['reply_failures']} candidate replies failed" if r.get("reply_failures") else ""),
        "",
        "| Measure | Fixed follow-up | One-shot (top option, first wording, unchecked) | Tree of Thoughts |",
        "|---|---|---|---|",
        f"| Checklist points recovered (of {avail} the candidates knew but had not said) | "
        + " | ".join(f"{'**' if v == 'tree' else ''}{t[v]['recovered']}/{avail}{'**' if v == 'tree' else ''}"
                     for v in VARIANTS) + " |",
        "| Follow-ups that gave an answer away | " + " | ".join(f"{t[v]['gave_away']}/{n}" for v in VARIANTS) + " |",
        "| Invalid follow-ups (yes/no, repeated question, not Hindi, length) | "
        + " | ".join(f"{t[v]['invalid']}/{n}" for v in VARIANTS) + " |",
        "| LLM calls by the Prober (all cases) | " + " | ".join(str(t[v]["llm_calls"]) for v in VARIANTS) + " |",
    ] + ([
        "| Checklist ticks for points the candidate did NOT know (key phrase used in passing) | "
        + " | ".join(str(t[v]["false_ticks"]) for v in VARIANTS) + " |",
    ] if r.get("candidate", "rules") != "rules" else []) + [
        "",
        "## Per case",
        "",
        "| Case | Candidate | Knew | Fixed | One-shot | Tree: asked → recovered |",
        "|---|---|---|---|---|---|",
    ]

    def cell(o: dict) -> str:
        bits = [f"{len(o['credited'])}"]
        if o.get("false_ticks"):
            bits.append(f"false tick: {', '.join(o['false_ticks'])}")
        if o["gave_away"]:
            bits.append(f"gave away: {', '.join(o['gave_away'])}")
        if o["invalid"]:
            bits.append("; ".join(o["invalid"]))
        return " · ".join(bits)

    for row in r["rows"]:
        tree = row["tree"]
        said = f" (said: “{tree['reply']}”)" if tree.get("reply") else ""
        out.append(f"| {row['id']} | {row['note']} | {row['knows']} | {cell(row['fixed'])} | {cell(row['one-shot'])} "
                   f"| “{tree['asked']}” → {cell(tree)}{said} |")
    out += [
        "",
        "## How to read this",
        "",
        "- **Fixed** asks the same generic question every time, so it only gets what a candidate volunteers.",
        "- **One-shot** aims at the best-looking option but takes its first wording as it comes: no checks, no "
        "going back. It is the 'single line of thought' baseline.",
        "- **Tree of Thoughts** tries several options and wordings, rejects any that give the answer away or are "
        "not open questions, and goes back to the next option when all wordings of one fail.",
        "",
        "## Caveats",
        "",
        ("- The candidates are **simulated by fixed rules** (see `data/eval/probe_cases.json`): a generic question "
         "gets what the case says the candidate volunteers, a targeted one gets only its target. Those rules "
         "largely decide the result."
         if r.get("candidate", "rules") == "rules" else
         "- The candidates are **played by an LLM**, told what each one knows (and the words to use for it), "
         "answering whatever was actually asked; each reply is read by the same checklist. One run per case, so "
         "small differences can be noise. An LLM is not a real candidate."),
        "- The cases are fictional, written by the author with an AI coding assistant. Treat the numbers as a "
        "check of how the search behaves, not as a measured effect on real interviews.",
        "- The *gave an answer away* and *invalid* rows use the same rules the tree search applies, so the tree "
        "scores 0 there **by construction**. The informative row is points recovered.",
        "- Offline, wordings come from a few templates, so the tree's advantage is mostly in *what* it probes and "
        "in avoiding give-aways; with an LLM the wordings follow the candidate's own words. Run "
        "`python -m hia.cli --llm claude probe-eval` for the LLM numbers (about 4 calls per case).",
        "- A follow-up adds one turn per behavioural question; the tree adds no turns over the fixed follow-up.",
    ]
    return "\n".join(out) + "\n"
