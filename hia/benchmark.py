"""Benchmark the Verifier on REAL policy facts (data/benchmark/real_policy_v1.json).

    python -m hia.cli benchmark      # → samples/benchmark_real.md

The fictional eval (hia/eval.py) tests the whole pipeline on data made to
exercise every branch. This benchmark asks a narrower question on real
documents: given a real, cited fact and a candidate's answer, does the
Verifier reach the label a careful examiner would?

* An item is **rule-gradable** if it has one current figure (an amount, an
  age, a number of days). Those are graded by the real Verifier, with the
  superseded versions of the same rule as history, so an old figure can be
  recognised as outdated rather than wrong.
* Items about lists, conditions or free-text rules ("exclusion criteria",
  "60:40 cost sharing") are reported as **needs the LLM Reader**: the
  rules cannot grade them yet, and that gap is shown rather than hidden.
* An **ablation** grades the same answers with no superseded history, to
  measure what the versioned fact bank adds.

Sample-answer labels map to verdicts: correct / correct_number_words →
matched, outdated → outdated, wrong → wrong, partial → partial, missing →
missing, hedged → ambiguous.
"""

from __future__ import annotations

import json
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from .agents import RunContext, VerifierAgent
from .bus import MessageBus
from .config import DATA_DIR, Settings
from .llm import LLMClient, OfflineLLM
from .models import Fact

BENCH = DATA_DIR / "benchmark" / "real_policy_v1.json"
LABEL_TO_VERDICT = {"correct": "matched", "correct_number_words": "matched", "outdated": "outdated",
                    "wrong": "wrong", "partial": "partial", "missing": "missing", "hedged": "ambiguous",
                    "correct_romanised": "matched", "hedged_romanised": "ambiguous"}
_PLAIN_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _figure(value) -> float | None:
    s = str(value).strip()
    return float(s.replace(",", "")) if _PLAIN_NUMBER.fullmatch(s) else None


def to_fact(f: dict, sources: dict) -> Fact:
    src = sources.get(f.get("source_id"), {})
    return Fact(fact_id=f["id"], scheme=f["scheme"], topic=f["topic"], kind="number", unit=f.get("unit", ""),
                circular_id=src.get("title", f.get("source_id", "")), page=0, pid=f["id"],
                effective_date=str(f.get("effective_date") or ""), quote_hi=f.get("quote_original", ""),
                quote_en=f.get("quote_en", ""), value=_figure(f["value"]),
                status="superseded" if f.get("status") == "superseded" else "current")


def gradable(item: dict, facts: dict) -> tuple[Fact | None, list[Fact], str]:
    """(current fact, superseded history, reason if not rule-gradable)."""
    fs = [facts[x] for x in item["fact_ids"] if x in facts]
    current = next((f for f in fs if f.status == "current" and f.value is not None), None)
    if current is None:
        return None, [], "no single current figure (a list, condition or free-text rule)"
    if item["topic"] != current.topic:  # e.g. "which states get the higher rate", not the rate itself
        return None, [], f"asks about '{item['topic']}', not the figure '{current.topic}'"
    # Like the real fact bank: every superseded version of the same rule in the same scheme.
    history = [f for f in facts.values() if f.status == "superseded" and f.value is not None
               and f.topic == current.topic and f.scheme.split(" ")[0] == current.scheme.split(" ")[0]]
    return current, history, ""


def run_benchmark(path: Path = BENCH, llm: LLMClient | None = None) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    sources = {s["id"]: s for s in data["sources"]}
    facts = {f["id"]: to_fact(f, sources) for f in data["facts"]}
    ctx = RunContext.create(Settings(), llm or OfflineLLM(), MessageBus(), store_dir=Path(tempfile.mkdtemp()))
    verifier = VerifierAgent(ctx)
    rows, skipped = [], []
    for item in data["benchmark"]:
        fact, history, why = gradable(item, facts)
        if fact is None:
            skipped.append({"id": item["id"], "topic": item["topic"], "answers": len(item["sample_answers"]),
                            "why": why})
            continue
        for a in item["sample_answers"]:
            want = LABEL_TO_VERDICT.get(a["label"])
            if want is None:
                continue
            full = verifier.grade(fact, history, a["text"], [], question_hi=item.get("question_hi", ""))["verdict"]
            plain = verifier.grade(fact, [], a["text"], [], question_hi=item.get("question_hi", ""))["verdict"]
            typed = _without_romanised(verifier, fact, history, a["text"], item) if "romanised" in a["label"] else None
            rows.append({"item": item["id"], "scheme": item["scheme"], "topic": item["topic"], "label": a["label"],
                         "want": want, "full": full, "no_history": plain, "text": a["text"],
                         "reference": fact.display_value(), "has_history": bool(history), "no_romanised": typed})
    return {"rows": rows, "skipped": skipped, "llm": ctx.llm.name, "sources": data["sources"],
            "n_items": len(data["benchmark"]), "n_facts": len(data["facts"]), "caveats": data.get("caveats", []),
            "title": data.get("title"), "blurb": data.get("blurb"), "scope": data.get("scope")}


def _without_romanised(verifier, fact, history, text, item) -> str:
    """The verdict if romanised Hindi were not converted (the ablation for that feature)."""
    from .agents import verifier as vmod
    real = vmod.to_devanagari
    vmod.to_devanagari = lambda t: t
    try:
        return verifier.grade(fact, history, text, [], question_hi=item.get("question_hi", ""))["verdict"]
    finally:
        vmod.to_devanagari = real


def _acc(rows: list[dict], key: str) -> tuple[int, int]:
    return sum(r[key] == r["want"] for r in rows), len(rows)


def render(r: dict) -> str:
    rows = r["rows"]
    ok, n = _acc(rows, "full")
    ok2, _ = _acc(rows, "no_history")
    by_label: dict[str, list] = defaultdict(list)
    for x in rows:
        by_label[x["label"]].append(x)
    out = [
        f"# {r.get('title') or 'Benchmark on real policy documents (v1)'}", "",
        "> " + (r.get("blurb") or
                "Built from **real, public Indian government documents** (PMAY-G, NSAP, MGNREGA): see "
                "`data/benchmark/README.md`. An AI research agent collected the facts and confirmed each one "
                "against the fetched page; many pages were read from Internet Archive snapshots. The Hindi "
                "questions and sample answers are translations, not official text. Benchmarking only; not "
                "legal advice."), "",
        f"LLM: `{r['llm']}` · {r['n_items']} items, {r['n_facts']} facts, "
        f"{len(r['sources'])} sources ({sum(bool(s.get('fetched_ok')) for s in r['sources'])} read successfully).", "",
        "## Headline", "",
        "| Measure | Result |", "|---|---|",
        f"| Rule-gradable sample answers graded correctly (Verifier + superseded history) | **{ok}/{n} ({100*ok/max(n,1):.0f}%)** |",
        f"| Same answers, no superseded history (ablation) | {ok2}/{n} ({100*ok2/max(n,1):.0f}%) |",
        f"| Items the rules cannot grade yet (need the LLM Reader) | {len(r['skipped'])} of {r['n_items']} "
        f"({sum(s['answers'] for s in r['skipped'])} sample answers) |",
        f"| All labelled answers graded correctly (gradable or not) | {ok}/{n + sum(s['answers'] for s in r['skipped'])} "
        f"({100*ok/max(n + sum(s['answers'] for s in r['skipped']),1):.0f}%) |", "",
        r.get("scope") or
        "Scope: this benchmark tests **only the Verifier** (the real facts are handed to it directly; research "
        "and prepare do not run on this data). The labels were written by the same AI research agent that "
        "collected the facts, not by an independent reviewer, and some grader errors were fixed against these "
        "cases, so treat it as a **development set**. All results are offline rules.", "",
        "## By label", "", "| Label | Correct (full) | Correct (no history) |", "|---|---|---|",
    ]
    for label in ("correct", "correct_number_words", "correct_romanised", "outdated", "wrong", "hedged",
                  "hedged_romanised", "missing", "partial"):
        xs = by_label.get(label, [])
        if xs:
            a, m = _acc(xs, "full")
            b, _ = _acc(xs, "no_history")
            out.append(f"| {label} | {a}/{m} | {b}/{m} |")
    rom = [x for x in rows if x.get("no_romanised")]
    if rom:
        a, m = _acc(rom, "full")
        b, _ = _acc(rom, "no_romanised")
        out += ["", f"Romanised Hindi answers (“do lakh pachas hazaar rupaye”, “shayad 3000 rupaye”): **{a}/{m}** "
                    f"graded correctly; {b}/{m} without the romanised reading (`hia/tools/romanised.py`)."]
    conf = Counter((x["want"], x["full"]) for x in rows)
    verdicts = ["matched", "outdated", "wrong", "ambiguous", "missing", "partial"]
    out += ["", "## Confusion (full system)", "", "| label ↓ / got → | " + " | ".join(verdicts) + " |",
            "|---" * (len(verdicts) + 1) + "|"]
    for w in verdicts:
        if any(k[0] == w for k in conf):
            out.append(f"| {w} | " + " | ".join(f"**{conf[(w, g)]}**" if w == g and conf[(w, g)] else
                                                 (str(conf[(w, g)]) if conf[(w, g)] else "·") for g in verdicts) + " |")
    errors = [x for x in rows if x["full"] != x["want"]]
    out += ["", f"## Errors ({len(errors)}) — each one is a concrete improvement target", ""]
    out += [f"- `{x['item']}` {x['scheme']} · {x['topic']} — label **{x['label']}**, got **{x['full']}** "
            f"(reference {x['reference']}): “{x['text']}”" for x in errors[:60]] or ["- none"]
    if len(errors) > 60:
        out.append(f"- … and {len(errors) - 60} more")
    out += ["", "## Not rule-gradable yet", ""]
    out += [f"- `{s['id']}` {s['topic']} ({s['answers']} answers): {s['why']}" for s in r["skipped"]]
    out += ["", "## Caveats", ""] + [f"- {c}" for c in r["caveats"]]
    return "\n".join(out) + "\n"
