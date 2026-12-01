"""Command-line entry point.

    python -m hia.cli --trace demo                 # research → prepare → interview in <tmp>/hia_demo, wiped each run
    python -m hia.cli --trace demo --save-samples  # ... and refresh samples/ (report + trace)
    python -m hia.cli --trace research             # build the fact bank in store/
    python -m hia.cli --trace prepare --posting housing_field_officer
    python -m hia.cli interview --posting housing_field_officer --candidate data/candidates/candidate_a_housing.json
    python -m hia.cli interview --posting housing_field_officer --interactive
    python -m hia.cli review                       # list facts waiting for a human decision
    python -m hia.cli --trace demo --tamper        # ... and show the Curator's fact-bank write being blocked
    python -m hia.cli diagrams                     # Mermaid diagrams → docs/diagrams/ and README
    python -m hia.cli eval                         # labelled answers + one-way ablation → samples/eval_results.md

Every run that sends messages (research, prepare, interview, demo) ends with a
coordination summary (who talked to whom, loops used against their caps,
rejections, escalations). review, eval and diagrams send none.

Add --llm claude|openai|offline to override LLM_PROVIDER from .env.
Add --store DIR to use another long-term memory folder (default: store/).
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

from .agents import RunContext
from .agents.candidate import InteractiveCandidate, ScriptedCandidate
from .bus import MessageBus
from .config import DATA_DIR, PROJECT_ROOT, SAMPLES_DIR, STORE_DIR, get_settings
from .graphs import load_question_set, run_interview, run_prepare, run_research
from .llm import get_llm
from .report import render_report
from .graphs.ingest import corpus_dirs, run_ingest
from .tools.corpus import load_json, load_passages, load_postings
from .tools.sources import LocalRepository, WebSource


DEMO_DIR = Path(tempfile.gettempdir()) / "hia_demo"


def _store_dir(args: argparse.Namespace) -> Path:
    """demo starts from an empty store unless --store is given, so it is repeatable.

    It always uses the same folder (<tmp>/hia_demo) and wipes it first, so
    repeated demos do not pile up temporary folders.
    """
    if args.store:
        return Path(args.store)
    if args.command == "demo":
        shutil.rmtree(DEMO_DIR, ignore_errors=True)
        DEMO_DIR.mkdir(parents=True)
        return DEMO_DIR
    return STORE_DIR


def _out_dir(args: argparse.Namespace, store_dir: Path) -> Path:
    """Reports go next to the store; samples/ is written only on request."""
    if getattr(args, "out", None):
        return Path(args.out)
    if getattr(args, "save_samples", False):
        return SAMPLES_DIR
    return store_dir / "reports"


def _context(args: argparse.Namespace, store_dir: Path) -> RunContext:
    settings = get_settings(args.llm)
    llm = get_llm(settings.llm_provider)
    print(f"LLM provider: {llm.name}" + ("" if llm.enabled else "  (deterministic offline rules)"))
    print(f"Store: {store_dir}")
    return RunContext.create(settings, llm, MessageBus(trace=args.trace), store_dir=store_dir)


def _circular_dirs(store_dir: Path) -> list[Path]:
    """Curated circulars, then any the Librarian catalogued with `ingest`."""
    return [DATA_DIR / "circulars", corpus_dirs(store_dir)[0]]


def _posting(posting_id: str, store_dir: Path) -> tuple[dict, list[dict]]:
    postings = load_postings([DATA_DIR / "postings", corpus_dirs(store_dir)[1]])
    match = next((p for p in postings if p["posting_id"] == posting_id), None)
    if match is None:
        raise SystemExit(f"unknown posting '{posting_id}'. Choices: {[p['posting_id'] for p in postings]}")
    return match, postings


def cmd_ingest(ctx: RunContext, args: argparse.Namespace) -> None:
    """Workflow 0: catalogue a document repository (circulars → research, postings → interviewable jobs).

    With --url / --url-file, documents are first fetched from allowlisted official domains
    (WebSource) and cached as .txt files in --cache, so the run can be reviewed and repeated offline."""
    urls = list(args.url or [])
    if args.url_file:
        urls += [ln.split("#", 1)[0].strip() for ln in Path(args.url_file).read_text(encoding="utf-8").splitlines()
                 if ln.split("#", 1)[0].strip()]
    if urls:
        web = WebSource(urls)
        fetched = web.documents()
        cache = Path(args.cache)
        cache.mkdir(parents=True, exist_ok=True)
        for d in fetched:
            head = "".join(f"{k}: {v}\n" for k, v in d.meta.items())
            (cache / f"{d.doc_id}.txt").write_text(f"---\n{head}---\n{d.body}\n", encoding="utf-8")
        for prob in web.problems:
            print(f"  not fetched: {prob['url']} — {prob['problem']}")
        print(f"Fetched {len(fetched)}/{len(urls)} URL(s) → cached in {cache} (add front matter there, or set an "
              "LLM key so the Librarian can read their metadata)")
        args.repo = str(cache)
    docs = LocalRepository(Path(args.repo)).documents()
    if not docs:
        raise SystemExit(f"no .txt/.md documents in {args.repo}")
    curated = {load_json(p)["circular_id"] for p in (DATA_DIR / "circulars").glob("*.json")}
    state = run_ingest(ctx, docs, curated)
    jobs = [c["path"] for c in state["catalogued"] if c["kind"] == "posting"]
    print(f"\nCatalogued {len(state['catalogued'])}, rejected {len(state['rejected'])}, "
          f"skipped {len(state['skipped'])} → {ctx.store_dir / 'corpus'}")
    if any(c["kind"] != "posting" for c in state["catalogued"]):
        print("Next: `python -m hia.cli research` — the Researcher and Verifier check every new fact.")
    for path in jobs:
        print(f"New job: `python -m hia.cli prepare --posting {Path(path).stem}`, then "
              f"`python -m hia.cli interview --posting {Path(path).stem} --interactive`")


def cmd_research(ctx: RunContext, args: argparse.Namespace) -> None:
    state = run_research(ctx, load_passages(_circular_dirs(ctx.store_dir)))
    current = [f for f in ctx.bank.all() if f.status == "current"]
    print(f"\nFact bank: {len(current)} current facts, "
          f"{len(ctx.bank.all()) - len(current)} superseded/conflict/pending, "
          f"{len(state['rejected'])} rejected, {len(state['skipped'])} skipped → {ctx.bank.path}")
    print(f"Review queue: {len(ctx.bank.open_reviews())} open item(s) → {ctx.bank.review_path}")


def cmd_prepare(ctx: RunContext, args: argparse.Namespace) -> None:
    posting, postings = _posting(args.posting, ctx.store_dir)
    if not ctx.bank.all():
        raise SystemExit("fact bank is empty — run `python -m hia.cli research` first")
    state = run_prepare(ctx, posting, postings)
    print(f"\nQuestion set: {len(state['questions'])} questions, {len(state['uncovered'])} uncovered duties, "
          f"{len(state['pending_review'])} pending review "
          f"→ {ctx.store_dir / ('questions_' + posting['posting_id'] + '.json')}")


def cmd_interview(ctx: RunContext, args: argparse.Namespace) -> None:
    posting, _ = _posting(args.posting, ctx.store_dir)
    questions, not_asked = load_question_set(ctx, posting["posting_id"])
    candidate = InteractiveCandidate() if args.interactive else ScriptedCandidate(Path(args.candidate))
    state = run_interview(ctx, questions, candidate)
    out_dir = _out_dir(args, ctx.store_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"report_{posting['posting_id']}_{candidate.candidate_id}.md"
    report_path.write_text(
        render_report(ctx, posting, candidate.candidate_id, questions, state["findings"], not_asked,
                      not_asked_time=state.get("not_asked"),
                      not_asked_reason=state.get("stop_reason") or "time budget",
                      timestamp=out_dir.resolve() != SAMPLES_DIR.resolve(),  # samples change only with results
                      skipped=state.get("skipped")),
        encoding="utf-8",
    )
    print(f"\nReport → {report_path}")


def tamper(ctx: RunContext) -> None:
    """Permission demo: the Curator tries to write a fact and is blocked by the permission table."""
    ctx.bus.section("PERMISSION CHECK · curator tries to write the fact bank")
    try:
        ctx.bank_writer("curator")
    except PermissionError as exc:
        print(f"blocked as expected: {exc}")


def cmd_demo(ctx: RunContext, args: argparse.Namespace) -> None:
    args.posting = args.posting or "housing_field_officer"
    cmd_research(ctx, args)
    if getattr(args, "tamper", False):
        tamper(ctx)
    cmd_prepare(ctx, args)
    cmd_interview(ctx, args)
    trace_path = _out_dir(args, ctx.store_dir) / "trace_demo.jsonl"
    ctx.bus.dump(trace_path)
    print(f"Agent message trace ({len(ctx.bus.messages)} messages) → {trace_path}")


def cmd_review(ctx: RunContext, args: argparse.Namespace) -> None:
    """Read-only view of the human review queue written by the research workflow."""
    items = ctx.bank.open_reviews()
    print(f"{len(items)} open review item(s) in {ctx.bank.review_path}")
    for item in items:
        scheme, jurisdiction, topic = item["key"]
        print(f"\n[{scheme} · {jurisdiction} · {topic}] {item['reason']}")
        for p in item["passages"]:
            print(f"  - {p['fact_id']} ({p['doc_type']}, p.{p['page']}, effective {p['effective_date']}): "
                  f"{p['value']}\n      {p['quote_hi']}")


def cmd_eval(args: argparse.Namespace) -> None:
    """Score the full system on data/eval/ and compare it with the one-way ablation (hia/eval.py)."""
    from .eval import write_results
    llm = get_llm(get_settings(args.llm).llm_provider)
    print(f"LLM provider: {llm.name}" + ("" if llm.enabled else "  (deterministic offline rules)"))
    path, r = write_results(Path(args.out), llm)
    full, one_way = r["interview"]["full"], r["interview"]["one-way"]
    print(f"Grader accuracy (first turn): {r['grader']['correct']}/{r['grader']['n']}")
    print(f"Interview outcome matches label: full {full['correct']}/{full['n']} · "
          f"one-way {one_way['correct']}/{one_way['n']}")
    for order, res in r["research"].items():
        print(f"Fact bank vs gold ({order}): full {res['full']['correct']}/{res['full']['n']} · "
              f"one-way {res['one-way']['correct']}/{res['one-way']['n']}")
    print(f"Results → {path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="hia", description="Hindi interview multi-agent system (main demo data is fictional; data/benchmark and "
                    "data/repository/real are real public documents; see data/DISCLAIMER.md)",
        epilog="Where files go: `demo` uses <tmp>/hia_demo, wiped at the start of each run (so the supersession "
               "event is always visible), and writes its report and trace there. Other commands use store/. "
               "samples/ is only written with --save-samples or --out samples, and by `eval` "
               "(samples/eval_results.md).")
    parser.add_argument("--llm", choices=None, help="override LLM_PROVIDER (offline | claude | openai | ...)")
    parser.add_argument("--trace", action="store_true", help="print every agent-to-agent message")
    parser.add_argument("--store", default=None,
                        help="long-term memory folder (fact bank, review queue, question sets). "
                             "Default: store/, except demo, which uses <tmp>/hia_demo (wiped each run)")
    sub = parser.add_subparsers(dest="command", required=True)

    ing = sub.add_parser("ingest", help="workflow 0: catalogue a document repository (circulars and job postings)")
    ing.add_argument("--repo", default=str(DATA_DIR / "repository"), help="folder of .txt/.md documents")
    ing.add_argument("--url", nargs="*", default=None,
                     help="fetch these https URLs (official .gov.in / .nic.in domains only) before ingesting")
    ing.add_argument("--url-file", default=None, help="file with one URL per line (# comments allowed)")
    ing.add_argument("--cache", default=str(DATA_DIR / "repository" / "web"),
                     help="where fetched documents are saved as .txt (default: data/repository/web)")
    sub.add_parser("research", help="workflow 1: build the fact bank")
    p = sub.add_parser("prepare", help="workflow 2: curate questions for a posting")
    p.add_argument("--posting", required=True)
    sub.add_parser("review", help="list facts waiting for a human decision (conflicts, press notes)")
    d = sub.add_parser("diagrams", help="write Mermaid diagrams of the 4 workflows to docs/diagrams/ "
                                        "and refresh the README block")
    d.add_argument("--out", default=str(PROJECT_ROOT / "docs" / "diagrams"))
    d.add_argument("--no-readme", action="store_true", help="do not touch README.md")
    for name in ("interview", "demo"):
        sp = sub.add_parser(
            name, help="workflow 3: run an interview" if name == "interview" else "run all three",
            description=("Run research → prepare → interview. Uses <tmp>/hia_demo, wiped at the start of each run "
                         "(unless the top-level --store is given) so the output is repeatable; report and trace go to "
                         "<store>/reports unless --out or --save-samples is given.") if name == "demo" else
                        "Interview a candidate with a stored question set; report goes to <store>/reports "
                        "unless --out or --save-samples is given.")
        sp.add_argument("--posting", required=(name == "interview"))
        sp.add_argument("--candidate", default=str(DATA_DIR / "candidates" / "candidate_a_housing.json"))
        sp.add_argument("--interactive", action="store_true", help="type answers yourself")
        sp.add_argument("--out", default=None, help="folder for the report (and demo trace). "
                                                    "Default: <store>/reports")
        sp.add_argument("--save-samples", action="store_true",
                        help=f"write the report (and demo trace) to {SAMPLES_DIR.name}/, the committed samples")
        if name == "demo":
            sp.add_argument("--tamper", action="store_true",
                            help="after research, let the Curator try to write the fact bank; "
                                 "the permission table blocks it and the bus logs a 'denied' message")

    bm = sub.add_parser("benchmark", help="grade labelled answers against REAL policy facts "
                                          "(data/benchmark/real_policy_v1.json)")
    bm.add_argument("--out", default=str(SAMPLES_DIR / "benchmark_real.md"))
    e = sub.add_parser("eval", help="score the system on the labelled answers in data/eval/ and compare it "
                                    "with a one-way (no verification, no follow-up) ablation")
    e.add_argument("--out", default=str(SAMPLES_DIR / "eval_results.md"), help="where to write the results")

    args = parser.parse_args(argv)
    if args.command == "benchmark":
        from .benchmark import render, run_benchmark
        settings = get_settings(args.llm)
        result = run_benchmark(llm=get_llm(settings.llm_provider))
        Path(args.out).write_text(render(result), encoding="utf-8")
        rows = result["rows"]
        ok = sum(r["full"] == r["want"] for r in rows)
        ok2 = sum(r["no_history"] == r["want"] for r in rows)
        print(f"Real-policy benchmark: {ok}/{len(rows)} with superseded history, {ok2}/{len(rows)} without; "
              f"{len(result['skipped'])} items need the LLM Reader → {args.out}")
        return
    if args.command == "eval":
        cmd_eval(args)  # builds its own temporary stores
        return
    if args.command == "diagrams":
        from .diagrams import write  # needs no store or LLM
        for path in write(Path(args.out), None if args.no_readme else PROJECT_ROOT / "README.md"):
            print(f"wrote {path}")
        return
    store_dir = _store_dir(args)
    ctx = _context(args, store_dir)
    {"ingest": cmd_ingest, "research": cmd_research, "prepare": cmd_prepare, "review": cmd_review,
     "interview": cmd_interview, "demo": cmd_demo}[args.command](ctx, args)
    if ctx.bus.messages:
        s = ctx.settings
        caps = {k: getattr(s, k) for k in ("max_research_attempts", "max_retrieval_queries",
                                           "max_draft_revisions", "max_followups", "max_repeats")}
        print("\n" + ctx.bus.summary(caps))


if __name__ == "__main__":
    main()
