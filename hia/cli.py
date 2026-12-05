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
    python -m hia.cli awareness                    # general-awareness practice round (MILU / sample questions)
    python -m hia.cli awareness --fetch            # download MILU's Hindi governance questions (needs HF_TOKEN)

Every run that sends messages (research, prepare, interview, demo) ends with a
coordination summary (who talked to whom, loops used against their caps,
rejections, escalations). review, eval and diagrams send none.

Add --llm claude|openai|offline to override LLM_PROVIDER from .env.
Add --store DIR to use another long-term memory folder (default: store/).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from .agents import RunContext
from .agents.candidate import InteractiveCandidate, ScriptedCandidate
from .bus import MessageBus
from .config import DATA_DIR, PROJECT_ROOT, SAMPLES_DIR, STORE_DIR, get_settings
from .graphs import load_question_set, run_interview, run_prepare, run_research
from .llm import get_llm
from .report import render_report
from .session import run_awareness, with_part2
from .discovery import Discovery, cache_documents, discover, discovery_path, fetch_approved, new_postings, search_provider
from .discovery import load as load_discovery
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
        cache_documents(fetched, cache)
        for prob in web.problems:
            print(f"  not fetched: {prob['url']} — {prob['problem']}")
        print(f"Fetched {len(fetched)}/{len(urls)} URL(s) → cached in {cache} (add front matter there, or set an "
              "LLM key so the Librarian can read their metadata)")
        args.repo = str(cache)
    repo = LocalRepository(Path(args.repo))
    docs = repo.documents()
    for name, reason in repo.problems:
        print(f"  not read: {name} — {reason}")
    if not docs:
        raise SystemExit(f"no readable documents (.txt, .md, .docx; PDF is switched off for now) in {args.repo}")
    curated = {load_json(p)["circular_id"] for p in (DATA_DIR / "circulars").glob("*.json")}
    state = run_ingest(ctx, docs, curated)
    jobs = [c["path"] for c in state["catalogued"] if c["kind"] == "posting"]
    for dup in state.get("duplicates", []):
        print(f"  duplicate: {dup['doc']} — {dup['reason']}")
    print(f"\nCatalogued {len(state['catalogued'])}, rejected {len(state['rejected'])}, "
          f"skipped {len(state['skipped'])}, duplicates {len(state.get('duplicates', []))} → {ctx.store_dir / 'corpus'}")
    if any(c["kind"] != "posting" for c in state["catalogued"]):
        print("Next: `python -m hia.cli research` — the Researcher and Verifier check every new fact.")
    for path in jobs:
        print(f"New job: `python -m hia.cli prepare --posting {Path(path).stem}`, then "
              f"`python -m hia.cli interview --posting {Path(path).stem} --interactive`")
    if getattr(args, "discover", False):
        for posting in new_postings(state):
            _discover(ctx, posting, args.approve, args.research, curated)
    elif jobs:
        print("Tip: add --discover to search official websites for circulars these new jobs need.")


def _discover(ctx: RunContext, posting: dict, approve: str | None, research: bool, curated: set[str],
              reuse: Discovery | None = None) -> None:
    """New job → search official sites for circulars its uncovered duties need → approve → fetch → ingest."""
    pid = posting["posting_id"]
    if reuse is not None:
        d = reuse
    else:
        search, why = search_provider(ctx)
        print(f"\nDiscovery for new job '{pid}':")
        d = discover(ctx, posting, search)
        if search is None and d.stopped == "web search is not available":
            d.stopped += f" ({why})"
    for g in d.gaps:
        print(f"  needs: {g['duty']} — {g['why']}")
    if d.stopped:
        print(f"  no search: {d.stopped}")
        return
    for prob in d.problems:
        print(f"  search problem: {prob}")
    open_ = [c for c in d.candidates if c.status == "found" or c.status.startswith("not fetched")]
    for c in d.candidates:
        if c not in open_:
            print(f"   -  {c.title}\n      {c.url}  ({c.status})")
    for n, c in enumerate(open_, 1):
        print(f"  [{n}] {c.title}\n      {c.url}" + (f"\n      “{c.snippet[:120]}”" if c.snippet else ""))
    if not open_:
        print("  no new links found on official sites")
        return
    if approve is None and sys.stdin.isatty():
        approve = input("Fetch which links? (e.g. 1,3 / all / Enter for none): ").strip()
    if not approve:
        print(f"  Saved → {discovery_path(ctx.store_dir, pid)}. To fetch later: "
              f"`python -m hia.cli discover --posting {pid} --approve 1,2` (or all)")
        return
    picks = range(1, len(open_) + 1) if approve.lower() == "all" else \
        [int(x) for x in approve.replace(" ", "").split(",") if x.isdigit()]
    urls = [open_[i - 1].url for i in picks if 1 <= i <= len(open_)]
    docs, d = fetch_approved(ctx, d, urls)
    for c in d.candidates:
        if c.status.startswith("not fetched"):
            print(f"  {c.status}: {c.url}")
    if not docs:
        print("  nothing fetched")
        return
    state = run_ingest(ctx, docs, curated)
    print(f"  Fetched {len(docs)} → catalogued {len(state['catalogued'])}, rejected {len(state['rejected'])}, "
          f"skipped {len(state['skipped'])}, duplicates {len(state.get('duplicates', []))}")
    if research and any(c["kind"] != "posting" for c in state["catalogued"]):
        cmd_research(ctx, argparse.Namespace())
        print(f"  Next: `python -m hia.cli prepare --posting {pid}`")
    elif state["catalogued"]:
        print(f"  Next: `python -m hia.cli research`, then `python -m hia.cli prepare --posting {pid}`")


def cmd_discover(ctx: RunContext, args: argparse.Namespace) -> None:
    """Search (or, with --approve and a saved search, reuse it) and fetch the approved links."""
    posting, _ = _posting(args.posting, ctx.store_dir)
    curated = {load_json(p)["circular_id"] for p in (DATA_DIR / "circulars").glob("*.json")}
    saved = load_discovery(ctx.store_dir, posting["posting_id"]) if args.approve and not args.again else None
    _discover(ctx, posting, args.approve, args.research, curated, reuse=saved)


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
    s = ctx.settings
    if args.interactive:
        from .display import ASK, CHOICES, LANGUAGES, choose
        if getattr(args, "language", None):
            s.interview_language = args.language
        elif sys.stdin.isatty():
            print(f"{ASK[0]}\n{ASK[1]}")
            for key, code in CHOICES.items():
                print(f"  {key}. {LANGUAGES[code]}")
            s.interview_language = choose(input("  (1 / 2 / 3, Enter = 2): "))
        print(f"Questions shown in: {LANGUAGES[s.interview_language]}")
    candidate = (InteractiveCandidate(language=s.interview_language) if args.interactive
                 else ScriptedCandidate(Path(args.candidate)))
    if getattr(args, "minutes", None):
        s.interview_time_budget_s = int(args.minutes * 60)
    if getattr(args, "awareness", None) is not None:
        s.awareness_questions = args.awareness
    if getattr(args, "awareness_minutes", None):
        s.awareness_time_budget_s = int(args.awareness_minutes * 60)
    if args.interactive:
        part2 = (f" + up to {s.awareness_time_budget_s // 60} min general awareness ({s.awareness_questions} questions)"
                 if s.awareness_questions else "")
        print(f"Session: up to {s.interview_time_budget_s // 60} min job questions{part2}.")
    state = run_interview(ctx, questions, candidate)
    part2 = None
    if state.get("stop_reason") != "candidate ended the session":
        part2 = run_awareness(ctx, posting, candidate)
    out_dir = _out_dir(args, ctx.store_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"report_{posting['posting_id']}_{candidate.candidate_id}.md"
    report_path.write_text(
        with_part2(render_report(ctx, posting, candidate.candidate_id, questions, state["findings"], not_asked,
                                 not_asked_time=state.get("not_asked"),
                                 not_asked_reason=state.get("stop_reason") or "time budget",
                                 timestamp=out_dir.resolve() != SAMPLES_DIR.resolve(),  # samples change only with results
                                 skipped=state.get("skipped")), part2),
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


def cmd_awareness(args: argparse.Namespace) -> None:
    """Optional general-awareness practice round (hia/awareness.py). Never touches the fact bank."""
    import os

    from . import awareness as aw
    store_dir = Path(args.store) if args.store else STORE_DIR
    settings = get_settings(args.llm)  # also loads .env, so HF_TOKEN is available
    if args.fetch:
        print(f"Downloading MILU (Hindi) from Hugging Face → {aw.milu_path(store_dir)} …")
        try:
            path, counts = aw.fetch_milu(os.getenv("HF_TOKEN", "").strip(), store_dir, args.subject or None)
        except aw.FetchError as exc:
            raise SystemExit(f"MILU download failed: {exc}")
        for subject, n in sorted(counts.items()):
            print(f"  {subject}: {n}")
        print(f"Saved {sum(counts.values())} questions → {path}")
        return
    bank_path = Path(args.bank) if args.bank else aw.default_bank_path(store_dir)
    bank = aw.load_bank(bank_path)
    if args.list_subjects:
        for s in aw.subjects(bank):
            print(f"{s}: {sum(q.subject == s for q in bank)}")
        return
    questions = aw.select(bank, args.n, args.subject or None, args.seed)
    if not questions:
        raise SystemExit(f"no questions for subjects {args.subject} in {bank_path}. "
                         f"Available: {', '.join(aw.subjects(bank))}")
    llm = get_llm(settings.llm_provider)
    print(f"Question bank: {bank_path} ({len(bank)} questions) · grader: "
          f"{llm.name if llm.enabled else 'offline rules'}")
    if bank_path == aw.SAMPLE_PATH:
        print("Using the 8 hand-written sample questions. For MILU: `python -m hia.cli awareness --fetch`.")
    rnd = aw.AwarenessRound(questions, llm=llm, show_options=args.options)
    hint = "विकल्प का अक्षर (क/ख/ग/घ) या उत्तर लिखें" if args.options else "अपना उत्तर हिंदी में लिखें"
    print(f"\nसामान्य जानकारी अभ्यास · {len(questions)} प्रश्न ({hint}; 'पता नहीं' भी चलेगा)\n")
    while (q := rnd.current) is not None:
        if not rnd.pending:  # after a clarification the reply already re-asked the question
            print(f"[{len(rnd.results) + 1}/{len(questions)}] {q.subject}\n{rnd.prompt()}")
        try:
            text = input("उत्तर > ")
        except EOFError:
            text = ""
        r = rnd.answer(text)
        if r["kind"] == "clarify":
            print(f"  ↺ {r['reply_hi']}\n    ({r['reply_en']})\n")
            continue
        print(f"  → {aw.VERDICT_HI[r['verdict']]} ({r['verdict'].replace('_', ' ')}) · सही उत्तर: {r['key']}\n"
              f"    {r['feedback_hi']} / {r['feedback_en']}\n")
    out_dir = Path(args.out) if args.out else store_dir / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"awareness_{datetime.now():%Y%m%d_%H%M%S}.md"
    path.write_text(rnd.summary_md(), encoding="utf-8")
    print(f"Score: {rnd.score:g}/{len(questions)} → {path}")


def cmd_duties(ctx: RunContext, args: argparse.Namespace) -> None:
    """How well job duties are matched to glossary topics: keywords only vs keywords + LLM."""
    from .quality import duty_matching, render_duty_matching
    result = duty_matching(ctx)
    out = Path(args.out) if args.out else ctx.store_dir / "reports" / "duty_matching.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_duty_matching(result), encoding="utf-8")
    for col, label in (("keywords", "keywords only"), ("full", f"keywords + {result['llm']}")):
        t = result[col]
        print(f"{label:>22}: {t['correct']}/{t['total']} correct, {t['covered']}/{t['with_topic']} duties with a "
              f"topic found, {t['stretched']} wrong topic(s) picked")
    print(f"→ {out}")


def cmd_quality(ctx: RunContext, args: argparse.Namespace) -> None:
    """Evidence that a question set is good: rules, simulated candidates, optional judge, human sheet."""
    from . import quality
    from .graphs.prepare import load_question_set
    posting, _ = _posting(args.posting, ctx.store_dir)
    questions, not_asked = load_question_set(ctx, posting["posting_id"])
    if args.judge and not ctx.llm.enabled:
        print("--judge needs an LLM (set LLM_PROVIDER in .env); running the other checks only")
    result = quality.audit(ctx, posting, questions, not_asked, use_judge=args.judge)
    ratings = quality.summarise_ratings([Path(p) for p in args.ratings]) if args.ratings else None
    out_dir = _out_dir(args, ctx.store_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = out_dir / f"quality_{posting['posting_id']}.md"
    report.write_text(quality.render(result, ratings), encoding="utf-8")
    sheet = quality.write_rating_sheet(result, out_dir / f"quality_{posting['posting_id']}_rating_sheet.csv")
    h = quality.headline(result)
    print(f"Duties with a question: {h['duties'][0]}/{h['duties'][1]}")
    for c in quality.CHECKS:
        if h[c][1]:
            print(f"{quality.CHECK_LABEL[c]}: {h[c][0]}/{h[c][1]}")
    print(f"Separates prepared from unprepared (simulated): {h['separates'][0]}/{h['separates'][1]}")
    if "judge" in h:
        print("Judge (1-5): " + ", ".join(f"{c} {v:.1f}" for c, v in h["judge"].items())
              + f" · blind vs generic: {h['pairs']}")
    for qid, msg in quality.flagged(result):
        print(f"  ⚠ {qid}: {msg}")
    print(f"Report → {report}\nRating sheet for human reviewers → {sheet}")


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
    ing.add_argument("--repo", default=str(DATA_DIR / "repository"),
                     help="folder of documents: .txt, .md, .docx (PDF is switched off for now)")
    ing.add_argument("--url", nargs="*", default=None,
                     help="fetch these https URLs (official .gov.in / .nic.in domains only) before ingesting")
    ing.add_argument("--url-file", default=None, help="file with one URL per line (# comments allowed)")
    ing.add_argument("--cache", default=str(DATA_DIR / "repository" / "web"),
                     help="where fetched documents are saved as .txt (default: data/repository/web)")
    for sp in (ing, dsc := sub.add_parser("discover", help="search official .gov.in/.nic.in sites (Claude web "
                                                         "search) for circulars a job's uncovered duties need")):
        if sp is dsc:
            sp.add_argument("--posting", required=True)
            sp.add_argument("--again", action="store_true", help="search again even if a saved search exists")
        else:
            sp.add_argument("--discover", action="store_true",
                            help="for each NEW job posting, search official sites for related circulars "
                                 "(needs LLM_PROVIDER=claude; nothing is fetched without approval)")
        sp.add_argument("--approve", default=None,
                        help="links to fetch without asking: 'all' or numbers like 1,3")
        sp.add_argument("--research", action="store_true", help="run research after ingesting fetched circulars")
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
        sp.add_argument("--language", choices=["hi", "hi+en", "en"], default=None,
                        help="questions shown in Hindi, Hindi + English, or English (default: ask the candidate)")
        sp.add_argument("--minutes", type=float, default=None,
                        help="Part 1 (job policy questions) time budget in minutes (default 20)")
        sp.add_argument("--awareness", type=int, default=None,
                        help="Part 2: number of general-awareness questions after the job questions "
                             "(default 3; 0 = none). Live candidates only, or a scripted file with "
                             "'general_awareness' answers")
        sp.add_argument("--awareness-minutes", type=float, default=None,
                        help="Part 2 time budget in minutes (default 10)")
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
    bm.add_argument("--out", default=None, help="report path (default: samples/benchmark_real.md, or "
                                                 "samples/benchmark_<name>.md for --data)")
    bm.add_argument("--data", default=None, help="benchmark file (default: data/benchmark/real_policy_v1.json)")
    bm.add_argument("--research", action="store_true",
                    help="also run the research workflow on each fact's sentence (myScheme file)")
    ms = sub.add_parser("import-myscheme", help="build a larger real test set from myScheme scheme pages "
                                                "(Hugging Face pramanikkunal65/GovtScheme_AI, downloaded once)")
    ms.add_argument("--per-topic", type=int, default=100, help="items per topic at most (default 100)")
    ms.add_argument("--seed", type=int, default=7)
    ms.add_argument("--csv", default=None, help="use a local copy of myscheme_cleaned.csv")
    ms.add_argument("--out", default=None, help="default: data/benchmark/myscheme_v1.json")
    e = sub.add_parser("eval", help="score the system on the labelled answers in data/eval/ and compare it "
                                    "with a one-way (no verification, no follow-up) ablation")
    e.add_argument("--out", default=str(SAMPLES_DIR / "eval_results.md"), help="where to write the results")
    pe = sub.add_parser("probe-eval", help="compare the Tree-of-Thoughts behavioural follow-up (Prober) with a fixed "
                                           "and a one-shot follow-up on simulated candidates (data/eval/probe_cases.json)")
    pe.add_argument("--out", default=None, help="default: samples/probe_eval[_<llm>][_llm_candidates].md")
    pe.add_argument("--candidate", choices=["rules", "llm"], default="rules",
                    help="who plays the candidates: the fixed rules in the case file, or the LLM (uses API calls)")

    aw = sub.add_parser("awareness", help="optional general-awareness practice round in Hindi (MILU questions; "
                                          "practice only, never enters the fact bank)")
    aw.add_argument("--fetch", action="store_true",
                    help="download MILU's Hindi governance/welfare questions (needs HF_TOKEN in .env and MILU's "
                         "terms accepted on Hugging Face) into <store>/awareness/")
    aw.add_argument("-n", type=int, default=5, help="number of questions (default 5)")
    aw.add_argument("--subject", action="append", default=None,
                    help="limit to a subject (repeatable), e.g. --subject 'Public Administration'")
    aw.add_argument("--options", action="store_true", help="show the four options (multiple-choice drill)")
    aw.add_argument("--seed", type=int, default=None, help="pick the same questions again")
    aw.add_argument("--bank", default=None, help="question file (default: downloaded MILU, else the sample)")
    aw.add_argument("--list-subjects", action="store_true", help="list subjects and question counts, then exit")
    aw.add_argument("--out", default=None, help="folder for the summary (default: <store>/reports)")

    du = sub.add_parser("duties", help="measure duty → topic matching on hand-labelled duties "
                                       "(keywords only vs keywords + LLM)")
    du.add_argument("--out", default=None, help="report path (default: <store>/reports/duty_matching.md)")
    qa = sub.add_parser("quality", help="audit a prepared question set: job link, source, no give-away, "
                                        "simulated candidates, optional independent LLM judge, human rating sheet")
    qa.add_argument("--posting", required=True)
    qa.add_argument("--judge", action="store_true",
                    help="also ask an independent LLM judge (needs LLM_PROVIDER; about 2 calls per question)")
    qa.add_argument("--ratings", nargs="*", default=None,
                    help="filled rating sheets (CSV, one per rater) to summarise in the report")
    qa.add_argument("--out", default=None, help="folder for the report and rating sheet (default: <store>/reports)")

    args = parser.parse_args(argv)
    if args.command == "awareness":
        cmd_awareness(args)
        return
    if args.command == "import-myscheme":
        from . import myscheme
        path = Path(args.csv) if args.csv else myscheme.download(_store_dir(args))
        data = myscheme.build(myscheme.load_rows(path), per_topic=args.per_topic, seed=args.seed)
        out = myscheme.write(data, Path(args.out) if args.out else myscheme.OUT)
        review = out.with_name(out.stem + "_review_sample.csv")
        import csv as _csv
        with open(review, "w", encoding="utf-8", newline="") as f:
            rows = myscheme.sample_for_review(data)
            w = _csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"myScheme: {len(data['facts'])} facts from {len(data['sources'])} schemes, "
              f"{sum(len(i['sample_answers']) for i in data['benchmark'])} labelled answers "
              f"(pool per topic: {data['pool']}) → {out}\n"
              f"Check the gold values by hand: {review}\n"
              f"Next: python -m hia.cli benchmark --data {out} --research")
        return
    if args.command == "benchmark":
        from .benchmark import BENCH, render, run_benchmark
        settings = get_settings(args.llm)
        data_path = Path(args.data) if args.data else BENCH
        out_path = Path(args.out) if args.out else (
            SAMPLES_DIR / "benchmark_real.md" if data_path == BENCH else
            SAMPLES_DIR / f"benchmark_{data_path.stem.removesuffix('_v1')}.md")
        args.out = str(out_path)
        result = run_benchmark(data_path, llm=get_llm(settings.llm_provider))
        text = render(result)
        if args.research:
            from . import myscheme
            res = myscheme.research_check(json.loads(data_path.read_text(encoding="utf-8")))
            text += myscheme.render_research(res)
            good = sum(x["outcome"] == "correct" for x in res["rows"])
            bad = sum(x["outcome"] in ("wrong value", "wrong topic") for x in res["rows"])
            print(f"Research on the sentences: {good}/{len(res['rows'])} correct, {bad} wrong, "
                  f"{len(res['rows']) - good - bad} declined")
        out_path.write_text(text, encoding="utf-8")
        rows = result["rows"]
        ok = sum(r["full"] == r["want"] for r in rows)
        ok2 = sum(r["no_history"] == r["want"] for r in rows)
        print(f"Real-policy benchmark: {ok}/{len(rows)} with superseded history, {ok2}/{len(rows)} without; "
              f"{len(result['skipped'])} items need the LLM Reader → {args.out}")
        return
    if args.command == "eval":
        cmd_eval(args)  # builds its own temporary stores
        return
    if args.command == "probe-eval":
        from .probe_eval import render, run_probe_eval
        llm = get_llm(get_settings(args.llm).llm_provider)
        cand = None
        if args.candidate == "llm":
            cand = llm if llm.enabled else get_llm("claude")
            if not cand.enabled:
                raise SystemExit("--candidate llm needs a working LLM (e.g. ANTHROPIC_API_KEY in .env)")
        r = run_probe_eval(llm, candidate_llm=cand)
        if args.out is None:
            args.out = str(SAMPLES_DIR / ("probe_eval" + ("" if llm.name == "offline" else f"_{llm.name}")
                                          + ("_llm_candidates" if cand else "") + ".md"))
        Path(args.out).write_text(render(r), encoding="utf-8")
        t = r["totals"]
        print(f"LLM provider: {llm.name} · points recovered of {r['available']}: "
              + " · ".join(f"{v} {t[v]['recovered']}" for v in t)
              + f" · gave away: " + " · ".join(f"{v} {t[v]['gave_away']}" for v in t) + f" → {args.out}")
        return
    if args.command == "diagrams":
        from .diagrams import write  # needs no store or LLM
        for path in write(Path(args.out), None if args.no_readme else PROJECT_ROOT / "README.md"):
            print(f"wrote {path}")
        return
    store_dir = _store_dir(args)
    ctx = _context(args, store_dir)
    {"ingest": cmd_ingest, "research": cmd_research, "prepare": cmd_prepare, "review": cmd_review,
     "interview": cmd_interview, "demo": cmd_demo, "quality": cmd_quality, "duties": cmd_duties,
     "discover": cmd_discover}[args.command](ctx, args)
    if ctx.bus.messages:
        s = ctx.settings
        caps = {k: getattr(s, k) for k in ("max_research_attempts", "max_retrieval_queries",
                                           "max_draft_revisions", "max_followups", "max_repeats", "max_clarifications")}
        print("\n" + ctx.bus.summary(caps))


if __name__ == "__main__":
    main()
