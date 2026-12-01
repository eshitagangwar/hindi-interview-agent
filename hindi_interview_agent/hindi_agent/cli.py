"""Normal entry points for corpus preparation, question plans, interviews and reports."""

import argparse
from datetime import date
import json
from pathlib import Path
import sys
import uuid
import sqlite3

from .backend import CrewBackend
from .controller import Controller
from .models import AgentError
from .retrieval import ConceptEncoder, E5Encoder


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise AgentError("JSON input could not be read.") from error


def emit(value):
    print(json.dumps(value, ensure_ascii=False, indent=2))


def parser():
    result = argparse.ArgumentParser(description="Evidence-grounded Hindi field-officer interview assistant")
    result.add_argument("--state-dir", default="runs/state", help="Policy and session database directory")
    result.add_argument("--backend", choices=("offline", "crewai"), default="offline")
    result.add_argument("--encoder", choices=("concept", "e5"), default="concept")
    result.add_argument("--threshold", type=float, help="Required calibrated similarity cutoff for E5")
    commands = result.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Run both retrieval conditions using synthetic fixtures")
    demo.add_argument("--data", default="data")
    demo.add_argument("--output", default="runs/demo")
    ingest = commands.add_parser("ingest", help="Stage and verify a source/fact bundle")
    ingest.add_argument("bundle")
    ingest.add_argument("--synthetic", action="store_true", help="Trust manually reviewed synthetic fixture annotations")
    research = commands.add_parser("research", help="Fetch one direct official text/PDF URL and extract facts")
    for name in ("url", "source-id", "scheme", "jurisdiction", "effective-date", "published-date"):
        research.add_argument("--" + name, required=True)
    prepare = commands.add_parser("prepare", help="Create a question plan from a job posting")
    prepare.add_argument("--posting", required=True)
    prepare.add_argument("--similar", default="data/similar_postings.json")
    prepare.add_argument("--as-of", type=date.fromisoformat, required=True)
    prepare.add_argument("--count", type=int, default=10)
    start = commands.add_parser("start", help="Start a pinned interview")
    start.add_argument("--plan", required=True)
    start.add_argument("--no-retrieval", action="store_true", help="Controlled ablation with the same fixed questions")
    next_item = commands.add_parser("next", help="Read the current question")
    next_item.add_argument("session")
    answer = commands.add_parser("answer", help="Submit one typed or transcribed answer")
    answer.add_argument("session")
    answer.add_argument("--text", required=True)
    answer.add_argument("--event-id", required=True, help="Reuse on retries of the same response")
    answer.add_argument("--revision", type=int)
    answer.add_argument("--transcript-confidence", type=float)
    stop = commands.add_parser("stop")
    stop.add_argument("session")
    report = commands.add_parser("report", help="Export English findings and original Hindi evidence")
    report.add_argument("session")
    report.add_argument("--output", default="runs/report")
    interactive = commands.add_parser("interview", help="Run a typed Hindi interview in the terminal")
    interactive.add_argument("--plan", required=True)
    interactive.add_argument("--output", default="runs/interview")
    commands.add_parser("review", help="Show pending corpus proposals")
    decision = commands.add_parser("review-decision", help="Record a human review of one corpus proposal")
    decision.add_argument("--fact", required=True)
    decision.add_argument("--decision", choices=("approve", "reject"), required=True)
    decision.add_argument("--reason", required=True)
    trace = commands.add_parser("branches", help="Inspect scenario search states and critic decisions")
    trace.add_argument("plan")
    return result


def dispatch(controller, args):
    if args.command == "demo":
        return controller.demo(args.data, args.output)
    if args.command == "ingest":
        return controller.researcher.ingest_bundle(read_json(args.bundle), args.synthetic)
    if args.command == "research":
        return controller.researcher.extract_from_source(
            args.url, args.source_id, args.scheme, args.jurisdiction, args.effective_date, args.published_date)
    if args.command == "prepare":
        plan = controller.prepare(read_json(args.posting), read_json(args.similar), args.as_of, args.count)
        return {"plan_id": plan["id"], "questions": plan["questions"], "uncovered": plan["uncovered"]}
    if args.command in ("start", "interview"):
        session_id = controller.interviewer.start(controller.policy.plan(args.plan),
                                                   retrieval=not getattr(args, "no_retrieval", False))
        if args.command == "start":
            return controller.interviewer.next_question(session_id)
        try:
            while True:
                item = controller.interviewer.next_question(session_id)
                if item["status"] != "active":
                    break
                print("\n" + item["prompt_hi"])
                text = input("उत्तर (/stop to end): ").strip()
                if text == "/stop":
                    controller.interviewer.stop(session_id)
                    break
                try:
                    emit(controller.interviewer.answer(session_id, text, uuid.uuid4().hex,
                                                        expected_revision=item["revision"]))
                except AgentError as error:
                    print(str(error), file=sys.stderr)
        except (EOFError, KeyboardInterrupt):
            controller.interviewer.stop(session_id)
        return {"session_id": session_id, "files": controller.export(session_id, args.output)}
    if args.command == "next":
        return controller.interviewer.next_question(args.session)
    if args.command == "answer":
        return controller.interviewer.answer(args.session, args.text, args.event_id, args.revision,
                                               args.transcript_confidence)
    if args.command == "stop":
        return controller.interviewer.stop(args.session)
    if args.command == "report":
        return {"files": controller.export(args.session, args.output)}
    if args.command == "review":
        return {"pending": [r for r in controller.policy.proposals() if r["status"] == "pending_review"]}
    if args.command == "review-decision":
        return controller.review_proposal(args.fact, args.decision == "approve", args.reason)
    if args.command == "branches":
        return controller.policy.branches(args.plan)
    raise AgentError("Unsupported command.")


def main():
    args = parser().parse_args()
    controller = None
    try:
        backend = CrewBackend() if args.backend == "crewai" else None
        encoder = E5Encoder(args.threshold) if args.encoder == "e5" else ConceptEncoder()
        controller = Controller(args.state_dir, backend, encoder)
        emit(dispatch(controller, args))
    except (AgentError, KeyError, ValueError, OSError, sqlite3.Error) as error:
        print("Unable to complete operation: " + str(error), file=sys.stderr)
        return 2
    finally:
        if controller:
            controller.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
