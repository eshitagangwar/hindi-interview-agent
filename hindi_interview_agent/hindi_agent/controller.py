"""The application controller owns routing, publication and persistence."""

from pathlib import Path
from datetime import date
import json

from .curator import QuestionCurator
from .interview import InterviewAgent
from .models import AgentError, clean_text, fact_from
from .report import report_data, write_report
from .research import ResearchAgent
from .retrieval import ConceptEncoder, Retriever
from .store import Store
from .verifier import Verifier


class Controller:
    def __init__(self, directory, backend=None, encoder=None):
        self.directory = Path(directory)
        self.policy = Store(self.directory / "policy.db")
        self.sessions = Store(self.directory / "sessions.db")
        self.evidence = Store(self.directory / "policy.db", readonly=True)
        self.backend = backend
        self.verifier = Verifier(backend)
        self.researcher = ResearchAgent(self.policy, self.verifier, backend)
        self.retriever = Retriever(self.evidence, encoder or ConceptEncoder())
        self.curator = QuestionCurator(self.evidence, self.retriever, self.verifier, backend)
        self.interviewer = InterviewAgent(self.sessions, self.verifier, backend)

    def close(self):
        self.evidence.close()
        self.sessions.close()
        self.policy.close()

    def prepare(self, posting, similar_postings, as_of, count=10):
        plan, trace = self.curator.prepare(posting, similar_postings, as_of, count)
        self.policy.save_plan(plan, trace)
        self.policy.audit("curator", plan["id"], "approved",
                          f"questions={len(plan['questions'])} gaps={len(plan['uncovered'])}")
        return plan

    def review_proposal(self, fact_id, approve, reason):
        reason = clean_text(reason, 1000)
        proposal = next((row for row in self.policy.proposals() if row["id"] == fact_id), None)
        if proposal is None or proposal["status"] != "pending_review":
            raise AgentError("Select a pending proposal from the review queue.")
        if approve:
            fact = fact_from(json.loads(proposal["data"]))
            source = self.evidence.source(fact.source_id)
            failure = self.verifier.verify_fact(fact, source, human_review=True)
            if failure:
                raise AgentError("Human approval cannot bypass source-integrity checks: " + failure)
            self.policy.publish_bundle([source], [fact])
            status = "approved"
        else:
            with self.policy.transaction():
                self.policy.db.execute("UPDATE proposals SET status='rejected',reason=? WHERE id=?",
                                       (reason, fact_id))
            status = "rejected"
        self.policy.audit("human_reviewer", fact_id, status, reason)
        return {"id": fact_id, "status": status, "review_reason": reason}

    def export(self, session_id, output):
        return write_report(report_data(self.sessions.session(session_id), self.backend), output)

    def demo(self, fixture_root, output):
        fixture_root = Path(fixture_root)
        bundle = json.loads((fixture_root / "synthetic_corpus.json").read_text(encoding="utf-8"))
        published = self.researcher.ingest_bundle(bundle, trusted_fixture=True)
        posting = json.loads((fixture_root / "posting.json").read_text(encoding="utf-8"))
        similar = json.loads((fixture_root / "similar_postings.json").read_text(encoding="utf-8"))
        plan = self.prepare(posting, similar, date(2026, 8, 1), count=10)
        answers = {item["topic"]: item["answer"] for item in json.loads(
            (fixture_root / "demo_answers.json").read_text(encoding="utf-8"))}
        reports = {}
        for mode in ("on", "off"):
            session_id = self.interviewer.start(plan, retrieval=mode == "on")
            turn = 0
            while True:
                current = self.interviewer.next_question(session_id)
                if current["status"] != "active":
                    break
                session = self.sessions.session(session_id)
                question = plan["questions"][session["index"]]
                answer = answers[question["topic"]]
                if session["pending"] and session["pending"]["type"] == "confirmation_required":
                    answer = "हाँ"
                turn += 1
                self.interviewer.answer(session_id, answer, f"demo-{mode}-{turn}")
            reports[mode] = self.export(session_id, Path(output) / ("retrieval_" + mode))
        return {"published": published, "plan_id": plan["id"], "question_count": len(plan["questions"]),
                "reports": reports}
