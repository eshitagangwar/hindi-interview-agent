import copy
from dataclasses import replace
from datetime import date
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from hindi_agent.controller import Controller
from hindi_agent.interview import InterviewAgent
from hindi_agent.language import amounts, numeric_claim
from hindi_agent.models import AgentError, fact_from
from hindi_agent.report import report_data
from hindi_agent.research import official_url
from hindi_agent.retrieval import rank_topics, resolve_versions, topic_set
from hindi_agent.verifier import Verifier

DATA = Path(__file__).resolve().parents[1] / "data"


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.controller = Controller(self.temporary.name)
        self.bundle = json.loads((DATA / "synthetic_corpus.json").read_text(encoding="utf-8"))
        self.controller.researcher.ingest_bundle(self.bundle, trusted_fixture=True)
        self.posting = json.loads((DATA / "posting.json").read_text(encoding="utf-8"))
        self.similar = json.loads((DATA / "similar_postings.json").read_text(encoding="utf-8"))

    def tearDown(self):
        self.controller.close()
        self.temporary.cleanup()

    def plan(self, count=10, as_of=date(2026, 8, 1)):
        return self.controller.prepare(self.posting, self.similar, as_of, count)

    def income_plan(self):
        posting = dict(self.posting, duties=["income"])
        return self.controller.prepare(posting, [], date(2026, 8, 1), 1)

    def session(self, plan=None, retrieval=True):
        return self.controller.interviewer.start(plan or self.income_plan(), retrieval)

    def test_full_demo_generates_ten_questions_and_cited_reports(self):
        result = self.controller.demo(DATA, Path(self.temporary.name) / "reports")
        self.assertEqual(result["question_count"], 10)
        on = json.loads(Path(result["reports"]["on"][0]).read_text())
        off = json.loads(Path(result["reports"]["off"][0]).read_text())
        self.assertEqual(len(on["results"]), 10)
        self.assertTrue(all(r["citations"] for r in on["results"]))
        self.assertTrue(all(r["status"] == "unverified" and not r["citations"] for r in off["results"]))
        self.assertIn("superseded", on["results"][0]["findings"][0]["reason_en"])

    def test_old_version_ranked_first_but_resolver_uses_current(self):
        hits = self.controller.retriever.search("income", "sakhi", "example")
        self.assertEqual(hits[0]["id"], "income-2026a")
        self.assertEqual(self.income_plan()["questions"][0]["reference_ids"], ["income-2026b"])

    def test_policy_is_pinned_when_newer_version_is_published(self):
        plan = self.income_plan()
        sid = self.session(plan)
        amendment = copy.deepcopy(self.bundle)
        amendment["sources"] = [amendment["sources"][1]]
        amendment["facts"] = [amendment["facts"][1]]
        source = amendment["sources"][0]
        fact = amendment["facts"][0]
        source["id"] = "SYN-income-2026c"
        source["pages"] = ["आय ₹1,80,000 या उससे कम है। यह income-2026b का स्थान लेता है।"]
        fact.update(id="income-2026c", source_id=source["id"], quote=source["pages"][0],
                    supersedes="income-2026b", value=180000, reference_en="Income must be 180000 or less.")
        self.controller.researcher.ingest_bundle(amendment, trusted_fixture=True)
        response = self.controller.interviewer.answer(sid, "150000", "a")
        self.assertEqual(response["status"], "matched")
        self.assertEqual(self.income_plan()["questions"][0]["reference_ids"], ["income-2026c"])

    def test_confirmation_before_incorrect_finding(self):
        sid = self.session()
        first = self.controller.interviewer.answer(sid, "120000", "a")
        self.assertEqual(first["status"], "confirmation_required")
        self.assertEqual(self.controller.sessions.session(sid)["results"], [])
        second = self.controller.interviewer.answer(sid, "हाँ", "b")
        self.assertEqual(second["status"], "confirmed_discrepancy")
        report = report_data(self.controller.sessions.session(sid))
        self.assertEqual(report["results"][0]["candidate_quote_hi"], "120000")
        self.assertEqual(len(report["results"][0]["citations"]), 2)

    def test_changed_answer_after_confirmation_is_checked_again(self):
        sid = self.session()
        self.controller.interviewer.answer(sid, "120000", "a")
        result = self.controller.interviewer.answer(sid, "150000", "b")
        self.assertEqual(result["status"], "matched")

    def test_conflicting_new_amount_needs_its_own_confirmation(self):
        sid = self.session()
        self.controller.interviewer.answer(sid, "120000", "a")
        result = self.controller.interviewer.answer(sid, "130000", "b")
        self.assertEqual(result["status"], "confirmation_required")
        self.assertEqual(self.controller.sessions.session(sid)["results"], [])

    def test_event_retry_is_idempotent(self):
        sid = self.session()
        result = self.controller.interviewer.answer(sid, "150000", "same")
        self.assertEqual(result, self.controller.interviewer.answer(sid, "150000", "same"))
        self.assertEqual(len(self.controller.sessions.session(sid)["turns"]), 1)
        with self.assertRaises(AgentError):
            self.controller.interviewer.answer(sid, "120000", "same")

    def test_optimistic_revision_rejects_stale_response(self):
        sid = self.session()
        self.controller.interviewer.answer(sid, "120000", "first", expected_revision=0)
        with self.assertRaises(AgentError):
            self.controller.interviewer.answer(sid, "150000", "next", expected_revision=0)

    def test_stale_session_write_cannot_overwrite_progress(self):
        sid = self.session()
        old = self.controller.sessions.session(sid)
        self.controller.interviewer.answer(sid, "120000", "first")
        with self.assertRaises(AgentError):
            self.controller.sessions.save_session(old, expected_revision=0)

    def test_low_confidence_transcript_is_never_graded(self):
        sid = self.session()
        result = self.controller.interviewer.answer(sid, "150000", "a", transcription_confidence=0.1)
        self.assertEqual(result["status"], "clarification_required")
        self.assertEqual(self.controller.sessions.session(sid)["pending"]["assessment"]["findings"], [])

    def test_clarification_budget_abstains(self):
        sid = self.session()
        for index in range(3):
            result = self.controller.interviewer.answer(sid, "मुझे ठीक से याद नहीं", str(index))
        self.assertEqual(result["status"], "unverified")
        self.assertEqual(len(self.controller.sessions.session(sid)["turns"]), 3)

    def test_twenty_minute_limit_and_candidate_stop(self):
        plan = self.income_plan()
        clock = [0]
        interviewer = InterviewAgent(self.controller.sessions, Verifier(), clock=lambda: clock[0])
        sid = interviewer.start(plan)
        clock[0] = 1200
        self.assertEqual(interviewer.next_question(sid)["reason"], "time_budget")
        self.assertEqual(report_data(self.controller.sessions.session(sid))["unassessed_questions"][0]["status"],
                         "unassessed")
        sid2 = interviewer.start(plan)
        self.assertEqual(interviewer.stop(sid2)["reason"], "candidate_stopped")
        with self.assertRaises(AgentError):
            interviewer.answer(sid2, "150000", "a")

    def test_behavioral_answer_has_no_factual_grade(self):
        plan = self.income_plan()
        plan["questions"] = [{"id": "behavioral", "topic": "conduct", "kind": "behavioral",
                              "question_hi": "आप शिकायत कैसे सुनेंगे?", "reference_ids": []}]
        sid = self.session(plan)
        result = self.controller.interviewer.answer(sid, "मैं पहले पूरी बात सुनूँगी।", "a")
        self.assertEqual(result["status"], "recorded")
        self.assertEqual(report_data(self.controller.sessions.session(sid))["results"][0]["findings"], [])

    def test_unrelated_jd_becomes_uncovered_with_three_attempts(self):
        posting = dict(self.posting, duties=["airfare"])
        plan = self.controller.prepare(posting, [], date(2026, 8, 1), 10)
        self.assertEqual(plan["questions"], [])
        self.assertEqual(len(plan["retrieval_log"]), 3)

    def test_readonly_evidence_cannot_publish_or_write_sessions(self):
        with self.assertRaises((sqlite3.OperationalError, AgentError)):
            self.controller.evidence.db.execute("DELETE FROM facts")
        self.assertEqual(self.controller.policy.db.execute("SELECT count(*) FROM sessions").fetchone()[0], 0)

    def test_import_retry_keeps_only_six_facts(self):
        self.controller.researcher.ingest_bundle(self.bundle, trusted_fixture=True)
        self.assertEqual(len(self.controller.policy.facts()), 6)

    def test_changed_source_id_causes_atomic_rollback(self):
        changed = copy.deepcopy(self.bundle)
        changed["sources"][0]["pages"][0] += "\nChanged original."
        with self.assertRaises(AgentError):
            self.controller.researcher.ingest_bundle(changed, trusted_fixture=True)
        self.assertEqual(len(self.controller.policy.facts()), 6)
        self.assertNotIn("Changed original", self.controller.policy.source(changed["sources"][0]["id"])["pages"][0])

    def test_invented_quote_is_staged_and_never_published(self):
        changed = copy.deepcopy(self.bundle)
        changed["facts"] = [dict(changed["facts"][0], id="fabricated", quote="आय ₹9,99,999 है।", value=999999)]
        result = self.controller.researcher.ingest_bundle(changed, trusted_fixture=True)
        self.assertEqual(result["approved"], 0)
        self.assertEqual(result["pending_review"][0]["id"], "fabricated")
        self.assertNotIn("fabricated", {f.id for f in self.controller.policy.facts()})

    def test_human_approval_preserves_integrity_gates(self):
        changed = copy.deepcopy(self.bundle)
        changed["facts"] = [dict(changed["facts"][0], id="fabricated", quote="आय ₹9,99,999 है।", value=999999)]
        self.controller.researcher.ingest_bundle(changed, trusted_fixture=True)
        with self.assertRaises(AgentError):
            self.controller.review_proposal("fabricated", True, "I checked it.")
        rejected = self.controller.review_proposal("fabricated", False, "Source does not contain the quote.")
        self.assertEqual(rejected["status"], "rejected")

    def test_human_can_approve_a_source_supported_pending_fact(self):
        changed = copy.deepcopy(self.bundle)
        changed["sources"] = [dict(changed["sources"][0], id="OFFICIAL", synthetic=False,
                                   url="https://example.gov.in/circular.txt")]
        changed["facts"] = [dict(changed["facts"][0], id="reviewable", source_id="OFFICIAL")]
        self.controller.researcher.ingest_bundle(changed)
        self.assertNotIn("reviewable", {f.id for f in self.controller.policy.facts()})
        result = self.controller.review_proposal("reviewable", True, "Verified the quoted passage and rule metadata.")
        self.assertEqual(result["status"], "approved")
        self.assertIn("reviewable", {f.id for f in self.controller.policy.facts()})

    def test_official_record_needs_semantic_review(self):
        source = dict(self.bundle["sources"][0], synthetic=False, url="https://example.gov.in/circular.txt")
        reason = Verifier().verify_fact(fact_from(self.bundle["facts"][0]), source)
        self.assertIn("semantic verification", reason)

    def test_tot_has_fifteen_nodes_and_preserves_parent_choices(self):
        plan = self.plan()
        nodes = self.controller.policy.branches(plan["id"])
        income = [n for n in nodes if n["topic"] == "income"]
        self.assertEqual(len(income), 15)
        by_id = {n["id"]: n for n in income}
        for node in income:
            if node["parent_id"]:
                self.assertEqual(node["choices"][:-1], by_id[node["parent_id"]]["choices"])
                self.assertEqual(node["angle"], by_id[node["parent_id"]]["angle"])
        self.assertEqual(max(n["depth"] for n in income), 3)

    def test_tot_deadline_does_not_accept_late_result(self):
        fact = next(f for f in self.controller.policy.facts() if f.id == "income-2026b")
        clock = [0]
        self.controller.curator.clock = lambda: clock[0]
        original = self.controller.verifier.critique

        def slow(*args, **kwargs):
            clock[0] += 30
            return original(*args, **kwargs)

        self.controller.verifier.critique = slow
        question, trace = self.controller.curator.scenario_search(fact)
        self.assertIsNone(question)
        self.assertEqual(len(trace), 1)

    def test_citations_stay_empty_in_no_retrieval_run(self):
        sid = self.session(retrieval=False)
        self.controller.interviewer.answer(sid, "150000", "a")
        report = report_data(self.controller.sessions.session(sid))
        self.assertEqual(report["results"][0]["status"], "unverified")
        self.assertEqual(report["results"][0]["citations"], [])

    def test_language_equivalence_and_conservative_abstention(self):
        for answer in ("150000", "₹१,५०,०००", "एक लाख पचास हज़ार", "one lakh fifty thousand", "डेढ़ लाख"):
            with self.subTest(answer=answer):
                self.assertEqual(numeric_claim(answer), 150000)
        for answer in ("₹150000 नहीं", "₹150000 या ₹120000", "above or below 150000", "my income is 150000"):
            self.assertIsNone(numeric_claim(answer))

    def test_comparison_operator_and_full_hindi_rule(self):
        fact = next(f for f in self.controller.policy.facts() if f.id == "income-2026b")
        valid = "परिवार की वार्षिक आय ₹1,50,000 या उससे कम होनी चाहिए।"
        self.assertEqual(self.controller.verifier.check_answer(valid, [fact], [])["status"], "matched")
        invalid = "परिवार की वार्षिक आय ₹1,50,000 या उससे अधिक होनी चाहिए।"
        self.assertEqual(self.controller.verifier.check_answer(invalid, [fact], [])["status"],
                         "confirmation_required")

    def test_explicit_wrong_units_are_not_marked_correct(self):
        fact = next(f for f in self.controller.policy.facts() if f.id == "income-2026b")
        result = self.controller.verifier.check_answer("150000 दिन", [fact], [])
        self.assertEqual(result["status"], "confirmation_required")

    def test_income_and_age_are_distinct_topics(self):
        self.assertNotIn("income", topic_set("आयु"))
        self.assertIn("age", topic_set("आयु"))

    def test_version_conflicts_missing_links_cycles_and_future_rules(self):
        facts = self.controller.policy.facts("sakhi", "example")
        current = next(f for f in facts if f.id == "income-2026b")
        old = next(f for f in facts if f.id == "income-2026a")
        before = resolve_versions(facts, "income_limit", date(2026, 6, 1))
        self.assertEqual(before[0].id, old.id)
        for changed in (replace(current, supersedes=None), replace(current, supersedes="missing")):
            result = resolve_versions([old, changed], "income_limit", date(2026, 8, 1))
            self.assertIsNone(result[0])
        result = resolve_versions([replace(old, supersedes=current.id), current], "income_limit", date(2026, 8, 1))
        self.assertIsNone(result[0])
        # A full history lookup resolves the current fact even if search returned only the old one.
        self.assertEqual(resolve_versions(facts, old.rule, date(2026, 8, 1))[0].id, current.id)

    def test_official_url_blocks_unapproved_hosts_and_credentials(self):
        for url in ("http://example.gov.in/a", "https://localhost/a", "https://evil.example/a",
                    "https://example.gov.in.evil.example/a", "https://a:b@example.gov.in/a"):
            with self.subTest(url=url), self.assertRaises(AgentError):
                official_url(url)
        self.assertEqual(official_url("https://example.gov.in/policy.txt"), "example.gov.in")

    def test_duplicate_postings_do_not_inflate_duty_frequency(self):
        a = {"id": "a", "duties": ["age"]}
        b = {"id": "b", "duties": ["income"]}
        c = {"id": "c", "duties": ["income"]}
        self.assertEqual(rank_topics({"duties": ["age", "income"]}, [a, a, a, b, c])[0], "income")


if __name__ == "__main__":
    unittest.main()
