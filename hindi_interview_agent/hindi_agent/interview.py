"""Interview state machine: pinned evidence, confirmations, budgets and retries."""

import time
import uuid
from .language import normalize
from .models import AgentError, clean_text, fact_from, validate_question


class InterviewAgent:
    def __init__(self, session_store, verifier, backend=None, clock=time.time):
        self.store = session_store
        self.verifier = verifier
        self.backend = backend
        self.clock = clock

    def start(self, plan, retrieval=True):
        for question in plan["questions"]:
            validate_question(question, [fact_from(value) for value in plan["facts"].values()])
        session = {
            "id": uuid.uuid4().hex, "revision": 0, "started_at": self.clock(),
            "ended_at": None, "status": "active" if plan["questions"] else "complete",
            "end_reason": None if plan["questions"] else "no_verified_questions",
            "plan": plan, "index": 0, "attempts": 0, "pending": None,
            "results": [], "turns": [], "receipts": {}, "retrieval": retrieval,
        }
        self.store.create_session(session)
        return session["id"]

    def _finish(self, session, reason):
        session["status"] = "complete"
        session["end_reason"] = reason
        session["ended_at"] = self.clock()

    def next_question(self, session_id):
        session = self.store.session(session_id)
        if session["status"] == "active" and self.clock() - session["started_at"] >= 1200:
            self._finish(session, "time_budget")
            self.store.save_session(session, session["revision"])
        if session["status"] != "active":
            return {"status": "complete", "reason": session["end_reason"], "session_id": session_id}
        question = session["plan"]["questions"][session["index"]]
        return {"status": "active", "session_id": session_id, "revision": session["revision"],
                "question_id": question["id"], "question_hi": question["question_hi"],
                "prompt_hi": session["pending"]["prompt_hi"] if session["pending"] else question["question_hi"]}

    def stop(self, session_id):
        session = self.store.session(session_id)
        if session["status"] == "active":
            self._finish(session, "candidate_stopped")
            self.store.save_session(session, session["revision"])
        return self.next_question(session_id)

    def answer(self, session_id, answer, event_id, expected_revision=None,
               transcription_confidence=None):
        answer = clean_text(answer)
        event_id = clean_text(event_id, 100)
        session = self.store.session(session_id)
        if event_id in session["receipts"]:
            receipt = session["receipts"][event_id]
            if receipt["answer"] != answer or receipt["confidence"] != transcription_confidence:
                raise AgentError("This event ID already identifies a different response.")
            return receipt["response"]
        if expected_revision is not None and session["revision"] != expected_revision:
            raise AgentError("Stale session revision. Reload before answering.")
        if session["status"] != "active":
            raise AgentError("This interview has ended.")
        if self.clock() - session["started_at"] >= 1200:
            self._finish(session, "time_budget")
            self.store.save_session(session, session["revision"])
            return {"status": "complete", "reason": "time_budget"}
        if transcription_confidence is not None and (type(transcription_confidence) not in (int, float)
                                                     or not 0 <= transcription_confidence <= 1):
            raise AgentError("Transcript confidence must be between 0 and 1.")
        question = session["plan"]["questions"][session["index"]]
        facts = [fact_from(session["plan"]["facts"][key]) for key in question["reference_ids"]]
        archived = [fact_from(session["plan"]["facts"][key]) for key in session["plan"]["archived_ids"]]
        pending = session["pending"]
        confirmation = False
        if transcription_confidence is not None and transcription_confidence < 0.85:
            assessment = {"status": "clarification_required", "findings": [],
                          "next_prompt_hi": "आवाज़ स्पष्ट नहीं है। कृपया उत्तर दोहराएँ या टाइप करें।",
                          "reason_en": "Transcript needs candidate correction before any assessment."}
        elif pending and pending["type"] == "confirmation_required" and normalize(answer).strip("।.!?") in ("हाँ", "हां", "yes"):
            assessment = pending["assessment"]
            confirmation = True
        else:
            try:
                assessment = self.verifier.check_answer(
                    answer, facts if session["retrieval"] else [], archived,
                    behavioral=question["kind"] == "behavioral",
                )
            except AgentError:
                assessment = {"status": "unverified", "findings": [], "next_prompt_hi": None,
                              "reason_en": "Answer checker failed; human review required."}
            if pending and pending["type"] == "confirmation_required" and normalize(answer) == normalize(pending["answer"]):
                confirmation = assessment["status"] == "confirmation_required"
        session["turns"].append({
            "event_id": event_id, "question_id": question["id"], "answer_hi": answer,
            "transcription_confidence": transcription_confidence, "at": self.clock(),
        })
        if confirmation:
            assessment = dict(assessment, status="confirmed_discrepancy", next_prompt_hi=None)
        unresolved = assessment["status"] in ("clarification_required", "followup_required", "confirmation_required")
        if unresolved and session["attempts"] < 2:
            session["attempts"] += 1
            session["pending"] = {"type": assessment["status"], "prompt_hi": assessment["next_prompt_hi"],
                                  "answer": answer, "assessment": assessment}
            response = {"status": assessment["status"], "prompt_hi": assessment["next_prompt_hi"],
                        "attempts": session["attempts"]}
        else:
            if unresolved:
                assessment = {"status": "unverified", "findings": [],
                              "reason_en": "Clarification budget exhausted; human review required."}
            if self.clock() - session["started_at"] >= 1200:
                assessment = {"status": "unverified", "findings": [],
                              "reason_en": "Interview time budget elapsed during assessment."}
            session["results"].append({
                "question": question, "assessment": assessment,
                "candidate_quote_hi": pending["answer"] if confirmation else answer,
                "confirmation_quote_hi": answer if confirmation else None,
            })
            session["index"] += 1
            session["attempts"] = 0
            session["pending"] = None
            if self.clock() - session["started_at"] >= 1200:
                self._finish(session, "time_budget")
            elif session["index"] == len(session["plan"]["questions"]):
                self._finish(session, "topics_covered")
            response = {"status": assessment["status"], "next": session["status"]}
        session["receipts"][event_id] = {"answer": answer, "confidence": transcription_confidence, "response": response}
        self.store.save_session(session, session["revision"])
        return response
