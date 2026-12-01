"""JD agenda, bounded retrieval, and explicit beam search for scenario questions."""

import time
import uuid

from .models import AgentError, validate_question
from .retrieval import GLOSSARY, rank_topics, resolve_versions

ANGLES = ("application", "missing_information", "explanation")


class QuestionCurator:
    def __init__(self, evidence_store, retriever, verifier, backend=None, clock=time.monotonic):
        self.store = evidence_store
        self.retriever = retriever
        self.verifier = verifier
        self.backend = backend
        self.clock = clock

    def _draft(self, fact, variant, depth, parent, timeout):
        angle = parent.get("angle") or variant
        question = {
            "id": uuid.uuid4().hex, "topic": fact.topic, "kind": "factual",
            "reference_ids": [fact.id], "angle": angle, "depth": depth,
            "parent_id": parent["id"], "question_hi": fact.question_hi,
            "choices": parent.get("choices", []) + [variant],
            "parent_question_hi": parent.get("question_hi"),
            "reviewed_template": self.backend is None,
        }
        if depth == 3:
            contexts = {
                "application": "एक व्यक्ति योजना के लिए आवेदन करना चाहता है। ",
                "missing_information": "एक आवेदक को पात्रता की जानकारी चाहिए। ",
                "explanation": "आपको एक परिवार को योजना का नियम समझाना है। ",
            }
            question["question_hi"] = contexts[angle] + fact.question_hi
        if self.backend:
            result = self.backend.json(
                "curator",
                'Return {"question_hi": "..."} for this branch, in Hindi. At depth 1 select the given '
                "scenario angle. At depth 2 refine information the candidate has. At depth 3 produce "
                "a complete, answerable scenario question. Keep the reference rule unchanged and "
                "do not disclose the expected answer. Build on the parent question and choices. "
                "Only use supplied evidence.",
                {"draft": question, "fact": fact.record()}, timeout=timeout,
            )
            question["question_hi"] = result.get("question_hi")
            question["reviewed_template"] = False
        validate_question(question, [fact])
        return question

    def scenario_search(self, fact, seconds=20):
        started = self.clock()
        beam = [{"id": None, "angle": None}]
        trace = []
        finished = []
        for depth in range(1, 4):
            children = []
            for parent in beam:
                for angle in ANGLES:
                    if len(trace) >= 15 or self.clock() - started >= seconds:
                        break
                    remaining = seconds - (self.clock() - started)
                    try:
                        node = self._draft(fact, angle, depth, parent, min(5, remaining / 2))
                        remaining = seconds - (self.clock() - started)
                        if remaining <= 0:
                            break
                        evaluation = self.verifier.critique(node, [fact], partial=depth < 3,
                                                            timeout=min(5, remaining))
                    except AgentError as error:
                        node = {"id": uuid.uuid4().hex, "topic": fact.topic, "depth": depth,
                                "parent_id": parent["id"], "angle": angle}
                        evaluation = {"approved": False, "scores": [0, 0, 0, 0], "reason": str(error)}
                    node["evaluation"] = evaluation
                    trace.append(node)
                    valid = evaluation["approved"]
                    if depth == 3:
                        valid = valid and sum(evaluation["scores"]) >= 6 and min(evaluation["scores"]) > 0
                    if valid and self.clock() - started <= seconds:
                        children.append(node)
            children.sort(key=lambda q: (-sum(q["evaluation"]["scores"]), len(q["question_hi"]), q["id"]))
            # Keep distinct angles when valid, preserving two alternatives.
            beam = []
            seen = set()
            for child in children:
                if child["angle"] not in seen:
                    beam.append(child)
                    seen.add(child["angle"])
                if len(beam) == 2:
                    break
            if depth == 3:
                finished = children
            if not beam:
                break
        if finished:
            return finished[0], trace
        remaining = seconds - (self.clock() - started)
        if remaining <= 0:
            return None, trace
        direct = {"id": uuid.uuid4().hex, "topic": fact.topic, "kind": "factual",
                  "question_hi": fact.question_hi, "reference_ids": [fact.id],
                  "reviewed_template": self.backend is None}
        try:
            check = self.verifier.critique(direct, [fact], timeout=min(5, remaining))
        except AgentError:
            return None, trace
        if check["approved"] and sum(check["scores"]) >= 6 and min(check["scores"]) > 0:
            return direct, trace
        return None, trace

    def prepare(self, posting, similar_postings, as_of, count=10):
        if not 1 <= count <= 15:
            raise AgentError("Question count must be between 1 and 15.")
        scheme = posting["scheme"]
        jurisdiction = posting["jurisdiction"]
        agenda = rank_topics(posting, similar_postings)
        facts = self.store.facts(scheme, jurisdiction)
        selected = []
        archive = []
        gaps = []
        retrieval_log = []
        for topic in agenda:
            hits = []
            queries = [topic, " ".join(GLOSSARY.get(topic, (topic,))), topic + " नियम पात्रता"]
            for attempt, query in enumerate(queries, 1):
                hits = self.retriever.search(query, scheme, jurisdiction)
                # Avoid filling an unsupported topic with a high-ranked different topic.
                hits = [h for h in hits if any(f.id == h["id"] and f.topic == topic for f in facts)]
                retrieval_log.append({"topic": topic, "attempt": attempt, "query": query, "hits": hits})
                if hits:
                    break
            if not hits:
                gaps.append({"topic": topic, "reason": "No evidence after three search attempts."})
                continue
            rules = list(dict.fromkeys(hit["rule"] for hit in hits))
            for rule in rules:
                fact, old, reason = resolve_versions(facts, rule, as_of)
                if fact is None:
                    gaps.append({"topic": topic, "reason": reason})
                elif fact.id not in {f.id for f in selected}:
                    selected.append(fact)
                    archive.extend(old)
        questions = []
        trace = []
        pinned = {f.id: f.record() for f in selected + archive}
        for fact in selected:
            if len(questions) == count:
                break
            q = {"id": uuid.uuid4().hex, "topic": fact.topic, "kind": "factual",
                 "question_hi": fact.question_hi, "reference_ids": [fact.id],
                 "reviewed_template": self.backend is None}
            try:
                evaluation = self.verifier.critique(q, [fact])
            except AgentError:
                evaluation = {"approved": False, "scores": [0, 0, 0, 0]}
            if evaluation["approved"] and sum(evaluation["scores"]) >= 6 and min(evaluation["scores"]) > 0:
                questions.append(q)
            else:
                gaps.append({"topic": fact.topic, "reason": "Question verification failed."})
        # One alternative scenario per accepted rule. Never pad with unsupported questions.
        for fact in selected:
            if len(questions) == count:
                break
            q, nodes = self.scenario_search(fact)
            trace.extend(nodes)
            if q:
                questions.append(q)
        if len(questions) < count:
            gaps.append({"topic": "coverage", "reason": f"Only {len(questions)} verified questions available; requested {count}."})
        return {
            "id": uuid.uuid4().hex, "posting_id": str(posting.get("id", "manual")),
            "scheme": scheme, "jurisdiction": jurisdiction, "as_of": as_of.isoformat(),
            "encoder": self.retriever.encoder.name, "backend": self.backend.name if self.backend else "offline-fixtures",
            "agenda": agenda, "questions": questions, "facts": pinned,
            "archived_ids": list(dict.fromkeys(f.id for f in archive)),
            "uncovered": gaps, "retrieval_log": retrieval_log,
        }, trace
