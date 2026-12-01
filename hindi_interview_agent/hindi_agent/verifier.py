"""The verifier/critic combines deterministic gates with optional semantic review."""

from .language import amounts, comparison, declared_unit, exact_alias, normalize, numeric_claim
from .models import AgentError, validate_question

OPERATORS = {
    "<=": ("या उससे कम", "से अधिक नहीं", "at most", "or less"),
    ">=": ("या उससे अधिक", "कम से कम", "at least", "or more"),
    "<": ("से कम", "less than"), ">": ("से अधिक", "more than"),
    "=": ("है", "is", "होंगे"),
}


class Verifier:
    def __init__(self, backend=None):
        self.backend = backend

    def verify_fact(self, fact, source, trusted_fixture=False, human_review=False):
        if source is None or not 1 <= fact.page <= len(source["pages"]):
            return "Source or page missing."
        if fact.quote not in source["pages"][fact.page - 1]:
            return "The quote is not verbatim text from the cited page."
        for key in ("scheme", "jurisdiction", "effective_date", "published_date"):
            if key in source and source[key] != getattr(fact, key):
                return f"Source metadata mismatch for {key}."
        if fact.value is not None and fact.value not in amounts(fact.quote):
            return "The stored number is absent from the original passage."
        if fact.operator and not any(term in normalize(fact.quote) for term in OPERATORS[fact.operator]):
            return "The comparison operator needs review."
        if fact.supersedes and fact.supersedes not in fact.quote:
            return "Supersession link needs an explicit cited predecessor ID."
        if human_review or (source.get("synthetic") and trusted_fixture):
            return ""
        if self.backend is None:
            return "Official-source facts require semantic verification with --backend crewai."
        try:
            decision = self.backend.json(
                "verifier",
                'Return {"approved": true|false, "reason": "English reason"}. '
                "Approve only if the source supports every extracted field, English reference and date. "
                "Check all exceptions and supersession. Ambiguity means rejection.",
                {"fact": fact.record(), "source_page": source["pages"][fact.page - 1]},
            )
            return "" if decision.get("approved") is True else "Semantic verifier requested human review."
        except AgentError:
            return "Semantic verifier unavailable; human review required."

    def critique(self, question, facts, partial=False, timeout=10):
        try:
            validate_question(question, facts)
        except AgentError as error:
            return {"approved": False, "scores": [0, 0, 0, 0], "reason": str(error)}
        if self.backend is None:
            # Only controller-built fixture templates use this path.
            approved = question.get("reviewed_template") is True
            return {"approved": approved, "scores": [2, 2, 2, 2] if approved else [0, 0, 0, 0],
                    "reason": "Reviewed fixture template." if approved else "Unreviewed question needs an LLM critic."}
        response = self.backend.json(
            "verifier",
            'Return {"approved": true|false, "scores": [job_relevance, coverage, Hindi_clarity, answerability], '
            '"reason": "English reason"}. Each score is an integer 0-2. Reject unsupported claims, '
            "inapplicable references, leading answers and missing scenario facts. "
            "For partial nodes, judge only choices already made. Use only supplied facts.",
            {"question": question, "facts": [f.record() for f in facts], "partial": partial}, timeout=timeout,
        )
        scores = response.get("scores")
        if not isinstance(scores, list) or len(scores) != 4 or any(type(x) is not int or not 0 <= x <= 2 for x in scores):
            raise AgentError("Critic returned an invalid rubric.")
        return {"approved": response.get("approved") is True, "scores": scores,
                "reason": str(response.get("reason", ""))[:600]}

    def check_answer(self, answer, facts, archived, behavioral=False):
        if behavioral:
            return {"status": "recorded", "findings": [], "next_prompt_hi": None,
                    "reason_en": "Behavioral response recorded for human interpretation."}
        if not facts:
            return {"status": "unverified", "findings": [], "next_prompt_hi": None,
                    "reason_en": "No verified reference was available."}
        findings = []
        unsupported = []
        if self.backend:
            result = self._semantic_answer(answer, facts)
            if len(facts) == 1 and facts[0].value is not None:
                parsed = numeric_claim(answer)
                item = result["findings"][0]
                stated_operator, _ = comparison(answer)
                agrees = (parsed == facts[0].value and stated_operator in (None, facts[0].operator)
                          and declared_unit(answer) in (None, facts[0].unit))
                expected = "matched" if agrees else "incorrect"
                if parsed is not None and item["status"] != expected:
                    return {"status": "unverified", "findings": [], "next_prompt_hi": None,
                            "reason_en": "Numeric validation and semantic review disagree; human review required."}
                if item["status"] == "incorrect" and parsed is not None:
                    item["superseded_ids"] = [f.id for f in archived
                                              if f.rule == facts[0].rule and f.value == parsed]
            return result
        for fact in facts:
            if fact.value is not None:
                value = numeric_claim(answer)
                if value is None:
                    unsupported.append(fact.id)
                    continue
                stated_operator, _ = comparison(answer)
                agrees = (value == fact.value and stated_operator in (None, fact.operator)
                          and declared_unit(answer) in (None, fact.unit))
                status = "matched" if agrees else "incorrect"
                old = [f for f in archived if f.rule == fact.rule and f.value == value]
                description = (f"Stated {stated_operator or 'limit'} {value} {declared_unit(answer) or fact.unit}; "
                               f"reference is {fact.operator} {fact.value} {fact.unit}.")
                if old:
                    description += " The stated value matches a superseded rule."
                findings.append({"fact_id": fact.id, "candidate_quote_hi": answer, "status": status,
                                 "reason_en": description, "superseded_ids": [f.id for f in old]})
            elif exact_alias(answer, fact.aliases + [fact.quote]):
                findings.append({"fact_id": fact.id, "candidate_quote_hi": answer, "status": "matched",
                                 "reason_en": "The response matches a reviewed equivalent answer.",
                                 "superseded_ids": []})
            else:
                unsupported.append(fact.id)
        if unsupported:
            return {"status": "clarification_required", "findings": findings,
                    "unverified_ids": unsupported,
                    "next_prompt_hi": "कृपया अपना उत्तर स्पष्ट कीजिए। आय सीमा पूछी गई हो तो एक राशि बताइए।",
                    "reason_en": "The deterministic checker cannot reliably interpret this wording."}
        wrong = any(f["status"] == "incorrect" for f in findings)
        return {"status": "confirmation_required" if wrong else "matched", "findings": findings,
                "next_prompt_hi": "क्या आप अपने बताए तथ्य की पुष्टि करते हैं? उत्तर दोबारा लिखें।" if wrong else None,
                "reason_en": "A conflicting fact needs candidate confirmation." if wrong else "Reference facts matched."}

    def _semantic_answer(self, answer, facts):
        response = self.backend.json(
            "verifier",
            'Return {"findings": [{"fact_id": "...", "candidate_quote_hi": "exact answer excerpt", '
            '"status": "matched|missing|incorrect|unverified", "reason_en": "..."}], '
            '"clarification_hi": "... or null"}. Include exactly one finding for each supplied fact. '
            "Judge factual content only. Preserve negation and units. A missing fact may have an empty quote. "
            "Unclear or ambiguous text is unverified. Do not grade accent, personality or emotion.",
            {"answer_hi": answer, "reference_facts": [f.record() for f in facts]},
        )
        findings = response.get("findings")
        expected = {f.id for f in facts}
        if (not isinstance(findings, list) or not all(isinstance(f, dict) for f in findings)
                or not all(isinstance(f.get("fact_id"), str) for f in findings)
                or {f.get("fact_id") for f in findings} != expected or len(findings) != len(expected)):
            raise AgentError("Answer checker omitted or invented a reference fact.")
        for item in findings:
            quote = item.get("candidate_quote_hi")
            status = item.get("status")
            if status not in ("matched", "missing", "incorrect", "unverified") or not isinstance(quote, str):
                raise AgentError("Invalid answer finding.")
            if not isinstance(item.get("reason_en"), str) or not item["reason_en"].strip():
                raise AgentError("Answer finding needs a review reason.")
            if quote not in answer or (status in ("matched", "incorrect") and not quote.strip()):
                raise AgentError("Answer checker invented a candidate quote.")
            item["superseded_ids"] = []
        statuses = {f["status"] for f in findings}
        status = "matched"
        if "incorrect" in statuses:
            status = "confirmation_required"
        elif "unverified" in statuses:
            status = "clarification_required"
        elif "missing" in statuses:
            status = "followup_required"
        prompt = response.get("clarification_hi")
        # Keep follow-ups neutral and avoid leaking the reference answer.
        if status == "confirmation_required":
            prompt = "क्या आप अपने बताए तथ्य की पुष्टि करते हैं? उत्तर दोबारा लिखें।"
        elif status in ("clarification_required", "followup_required"):
            prompt = "कृपया इसी प्रश्न का उत्तर स्पष्ट करके और पूरा बताइए।"
        return {"status": status, "findings": findings,
                "next_prompt_hi": prompt if status != "matched" else None,
                "reason_en": "Evidence comparison completed; unresolved claims require clarification."}
