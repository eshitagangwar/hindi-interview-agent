"""Export structured findings without upgrading uncertain results into judgments."""

import json
from pathlib import Path

from .models import AgentError


def report_data(session, backend=None):
    plan = session["plan"]
    records = []
    for result in session["results"]:
        question = result["question"]
        assessment = result["assessment"]
        ids = list(question["reference_ids"]) if session["retrieval"] else []
        for finding in assessment.get("findings", []):
            ids.extend(finding.get("superseded_ids", []))
        citations = []
        for fact_id in dict.fromkeys(ids):
            fact = plan["facts"].get(fact_id)
            if fact is None:
                raise AgentError("A report reference is missing from the pinned evidence.")
            citations.append({key: fact[key] for key in
                              ("id", "source_id", "page", "quote", "effective_date", "reference_en")})
        quote = result["candidate_quote_hi"]
        reviewed_translations = {
            "वार्षिक आय सीमा एक लाख बीस हज़ार रुपये है।":
                "The annual income limit is one lakh twenty thousand rupees.",
            "सहमति": "Consent.",
            "उदाहरण जिला": "Example District.",
        }
        translation = reviewed_translations.get(quote)
        if translation is None and quote.strip().isdigit():
            translation = quote.strip()
        if translation is None:
            translation = "Translation unavailable in offline mode; consult the original Hindi response."
        if backend and quote:
            try:
                translated = backend.json("interviewer", 'Return {"translation_en": "faithful English translation"}.',
                                          {"quote_hi": quote})
                translation = str(translated.get("translation_en", translation))[:6000]
            except AgentError:
                translation = "Translation requires human review."
        records.append({
            "question_id": question["id"], "question_hi": question["question_hi"],
            "candidate_quote_hi": quote, "candidate_translation_en": translation,
            "confirmation_quote_hi": result["confirmation_quote_hi"],
            "status": assessment["status"], "reason_en": assessment.get("reason_en", ""),
            "findings": assessment.get("findings", []), "citations": citations,
        })
    completed = {result["question"]["id"] for result in session["results"]}
    unassessed = [{"question_id": q["id"], "question_hi": q["question_hi"], "status": "unassessed"}
                  for q in plan["questions"] if q["id"] not in completed]
    return {
        "title": "Hindi field-officer interview evidence report",
        "session_id": session["id"], "status": session["status"],
        "end_reason": session["end_reason"], "policy_as_of": plan["as_of"],
        "retrieval": session["retrieval"], "backend": plan["backend"], "encoder": plan["encoder"],
        "purpose": "Practice feedback and human interpretation. Hiring decisions belong to the interviewer.",
        "results": records, "unassessed_questions": unassessed,
        "uncovered_topics": plan["uncovered"], "turns": session["turns"],
    }


def write_report(data, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / "report.json"
    markdown_path = directory / "report.md"
    json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    parts = ["# " + data["title"], "", data["purpose"], "",
             f"Policy reference date: {data['policy_as_of']}", f"Session status: {data['status']}", ""]
    for index, result in enumerate(data["results"], 1):
        parts.extend([
            f"## Question {index}", "", result["question_hi"], "",
            "Original Hindi response", "", result["candidate_quote_hi"], "",
            "English translation", "", result["candidate_translation_en"], "",
            f"Finding: {result['status']}", result["reason_en"], "",
        ])
        if result["confirmation_quote_hi"]:
            parts.extend(["Candidate confirmation", result["confirmation_quote_hi"], ""])
        for finding in result["findings"]:
            parts.append(f"- {finding['fact_id']}: {finding['status']}. {finding['reason_en']}")
        parts.append("")
        for citation in result["citations"]:
            parts.extend([f"Source {citation['source_id']}, page {citation['page']} ({citation['id']})",
                          citation["reference_en"], citation["quote"], ""])
    parts.extend(["## Uncovered topics", "", json.dumps(data["uncovered_topics"], ensure_ascii=False, indent=2),
                  "", "## Unassessed questions", "",
                  json.dumps(data["unassessed_questions"], ensure_ascii=False, indent=2)])
    markdown_path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return [str(json_path), str(markdown_path)]
