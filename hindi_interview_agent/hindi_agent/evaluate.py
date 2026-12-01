"""Small synthetic evaluation; results do not estimate real-world accuracy."""

from datetime import date
import json
from pathlib import Path
import tempfile
import time

from .controller import Controller
from .retrieval import resolve_versions

CASES = [
    ("current_digits", "150000", "matched"),
    ("current_devanagari", "₹१,५०,०००", "matched"),
    ("current_hindi_words", "एक लाख पचास हज़ार", "matched"),
    ("current_english_words", "one lakh fifty thousand", "matched"),
    ("old_limit", "120000", "confirmation_required"),
    ("negated", "150000 नहीं", "clarification_required"),
    ("two_alternatives", "120000 या 150000", "clarification_required"),
    ("uncertain", "शायद 150000", "clarification_required"),
    ("no_knowledge", "मुझे नहीं पता", "clarification_required"),
]


def evaluate(data_root):
    durations = []
    results = []
    with tempfile.TemporaryDirectory() as directory:
        controller = Controller(directory)
        try:
            bundle = json.loads((Path(data_root) / "synthetic_corpus.json").read_text(encoding="utf-8"))
            controller.researcher.ingest_bundle(bundle, trusted_fixture=True)
            facts = controller.evidence.facts("sakhi", "example")
            current, archived, _ = resolve_versions(facts, "income_limit", date(2026, 8, 1))
            for name, answer, expected in CASES:
                started = time.perf_counter()
                actual = controller.verifier.check_answer(answer, [current], archived)["status"]
                durations.append(time.perf_counter() - started)
                results.append({"case": name, "expected": expected, "actual": actual, "passed": actual == expected})
            hits = controller.retriever.search("annual income limit", "sakhi", "example")
            recall = current.id in {hit["id"] for hit in hits}
        finally:
            controller.close()
    required = [r for r in results if r["expected"] != "matched"]
    return {
        "scope": "Nine synthetic income-rule cases; offline fixture checker.",
        "case_count": len(results),
        "status_agreement": sum(r["passed"] for r in results) / len(results),
        "uncertainty_handling": sum(r["passed"] for r in required) / len(required),
        "expected_reference_in_top_three": recall,
        "max_checker_latency_seconds": max(durations),
        "results": results,
        "acceptance_targets": {"assessment_accuracy": 0.95, "uncertainty_handling": 0.95,
                               "groundedness": 1.0, "language_consistency": 0.95},
        "target_status": "Proposed targets. The fixture set is insufficient to validate deployment readiness.",
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data")
    parser.add_argument("--output", default="runs/evaluation.json")
    args = parser.parse_args()
    result = evaluate(args.data)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
