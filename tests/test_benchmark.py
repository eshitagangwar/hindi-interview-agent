"""The real-policy benchmark runs offline and shows what the superseded history adds."""

from hia.benchmark import render, run_benchmark


def test_real_benchmark_runs_and_supersession_matters():
    r = run_benchmark()
    rows = r["rows"]
    assert len(rows) >= 50 and r["skipped"]            # some items honestly need the LLM Reader
    outdated = [x for x in rows if x["label"] == "outdated"]
    assert outdated and all(x["full"] == "outdated" for x in outdated)
    assert not any(x["no_history"] == "outdated" for x in outdated)  # without history they look wrong
    full = sum(x["full"] == x["want"] for x in rows)
    plain = sum(x["no_history"] == x["want"] for x in rows)
    assert full > plain
    md = render(r)
    assert "real, public Indian government documents" in md and "not legal advice" in md
