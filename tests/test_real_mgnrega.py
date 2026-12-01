"""End to end on REAL data: the MGNREGA Operational Guidelines 2013 and a real Gram Rozgar Sevak notice."""

from pathlib import Path

from hia.agents import RunContext
from hia.agents.candidate import ScriptedCandidate
from hia.bus import MessageBus
from hia.config import DATA_DIR, Settings
from hia.graphs import run_interview, run_prepare, run_research
from hia.graphs.ingest import corpus_dirs, run_ingest
from hia.llm import OfflineLLM
from hia.tools.corpus import load_passages, load_postings
from hia.tools.sources import LocalRepository


def test_real_mgnrega_job_from_ingest_to_interview(tmp_path: Path):
    ctx = RunContext.create(Settings(), OfflineLLM(), MessageBus(), store_dir=tmp_path)
    state = run_ingest(ctx, LocalRepository(DATA_DIR / "repository" / "real").documents(), set())
    assert {c["kind"] for c in state["catalogued"]} == {"circular", "posting"} and not state["rejected"]

    research = run_research(ctx, load_passages([DATA_DIR / "circulars", corpus_dirs(tmp_path)[0]]))
    assert not [r for r in research["rejected"] if r["pid"].startswith("MGNREGA")]
    facts = {f.topic: f.value for f in ctx.bank.all() if f.scheme == "mgnrega" and f.status == "current"}
    assert facts == {"guaranteed_days": 100, "work_provision_days": 15, "job_card_issue_days": 15,
                     "minimum_work_days": 14}

    postings = load_postings([DATA_DIR / "postings", corpus_dirs(tmp_path)[1]])
    job = next(p for p in postings if p["posting_id"] == "gram_rozgar_sevak_ranchi")
    prep = run_prepare(ctx, job, postings)
    assert {q.topic for q in prep["questions"] if q.kind == "factual"} == set(facts)
    assert [u["duty"] for u in prep["uncovered"]] == ["Handle unemployment allowance claims when work is not provided"]

    cand = ScriptedCandidate(DATA_DIR / "candidates" / "candidate_grs_ranchi.json")
    verdicts = {f.topic: f.verdict for f in run_interview(ctx, prep["questions"], cand)["findings"]}
    assert verdicts == {"guaranteed_days": "matched", "work_provision_days": "matched",
                        "job_card_issue_days": "matched", "minimum_work_days": "wrong", "B1": "recorded"}


def test_real_job_report_says_real_sources_not_fictional(tmp_path: Path):
    from hia.report import render_report
    ctx = RunContext.create(Settings(), OfflineLLM(), MessageBus(), store_dir=tmp_path)
    run_ingest(ctx, LocalRepository(DATA_DIR / "repository" / "real").documents(), set())
    run_research(ctx, load_passages([corpus_dirs(tmp_path)[0]]))
    postings = load_postings([corpus_dirs(tmp_path)[1]])
    job = postings[0]
    prep = run_prepare(ctx, job, postings)
    cand = ScriptedCandidate(DATA_DIR / "candidates" / "candidate_grs_ranchi.json")
    state = run_interview(ctx, prep["questions"], cand)
    md = render_report(ctx, job, "c", prep["questions"], state["findings"], [])
    assert "Real public sources" in md and "Fictional demo data" not in md
    assert "> **" not in md  # an English-only quote is not repeated as an empty italic line
