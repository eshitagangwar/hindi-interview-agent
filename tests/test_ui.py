"""Smoke test of the Streamlit UI, headless (no browser, no network port)."""

from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def click(at, label):
    next(b for b in at.button if b.label == label).click()
    at.run()


def test_pipeline_then_interview_in_the_ui(tmp_path):
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["store"] = str(tmp_path)
    at.session_state["provider"] = "offline"
    at.session_state["real_only"] = False  # this test walks the built-in (fictional) development jobs
    at.run()
    assert not at.exception
    assert any("No question sets yet" in i.value for i in at.info)

    click(at, "Run ingest")
    assert any("Ingest" in s.value for s in at.success)
    click(at, "Run research")
    assert any("Research" in s.value and "current facts" in s.value for s in at.success)
    click(at, "Run prepare")
    assert any("Prepare" in s.value for s in at.success)
    assert not at.exception
    at.run()  # the Interview tab renders before the Pipeline tab: it sees the new question set on the next run

    click(at, "Start interview")
    assert at.session_state["live"].current is not None
    at.chat_input[0].set_value("सीमा ₹2.5 लाख है").run()
    assert not at.exception
    live = at.session_state["live"]
    assert live.current.qid == "Q-income_limit-scenario"  # the Planner deepened after a strong answer
    click(at, "End interview now")
    assert live.finished and "Interview report" in live.report
    assert any("Interview finished" in s.value for s in at.success)


def test_eval_tab_renders_the_ablation_chart(tmp_path):
    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state["store"] = str(tmp_path)
    at.session_state["provider"] = "offline"
    at.session_state["real_only"] = False
    at.run()
    click(at, "Run evaluation")
    assert not at.exception
    assert {m.label for m in at.metric} >= {"Messages, full system", "Messages, one-way"}


def test_new_job_discovery_panel(tmp_path):
    """Ingest the real MGNREGA job with the discovery box ticked (offline: says why there is no search),
    then a saved search shows its links as checkboxes to approve."""
    from hia import discovery
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["store"] = str(tmp_path)
    at.session_state["provider"] = "offline"
    at.run()
    at.radio(key="ingest_source").set_value("Real MGNREGA job + guidelines (data/repository/real)")
    at.checkbox(key="discover_new").check()
    click(at, "Run ingest")
    assert not at.exception
    new = at.session_state["discovered"]
    assert new and any("no web search" in w.value and "LLM_PROVIDER=claude" in w.value for w in at.warning)

    saved = discovery.Discovery(posting_id=new[0], gaps=[{"duty": "d", "topic": None, "why": "w"}],
                                candidates=[discovery.Candidate(url="https://nrega.nic.in/c.pdf", title="C",
                                                                query="q")])
    discovery.save(tmp_path, saved)
    at.run()
    box = at.checkbox(key=f"disc_{new[0]}_0")
    assert "https://nrega.nic.in/c.pdf" in box.label
    go = next(b for b in at.button if b.label == "Fetch approved links and ingest them")
    assert go.disabled  # nothing approved yet


def test_real_only_hides_fictional_schemes(tmp_path):
    """Default demo mode: the new-job demo end to end, and nothing from the fictional schemes anywhere."""
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["store"] = str(tmp_path)
    at.session_state["provider"] = "offline"
    at.run()
    assert at.session_state["real_only"] is True
    options = at.radio(key="ingest_source").options
    assert not any("fictional" in o.lower() for o in options) and "new_jd_demo" in options[0]
    click(at, "Run ingest")
    click(at, "Run research")
    click(at, "Run prepare")
    at.run()
    assert not at.exception
    assert any("Prepare" in s.value and "2 questions" in s.value for s in at.success)
    jobs = at.selectbox(key="prep_pid").options   # shown as titles
    assert len(jobs) == 1 and "Bhopalpatnam" in jobs[0]
    page = " ".join(str(e.value) for e in (*at.markdown, *at.caption, *at.info, *at.success, *at.subheader))
    assert "Kalpanik" not in page and "fictional" not in page.lower()
    for frame in at.dataframe:   # fact bank and question sets
        assert not frame.value.astype(str).apply(lambda c: c.str.contains("gramin_awas|vriddha_pension|Kalpanik")).any().any()


def test_switching_to_real_only_drops_a_hidden_job_choice(tmp_path):
    """A job chosen with the switch off must not linger (and crash Prepare) once it is hidden."""
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["store"] = str(tmp_path)
    at.session_state["provider"] = "offline"
    at.session_state["real_only"] = False
    at.run()
    at.selectbox(key="prep_pid").set_value("pension_field_officer").run()
    at.toggle(key="real_only").set_value(True).run()
    assert not at.exception
    assert not any("Pension" in o for o in at.selectbox(key="prep_pid").options)


def test_language_choice_in_the_web_app(tmp_path):
    """English only: the first question is shown without Devanagari, and the report records the choice."""
    import re
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["store"] = str(tmp_path)
    at.session_state["provider"] = "offline"
    at.run()
    for label in ("Run ingest", "Run research", "Run prepare"):
        click(at, label)
    at.run()
    at.radio(key="interview_language").set_value("en").run()
    click(at, "Start interview")
    live = at.session_state["live"]
    assert live.ctx.settings.interview_language == "en"
    shown = [m.value for m in at.markdown if "rural household" in str(m.value) or "employment" in str(m.value)]
    assert shown and not re.search(r"[ऀ-ॿ]", shown[-1])
    click(at, "End interview now")
    assert "Questions shown in: English only" in live.report
