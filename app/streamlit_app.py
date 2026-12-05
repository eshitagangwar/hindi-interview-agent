"""Streamlit UI for the Hindi interview multi-agent system.

    streamlit run app/streamlit_app.py      # from the project folder; opens http://127.0.0.1:8501

Five tabs:
  * Interview      — chat with the agents; the agent trace updates live beside the chat
  * General awareness — optional Hindi practice round (MILU / sample questions); never enters the fact bank
  * Pipeline       — run ingest → research → prepare, upload repository documents
  * Memory         — the fact bank, review queue and question sets
  * Eval & diagrams — full system vs one-way ablation, and the workflow diagrams

The app listens on 127.0.0.1 only (.streamlit/config.toml). Main demo data is fictional; see data/DISCLAIMER.md.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hia.agents import RunContext  # noqa: E402
from hia.bus import MessageBus  # noqa: E402
from hia.config import DATA_DIR, STORE_DIR, get_settings  # noqa: E402
from hia.graphs import load_question_set, run_prepare, run_research  # noqa: E402
from hia.graphs.ingest import corpus_dirs, run_ingest  # noqa: E402
from hia.live import LiveInterview  # noqa: E402
from hia.llm import PROVIDERS, get_llm  # noqa: E402
from hia.tools.corpus import load_json, load_passages, load_postings  # noqa: E402
from hia.tools.sources import LocalRepository  # noqa: E402
from hia import discovery  # noqa: E402
from hia import display  # noqa: E402

st.set_page_config(page_title="Hindi Interview Agents", page_icon="🗣️", layout="wide")

# Two-series palette (validated with the dataviz validator: light and dark pass).
SERIES = {"light": ("#2a78d6", "#eb6834"), "dark": ("#3987e5", "#d95926")}
AGENT_ICON = {"librarian": "📚", "researcher": "🔎", "verifier": "🔬", "critic": "🧐", "curator": "🗂️",
              "planner": "🧭", "interviewer": "🎤", "reader": "👂", "candidate": "🙋", "controller": "⚙️",
              "factbank": "🗄️", "question_set": "📋", "report": "📝", "llm": "🤖", "prober": "🌳"}
KIND_STYLE = {"reject": "🔴", "drop": "🔴", "denied": "🔴", "approve": "🟢", "publish": "🟢", "commit": "🟢",
              "skip": "⚪", "next": "🧭", "grade": "⚖️", "claim": "👂", "escalate": "🟠",
              "probe_option": "🌿", "probe_prune": "✂️", "probe_backtrack": "↩️", "probe_choice": "🌳"}


# ---- shared helpers --------------------------------------------------------------------
def theme() -> str:
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:
        return "light"


def make_ctx() -> RunContext:
    settings = get_settings(st.session_state.provider)
    llm = get_llm(settings.llm_provider)
    return RunContext.create(settings, llm, MessageBus(), store_dir=Path(st.session_state.store))


SCHEMES = load_json(DATA_DIR / "glossary.json")["schemes"]
REAL_SCHEMES = {k for k, v in SCHEMES.items() if v.get("provenance") == "real"}


def real_only() -> bool:
    """Demo switch (sidebar, on by default): show only schemes backed by real public documents."""
    return st.session_state.get("real_only", True)


def shown(scheme: str | None) -> bool:
    return not real_only() or scheme in REAL_SCHEMES


def keep_valid(key: str, options: list[str]) -> None:
    """A selectbox remembers its last choice; drop it when that job is no longer listed (just ingested,
    or hidden by the Real schemes only switch), so the box falls back to the first job shown."""
    if st.session_state.get(key) not in options:
        st.session_state.pop(key, None)


def all_postings(store: Path) -> list[dict]:
    return [p for p in load_postings([DATA_DIR / "postings", corpus_dirs(store)[1]]) if shown(p.get("scheme"))]


def _per_line(text: str, mark: str) -> str:
    """Markdown emphasis per line, lines joined with hard breaks: one ** pair cannot span a blank line,
    and a single newline would otherwise run the options (क) (ख) (ग) (घ) together on one line."""
    return "\n\n".join("  \n".join(f"{mark}{ln.strip()}{mark}" for ln in p.splitlines() if ln.strip())
                       for p in text.split("\n\n") if p.strip())


def question_md(text_hi: str, text_en: str, language: str) -> str:
    """The question as the candidate chose to see it: Hindi bold, English italic (or English alone)."""
    out = []
    for kind, text in display.parts(text_hi, text_en, language):
        out.append(bold(text) if kind == "hi" or (kind == "en" and language == "en") else
                   italic(text))
    return "  \n".join(out)


def bold(text: str) -> str:
    return _per_line(text, "**")


def italic(text: str) -> str:
    return _per_line(text, "*")


def party(name: str) -> str:
    base = name.split("[")[0]
    return f"{AGENT_ICON.get(base, '•')} {base}"


def messages_frame(messages, start: int = 0) -> pd.DataFrame:
    rows = [{"#": m.step, "who": f"{party(m.sender)} → {party(m.receiver)}",
             "kind": f"{KIND_STYLE.get(m.kind, '')} {m.kind}".strip(), "message": m.summary,
             "re": m.reply_to or ""} for m in messages[start:]]
    return pd.DataFrame(rows)


def show_trace(messages, start: int = 0, height: int = 420) -> None:
    if len(messages) <= start:
        st.caption("No agent messages yet.")
        return
    st.dataframe(messages_frame(messages, start), hide_index=True, height=height, width="stretch",
                 column_config={"#": st.column_config.NumberColumn(width=40),
                                "who": st.column_config.TextColumn(width=200),
                                "kind": st.column_config.TextColumn(width=110),
                                "message": st.column_config.TextColumn(width="large"),
                                "re": st.column_config.TextColumn(width=50)})


def show_feed(messages, height: int = 600) -> None:
    """Compact live feed for a narrow column: one entry per hand-off, newest first."""
    box = st.container(height=height)
    if not messages:
        box.caption("No agent messages yet.")
    for m in reversed(messages):
        re_ = f" · ↳ re {m.reply_to}" if m.reply_to else ""
        box.markdown(f"`{m.msg_id or m.step}` {party(m.sender)} → {party(m.receiver)} · "
                     f"**{(KIND_STYLE.get(m.kind, '') + ' ' + m.kind).strip()}**{re_}")
        box.caption(m.summary)


def summary_block(ctx: RunContext) -> None:
    s = ctx.settings
    caps = {k: getattr(s, k) for k in ("max_research_attempts", "max_retrieval_queries", "max_draft_revisions",
                                       "max_followups", "max_repeats", "max_clarifications")}
    with st.expander("Coordination summary (who talked to whom, loops vs caps)"):
        st.code(ctx.bus.summary(caps), language=None)


# ---- sidebar ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🗣️ Hindi Interview Agents")
    st.session_state.setdefault("real_only", True)
    st.toggle("Real schemes only", key="real_only",
              help="On (default): only schemes backed by real public documents (MGNREGA, VB-G RAM G). "
                   "Off: also the built-in development data used by the tests and the evaluation.")
    if real_only():
        st.caption("Multi-agent capstone demo · real public documents: MGNREGA guidelines and the VB-G RAM G "
                   "Act, 2025 (see `data/DISCLAIMER.md`)")
    else:
        st.caption("Multi-agent capstone demo · main demo data is **fictional**; the MGNREGA job and the "
                   "benchmark use **real** public documents (see `data/DISCLAIMER.md`)")
    st.session_state.setdefault("store", str(STORE_DIR))
    st.session_state.setdefault("provider", get_settings().llm_provider)
    st.text_input("Store folder (long-term memory)", key="store")
    st.selectbox("LLM provider", list(PROVIDERS), key="provider",
                 help="Keys go in .env (see .env.example). 'offline' runs on deterministic rules.")
    st.session_state.setdefault("show_grading", False)
    st.toggle("Show grading after each answer", key="show_grading",
              help="Off (default): like a real panel, the candidate only sees the next question; verdicts "
                   "appear in the final report. On: a ⚖️ note after each answer shows the Verifier's verdict "
                   "and the Planner's choice (useful for demos). Correct answers are never shown mid-interview.")
    st.markdown("**Agents:** 📚 Librarian · 🔎 Researcher · 🔬 Verifier · 🧐 Critic · 🗂️ Curator · "
                "🧭 Planner · 🎤 Interviewer · 👂 Reader (LLM)")

tab_interview, tab_aware, tab_pipeline, tab_memory, tab_eval = st.tabs(
    ["🎤 Interview", "🧠 General awareness", "🛠️ Pipeline", "🗄️ Memory", "📊 Eval & diagrams"])
store = Path(st.session_state.store)


# ---- Interview -------------------------------------------------------------------------
with tab_interview:
    live: LiveInterview | None = st.session_state.get("live")
    ready = [p for p in all_postings(store) if (store / f"questions_{p['posting_id']}.json").exists()]
    if not ready:
        st.info("No question sets yet. In **Pipeline**, run *Research* and *Prepare* first.")
    elif live is None:
        st.subheader("Start an interview")
        keep_valid("job_pid", [p["posting_id"] for p in ready])
        pid = st.selectbox("Job", [p["posting_id"] for p in ready], key="job_pid",
                           format_func=lambda i: next(p["title_en"] for p in ready if p["posting_id"] == i))
        st.caption("You are the candidate. Answer in Hindi — Devanagari or typed in English letters "
                   "(`dhai lakh rupaye`, `pandrah din`, `pata nahi`) — or with figures such as `2.5 lakh`. "
                   "Press Enter on an empty box to see the 'please repeat' path.")
        qs = load_json(store / f"questions_{pid}.json")["questions"]
        if not any(q.get("role") for q in qs):
            st.warning("This question set was prepared by an older version (no scenario probes for the "
                       "Planner). Re-run **Prepare** in the Pipeline tab to get adaptive interviewing.")
        defaults = get_settings()
        st.markdown("**Session**: Part 1 job policy questions, then Part 2 general awareness "
                    "(scored separately, in its own report section).")
        c1, c2, c3 = st.columns(3)
        p1_min = c1.number_input("Part 1 minutes", 5, 60, defaults.interview_time_budget_s // 60, step=5)
        p2_n = c2.number_input("Part 2 questions", 0, 10, defaults.awareness_questions,
                               help="General-awareness questions after the job questions (0 = none).")
        p2_min = c3.number_input("Part 2 minutes", 2, 30, defaults.awareness_time_budget_s // 60, step=1,
                                 disabled=p2_n == 0)
        st.caption(f"Up to **{p1_min + (p2_min if p2_n else 0)} minutes** in total.")
        language = st.radio(f"{display.ASK[0]}  \n{display.ASK[1]}", list(display.LANGUAGES),
                            index=list(display.LANGUAGES).index(display.DEFAULT), horizontal=True,
                            format_func=display.LANGUAGES.get, key="interview_language",
                            help="Only changes what is shown. Answer in any form; grading is the same, and the "
                                 "report records the choice.")
        probe = st.radio("Behavioural follow-up", ["fixed", "tree"], horizontal=True, key="probe_strategy",
                         format_func={"fixed": "Fixed open question (default)", "tree": "Tree-of-Thoughts search"}.get,
                         help="When a behavioural answer leaves checklist points unmentioned, one follow-up is asked. "
                              "The fixed question recovered as many points or more in every evaluation run "
                              "(samples/probe_eval*.md); the search is kept to demonstrate and compare.")
        if st.button("Start interview", type="primary"):
            ctx = make_ctx()
            ctx.settings.interview_language = language
            ctx.settings.probe_strategy = probe
            ctx.settings.interview_time_budget_s = int(p1_min * 60)
            ctx.settings.awareness_questions = int(p2_n)
            ctx.settings.awareness_time_budget_s = int(p2_min * 60)
            posting = next(p for p in ready if p["posting_id"] == pid)
            questions, not_asked = load_question_set(ctx, pid)
            live = LiveInterview(ctx, posting, questions, not_asked)
            live.start()
            live.wait_for_turn()
            st.session_state.live, st.session_state.chat = live, []
            st.rerun()
    else:
        chat: list[dict] = st.session_state.chat
        left, right = st.columns([3, 2], gap="large")
        with left:
            st.subheader(live.posting["title_en"])
            show_grading = st.session_state.get("show_grading", False)
            for entry in chat:
                if entry.get("grading") and not show_grading:
                    continue
                with st.chat_message(entry["role"], avatar=entry.get("avatar")):
                    st.markdown(entry["text"])
            turn = live.current
            if turn is not None:
                lang = live.ctx.settings.interview_language
                with st.chat_message("assistant", avatar="🎤"):
                    st.markdown(question_md(turn.text_hi, turn.text_en, lang))
                    if show_grading:  # the mode ("followup", "confirm") would hint at the verdict
                        st.caption(f"{turn.qid} · {turn.mode}")
                answer = st.chat_input("उत्तर / your answer")
                if answer is not None:
                    chat.append({"role": "assistant", "avatar": "🎤",
                                 "text": question_md(turn.text_hi, turn.text_en, lang)})
                    chat.append({"role": "user", "avatar": "🙋", "text": answer or "*(no answer)*"})
                    before = len(live.ctx.bus.messages)
                    live.answer(answer)
                    grades = [m for m in live.ctx.bus.messages[before:] if m.kind in ("grade", "next", "skip", "probe_choice")]
                    if grades:
                        chat.append({"role": "assistant", "avatar": "⚖️", "grading": True,
                                     "text": "\n".join(f"- {party(m.sender)}: {m.summary}" for m in grades)})
                    st.rerun()
                if st.button("End interview now"):
                    live.end()
                    st.rerun()
            elif live.error:
                st.error(live.error)
            else:
                st.success("Interview finished. The English report is below.")
                st.markdown(live.report)
                st.download_button("Download report (.md)", live.report,
                                   file_name=f"report_{live.posting['posting_id']}_live.md")
            if st.button("New interview"):
                live.end()
                st.session_state.pop("live", None)
                st.rerun()
        with right:
            st.subheader("Agents talking")
            st.caption("Every hand-off between agents, newest first. 🧭 = Planner's choice, ⚖️ = Verifier's grade, "
                       "🌳 = Prober's follow-up search (🌿 option, ✂️ rejected wording, ↩️ going back).")
            if show_grading or live.finished:
                show_feed(live.ctx.bus.messages)
            else:  # the feed carries the Verifier's grades, so it waits for the end like the report
                st.info("Hidden while the interview runs, so the candidate cannot see how answers were "
                        "graded. Turn on **Show grading after each answer** in the sidebar to watch live; "
                        "it appears here anyway when the interview ends.")
            if live.finished:
                summary_block(live.ctx)


# ---- General awareness -----------------------------------------------------------------
with tab_aware:
    from hia import awareness as aw

    rnd: aw.AwarenessRound | None = st.session_state.get("aw_round")
    if rnd is None:
        st.subheader("General awareness practice · सामान्य जानकारी अभ्यास")
        st.caption("Optional practice round. Questions come from an exam benchmark, not verified circulars: "
                   "they never enter the fact bank and never change a job interview report.")
        bank_path = aw.default_bank_path(store)
        bank = aw.load_bank(bank_path)
        if bank_path == aw.SAMPLE_PATH:
            st.info(f"Using the {len(bank)} hand-written sample questions. For ~thousands of real Hindi exam "
                    f"questions, download [MILU]({aw.MILU_PAGE}): accept its terms on Hugging Face, put "
                    "`HF_TOKEN=...` in `.env`, then click below.")
        else:
            st.success(f"MILU (AI4Bharat, CC-BY-4.0): {len(bank)} Hindi questions in `{bank_path}`")
        if st.button("Download MILU questions" if bank_path == aw.SAMPLE_PATH else "Re-download MILU"):
            import os
            get_settings()  # loads .env
            with st.spinner("Downloading MILU (Hindi) from Hugging Face…"):
                try:
                    path, counts = aw.fetch_milu(os.getenv("HF_TOKEN", "").strip(), store)
                    st.success(f"Saved {sum(counts.values())} questions: "
                               + ", ".join(f"{s} {n}" for s, n in sorted(counts.items())))
                    st.rerun()
                except aw.FetchError as exc:
                    st.error(str(exc))
        all_subjects = aw.subjects(bank)
        chosen = st.multiselect("Subjects", all_subjects, default=all_subjects)
        c1, c2 = st.columns(2)
        n = c1.slider("Questions", 1, min(20, max(1, len(bank))), min(5, len(bank)))
        show_opts = c2.toggle("Show options (multiple choice)", value=False,
                              help="Off = answer in your own words, as in a spoken interview.")
        if st.button("Start practice", type="primary", disabled=not chosen):
            questions = aw.select(bank, n, chosen)
            llm = get_llm(get_settings(st.session_state.provider).llm_provider)
            st.session_state.aw_round = aw.AwarenessRound(questions, llm=llm, show_options=show_opts)
            st.rerun()
    else:
        done = len(rnd.results)
        st.progress(done / len(rnd.questions), text=f"{done} / {len(rnd.questions)} · score {rnd.score:g}")
        def clarification_turns(turns: list[dict]) -> None:
            for c in turns:
                with st.chat_message("user", avatar="🙋"):
                    st.markdown(c["request"])
                with st.chat_message("assistant", avatar="💬"):
                    st.markdown(f"{c['reply_hi']}  \n*{c['reply_en']}*")
                    st.caption(f"clarification · not graded · by {c['decided_by']}")

        for r in rnd.results:
            with st.chat_message("assistant", avatar="🧠"):
                st.markdown(f"**{r['question_hi']}**")
            clarification_turns(r.get("clarifications", []))
            with st.chat_message("user", avatar="🙋"):
                st.markdown(r["answer"] or "*(no answer)*")
            icon = {"correct": "🟢", "partially_correct": "🟡"}.get(r["verdict"], "🔴")
            with st.chat_message("assistant", avatar="⚖️"):
                st.markdown(f"{icon} **{aw.VERDICT_HI[r['verdict']]}** · सही उत्तर: **{r['key']}**  \n"
                            f"{r['feedback_hi']}  \n*{r['feedback_en']}*")
                st.caption(f"graded by {r['graded_by']} · {r['subject']} · {r['source']}")
        q = rnd.current
        if q is not None:
            with st.chat_message("assistant", avatar="🧠"):
                st.markdown(f"**{q.question_hi}**")
                if rnd.show_options:
                    st.markdown("  \n".join(f"**{i + 1}.** {o}" for i, o in enumerate(q.options)))
                    st.caption(aw.CHOOSE_HI.format(n=len(q.options)) + " · " + aw.CHOOSE_EN.format(n=len(q.options)))
                st.caption(f"{done + 1} / {len(rnd.questions)} · {q.subject} · not sure what is asked? "
                           "Say so ('समझ नहीं आया', 'X का मतलब?') and it will be explained")
            clarification_turns(rnd.pending)
            with st.form(f"aw_form_{done}_{len(rnd.pending)}", clear_on_submit=True):
                text = st.text_input("उत्तर / your answer",
                                     placeholder="1 / 2 / 3 / 4, या उत्तर" if rnd.show_options else
                                     "अपने शब्दों में उत्तर दें ('पता नहीं' भी चलेगा)")
                if st.form_submit_button("Submit"):
                    with st.spinner("Grading…"):
                        rnd.answer(text)
                    st.rerun()
        else:
            report = rnd.summary_md()
            st.success(f"Finished: {rnd.score:g} / {len(rnd.questions)}")
            st.download_button("Download summary (.md)", report, file_name="awareness_practice.md")
            with st.expander("Summary"):
                st.markdown(report)
        if st.button("New practice round"):
            st.session_state.pop("aw_round", None)
            st.rerun()


# ---- Pipeline --------------------------------------------------------------------------
with tab_pipeline:
    st.subheader("Workflow 0 · Ingest a document repository")
    uploads = store / "uploads"
    c1, c2 = st.columns([2, 3])
    with c1:
        my_uploads = "My uploads"

        def save_uploads() -> None:
            """Runs before the rerun, so it may switch the radio below to My uploads."""
            saved = []
            uploads.mkdir(parents=True, exist_ok=True)
            for f in st.session_state.get("ingest_files") or []:
                name = Path(f.name).name  # never trust a client path
                if re.fullmatch(r"[\w\-. ()]+\.(txt|md|docx|doc)", name, flags=re.I):
                    (uploads / name).write_bytes(f.getvalue())
                    saved.append(name)
            if saved:
                st.session_state.ingest_source = my_uploads
                st.session_state.ingest_saved = saved

        new_jd = "New job demo: Gram Rozgar Sahayak 2026 + VB-G RAM G Act (data/repository/new_jd_demo)"
        real = "Real MGNREGA job + guidelines (data/repository/real)"
        sample = "Sample repository (fictional, data/repository)"
        sources = [new_jd, real, my_uploads] if real_only() else [sample, real, new_jd, my_uploads]
        if st.session_state.get("ingest_source") not in sources:
            st.session_state.ingest_source = sources[0]
        source = st.radio("Repository", sources, horizontal=False, key="ingest_source")
        st.file_uploader("Add documents (.txt, .md, .docx)",
                         type=["txt", "md", "docx", "doc"], accept_multiple_files=True,
                         key="ingest_files", on_change=save_uploads,
                         help="Word files are converted to text. PDF files are switched off for now (Hindi "
                              "PDFs often use old fonts that cannot be read); save a PDF as Word or text "
                              "first. Old .doc files cannot be read either; you will see why.")
        if st.session_state.get("ingest_saved"):
            names = st.session_state.ingest_saved
            st.success(f"{len(names)} file(s) saved to My uploads: {', '.join(names)}. "
                       "**My uploads** is selected; click **Run ingest**.")
        if source == my_uploads and uploads.exists():
            waiting = sorted(p.name for p in uploads.iterdir() if p.is_file())
            st.caption(f"My uploads holds {len(waiting)} file(s). Files already catalogued unchanged are "
                       "skipped automatically.")
        st.checkbox("When a new job is added, search official websites for its circulars",
                    key="discover_new", value=False,
                    help="Only for job postings not already in the database. Searches .gov.in / .nic.in with "
                         "Claude web search (needs the Claude provider; each search is a paid call) for the "
                         "duties the fact bank cannot cover yet. Nothing is fetched until you approve it below.")
        if st.button("Run ingest", type="primary"):
            repo = {sample: DATA_DIR / "repository", real: DATA_DIR / "repository" / "real",
                    new_jd: DATA_DIR / "repository" / "new_jd_demo"}.get(source, uploads)
            ctx = make_ctx()
            local = LocalRepository(repo)
            docs = local.documents() if repo.exists() else []
            for name, reason in local.problems:
                st.warning(f"**{name}** was not read: {reason}")
            if not docs:
                st.warning(f"No readable documents in {repo}")
            else:
                curated = {load_json(p)["circular_id"] for p in (DATA_DIR / "circulars").glob("*.json")}
                state = run_ingest(ctx, docs, curated)
                st.session_state.ingest_saved = []
                st.session_state.pipeline = ("Ingest", ctx, f"Catalogued {len(state['catalogued'])}, "
                                             f"rejected {len(state['rejected'])}, skipped {len(state['skipped'])}, "
                                             f"duplicates {len(state.get('duplicates', []))}")
                for dup in state.get("duplicates", []):
                    st.info(f"**{dup['doc']}** not catalogued again: {dup['reason']}")
                if st.session_state.get("discover_new"):
                    search, why = discovery.search_provider(ctx)
                    for posting in discovery.new_postings(state):
                        found = discovery.discover(ctx, posting, search)
                        if found.stopped == "web search is not available":
                            st.warning(f"New job **{posting['posting_id']}**: no web search — {why}")
                        st.session_state.setdefault("discovered", [])
                        if posting["posting_id"] not in st.session_state.discovered:
                            st.session_state.discovered.append(posting["posting_id"])
    with c2:
        st.markdown("The 📚 **Librarian** classifies each document: circulars go to research, job postings "
                    "become interviewable jobs, the rest is skipped. Documents with missing metadata are "
                    "rejected with the reason (front matter format: `data/repository/README.md`).")

    for pid_found in st.session_state.get("discovered", []):
        found = discovery.load(store, pid_found)
        if found is None:
            continue
        with st.container(border=True):
            st.markdown(f"**🌐 New job `{pid_found}`: related circulars on official websites**")
            for g in found.gaps:
                st.caption(f"Needs: {g['duty']} — {g['why']}")
            if found.stopped:
                st.info(f"No search: {found.stopped}")
                continue
            for prob in found.problems:
                st.warning(f"Search problem: {prob}")
            open_links = [c for c in found.candidates if c.status == "found" or c.status.startswith("not fetched")]
            for c in found.candidates:
                if c not in open_links:
                    st.caption(f"✓ {c.title} — {c.url} ({c.status})")
            if not open_links:
                st.caption("No new links to approve.")
                continue
            picked = [c.url for i, c in enumerate(open_links)
                      if st.checkbox(f"{c.title}  \n{c.url}" + (f"  \n“{c.snippet[:140]}”" if c.snippet else ""),
                                     key=f"disc_{pid_found}_{i}")]
            if st.button("Fetch approved links and ingest them", key=f"disc_go_{pid_found}", disabled=not picked):
                ctx = make_ctx()
                docs, found = discovery.fetch_approved(ctx, found, picked)
                for c in found.candidates:
                    if c.status.startswith("not fetched"):
                        st.warning(f"{c.url}: {c.status}")
                if docs:
                    curated = {load_json(p)["circular_id"] for p in (DATA_DIR / "circulars").glob("*.json")}
                    state = run_ingest(ctx, docs, curated)
                    st.session_state.pipeline = ("Ingest (web)", ctx, f"Fetched {len(docs)}: catalogued "
                                                 f"{len(state['catalogued'])}, rejected {len(state['rejected'])}"
                                                 " — next, Run research, then Run prepare for this job")
                st.rerun()

    st.divider()
    r1, r2 = st.columns(2)
    with r1:
        st.subheader("Workflow 1 · Research")
        st.caption("🔎 Researcher proposes facts → 🔬 Verifier checks them against the passage → fact bank.")
        if st.button("Run research"):
            ctx = make_ctx()
            passages = [p for p in load_passages([DATA_DIR / "circulars", corpus_dirs(store)[0]]) if shown(p.scheme)]
            state = run_research(ctx, passages)
            current = [f for f in ctx.bank.all() if f.status == "current" and shown(f.scheme)]
            st.session_state.pipeline = ("Research", ctx, f"{len(current)} current facts, "
                                         f"{len(state['rejected'])} rejected, {len(ctx.bank.open_reviews())} for review")
    with r2:
        st.subheader("Workflow 2 · Prepare a job")
        st.caption("🗂️ Curator drafts cited questions → 🧐 Critic scores them → best committed (+ scenario probe).")
        postings = all_postings(store)
        keep_valid("prep_pid", [p["posting_id"] for p in postings])
        pid = st.selectbox("Job posting", [p["posting_id"] for p in postings], key="prep_pid",
                           format_func=lambda i: next(p["title_en"] for p in postings if p["posting_id"] == i))
        if st.button("Run prepare", disabled=not postings):
            ctx = make_ctx()
            if not ctx.bank.all():
                st.warning("The fact bank is empty: run research first.")
            else:
                state = run_prepare(ctx, next(p for p in postings if p["posting_id"] == pid), postings)
                st.session_state.pipeline = ("Prepare", ctx, f"{len(state['questions'])} questions, "
                                             f"{len(state['uncovered'])} uncovered duties")
    if "pipeline" in st.session_state:
        name, ctx, text = st.session_state.pipeline
        st.success(f"**{name}:** {text}")
        show_trace(ctx.bus.messages)
        summary_block(ctx)


# ---- Memory ----------------------------------------------------------------------------
with tab_memory:
    ctx = make_ctx()
    facts = [f for f in ctx.bank.all() if shown(f.scheme)]
    st.subheader(f"Fact bank · {len(facts)} facts")
    if facts:
        st.dataframe(pd.DataFrame([{"scheme": f.scheme, "topic": f.topic, "value": f.display_value(),
                                    "unit": f.unit, "status": f.status, "circular": f.circular_id,
                                    "effective": f.effective_date, "quote (Hindi)": f.quote_hi} for f in facts]),
                     hide_index=True, width="stretch")
    else:
        st.caption("Empty: run research in the Pipeline tab.")
    reviews = [r for r in ctx.bank.open_reviews() if shown(r["key"][0])]
    st.subheader(f"Review queue · {len(reviews)} open")
    if reviews:
        st.json(reviews, expanded=False)
    st.subheader("Question sets")
    listed = {p["posting_id"] for p in all_postings(store)}
    for path in sorted(store.glob("questions_*.json")):
        data = load_json(path)
        if data["posting_id"] not in listed:
            continue
        with st.expander(f"{data['posting_id']} · {len(data['questions'])} questions"):
            st.dataframe(pd.DataFrame([{"qid": q["qid"], "role": q.get("role", "main"), "level": q.get("level", ""),
                                        "question (English)": q["text_en"], "pinned value":
                                        q.get("fact_version", {}).get("value", "")} for q in data["questions"]]),
                         hide_index=True, width="stretch")
            if data.get("uncovered"):
                st.caption("Uncovered duties: " + "; ".join(u["duty"] for u in data["uncovered"]))
            for q in data["questions"]:
                if q.get("checklist"):
                    st.markdown(f"**{q['qid']} checklist** (points a good answer usually mentions; shown in the "
                                "report as covered / not mentioned, never scored):\n"
                                + "\n".join(f"- {c['point']}" + (" · *linked to a rule*" if c.get("fact_id") else "")
                                             for c in q["checklist"]))


# ---- Eval & diagrams -------------------------------------------------------------------
@st.cache_data(show_spinner="Running the evaluation (offline)…")
def eval_results() -> dict:
    from hia.eval import run_eval
    return run_eval()


def mermaid(code: str, height: int = 520) -> None:
    """Render one of our own generated diagrams (docs/diagrams/*.md, trusted repo files — never user input).

    The code is passed to mermaid.render() as a JSON string, so no HTML parsing can alter it."""
    dark = theme() == "dark"
    st.iframe(f"""
<div id="out"></div>
<script type="module">
  import mermaid from "https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs";
  mermaid.initialize({{ startOnLoad: false, theme: "{'dark' if dark else 'default'}", securityLevel: "strict" }});
  // Streamlit sizes the frame after it loads; Mermaid needs real width to measure labels.
  while (document.body.clientWidth < 50) await new Promise(r => setTimeout(r, 50));
  const {{ svg }} = await mermaid.render("diagram", {json.dumps(code)});
  document.getElementById("out").innerHTML = svg;
</script>""", height=height)


with tab_eval:
    st.subheader("Does the multi-agent design help? Full system vs one-way ablation")
    if real_only():
        st.caption("This evaluation runs on the built-in development set, not on real schemes. Turn off "
                   "**Real schemes only** in the sidebar to run it.")
    else:
        st.caption("Fictional development set (data/eval/), labelled by the author with an AI assistant; offline "
                   "rules. One-way = same agents, but every hand-off happens once: no Verifier checks, no "
                   "supersession, no follow-ups.")
    if not real_only() and (st.button("Run evaluation") or "eval" in st.session_state):
        r = st.session_state.setdefault("eval", eval_results())
        rows = [("Interview outcome", r["interview"]["full"], r["interview"]["one-way"]),
                ("First-answer grade", r["grader"], r["grader_one_way"]),
                ("Fact bank (file order)", r["research"]["file order"]["full"], r["research"]["file order"]["one-way"]),
                ("Fact bank (reverse order)", r["research"]["reverse order"]["full"],
                 r["research"]["reverse order"]["one-way"])]
        data = pd.DataFrame([{"measure": m, "variant": v, "pct": 100 * s["correct"] / s["n"],
                              "label": f"{s['correct']}/{s['n']}"}
                             for m, full, one in rows for v, s in (("Full system", full), ("One-way", one))])
        full_c, one_c = SERIES[theme()]
        color = alt.Color("variant:N", scale=alt.Scale(domain=["Full system", "One-way"], range=[full_c, one_c]),
                          legend=alt.Legend(orient="top", title=None))
        base = alt.Chart(data).encode(
            y=alt.Y("measure:N", sort=[m for m, *_ in rows], title=None, axis=alt.Axis(labelLimit=260)),
            yOffset=alt.YOffset("variant:N", sort=["Full system", "One-way"]),
            x=alt.X("pct:Q", title="% correct", scale=alt.Scale(domain=[0, 105]),
                    axis=alt.Axis(grid=True, gridOpacity=0.25, tickCount=5)),
            tooltip=[alt.Tooltip("measure:N"), alt.Tooltip("variant:N"), alt.Tooltip("label:N", title="correct"),
                     alt.Tooltip("pct:Q", title="%", format=".0f")])
        bars = base.mark_bar(size=12, cornerRadiusEnd=4).encode(color=color)
        labels = base.mark_text(align="left", dx=4, fontSize=11).encode(text="label:N")
        st.altair_chart((bars + labels).properties(height=280), width="stretch")
        m1, m2, m3 = st.columns(3)
        m1.metric("Messages, full system", r["messages"]["full"])
        m2.metric("Messages, one-way", r["messages"]["one-way"])
        m3.metric("Critic: drafts rejected", f"{r['prepare']['prune']['rejected']}/{r['prepare']['prune']['reviewed']}")
        with st.expander("Table view"):
            st.dataframe(data[["measure", "variant", "label", "pct"]].round(0), hide_index=True)
        st.caption("Coordination costs messages: the full system's extra checks and turns are what fix the cases "
                   "the one-way variant gets wrong. Full write-up: samples/eval_results.md")

    st.divider()
    st.subheader("Are the questions good? Question-quality audit")
    st.caption("The Critic chose these questions, so its scores are not the proof. This audit checks each "
               "question separately: linked to a job duty, answer written in the cited circular, no give-away, "
               "asks one thing; simulated candidates graded by the real Verifier; optionally an independent LLM "
               "judge (blind comparison with a generic question); and a rating sheet for human reviewers.")
    from hia import quality
    q_ready = [p for p in all_postings(store) if (store / f"questions_{p['posting_id']}.json").exists()]
    if not q_ready:
        st.info("No question sets yet. Run *Research* and *Prepare* in the Pipeline tab first.")
    else:
        qc1, qc2 = st.columns([3, 2])
        keep_valid("q_pid", [p["posting_id"] for p in q_ready])
        q_pid = qc1.selectbox("Question set", [p["posting_id"] for p in q_ready], key="q_pid",
                              format_func=lambda i: next(p["title_en"] for p in q_ready if p["posting_id"] == i))
        use_judge = qc2.checkbox("Independent LLM judge", value=False,
                                 disabled=st.session_state.provider == "offline",
                                 help="About 2 LLM calls per question. Needs a provider other than 'offline'.")
        if st.button("Audit question quality"):
            with st.spinner("Auditing…"):
                q_ctx = make_ctx()
                q_posting = next(p for p in q_ready if p["posting_id"] == q_pid)
                q_questions, q_not_asked = load_question_set(q_ctx, q_pid)
                st.session_state.quality = (q_pid, quality.audit(q_ctx, q_posting, q_questions, q_not_asked,
                                                                 use_judge=use_judge and q_ctx.llm.enabled))
        if st.session_state.get("quality", (None,))[0] == q_pid:
            q_res = st.session_state.quality[1]
            h = quality.headline(q_res)
            cols = st.columns(3)
            cols[0].metric("Job duties with a question", f"{h['duties'][0]}/{h['duties'][1]}")
            cols[1].metric("Answer in cited circular", f"{h['source'][0]}/{h['source'][1]}")
            cols[2].metric("Separates prepared vs unprepared", f"{h['separates'][0]}/{h['separates'][1]}")
            cols = st.columns(3)
            cols[0].metric("No give-away", f"{h['no_giveaway'][0]}/{h['no_giveaway'][1]}")
            cols[1].metric("Asks one thing", f"{h['one_thing'][0]}/{h['one_thing'][1]}")
            if "judge" in h:
                cols[2].metric("Judge prefers prepared (blind)",
                               f"{h['pairs']['prepared']}/{sum(h['pairs'].values())}")
                st.dataframe(pd.DataFrame([{"criterion": c, "judge mean (1-5)": round(v, 1),
                                            "means": quality.CRITERIA_HELP[c]} for c, v in h["judge"].items()]),
                             hide_index=True)
            flags = quality.flagged(q_res)
            for qid, msg in flags:
                st.warning(f"**{qid}** — {msg}")
            if not flags:
                st.success("Nothing flagged.")
            md = quality.render(q_res)
            with st.expander("Full report (question by question)"):
                st.markdown(md)
            d1, d2 = st.columns(2)
            d1.download_button("Download report (.md)", md, file_name=f"quality_{q_pid}.md")
            sheet = quality.write_rating_sheet(q_res, store / "reports" / f"quality_{q_pid}_rating_sheet.csv")
            d2.download_button("Rating sheet for human reviewers (.csv)", sheet.read_bytes(),
                               file_name=sheet.name, mime="text/csv")

    st.divider()
    st.subheader("Workflow diagrams (generated from the LangGraph graphs)")
    diagrams = {}
    for path in sorted((ROOT / "docs" / "diagrams").glob("*.md")):
        block = re.search(r"```mermaid\n(.*?)```", path.read_text(encoding="utf-8"), re.S)
        if block:
            diagrams[path.stem] = block.group(1)
    order = [n for n in ("overview", "ingest", "research", "prepare", "interview") if n in diagrams]
    if order:
        # One visible diagram at a time: Mermaid cannot lay out a diagram inside a hidden (collapsed) frame.
        name = st.radio("Workflow", order, index=order.index("interview") if "interview" in order else 0,
                        horizontal=True, format_func=lambda n: n if n == "overview" else f"{order.index(n) - 1} · {n}")
        mermaid(diagrams[name], height=2000 if name == "overview" else 900 if name in ("interview", "prepare") else 650)
        st.caption("Each node is coloured by the agent that owns it; dotted edges are routing decisions.")
