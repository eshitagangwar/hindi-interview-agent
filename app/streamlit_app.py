"""Streamlit UI for the Hindi interview multi-agent system.

    streamlit run app/streamlit_app.py      # from the project folder; opens http://127.0.0.1:8501

Four tabs:
  * Interview      — chat with the agents; the agent trace updates live beside the chat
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

st.set_page_config(page_title="Hindi Interview Agents", page_icon="🗣️", layout="wide")

# Two-series palette (validated with the dataviz validator: light and dark pass).
SERIES = {"light": ("#2a78d6", "#eb6834"), "dark": ("#3987e5", "#d95926")}
AGENT_ICON = {"librarian": "📚", "researcher": "🔎", "verifier": "🔬", "critic": "🧐", "curator": "🗂️",
              "planner": "🧭", "interviewer": "🎤", "reader": "👂", "candidate": "🙋", "controller": "⚙️",
              "factbank": "🗄️", "question_set": "📋", "report": "📝", "llm": "🤖"}
KIND_STYLE = {"reject": "🔴", "drop": "🔴", "denied": "🔴", "approve": "🟢", "publish": "🟢", "commit": "🟢",
              "skip": "⚪", "next": "🧭", "grade": "⚖️", "claim": "👂", "escalate": "🟠"}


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


def all_postings(store: Path) -> list[dict]:
    return load_postings([DATA_DIR / "postings", corpus_dirs(store)[1]])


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
                                       "max_followups", "max_repeats")}
    with st.expander("Coordination summary (who talked to whom, loops vs caps)"):
        st.code(ctx.bus.summary(caps), language=None)


# ---- sidebar ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🗣️ Hindi Interview Agents")
    st.caption("Multi-agent capstone demo · main demo data is **fictional**; the MGNREGA job and the benchmark "
               "use **real** public documents (see `data/DISCLAIMER.md`)")
    st.session_state.setdefault("store", str(STORE_DIR))
    st.session_state.setdefault("provider", get_settings().llm_provider)
    st.text_input("Store folder (long-term memory)", key="store")
    st.selectbox("LLM provider", list(PROVIDERS), key="provider",
                 help="Keys go in .env (see .env.example). 'offline' runs on deterministic rules.")
    st.markdown("**Agents:** 📚 Librarian · 🔎 Researcher · 🔬 Verifier · 🧐 Critic · 🗂️ Curator · "
                "🧭 Planner · 🎤 Interviewer · 👂 Reader (LLM)")

tab_interview, tab_pipeline, tab_memory, tab_eval = st.tabs(
    ["🎤 Interview", "🛠️ Pipeline", "🗄️ Memory", "📊 Eval & diagrams"])
store = Path(st.session_state.store)


# ---- Interview -------------------------------------------------------------------------
with tab_interview:
    live: LiveInterview | None = st.session_state.get("live")
    ready = [p for p in all_postings(store) if (store / f"questions_{p['posting_id']}.json").exists()]
    if not ready:
        st.info("No question sets yet. In **Pipeline**, run *Research* and *Prepare* first.")
    elif live is None:
        st.subheader("Start an interview")
        pid = st.selectbox("Job", [p["posting_id"] for p in ready],
                           format_func=lambda i: next(p["title_en"] for p in ready if p["posting_id"] == i))
        st.caption("You are the candidate. Answer in Hindi (or English figures such as `2.5 lakh`). "
                   "Press Enter on an empty box to see the 'please repeat' path.")
        qs = load_json(store / f"questions_{pid}.json")["questions"]
        if not any(q.get("role") for q in qs):
            st.warning("This question set was prepared by an older version (no scenario probes for the "
                       "Planner). Re-run **Prepare** in the Pipeline tab to get adaptive interviewing.")
        if st.button("Start interview", type="primary"):
            ctx = make_ctx()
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
            for entry in chat:
                with st.chat_message(entry["role"], avatar=entry.get("avatar")):
                    st.markdown(entry["text"])
            turn = live.current
            if turn is not None:
                with st.chat_message("assistant", avatar="🎤"):
                    st.markdown(f"**{turn.text_hi}**  \n*{turn.text_en}*")
                    st.caption(f"{turn.qid} · {turn.mode}")
                answer = st.chat_input("उत्तर / your answer")
                if answer is not None:
                    chat.append({"role": "assistant", "avatar": "🎤",
                                 "text": f"**{turn.text_hi}**  \n*{turn.text_en}*"})
                    chat.append({"role": "user", "avatar": "🙋", "text": answer or "*(no answer)*"})
                    before = len(live.ctx.bus.messages)
                    live.answer(answer)
                    grades = [m for m in live.ctx.bus.messages[before:] if m.kind in ("grade", "next", "skip")]
                    if grades:
                        chat.append({"role": "assistant", "avatar": "⚖️",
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
            st.caption("Every hand-off between agents, newest first. 🧭 = Planner's choice, ⚖️ = Verifier's grade.")
            show_feed(live.ctx.bus.messages)
            if live.finished:
                summary_block(live.ctx)


# ---- Pipeline --------------------------------------------------------------------------
with tab_pipeline:
    st.subheader("Workflow 0 · Ingest a document repository")
    uploads = store / "uploads"
    c1, c2 = st.columns([2, 3])
    with c1:
        source = st.radio("Repository", ["Sample repository (fictional, data/repository)",
                                          "Real MGNREGA job + guidelines (data/repository/real)", "My uploads"],
                          horizontal=False)
        files = st.file_uploader("Add .txt / .md documents", type=["txt", "md"], accept_multiple_files=True)
        if files:
            uploads.mkdir(parents=True, exist_ok=True)
            for f in files:
                name = Path(f.name).name  # never trust a client path
                if re.fullmatch(r"[\w\-. ]+\.(txt|md)", name):
                    (uploads / name).write_bytes(f.getvalue())
            st.caption(f"Saved to {uploads}")
        if st.button("Run ingest", type="primary"):
            repo = (DATA_DIR / "repository" if source.startswith("Sample") else
                    DATA_DIR / "repository" / "real" if source.startswith("Real") else uploads)
            ctx = make_ctx()
            docs = LocalRepository(repo).documents() if repo.exists() else []
            if not docs:
                st.warning(f"No .txt/.md documents in {repo}")
            else:
                curated = {load_json(p)["circular_id"] for p in (DATA_DIR / "circulars").glob("*.json")}
                state = run_ingest(ctx, docs, curated)
                st.session_state.pipeline = ("Ingest", ctx, f"Catalogued {len(state['catalogued'])}, "
                                             f"rejected {len(state['rejected'])}, skipped {len(state['skipped'])}")
    with c2:
        st.markdown("The 📚 **Librarian** classifies each document: circulars go to research, job postings "
                    "become interviewable jobs, the rest is skipped. Documents with missing metadata are "
                    "rejected with the reason (front matter format: `data/repository/README.md`).")

    st.divider()
    r1, r2 = st.columns(2)
    with r1:
        st.subheader("Workflow 1 · Research")
        st.caption("🔎 Researcher proposes facts → 🔬 Verifier checks them against the passage → fact bank.")
        if st.button("Run research"):
            ctx = make_ctx()
            state = run_research(ctx, load_passages([DATA_DIR / "circulars", corpus_dirs(store)[0]]))
            current = [f for f in ctx.bank.all() if f.status == "current"]
            st.session_state.pipeline = ("Research", ctx, f"{len(current)} current facts, "
                                         f"{len(state['rejected'])} rejected, {len(ctx.bank.open_reviews())} for review")
    with r2:
        st.subheader("Workflow 2 · Prepare a job")
        st.caption("🗂️ Curator drafts cited questions → 🧐 Critic scores them → best committed (+ scenario probe).")
        postings = all_postings(store)
        pid = st.selectbox("Job posting", [p["posting_id"] for p in postings], key="prep_pid",
                           format_func=lambda i: next(p["title_en"] for p in postings if p["posting_id"] == i))
        if st.button("Run prepare"):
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
    facts = ctx.bank.all()
    st.subheader(f"Fact bank · {len(facts)} facts")
    if facts:
        st.dataframe(pd.DataFrame([{"scheme": f.scheme, "topic": f.topic, "value": f.display_value(),
                                    "unit": f.unit, "status": f.status, "circular": f.circular_id,
                                    "effective": f.effective_date, "quote (Hindi)": f.quote_hi} for f in facts]),
                     hide_index=True, width="stretch")
    else:
        st.caption("Empty: run research in the Pipeline tab.")
    reviews = ctx.bank.open_reviews()
    st.subheader(f"Review queue · {len(reviews)} open")
    if reviews:
        st.json(reviews, expanded=False)
    st.subheader("Question sets")
    for path in sorted(store.glob("questions_*.json")):
        data = load_json(path)
        with st.expander(f"{data['posting_id']} · {len(data['questions'])} questions"):
            st.dataframe(pd.DataFrame([{"qid": q["qid"], "role": q.get("role", "main"), "level": q.get("level", ""),
                                        "question (English)": q["text_en"], "pinned value":
                                        q.get("fact_version", {}).get("value", "")} for q in data["questions"]]),
                         hide_index=True, width="stretch")
            if data.get("uncovered"):
                st.caption("Uncovered duties: " + "; ".join(u["duty"] for u in data["uncovered"]))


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
    st.caption("Fictional development set (data/eval/), labelled by the author with an AI assistant; offline rules. One-way = same agents, but every hand-off "
               "happens once: no Verifier checks, no supersession, no follow-ups.")
    if st.button("Run evaluation") or "eval" in st.session_state:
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
