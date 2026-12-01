# System overview: all four workflows

All data in `data/` is fictional except `data/benchmark/` and `data/repository/real/`; see [data/DISCLAIMER.md](../../data/DISCLAIMER.md).

```mermaid
flowchart TB
    subgraph SRC["Sources"]
        REPO["Local repository<br/>data/repository/*.txt"]
        WEB["Official websites<br/>.gov.in / .nic.in only<br/>(ingest --url)"]
    end

    subgraph W0["Workflow 0 · Ingest"]
        LIB["📚 Librarian<br/>classify: circular / posting / irrelevant<br/>extract metadata"]
        CHK0{"rules check:<br/>ID in text? real date?<br/>known scheme? duties?"}
    end

    subgraph W1["Workflow 1 · Research"]
        RES["🔎 Researcher<br/>propose a fact from a passage"]
        VER1{"🔬 Verifier<br/>right topic and unit?<br/>one firm figure? no hedge?"}
    end

    subgraph W2["Workflow 2 · Prepare"]
        CUR["🗂️ Curator<br/>rank duties, retrieve facts,<br/>draft question branches"]
        CRI{"🧐 Critic<br/>cited? specific?<br/>does not reveal the answer?"}
    end

    subgraph W3["Workflow 3 · Interview"]
        PLN["🧭 Planner<br/>pick the next approved question<br/>(deepen / basics / related / streak)"]
        INT["🎤 Interviewer<br/>ask in Hindi, follow up,<br/>confirm, repeat"]
        CAND(["🙋 Candidate<br/>chat UI / terminal / script"])
        VER3{"🔬 Verifier<br/>parse the answer,<br/>compare with the pinned fact"}
        RDR["👂 Reader (LLM only)<br/>free-form answer → quoted claim"]
        RPT["📝 English report<br/>Hindi quotes + citations"]
    end

    subgraph MEM["Memory"]
        CAT[("Catalogue<br/>store/corpus/")]
        FB[("Fact bank<br/>current + superseded<br/>long-term")]
        RQ[("Review queue<br/>conflicts, press notes")]
        QS[("Question sets<br/>main + probes,<br/>version-pinned")]
        STM[("Session state<br/>last grade, items, follow-ups<br/>short-term")]
    end

    LLM["🤖 Optional LLM<br/>Claude / OpenAI / any<br/>helps; rules still decide"]

    REPO --> LIB
    WEB --> LIB
    LIB --> CHK0
    CHK0 -- "pass" --> CAT
    CHK0 -- "fail: reason logged" --> LIB

    CAT -- "circular passages" --> RES
    RES -- "propose" --> VER1
    VER1 -- "reject + hint, re-read once" --> RES
    VER1 -- "approve" --> FB
    VER1 -- "same-date conflict / press note" --> RQ

    CAT -- "job postings" --> CUR
    FB -- "read-only" --> CUR
    CUR -- "draft branches" --> CRI
    CRI -- "reject + reasons, revise once" --> CUR
    CRI -- "best draft (+ scenario probe)" --> QS

    QS --> PLN
    PLN -- "next question + reason" --> INT
    INT -- "ask" --> CAND
    CAND -- "answer" --> INT
    INT -- "grade_request" --> VER3
    VER3 -. "read_request" .-> RDR
    RDR -. "claim (quotes checked)" .-> VER3
    FB -- "pinned fact + old versions" --> VER3
    VER3 -- "matched / partial / outdated /<br/>wrong / ambiguous / missing" --> INT
    INT <--> STM
    INT -- "record" --> PLN
    PLN -- "all asked / time up" --> RPT

    LLM -.-> LIB
    LLM -.-> RES
    LLM -.-> CUR
    LLM -.-> CRI
    LLM -.-> PLN
    LLM -.-> RDR

    classDef agent fill:#dbeafe,stroke:#1d4ed8,color:#0b0b0b
    classDef check fill:#dcfce7,stroke:#15803d,color:#0b0b0b
    classDef store fill:#f3f4f6,stroke:#6b7280,color:#0b0b0b
    classDef human fill:#ede9fe,stroke:#6d28d9,stroke-dasharray:4 2,color:#0b0b0b
    classDef llm fill:#fef9c3,stroke:#a16207,stroke-dasharray:4 2,color:#0b0b0b
    class LIB,RES,CUR,PLN,INT,RPT agent
    class CHK0,VER1,CRI,VER3 check
    class CAT,FB,RQ,QS,STM store
    class CAND human
    class LLM,RDR llm
```

**How to read it**

- Blue boxes are agents that propose or act; green diamonds are the checks that can say no.
- Grey cylinders are memory. Only the research controller writes the fact bank; every
  other agent reads it.
- Dotted yellow is the optional LLM. With no key, every agent uses its rules and the
  Reader does not run.
- Every arrow between agents is a message on the bus (`--trace`, or the UI's "Agents talking" panel).

The detailed per-workflow graphs (generated from the LangGraph code) are in
[ingest.md](ingest.md), [research.md](research.md), [prepare.md](prepare.md) and
[interview.md](interview.md).
