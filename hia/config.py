"""Settings and API-key loading.

Keys live in a `.env` file at the project root (copy `.env.example`).
Nothing here hardcodes a key; real environment variables override `.env`.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
STORE_DIR = PROJECT_ROOT / "store"
SAMPLES_DIR = PROJECT_ROOT / "samples"


def _parse_env_value(raw: str) -> str:
    """One .env value: matching quotes are stripped; unquoted values end at ' #'."""
    value = raw.strip()
    if value and value[0] in "\"'":
        end = value.find(value[0], 1)
        if end > 0:  # "quoted value"  or  "quoted value"  # a comment
            return value[1:end]
    return re.split(r"(?:^|\s+)#", value, maxsplit=1)[0].strip()


def load_env_file(path: Path = PROJECT_ROOT / ".env") -> None:
    """Minimal .env reader. Existing (non-empty) environment variables win.

    Understands `KEY=VALUE`, `export KEY=VALUE`, "quoted" or 'quoted' values,
    inline comments after an unquoted value (`LLM_PROVIDER=claude  # note`),
    and a UTF-8 byte-order mark written by some editors. Empty values are ignored.
    """
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), _parse_env_value(value)
        if value and not os.environ.get(key):
            os.environ[key] = value


@dataclass
class Settings:
    """Run-time limits: the guardrail caps from the checkpoints.

    Each comment states exactly what the routing allows, so the README, the
    coordination summary and the trace all agree.
    """

    llm_provider: str = "offline"
    max_research_attempts: int = 2     # Researcher proposals per passage: the first + at most 1 re-read
    max_retrieval_queries: int = 3     # Curator queries per topic: the first + at most 2 rewrites
    max_draft_revisions: int = 1       # Curator redrafts per topic after the Critic rejects every draft
    beam_width: int = 2                # drafts kept after the Critic ranks them (the rest are ranked out)
    max_followups: int = 2             # Interviewer follow-ups per question (missing / partial answers)
    probe_followups: bool = True       # one follow-up after a behavioural answer that left checklist points unmentioned
    # How that follow-up is chosen: "fixed" asks "what other steps would you take?" (default: it recovered as many
    # or more points in every probe-eval run); "tree" runs the Tree-of-Thoughts search (agents/prober.py).
    probe_strategy: str = "fixed"
    probe_breadth: int = 3             # wordings tried per probe option (level 2 of the search)
    probe_beam: int = 2                # probe options kept from level 1 (the search backtracks through them)
    confirm_answers: bool = False      # ask "do you confirm?" after a wrong / outdated / unsure answer (off: record it)
    max_repeats: int = 1               # "please repeat" requests per question on a low-confidence transcript
    max_clarifications: int = 2        # "I don't understand" turns per question answered by a rephrasing
    min_transcript_confidence: float = 0.6
    interview_time_budget_s: int = 20 * 60   # Part 1 of a session: job policy questions
    awareness_questions: int = 3             # Part 2: general-awareness questions (0 = no Part 2)
    interview_language: str = "hi+en"        # what the candidate sees: "hi", "hi+en" or "en" (hia/display.py)
    awareness_show_options: bool = True      # Part 2: show the numbered options (1-4) (most MILU questions need them)
    awareness_time_budget_s: int = 10 * 60   # Part 2's own budget, so Part 1 can never crowd it out

    @property
    def session_minutes(self) -> int:
        return (self.interview_time_budget_s + (self.awareness_time_budget_s if self.awareness_questions else 0)) // 60


def get_settings(provider_override: str | None = None) -> Settings:
    load_env_file()
    provider = provider_override or os.getenv("LLM_PROVIDER", "offline")
    strategy = os.getenv("PROBE_STRATEGY", "fixed").strip().lower()
    return Settings(llm_provider=provider.strip().lower(), probe_strategy=strategy if strategy in ("fixed", "tree")
                    else "fixed")
