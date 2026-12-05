"""Candidate side of the interview: scripted (for demos/tests) or a live person."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from ..models import Question


class CandidateLeft(Exception):
    """The live candidate ended the session (Ctrl-D / Ctrl-C). run_interview saves what it has."""


class ScriptedCandidate:
    """Replays answers from a JSON file, in order, per topic."""

    name = "candidate"

    def __init__(self, path: Path) -> None:
        data = json.loads(path.read_text(encoding="utf-8"))
        self.candidate_id = data.get("candidate_id", path.stem)
        self._queues = {k: list(v) for k, v in data["answers"].items()}
        # Part 2 of a session (general awareness) only if the file scripts answers for it.
        self.takes_awareness = "general_awareness" in self._queues
        # Which sample questions Part 2 asks (fixed, so the scripted answers fit them); see hia/session.py.
        self.awareness_qids = list(data.get("awareness_qids", []))

    def respond(self, q: Question, mode: str, prompt_hi: str) -> tuple[str, float]:
        queue = self._queues.get(q.topic, [])
        if not queue:
            return "पता नहीं।", 1.0  # "I don't know."
        turn = queue.pop(0)
        return turn["text"], float(turn.get("confidence", 1.0))


class InteractiveCandidate:
    """A real person typing answers in the terminal (speech-to-text is a next step).

    * Pressing Enter on an empty line is *no answer*, not "I don't know": it is
      sent with confidence 0.0, so the Verifier marks it unclear and the
      Interviewer asks the candidate to repeat (like a bad transcript).
    * Ctrl-D (EOF) or Ctrl-C ends the session; the interview keeps every
      finding so far and lists the rest as not asked.
    """

    name = "candidate"
    candidate_id = "live"

    def __init__(self, read: Callable[[str], str] = input, language: str = "hi+en") -> None:
        self._read = read  # tests inject a fake reader
        self.language = language  # what to show: "hi", "hi+en" or "en" (hia/display.py)
        self.prompt_en: str | None = None  # set by the interview to the English of the current prompt

    def respond(self, q: Question, mode: str, prompt_hi: str) -> tuple[str, float]:
        from ..display import parts
        english = self.prompt_en if self.prompt_en is not None else q.text_en
        self.prompt_en = None
        print()
        for i, (kind, text) in enumerate(parts(prompt_hi, english, self.language)):
            if kind == "note":
                print(f"  {text}")
                continue
            head = ("प्रश्न / Q" if kind == "hi" else "Q") if i == 0 else "EN"
            print(f"  {head}: " + text.replace("\n", "\n      "))
        try:
            answer = self._read({"hi": "  उत्तर: ", "en": "  A: "}.get(self.language, "  उत्तर / A: ")).strip()
        except (EOFError, KeyboardInterrupt) as exc:
            raise CandidateLeft("candidate ended the session") from exc
        return (answer, 1.0) if answer else ("", 0.0)
