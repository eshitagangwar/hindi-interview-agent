"""Versioned fact bank (long-term memory shared by all agents).

Stored as readable JSON (`store/factbank.json`), plus a human review queue
(`store/review_queue.json`). Facts are grouped by a *key*:

    (scheme, jurisdiction, topic)   e.g. ("gramin_awas", "Kalpanik Pradesh", "income_limit")

so a neighbouring state's circular can never replace the local rule.

Conflicts are resolved by rules, never by model judgement:

* a strictly newer **official circular** supersedes the current fact; the old
  value is kept as `superseded`, because candidates often still hold it;
* an older circular arriving late is stored as superseded on arrival;
* two circulars with the **same effective date** and different values are a
  conflict: the topic is *blocked* (no current fact) until a human decides or
  a strictly newer circular resolves it;
* a press note (or any non-circular) that disagrees is sent to review and
  never becomes the reference answer;
* the same value restated by a document that is not newer is a corroborating
  citation; a strictly newer circular that repeats a value still supersedes
  (event `reissues`; the older fact is listed in `corroborated_by`), so the
  result never depends on the order in which circulars arrive.

Every `add()` returns one of these events (the research graph logs them):

    new | already_stored | updated | corroborates | reissues | supersedes | resolves_conflict
    | superseded_on_arrival | conflict | needs_review
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import fields
from pathlib import Path

from ..models import Fact

OFFICIAL_DOC_TYPES = {"circular"}
ACTIVE = ("current", "conflict")  # statuses that still compete for "the" answer
_HYPHENS = re.compile(r"[‐-―−-]")
_FACT_FIELDS = {f.name for f in fields(Fact)}


def _key(f: Fact) -> tuple[str, str, str]:
    return f.scheme, f.jurisdiction, f.topic


def _norm_item(text: str) -> str:
    """Compare list items loosely: Unicode NFC, one kind of hyphen, single spaces."""
    text = _HYPHENS.sub("-", unicodedata.normalize("NFC", text))
    return " ".join(text.split()).casefold()


class FactBank:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.review_path = path.with_name("review_queue.json")
        self.facts: dict[str, Fact] = {}
        self.review_queue: list[dict] = []
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            for raw in data.get("facts", []):
                fact = Fact(**{k: v for k, v in raw.items() if k in _FACT_FIELDS})
                self.facts[fact.fact_id] = fact
        if self.review_path.exists():
            self.review_queue = json.loads(self.review_path.read_text(encoding="utf-8")).get("items", [])

    # ---- writes (research workflow only) -----------------------------------
    def add(self, fact: Fact) -> tuple[str, Fact | None]:
        """Insert a verified fact. Returns (event, other_fact); see the module docstring."""
        old = self.facts.get(fact.fact_id)
        if old is not None:
            if self._same_value(old, fact):
                return "already_stored", old  # re-running research on a persisted store
            # Re-extraction changed the value: replace in place instead of conflicting with itself.
            self._remove(old)
            self.add(fact)
            return "updated", old

        active = self._active(_key(fact))
        if not active:
            if fact.doc_type not in OFFICIAL_DOC_TYPES:
                return self._to_review(fact, [], "not an official circular; nothing to compare with")
            self.facts[fact.fact_id] = fact
            return "new", None

        official = fact.doc_type in OFFICIAL_DOC_TYPES
        newest = max(a.effective_date for a in active)
        # Restating a value is only a citation if the document is not newer than
        # everything active. A strictly newer circular goes through supersession
        # below even when it repeats a value, so arrival order never decides.
        same = next((a for a in active if self._same_value(a, fact)
                     and (not official or fact.effective_date <= newest)), None)
        if same is not None:
            if fact.circular_id != same.circular_id and fact.fact_id not in same.corroborated_by:
                same.corroborated_by.append(fact.fact_id)
            return "corroborates", same

        if not official:
            return self._to_review(fact, active, f"{fact.doc_type} disagrees with an official circular")

        if fact.effective_date > newest:
            was_conflict = any(a.status == "conflict" for a in active)
            for a in active:
                a.status, a.superseded_by = "superseded", fact.fact_id
                if self._same_value(a, fact) and a.fact_id not in fact.corroborated_by:
                    fact.corroborated_by.append(a.fact_id)  # the newer circular re-issues this value
            explicit = any(fact.supersedes == a.circular_id for a in active)
            fact.supersession_basis = "explicit" if explicit else "date-inferred"
            self.facts[fact.fact_id] = fact
            if was_conflict:
                self._resolve_reviews(_key(fact), fact.fact_id)
                return "resolves_conflict", active[0]
            return ("reissues" if fact.corroborated_by else "supersedes"), active[0]

        if fact.effective_date < newest:
            nxt = self._next_newer(fact)
            fact.status, fact.superseded_by = "superseded", nxt.fact_id
            self.facts[fact.fact_id] = fact
            return "superseded_on_arrival", nxt

        # Same effective date, different values: block the topic until a human decides.
        for a in active:
            a.status = "conflict"
        fact.status = "conflict"
        self.facts[fact.fact_id] = fact
        self._queue("same-date conflict between circulars", [*active, fact])
        return "conflict", active[0]

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"facts": [f.to_dict() for f in self.facts.values()]}
        self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        self.review_path.write_text(
            json.dumps({"items": self.review_queue}, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # ---- reads (curator / verifier / interviewer) ---------------------------
    def current(self, scheme: str, topic: str, jurisdiction: str | None = None) -> Fact | None:
        """The one current fact for a topic, or None (missing, or blocked by a conflict).

        jurisdiction=None matches any jurisdiction (fine for a one-state corpus).
        """
        for f in self.facts.values():
            if (f.scheme == scheme and f.topic == topic and f.status == "current"
                    and jurisdiction in (None, f.jurisdiction)):
                return f
        return None

    def history(self, scheme: str, topic: str, jurisdiction: str | None = None) -> list[Fact]:
        """All superseded versions of a fact, newest first."""
        old = [f for f in self.facts.values()
               if f.scheme == scheme and f.topic == topic and f.status == "superseded"
               and jurisdiction in (None, f.jurisdiction)]
        return sorted(old, key=lambda f: f.effective_date, reverse=True)

    def blocked(self, scheme: str, topic: str, jurisdiction: str | None = None) -> bool:
        """True while a topic waits for human review (conflict, or only a press note)."""
        return self.current(scheme, topic, jurisdiction) is None and any(
            f.scheme == scheme and f.topic == topic and f.status in ("conflict", "pending_review")
            and jurisdiction in (None, f.jurisdiction)
            for f in self.facts.values()
        )

    def get(self, fact_id: str | None) -> Fact | None:
        return self.facts.get(fact_id) if fact_id else None

    def all(self) -> list[Fact]:
        return list(self.facts.values())

    # ---- version pins (prepare writes them, interview checks them) ---------
    @staticmethod
    def pin(fact: Fact) -> dict:
        """What a question remembers about the fact version it was written for."""
        return {"fact_id": fact.fact_id, "circular_id": fact.circular_id,
                "effective_date": fact.effective_date, "value": fact.display_value(), "status": fact.status}

    def stale_reason(self, fact_id: str | None, pin: dict | None = None) -> str | None:
        """None if the cited fact is still the current version, else why it is not."""
        fact = self.get(fact_id)
        if fact is None:
            return f"cited fact {fact_id} is no longer in the fact bank"
        if fact.status != "current":
            newer = f" by {fact.superseded_by}" if fact.superseded_by else ""
            return f"cited fact {fact_id} is now '{fact.status}'{newer}"
        if pin and (pin.get("effective_date"), pin.get("value")) != (fact.effective_date, fact.display_value()):
            return f"cited fact {fact_id} changed since the questions were prepared ({pin.get('value')} → {fact.display_value()})"
        return None

    def open_reviews(self) -> list[dict]:
        return [r for r in self.review_queue if r["status"] == "open"]

    # ---- helpers -------------------------------------------------------------
    def _active(self, key: tuple[str, str, str]) -> list[Fact]:
        return [f for f in self.facts.values() if _key(f) == key and f.status in ACTIVE]

    def _next_newer(self, fact: Fact) -> Fact:
        """The closest version newer than `fact`, so the history chain stays in date order."""
        newer = [f for f in self.facts.values()
                 if _key(f) == _key(fact) and f.effective_date > fact.effective_date
                 and f.status in ("current", "conflict", "superseded")]
        return min(newer, key=lambda f: f.effective_date)

    def _remove(self, fact: Fact) -> None:
        del self.facts[fact.fact_id]
        left = [f for f in self._active(_key(fact)) if f.status == "conflict"]
        if len(left) == 1:  # the conflict partner no longer conflicts with anything
            left[0].status = "current"
            self._resolve_reviews(_key(fact), "re-extraction")

    def _to_review(self, fact: Fact, against: list[Fact], reason: str) -> tuple[str, Fact | None]:
        fact.status = "pending_review"
        self.facts[fact.fact_id] = fact
        self._queue(reason, [*against, fact])
        return "needs_review", (against[0] if against else None)

    def _queue(self, reason: str, facts: list[Fact]) -> None:
        ids = sorted(f.fact_id for f in facts)
        for item in self.review_queue:
            if item["status"] == "open" and item["key"] == list(_key(facts[0])):
                item["fact_ids"] = sorted(set(item["fact_ids"]) | set(ids))
                item["passages"] = self._passages(item["fact_ids"], facts)
                return
        self.review_queue.append({
            "key": list(_key(facts[0])), "reason": reason, "status": "open",
            "fact_ids": ids, "passages": self._passages(ids, facts), "resolved_by": None,
        })

    def _passages(self, ids: list[str], extra: list[Fact]) -> list[dict]:
        pool = {**self.facts, **{f.fact_id: f for f in extra}}
        return [{"fact_id": i, "circular_id": pool[i].circular_id, "doc_type": pool[i].doc_type,
                 "page": pool[i].page, "effective_date": pool[i].effective_date,
                 "value": pool[i].display_value(), "quote_hi": pool[i].quote_hi, "quote_en": pool[i].quote_en}
                for i in ids if i in pool]

    def _resolve_reviews(self, key: tuple[str, str, str], resolved_by: str) -> None:
        for item in self.review_queue:
            if item["status"] == "open" and item["key"] == list(key):
                item["status"], item["resolved_by"] = "resolved", resolved_by

    @staticmethod
    def _same_value(a: Fact, b: Fact) -> bool:
        if a.kind != b.kind:
            return False
        if a.kind == "list":
            return sorted(map(_norm_item, a.items)) == sorted(map(_norm_item, b.items))
        return a.value is not None and b.value is not None and abs(a.value - b.value) < 0.5
