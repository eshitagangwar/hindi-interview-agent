"""Retrieval over the fact bank.

Skeleton version: keyword overlap against the Hindi source quote. An English
query therefore finds nothing until the curator rewrites it with Hindi
glossary terms — the cross-lingual gap that motivates multilingual
embeddings.

TODO (next step, once the fact bank / question bank is large enough to need it):
  1. embed facts with intfloat/multilingual-e5-base ("query: " / "passage: " prefixes);
  2. store them in a vector database (e.g. Chroma, or FAISS for a single machine) with
     scheme, jurisdiction, topic and status as metadata filters;
  3. search = metadata filter (current facts of this scheme) + cosine >= a cutoff tuned on
     the eval set, keeping the keyword search as a fallback for IDs and scheme codes.
Keep the same `search` signature so no agent changes. At today's size (tens of facts),
a linear keyword scan is simpler and exact, so a vector DB would add a dependency
without improving results.
"""

from __future__ import annotations

from .factbank import FactBank
from ..models import Fact


def search(bank: FactBank, scheme: str, terms: list[str], top_k: int = 3,
           jurisdiction: str | None = None) -> list[tuple[Fact, int]]:
    """Only current facts of this scheme (and jurisdiction, if given) are searched."""
    scored: list[tuple[Fact, int]] = []
    for fact in bank.all():
        if fact.scheme != scheme or fact.status != "current":
            continue
        if jurisdiction and fact.jurisdiction and fact.jurisdiction != jurisdiction:
            continue
        haystack = fact.quote_hi.lower()
        score = sum(1 for t in terms if t and t.lower() in haystack)
        if score:
            scored.append((fact, score))
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored[:top_k]
