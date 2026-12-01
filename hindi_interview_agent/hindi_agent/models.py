"""Validated records exchanged between the four agent roles."""

from dataclasses import asdict, dataclass, field
from datetime import date
import hashlib
import json
import re
import unicodedata


class AgentError(Exception):
    """An expected validation, evidence, budget, or concurrency failure."""


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def clean_text(value, limit=6000):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise AgentError(f"Expected nonempty text up to {limit} characters.")
    return unicodedata.normalize("NFC", value.strip())


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", value):
        raise AgentError("Identifiers must contain 1-100 letters, digits, dots, underscores or hyphens.")
    return value


@dataclass(frozen=True)
class Fact:
    id: str
    rule: str
    source_id: str
    page: int
    quote: str
    scheme: str
    jurisdiction: str
    effective_date: str
    published_date: str
    topic: str
    question_hi: str
    reference_en: str
    value: int | None = None
    unit: str = ""
    operator: str = ""
    supersedes: str | None = None
    aliases: list[str] = field(default_factory=list)

    def __post_init__(self):
        for name in ("id", "rule", "source_id", "scheme", "jurisdiction", "topic"):
            identifier(getattr(self, name))
        for name in ("quote", "question_hi", "reference_en"):
            clean_text(getattr(self, name), 4000)
        date.fromisoformat(self.effective_date)
        date.fromisoformat(self.published_date)
        if self.page < 1 or self.operator not in ("", "<=", ">=", "=", "<", ">"):
            raise AgentError("Invalid fact page or comparison operator.")
        if self.value is not None and (type(self.value) is not int or self.value < 0):
            raise AgentError("Fact values must be nonnegative integers.")
        if len(self.aliases) > 30 or any(not isinstance(x, str) or not x.strip() for x in self.aliases):
            raise AgentError("Invalid reviewed answer aliases.")
        if self.supersedes:
            identifier(self.supersedes)

    def record(self):
        return asdict(self)


def fact_from(value):
    try:
        return Fact(**value)
    except (TypeError, ValueError) as error:
        raise AgentError("Invalid fact record or date.") from error


def validate_question(question, facts):
    required = ("id", "topic", "question_hi", "reference_ids", "kind")
    if any(key not in question for key in required):
        raise AgentError("Incomplete question record.")
    identifier(question["id"])
    clean_text(question["question_hi"], 3000)
    if not re.search(r"[\u0900-\u097f]", question["question_hi"]):
        raise AgentError("An interview question must include Hindi text.")
    if question["kind"] not in ("factual", "behavioral"):
        raise AgentError("Unsupported question kind.")
    known = {fact.id for fact in facts}
    if question["kind"] == "factual" and not question["reference_ids"]:
        raise AgentError("A factual question needs verified references.")
    if (not isinstance(question["reference_ids"], list)
            or not all(isinstance(key, str) for key in question["reference_ids"])
            or not set(question["reference_ids"]) <= known):
        raise AgentError("Unknown question reference.")
