"""System prompts and JSON schemas for LLM mode.

Used only when LLM_PROVIDER is not `offline`. Each LLM output is still
checked by deterministic tools before it is trusted.

The schemas do double duty: they are sent to the provider as the structured
output format, and `hia.llm.validated(out, schema)` checks every reply against
them. A reply with a missing key or a wrong type is treated as no reply, and
the agent uses its offline rules for that step. All schemas list every
property as required and forbid extra keys, as OpenAI's strict mode demands.
"""

import copy

RESEARCHER_SYSTEM = (
    "You extract one checkable fact from a passage of a Hindi government circular. "
    "Use only the passage. Topics: {topics}. If the passage states no checkable fact, "
    "return topic 'none'. Copy figures exactly as written in the passage. In evidence_hi, "
    "copy the one clause of the passage that states the fact, word for word."
)
RESEARCHER_RETRY = (
    "\n\nYour previous proposal for this passage was rejected by the verifier because: {feedback}\n"
    "Read the passage again and fix that problem. If the passage states several figures, "
    "give only the one for the topic and quote its clause in evidence_hi."
)
RESEARCHER_SCHEMA = {
    "type": "object",
    "properties": {
        "topic": {"type": "string"},
        "value_text": {"type": "string", "description": "the figure exactly as written, or empty"},
        "items": {"type": "array", "items": {"type": "string"}},
        "evidence_hi": {"type": "string", "description": "the clause that states the fact, copied exactly"},
    },
    "required": ["topic", "value_text", "items", "evidence_hi"],
    "additionalProperties": False,
}


def researcher_schema(topics: list[str]) -> dict:
    """RESEARCHER_SCHEMA with `topic` limited to the glossary topics (plus 'none')."""
    schema = copy.deepcopy(RESEARCHER_SCHEMA)
    schema["properties"]["topic"]["enum"] = [*topics, "none"]
    return schema

CURATOR_SYSTEM = (
    "You write Hindi interview questions for field-officer candidates. Each question must be "
    "answerable from the cited fact, must ask for that fact specifically, and must NOT reveal "
    "the answer. Return {n} different drafts; one may be a short realistic scenario."
)
CURATOR_SCHEMA = {
    "type": "object",
    "properties": {
        "drafts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "strategy": {"type": "string"},
                    "text_hi": {"type": "string"},
                    "text_en": {"type": "string"},
                },
                "required": ["strategy", "text_hi", "text_en"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["drafts"],
    "additionalProperties": False,
}

CRITIC_SYSTEM = (
    "You review one Hindi interview question against its cited fact. Score clarity and "
    "fairness from 0 to 2. Flag the question if it is ambiguous or unfair to a candidate."
)
CRITIC_SCHEMA = {
    "type": "object",
    "properties": {
        "score": {"type": "integer", "description": "clarity and fairness: 0, 1 or 2"},
        "ok": {"type": "boolean", "description": "false flags the question as ambiguous or unfair"},
        "reason": {"type": "string"},
    },
    "required": ["score", "ok", "reason"],
    "additionalProperties": False,
}

GRADER_SYSTEM = (
    "You compare a candidate's Hindi answer with a list of required items from a policy. "
    "Return the required items the answer mentions, even when phrased differently. "
    "Return only items from the given list."
)
GRADER_SCHEMA = {
    "type": "object",
    "properties": {"mentioned": {"type": "array", "items": {"type": "string"}}},
    "required": ["mentioned"],
    "additionalProperties": False,
}

TRANSLATOR_SYSTEM = (
    "Translate the candidate's Hindi answer into plain English. Keep figures exactly. "
    "Do not correct or improve the answer."
)
TRANSLATOR_SCHEMA = {
    "type": "object",
    "properties": {"english": {"type": "string"}},
    "required": ["english"],
    "additionalProperties": False,
}


# ---- Reader: understand a free-form answer (LLM mode only) ---------------------------
READER_SYSTEM = (
    "You read one interview answer, in Hindi, English or a mix, and report what the candidate "
    "CLAIMED. Do not judge whether it is right. For every figure, copy the exact words from the "
    "answer into 'quote' and give its numeric value (rupees as a plain number, e.g. two and a half "
    "lakh = 250000). role: 'asserted' = the candidate's answer; 'retracted' = a figure they say is "
    "NOT the answer; 'past' = a figure they say was the old/earlier rule; 'echo' = a figure they only "
    "repeat from the question. Documents: name each one using the closest name from the allowed list "
    "and copy the words they used into 'quote'. Set hedged=true only if they sound unsure about "
    "their figure (maybe, I think, roughly). Every quote must be copied exactly from the answer."
)
READER_SCHEMA = {
    "type": "object",
    "properties": {
        "figures": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "quote": {"type": "string"},
                "value": {"type": "number"},
                "role": {"type": "string", "enum": ["asserted", "retracted", "past", "echo"]},
            },
            "required": ["quote", "value", "role"],
            "additionalProperties": False,
        }},
        "items": {"type": "array", "items": {
            "type": "object",
            "properties": {"quote": {"type": "string"}, "item": {"type": "string"}},
            "required": ["quote", "item"],
            "additionalProperties": False,
        }},
        "conclusion": {"type": "string", "enum": ["eligible", "not_eligible", "none"]},
        "conclusion_quote": {"type": "string"},
        "hedged": {"type": "boolean"},
        "hedge_quote": {"type": "string"},
        "dont_know": {"type": "boolean"},
    },
    "required": ["figures", "items", "conclusion", "conclusion_quote", "hedged", "hedge_quote", "dont_know"],
    "additionalProperties": False,
}

# ---- Planner: choose the next approved question (LLM mode only) ----------------------
PLANNER_SYSTEM = (
    "You plan a mock interview. Choose the NEXT question from the allowed list only, using what "
    "the candidate has shown so far. Prefer probing weak areas and deepening strong ones. Give a "
    "one-sentence reason an interviewer can read."
)
PLANNER_SCHEMA = {
    "type": "object",
    "properties": {"qid": {"type": "string"}, "reason": {"type": "string"}},
    "required": ["qid", "reason"],
    "additionalProperties": False,
}
