"""Multilingual retrieval and policy applicability are separate operations."""

from datetime import date
from math import sqrt
import re

from .models import AgentError
from .language import normalize

GLOSSARY = {
    "income": ("income", "eligibility", "annual income", "आय", "आमदनी", "पात्रता"),
    "age": ("age", "उम्र", "आयु"),
    "residence": ("district", "residence", "निवास", "जिला", "रहते"),
    "consent": ("consent", "permission", "सहमति", "अनुमति"),
    "documents": ("documents", "proof", "दस्तावेज", "प्रमाण"),
    "deadline": ("deadline", "days", "दिन", "समय", "अंतिम"),
}


def topic_set(text):
    text = normalize(text)
    return {name for name, terms in GLOSSARY.items()
            if any(re.search(r"(?<![a-z\u0900-\u097f])" + re.escape(term)
                             + r"(?![a-z\u0900-\u097f])", text) for term in terms)}


class ConceptEncoder:
    """Transparent offline fixture encoder. Not pretrained E5."""

    name = "reviewed-concepts-v1"
    threshold = 0.45

    def encode(self, texts, query=False):
        return [[float(name in topic_set(text)) for name in GLOSSARY] for text in texts]


class E5Encoder:
    name = "intfloat/multilingual-e5-base"

    def __init__(self, threshold):
        if threshold is None or not 0 <= threshold <= 1:
            raise AgentError("E5 requires an explicit calibrated --threshold between 0 and 1.")
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
        except ImportError as error:
            raise AgentError("Install retrieval dependencies with pip install -e '.[retrieval]'.") from error
        self.threshold = threshold
        self.model = HuggingFaceEmbeddings(
            model_name=self.name, encode_kwargs={"normalize_embeddings": True},
            model_kwargs={"device": "cpu"},
        )

    def encode(self, texts, query=False):
        prefix = "query: " if query else "passage: "
        prepared = [prefix + text for text in texts]
        client = getattr(self.model, "_client", None)
        if client is None:
            raise AgentError("The installed LangChain embedding adapter does not expose its tokenizer.")
        for text in prepared:
            tokens = client.tokenizer(text, truncation=False, add_special_tokens=True)["input_ids"]
            if len(tokens) > 512:
                raise AgentError("A passage exceeds the E5 token limit. Re-segment and review it before indexing.")
        # embed_documents handles batched query strings too; prefixes are supplied explicitly.
        return self.model.embed_documents(prepared)


def cosine(left, right):
    if len(left) != len(right):
        raise AgentError("Embedding dimensions differ.")
    denominator = sqrt(sum(x*x for x in left) * sum(x*x for x in right))
    return sum(x*y for x, y in zip(left, right)) / denominator if denominator else 0.0


class Retriever:
    def __init__(self, evidence_store, encoder):
        self.store = evidence_store
        self.encoder = encoder
        self.cache = {}

    def search(self, query, scheme, jurisdiction):
        facts = self.store.facts(scheme, jurisdiction)
        if not facts:
            return []
        texts = [fact.topic + " " + fact.question_hi + " " + fact.quote for fact in facts]
        cache_key = tuple((fact.id, text) for fact, text in zip(facts, texts))
        if cache_key not in self.cache:
            self.cache[cache_key] = self.encoder.encode(texts)
        query_vector = self.encoder.encode([query], query=True)[0]
        scored = [(cosine(query_vector, vector), fact)
                  for vector, fact in zip(self.cache[cache_key], facts)]
        scored.sort(key=lambda entry: (-entry[0], entry[1].id))
        return [{"id": fact.id, "score": round(score, 6), "rule": fact.rule}
                for score, fact in scored[:3] if score >= self.encoder.threshold]


def resolve_versions(facts, rule, as_of):
    """Return one applicable version and its superseded predecessors, or abstain."""
    eligible = {fact.id: fact for fact in facts if fact.rule == rule
                and date.fromisoformat(fact.effective_date) <= as_of
                and date.fromisoformat(fact.published_date) <= as_of}
    if not eligible:
        return None, [], "No effective rule."
    scopes = {(fact.scheme, fact.jurisdiction) for fact in eligible.values()}
    if len(scopes) != 1:
        return None, [], "Multiple jurisdictions were passed to policy resolution."
    retired = set()
    for fact in eligible.values():
        seen = {fact.id}
        current = fact
        while current.supersedes:
            parent = eligible.get(current.supersedes)
            if parent is None or parent.rule != fact.rule:
                return None, [], "Supersession target is missing or outside the applicable version history."
            if parent.id in seen or parent.effective_date > current.effective_date:
                return None, [], "Invalid or cyclic supersession history."
            seen.add(parent.id)
            retired.add(parent.id)
            current = parent
    live = [fact for key, fact in eligible.items() if key not in retired]
    if len(live) != 1:
        return None, [], "Conflicting rule versions require human review."
    return live[0], [fact for key, fact in eligible.items() if key in retired], ""


def rank_topics(posting, similar_postings):
    """Target JD determines coverage; deduplicated similar postings prioritize it."""
    if not isinstance(posting, dict) or not isinstance(similar_postings, list):
        raise AgentError("Use a posting object and an array of similar postings.")
    if not all(isinstance(item, dict) for item in similar_postings):
        raise AgentError("Every similar posting must be an object.")
    text = posting.get("text", "")
    if not isinstance(text, str) or len(text) > 40000:
        raise AgentError("Posting text must contain up to 40,000 characters.")
    duties = posting.get("duties") or sorted(topic_set(text))
    if not isinstance(duties, list) or not all(isinstance(topic, str) for topic in duties):
        raise AgentError("Posting duties must be a list of topic names.")
    unique_similar = {str(item.get("id", item.get("text", ""))): item for item in similar_postings}
    counts = {topic: sum(topic in set(item.get("duties") or topic_set(item.get("text", "")))
                         for item in unique_similar.values()) for topic in set(duties)}
    return sorted(set(duties), key=lambda topic: (-counts[topic], topic))
