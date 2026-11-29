"""Tool registry and top-k retrieval (BM25 over name, description and parameters).

TODO(v0.2): dense retrieval, hybrid fusion, near-duplicate clustering,
dependency bundling and compact schema rendering.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Protocol

from tokenos.models import ToolSpec
from tokenos.tokens import count_json

_WORD = re.compile(r"[a-z0-9]+")
_STOP = {
    "the",
    "a",
    "an",
    "of",
    "for",
    "to",
    "and",
    "or",
    "on",
    "in",
    "is",
    "it",
    "by",
    "with",
    "this",
    "that",
    "be",
    "its",
    "as",
}


def tokenize(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower().replace("_", " ")) if w not in _STOP]


def tool_wire_format(t: ToolSpec) -> dict:
    """The exact shape sent to the LLM. Schema tokens are measured on this."""
    return {"type": "function", "name": t.name, "description": t.description, "parameters": t.input_schema}


def enrich_query(task: str) -> str:
    """Add entity-type words the task implies but rarely states (an email implies 'customer email')."""
    extra = []
    if re.search(r"\S+@\S+", task):
        extra.append("customer email")
    if re.search(r"\b[A-Z][a-z]+ [A-Z][a-z]+\b", task):
        extra.append("customer name")
    if re.search(r"\border\b", task, re.I):
        extra.append("orders order_id status")
    if re.search(r"\b\d+ units? of\b|\border for \d+\b", task, re.I):
        extra.append("find product catalogue product_id")
    return task + " " + " ".join(extra)


class ToolRetriever(Protocol):
    def select(self, query: str, token_budget: int, top_k: int) -> list[ToolSpec]: ...


class ToolRegistry:
    def __init__(self, tools: list[ToolSpec]) -> None:
        self.tools = []
        for t in tools:
            t = t.model_copy(update={"schema_tokens": count_json(tool_wire_format(t))})
            self.tools.append(t)
        self._docs = [self._doc_terms(t) for t in self.tools]
        self._df = Counter(term for doc in self._docs for term in set(doc))
        self._avgdl = sum(len(d) for d in self._docs) / max(1, len(self._docs))

    @staticmethod
    def _doc_terms(t: ToolSpec) -> list[str]:
        params = " ".join(t.input_schema.get("properties", {}).keys())
        return tokenize(f"{t.name} {t.name} {t.description} {params}")

    def bm25(
        self, query: str, k1: float = 1.2, b: float = 0.75, name_boost: float = 1.5
    ) -> list[tuple[float, ToolSpec]]:
        """BM25 plus a bonus for each query term that appears in the tool's name."""
        q = tokenize(query)
        n = len(self.tools)
        scored = []
        for doc, tool in zip(self._docs, self.tools, strict=True):
            tf = Counter(doc)
            s = 0.0
            for term in q:
                if term not in tf:
                    continue
                idf = math.log(1 + (n - self._df[term] + 0.5) / (self._df[term] + 0.5))
                s += idf * tf[term] * (k1 + 1) / (tf[term] + k1 * (1 - b + b * len(doc) / self._avgdl))
            name_terms = set(tokenize(tool.name))
            s += name_boost * sum(1 for term in set(q) if term in name_terms)
            scored.append((s, tool))
        scored.sort(key=lambda x: (-x[0], x[1].name))
        return scored

    def select(self, query: str, token_budget: int, top_k: int) -> list[ToolSpec]:
        """Highest-scoring tools that fit both top_k and the tool-schema token budget."""
        chosen, used = [], 0
        for score, tool in self.bm25(enrich_query(query)):
            if len(chosen) >= top_k or score <= 0:
                break
            if used + tool.schema_tokens > token_budget:
                continue
            chosen.append(tool)
            used += tool.schema_tokens
        return chosen
