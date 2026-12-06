"""Tool registry and selection.

Selection for one run:
1. Rank every tool by Reciprocal Rank Fusion of BM25 (name-boosted), dense cosine and
   tool-name coverage.
2. Walk the ranking for `top_k` primary tools. Of each cluster of near-duplicates
   (dense cosine at or above CLUSTER_THRESHOLD) only the best-ranked member is kept,
   so the model is not shown several copies of one idea.
3. Bundle dependencies: each ID-like required parameter (`*_id`, `*_token`) that the
   task does not state literally is resolved to the best-ranked read-only tool that
   produces it (its description names the field, and it does not need that field
   itself), transitively up to MAX_DEPTH.
4. Fit the tool-schema budget, rendering a tool compactly when the full form would
   not fit.

`Selection.ranked` keeps the full ranking, from which the cache planner takes the
next candidates when it fills the stable prefix up to the provider's cache threshold.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

from tokenos.models import ToolSpec
from tokenos.tokens import count_json
from tokenos.tools.embeddings import Embedder, HashingEmbedder, cosine, embed_cached
from tokenos.tools.render import render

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
    "at",
    "them",
    "their",
}
_ID_PARAM = re.compile(r".*(_id|_token)$")
# Literal identifiers a task may state directly, per parameter.
_LITERALS = {
    "order_id": r"\bO\d{3,}\b",
    "customer_id": r"\bC\d{3,}\b",
    "product_id": r"\bP\d{3,}\b",
    "event_id": r"\bEV\d{3,}\b",
    "ticket_id": r"\bT\d{3,}\b",
}

CLUSTER_THRESHOLD = 0.88
MAX_DEPTH = 3
RRF_K = 60


def _stem(w: str) -> str:
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w


def tokenize(text: str) -> list[str]:
    return [_stem(w) for w in _WORD.findall(text.lower().replace("_", " ")) if w not in _STOP]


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
    if re.search(r"\b\d{4}-\d{2}-\d{2}\b", task):
        extra.append("calendar date")
    return task + " " + " ".join(extra)


def required_ids(t: ToolSpec) -> list[str]:
    return [p for p in t.input_schema.get("required", []) if _ID_PARAM.match(p)]


@dataclass
class Selection:
    tools: list[ToolSpec]
    ranked: list[ToolSpec]  # full ranking, best first
    bundled: dict[str, list[str]] = field(default_factory=dict)  # primary -> dependencies added for it
    suppressed: list[str] = field(default_factory=list)  # near-duplicates left out
    compacted: list[str] = field(default_factory=list)

    @property
    def names(self) -> set[str]:
        return {t.name for t in self.tools}


class ToolRegistry:
    def __init__(
        self, tools: list[ToolSpec], model: str | None = None, embedder: Embedder | None = None, store=None
    ) -> None:  # noqa: ANN001
        self.model = model
        self.embedder = embedder or HashingEmbedder()
        self.store = store
        self.tools = [self._measure(t) for t in tools]
        self.by_name = {t.name: t for t in self.tools}
        self._docs = [self._doc_terms(t) for t in self.tools]
        self._df = Counter(term for doc in self._docs for term in set(doc))
        self._avgdl = sum(len(d) for d in self._docs) / max(1, len(self._docs))
        self._vecs = embed_cached(self.embedder, [self._dense_text(t) for t in self.tools], store)
        self._cluster = self._clusters()
        self._producers = self._producer_index()

    # ------------------------------------------------------------ measuring
    def _measure(self, t: ToolSpec) -> ToolSpec:
        return t.model_copy(update={"schema_tokens": count_json(tool_wire_format(t), self.model, "tool_schema")})

    def schema_tokens(self, t: ToolSpec, level: str) -> int:
        return count_json(tool_wire_format(render(t, level)), self.model, "tool_schema")

    @staticmethod
    def _doc_terms(t: ToolSpec) -> list[str]:
        params = " ".join(t.input_schema.get("properties", {}).keys())
        return tokenize(f"{t.name} {t.name} {t.description} {params}")

    @staticmethod
    def _dense_text(t: ToolSpec) -> str:
        return f"{t.name.replace('_', ' ')}: {t.description}"

    # -------------------------------------------------------------- ranking
    def bm25(self, query: str, k1: float = 1.2, b: float = 0.75, name_boost: float = 1.5) -> dict[str, float]:
        q = tokenize(query)
        n = len(self.tools)
        scores = {}
        for doc, tool in zip(self._docs, self.tools, strict=True):
            tf = Counter(doc)
            s = 0.0
            for term in q:
                if term in tf:
                    idf = math.log(1 + (n - self._df[term] + 0.5) / (self._df[term] + 0.5))
                    s += idf * tf[term] * (k1 + 1) / (tf[term] + k1 * (1 - b + b * len(doc) / self._avgdl))
            name_terms = set(tokenize(tool.name))
            s += name_boost * sum(1 for term in set(q) if term in name_terms)
            scores[tool.name] = s
        return scores

    def dense(self, query: str) -> dict[str, float]:
        qv = embed_cached(self.embedder, [query], self.store)[0]
        return {t.name: cosine(qv, v) for t, v in zip(self.tools, self._vecs, strict=True)}

    def name_coverage(self, query: str) -> dict[str, float]:
        """Share of the tool's name words that the task uses: 'cancel_order' for 'Cancel the ... order'."""
        q = set(tokenize(query))
        out = {}
        for t in self.tools:
            words = tokenize(t.name)
            out[t.name] = sum(1 for w in words if w in q) / len(words) if words else 0.0
        return out

    def rank(self, query: str) -> list[tuple[float, ToolSpec]]:
        """Reciprocal Rank Fusion of BM25, dense similarity and name coverage (computed on the raw task)."""
        q = enrich_query(query)
        fused: dict[str, float] = {t.name: 0.0 for t in self.tools}
        bm = self.bm25(q)
        cover = self.name_coverage(query)
        cover_scores = {n: cover[n] + 1e-3 * bm[n] for n in cover}  # ties broken by BM25
        for scores in (bm, self.dense(q), cover_scores):
            order = sorted(scores, key=lambda name: (-scores[name], name))
            for r, name in enumerate(order):
                fused[name] += 1.0 / (RRF_K + r + 1)
        return sorted(((fused[t.name], t) for t in self.tools), key=lambda x: (-x[0], x[1].name))

    # ------------------------------------------------------ structure of the catalogue
    def _clusters(self) -> dict[str, int]:
        parent = list(range(len(self.tools)))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for i in range(len(self.tools)):
            for j in range(i + 1, len(self.tools)):
                if cosine(self._vecs[i], self._vecs[j]) >= CLUSTER_THRESHOLD:
                    parent[find(i)] = find(j)
        return {t.name: find(i) for i, t in enumerate(self.tools)}

    def _producer_index(self) -> dict[str, list[str]]:
        """ID field -> read-only tools whose description names it and that do not need it themselves."""
        fields = {p for t in self.tools for p in required_ids(t)}
        index: dict[str, list[str]] = {f: [] for f in fields}
        for t in self.tools:
            if t.side_effect != "read":
                continue
            text = t.description.lower()
            for f in fields:
                if f in text and f not in t.input_schema.get("required", []):
                    index[f].append(t.name)
        return index

    def _deps(self, tool: ToolSpec, task: str, rank_pos: dict[str, int], have: set[str], depth: int = 0) -> list[str]:
        if depth >= MAX_DEPTH:
            return []
        out: list[str] = []
        for p in required_ids(tool):
            lit = _LITERALS.get(p)
            if lit and re.search(lit, task):
                continue
            producers = self._producers.get(p, [])
            if any(name in have or name in out for name in producers):
                continue
            if not producers:
                continue
            best = min(producers, key=lambda name: rank_pos[name])
            out.append(best)
            out.extend(
                d for d in self._deps(self.by_name[best], task, rank_pos, have | set(out), depth + 1) if d not in out
            )
        return out

    # ------------------------------------------------------------ selection
    def select(self, query: str, token_budget: int, top_k: int) -> Selection:
        ranked = [t for _, t in self.rank(query)]
        rank_pos = {t.name: i for i, t in enumerate(ranked)}
        chosen: list[ToolSpec] = []
        have: set[str] = set()
        used = 0
        sel = Selection(tools=chosen, ranked=ranked)
        cluster_seen: set[int] = set()
        primaries = 0

        def add(t: ToolSpec) -> bool:
            nonlocal used
            for level in ("full", "compact"):
                cost = self.schema_tokens(t, level)
                if used + cost <= token_budget:
                    chosen.append(render(t, level).model_copy(update={"schema_tokens": cost}))
                    have.add(t.name)
                    used += cost
                    if level == "compact":
                        sel.compacted.append(t.name)
                    return True
            return False

        for t in ranked:
            if primaries >= top_k:
                break
            if t.name in have:
                continue
            c = self._cluster[t.name]
            if c in cluster_seen:
                sel.suppressed.append(t.name)
                continue
            deps = [d for d in self._deps(t, query, rank_pos, have) if d not in have]
            bundle_cost = sum(self.schema_tokens(self.by_name[n], "compact") for n in [t.name, *deps])
            if used + bundle_cost > token_budget:
                continue
            if not add(t):
                continue
            cluster_seen.add(c)
            primaries += 1
            added = [d for d in deps if add(self.by_name[d])]
            if added:
                sel.bundled[t.name] = added
        return sel

    def schema_total(self, tools: list[ToolSpec]) -> int:
        return sum(t.schema_tokens for t in tools)
