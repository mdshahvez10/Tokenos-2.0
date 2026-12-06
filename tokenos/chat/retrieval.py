"""Hybrid retrieval over arbitrary passages: the same technique TokenOS uses for tools.

BM25 (keywords) and dense similarity (embeddings) are fused with Reciprocal Rank Fusion, so a
passage that is strong on either signal ranks well. Used for document chunks (RAG) and for
older conversation turns (context memory).
"""

from __future__ import annotations

import math
from collections import Counter

from tokenos.tools.embeddings import Embedder, HashingEmbedder, cosine, embed_cached
from tokenos.tools.registry import tokenize

RRF_K = 60


class HybridIndex:
    def __init__(self, texts: list[str], embedder: Embedder | None = None) -> None:
        self.embedder = embedder or HashingEmbedder()
        self.texts: list[str] = []
        self._docs: list[list[str]] = []
        self._vecs: list[list[float]] = []
        self.add(texts)

    def add(self, texts: list[str]) -> None:
        if not texts:
            return
        self.texts.extend(texts)
        self._docs.extend(tokenize(t) for t in texts)
        self._vecs.extend(embed_cached(self.embedder, texts))
        self._df = Counter(term for doc in self._docs for term in set(doc))
        self._avgdl = sum(len(d) for d in self._docs) / max(1, len(self._docs))

    def __len__(self) -> int:
        return len(self.texts)

    def _bm25(self, query: str, k1: float = 1.2, b: float = 0.75) -> list[float]:
        q = tokenize(query)
        n = len(self._docs)
        out = []
        for doc in self._docs:
            tf = Counter(doc)
            s = 0.0
            for term in q:
                if term in tf:
                    idf = math.log(1 + (n - self._df[term] + 0.5) / (self._df[term] + 0.5))
                    s += idf * tf[term] * (k1 + 1) / (tf[term] + k1 * (1 - b + b * len(doc) / max(self._avgdl, 1)))
            out.append(s)
        return out

    def search(self, query: str, k: int, among: list[int] | None = None) -> list[tuple[int, float]]:
        """Top-k (index, fused score), best first. `among` limits the candidates."""
        if not self.texts or k <= 0:
            return []
        ids = list(range(len(self.texts))) if among is None else list(among)
        if not ids:
            return []
        bm = self._bm25(query)
        qv = embed_cached(self.embedder, [query])[0]
        dense = {i: cosine(qv, self._vecs[i]) for i in ids}
        fused = dict.fromkeys(ids, 0.0)
        for scores in ({i: bm[i] for i in ids}, dense):
            for rank, i in enumerate(sorted(ids, key=lambda i: (-scores[i], i))):
                fused[i] += 1.0 / (RRF_K + rank + 1)
        # A passage with no keyword overlap and little semantic overlap is not evidence.
        keep = [i for i in ids if bm[i] > 0 or dense[i] > 0.15]
        return sorted(((i, fused[i]) for i in keep), key=lambda x: -x[1])[:k]
