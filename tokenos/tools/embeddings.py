"""Embedders for dense tool retrieval.

hashing : deterministic, offline, free. Signed feature hashing of words, word bigrams
          and character trigrams. It captures shared vocabulary and morphology, not
          meaning, so it is a test and CI stand-in, not a semantic model.
openai  : text-embedding-3-small through the OpenAI embeddings API (UNVERIFIED model
          availability for Nov 2026; check with `tests/test_openai_live.py`).

Vectors are cached in-process and, when a Store is given, in the `embeddings` table,
so a catalogue is embedded once per model, not once per run.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

import httpx

from tokenos.config import get_settings

_WORD = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


def _h(feature: str, dim: int) -> tuple[int, float]:
    d = hashlib.blake2b(feature.encode(), digest_size=8).digest()
    v = int.from_bytes(d, "little")
    return v % dim, 1.0 if (v >> 63) & 1 else -1.0


class HashingEmbedder:
    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _one(self, text: str) -> list[float]:
        words = _WORD.findall(text.lower().replace("_", " "))
        feats: dict[str, float] = {}
        for w in words:
            feats[f"w:{w}"] = feats.get(f"w:{w}", 0) + 1.0
            padded = f"#{w}#"
            for i in range(len(padded) - 2):
                tri = f"c:{padded[i : i + 3]}"
                feats[tri] = feats.get(tri, 0) + 0.3
        for a, b in zip(words, words[1:], strict=False):
            feats[f"b:{a}_{b}"] = feats.get(f"b:{a}_{b}", 0) + 0.7
        vec = [0.0] * self.dim
        for f, weight in feats.items():
            idx, sign = _h(f, self.dim)
            vec[idx] += sign * (1 + math.log(weight)) if weight >= 1 else sign * weight
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._one(t) for t in texts]


class OpenAIEmbedder:
    def __init__(self, model: str | None = None) -> None:
        s = get_settings()
        if not s.openai_api_key:
            raise RuntimeError("TOKENOS_OPENAI_API_KEY is required for the openai embedder")
        self.model = model or s.embedding_model
        self.name = f"openai-{self.model}"
        self._url = s.openai_base_url.rstrip("/") + "/embeddings"
        self._headers = {"Authorization": f"Bearer {s.openai_api_key}"}

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        with httpx.Client(timeout=60) as client:
            for i in range(0, len(texts), 100):
                r = client.post(
                    self._url, headers=self._headers, json={"model": self.model, "input": texts[i : i + 100]}
                )
                r.raise_for_status()
                out.extend(item["embedding"] for item in sorted(r.json()["data"], key=lambda x: x["index"]))
        return out


_MEMORY: dict[tuple[str, str], list[float]] = {}


def text_key(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:32]


def embed_cached(embedder: Embedder, texts: list[str], store=None) -> list[list[float]]:  # noqa: ANN001
    keys = [text_key(t) for t in texts]
    missing = [i for i, k in enumerate(keys) if (embedder.name, k) not in _MEMORY]
    if missing and store is not None:
        for k, vec in store.get_embeddings(embedder.name, [keys[i] for i in missing]).items():
            _MEMORY[(embedder.name, k)] = vec
        missing = [i for i in missing if (embedder.name, keys[i]) not in _MEMORY]
    if missing:
        vectors = embedder.embed([texts[i] for i in missing])
        fresh = {}
        for i, vec in zip(missing, vectors, strict=True):
            _MEMORY[(embedder.name, keys[i])] = vec
            fresh[keys[i]] = vec
        if store is not None:
            store.put_embeddings(embedder.name, fresh)
    return [_MEMORY[(embedder.name, k)] for k in keys]


def get_embedder(name: str | None = None) -> Embedder:
    name = name or get_settings().embedder
    if name == "hashing":
        return HashingEmbedder()
    if name == "openai":
        return OpenAIEmbedder()
    raise ValueError(f"unknown embedder {name!r}")


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))
