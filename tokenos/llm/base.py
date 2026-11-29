"""Provider-neutral LLM interface (design decision 6)."""

from __future__ import annotations

from typing import Protocol

from tokenos.models import LLMRequest, LLMResponse


class LLMAdapter(Protocol):
    name: str

    async def generate(self, request: LLMRequest) -> LLMResponse: ...


def get_llm(model: str) -> LLMAdapter:
    if model == "mock":
        from tokenos.llm.mock import MockLLM

        return MockLLM()
    if model.startswith("gpt-"):
        from tokenos.llm.openai_responses import OpenAIResponsesAdapter

        return OpenAIResponsesAdapter(model)
    raise ValueError(f"unknown model {model!r}")
